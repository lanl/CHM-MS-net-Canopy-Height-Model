"""Distribution-level comparison of AlphaEarth embedding vectors.

This module provides end-to-end comparison of sites or site groups based on
their AlphaEarth embeddings.  The main entry point loads rasters, clusters them,
and computes similarity scores using Optimal Transport (EMD) or Maximum Mean
Discrepancy (MMD).

Two comparison methods are provided:

* HDBSCAN clustering followed by Optimal Transport using cosine distance as
  the transport cost.  HDBSCAN supplies an adaptive number of clusters.  The
  vectors themselves are retained; cluster centroids are not used as the
  comparison representation.
* RBF-kernel Maximum Mean Discrepancy (MMD), which compares the sampled
  distributions directly without clustering.

Both methods convert their distance to a bounded similarity with
``exp(-distance)``.  This is a monotonic distance-to-similarity transform and
does not require assuming a maximum distance for MMD.

Usage:
    python infer/simAE.py --model-loc path/to/checkpoint.ckpt \
        --sites fs_train tt_train --sites fw_train os_train --method both
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hdbscan
import numpy as np
import ot
import pandas as pd
import rasterio
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import normalize

# Allow imports from prepTrainInputs and ms_net
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from prepTrainInputs.utils import dequantize_int8_to_float32
    from ms_net.pore_utils_2D import load_hparams
    from site_config import load_global_vars
    from treelist_evaluation import _extract_model_name
finally:
    sys.path.pop(0)


def _validate_vectors(vectors: np.ndarray, name: str) -> np.ndarray:
    """Validate and return a finite two-dimensional float array."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array; got {array.shape}")
    if array.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one vector")
    if array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one embedding dimension")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def cluster_aef_vectors(
    vectors: np.ndarray,
    min_cluster_size: int = 100,
    min_samples: Optional[int] = 10,
) -> Tuple[np.ndarray, int]:
    """Cluster AEF vectors with HDBSCAN's automatic cluster selection.

    HDBSCAN labels low-density/noise vectors -1.  Noise is retained by
    downstream comparison functions as a valid group, rather than discarded.

    Args:
        vectors: Array with shape (n_vectors, n_dimensions).
        min_cluster_size: Smallest cluster HDBSCAN may return.
        min_samples: HDBSCAN density parameter. None lets HDBSCAN choose
            its default behavior.

    Returns:
        (labels, n_clusters) where labels has one label per vector and
        n_clusters excludes the noise label.
    """
    vectors = _validate_vectors(vectors, "vectors")
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be at least 2")
    if min_samples is not None and min_samples < 1:
        raise ValueError("min_samples must be at least 1 or None")

    print(
        f"Clustering {len(vectors)} AEF vectors with HDBSCAN "
        f"(min_cluster_size={min_cluster_size}, min_samples={min_samples})"
    )
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        core_dist_n_jobs=-1,
    )
    labels = clusterer.fit_predict(vectors).astype(np.int32, copy=False)
    n_clusters = len(set(labels.tolist()) - {-1})
    print(f"HDBSCAN found {n_clusters} clusters and {(labels == -1).sum()} noise vectors")
    return labels, n_clusters


def subsample_clusters(
    vectors: np.ndarray,
    labels: np.ndarray,
    cluster_sample_percentage: Optional[float] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratify vector sampling by cluster, including HDBSCAN noise.

    A percentage of 100 (or None) retains every vector.  Percentages below
    100 retain approximately that fraction independently within every cluster
    and the noise group.  At least one vector is retained from every non-empty
    group.

    Args:
        vectors: Array with shape (n_vectors, n_dimensions).
        labels: HDBSCAN labels with shape (n_vectors,); -1 is noise.
        cluster_sample_percentage: Percentage in (0, 100]. None means
            100 percent.
        seed: Seed for reproducible within-group sampling.

    Returns:
        The sampled vectors and corresponding labels.
    """
    vectors = _validate_vectors(vectors, "vectors")
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(vectors):
        raise ValueError("labels must be one-dimensional and match vectors")
    if cluster_sample_percentage is None:
        percentage = 100.0
    else:
        percentage = float(cluster_sample_percentage)
        if not 0.0 < percentage <= 100.0:
            raise ValueError("cluster_sample_percentage must be in (0, 100]")

    rng = np.random.default_rng(seed)
    selected_indices = []
    for cluster_label in np.unique(labels):
        group_indices = np.flatnonzero(labels == cluster_label)
        n_keep = len(group_indices) if percentage == 100.0 else max(
            1, int(np.ceil(len(group_indices) * percentage / 100.0))
        )
        if n_keep < len(group_indices):
            group_indices = rng.choice(group_indices, size=n_keep, replace=False)
        selected_indices.append(group_indices)

    indices = np.concatenate(selected_indices)
    rng.shuffle(indices)
    return vectors[indices], labels[indices]


def _cluster_group_counts(labels: np.ndarray) -> Dict[int, int]:
    """Return counts for clusters and the retained noise group."""
    unique, counts = np.unique(labels, return_counts=True)
    return {int(label): int(count) for label, count in zip(unique, counts)}


def _weighted_cosine_summary(
    cosine_similarity: np.ndarray,
    transport_plan: np.ndarray,
) -> Tuple[float, float]:
    """Summarize normalized cosine similarities under an OT plan."""
    normalized_similarity = (cosine_similarity + 1.0) / 2.0
    plan_mass = transport_plan.sum()
    if plan_mass <= 0:
        return float("nan"), float("nan")
    weights = transport_plan / plan_mass
    mean = float(np.sum(weights * normalized_similarity))
    variance = float(np.sum(weights * (normalized_similarity - mean) ** 2))
    return mean, float(np.sqrt(max(variance, 0.0)))


def compare_vector_sets_emd(
    vectors_A: np.ndarray,
    labels_A: np.ndarray,
    vectors_B: np.ndarray,
    labels_B: np.ndarray,
    cluster_sample_percentage: Optional[float] = None,
    seed: int = 42,
) -> Tuple[float, Dict[str, Any]]:
    """Compare two clustered vector sets with cosine-cost Optimal Transport.

    The transport mass is uniform over the retained vectors.  Stratified
    sampling is optional and is controlled by cluster_sample_percentage;
    because each cluster is sampled proportionally, the resulting empirical
    distribution preserves the cluster proportions.  The full vectors are
    compared rather than cluster means.

    Returns:
        (similarity, metadata). Similarity is exp(-EMD) in (0, 1].
        Metadata includes the weighted mean/std of normalized pairwise cosine
        similarities under the optimal transport plan.
    """
    start = time.perf_counter()
    vectors_A, labels_A = subsample_clusters(
        vectors_A, labels_A, cluster_sample_percentage, seed
    )
    vectors_B, labels_B = subsample_clusters(
        vectors_B, labels_B, cluster_sample_percentage, seed + 1
    )

    # Cosine distance is well-defined for nonzero embeddings. Zero vectors
    # have no direction; normalize() leaves them zero, yielding cosine 0.
    normalized_A = normalize(vectors_A, norm="l2", axis=1)
    normalized_B = normalize(vectors_B, norm="l2", axis=1)
    cosine_similarity = normalized_A @ normalized_B.T
    cost_matrix = np.clip(1.0 - cosine_similarity, 0.0, 2.0).astype(np.float64)
    weights_A = np.full(len(vectors_A), 1.0 / len(vectors_A), dtype=np.float64)
    weights_B = np.full(len(vectors_B), 1.0 / len(vectors_B), dtype=np.float64)

    print(
        f"Computing Optimal Transport for {len(vectors_A)} x {len(vectors_B)} "
        "retained vectors"
    )
    transport_plan = ot.emd(weights_A, weights_B, cost_matrix)
    emd_distance = float(np.sum(transport_plan * cost_matrix))
    similarity = float(np.exp(-emd_distance))
    cosine_mean, cosine_std = _weighted_cosine_summary(
        cosine_similarity, transport_plan
    )
    elapsed = time.perf_counter() - start

    metadata = {
        "method": "emd",
        "emd_distance": emd_distance,
        "similarity_mean": similarity,
        "similarity_std": cosine_std,
        "weighted_normalized_cosine_mean": cosine_mean,
        "weighted_normalized_cosine_std": cosine_std,
        "n_clusters_A": len(set(labels_A.tolist()) - {-1}),
        "n_clusters_B": len(set(labels_B.tolist()) - {-1}),
        "cluster_counts_A": _cluster_group_counts(labels_A),
        "cluster_counts_B": _cluster_group_counts(labels_B),
        "n_samples_A": len(vectors_A),
        "n_samples_B": len(vectors_B),
        "cluster_sample_percentage": (
            100.0 if cluster_sample_percentage is None else cluster_sample_percentage
        ),
        "elapsed_seconds": elapsed,
    }
    print(
        f"EMD distance={emd_distance:.6f}, similarity={similarity:.6f}, "
        f"elapsed={elapsed:.2f}s"
    )
    return similarity, metadata


def _median_heuristic_gamma(vectors_A: np.ndarray, vectors_B: np.ndarray) -> float:
    """Calculate RBF gamma from the positive combined-sample median distance."""
    combined = np.vstack((vectors_A, vectors_B))
    distances = pairwise_distances(combined, metric="euclidean")
    positive_distances = distances[distances > 0]
    if positive_distances.size == 0:
        return 1.0
    median_distance = float(np.median(positive_distances))
    return 1.0 / (2.0 * median_distance * median_distance)


def compare_vector_sets_mmd(
    vectors_A: np.ndarray,
    vectors_B: np.ndarray,
    gamma: Optional[float] = None,
    subsample_size: Optional[int] = None,
    seed: int = 42,
) -> Tuple[float, Dict[str, Any]]:
    """Compare two vector distributions with RBF-kernel MMD.

    MMD compares the full empirical distributions without clustering.  If
    subsample_size is supplied, each input is sampled independently to at
    most that many vectors for the quadratic kernel calculation.

    The returned similarity is exp(-MMD).  The metadata's kernel mean/std
    describe the cross-site RBF similarities and are useful spread diagnostics;
    they are not additional MMD values.
    """
    start = time.perf_counter()
    vectors_A = _validate_vectors(vectors_A, "vectors_A")
    vectors_B = _validate_vectors(vectors_B, "vectors_B")
    rng = np.random.default_rng(seed)

    if subsample_size is not None:
        if subsample_size < 1:
            raise ValueError("subsample_size must be at least 1 or None")
        if len(vectors_A) > subsample_size:
            vectors_A = vectors_A[rng.choice(len(vectors_A), subsample_size, replace=False)]
        if len(vectors_B) > subsample_size:
            vectors_B = vectors_B[rng.choice(len(vectors_B), subsample_size, replace=False)]

    if gamma is None:
        gamma = _median_heuristic_gamma(vectors_A, vectors_B)
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a finite positive number")

    print(
        f"Computing RBF MMD for {len(vectors_A)} and {len(vectors_B)} vectors "
        f"(gamma={gamma:.6g})"
    )
    kernel_AA = rbf_kernel(vectors_A, vectors_A, gamma=gamma)
    kernel_BB = rbf_kernel(vectors_B, vectors_B, gamma=gamma)
    kernel_AB = rbf_kernel(vectors_A, vectors_B, gamma=gamma)
    mmd_squared = float(kernel_AA.mean() + kernel_BB.mean() - 2.0 * kernel_AB.mean())
    mmd_distance = float(np.sqrt(max(mmd_squared, 0.0)))
    similarity = float(np.exp(-mmd_distance))
    elapsed = time.perf_counter() - start

    metadata = {
        "method": "mmd",
        "mmd_squared": mmd_squared,
        "mmd_distance": mmd_distance,
        "similarity_mean": similarity,
        "similarity_std": float(kernel_AB.std()),
        "cross_kernel_mean": float(kernel_AB.mean()),
        "cross_kernel_std": float(kernel_AB.std()),
        "gamma": gamma,
        "n_samples_A": len(vectors_A),
        "n_samples_B": len(vectors_B),
        "elapsed_seconds": elapsed,
    }
    print(
        f"MMD distance={mmd_distance:.6f}, similarity={similarity:.6f}, "
        f"elapsed={elapsed:.2f}s"
    )
    return similarity, metadata


def compare_sites(
    site_A_vectors: np.ndarray,
    site_B_vectors: np.ndarray,
    method: str = "emd",
    **kwargs: Any,
) -> Tuple[float, Dict[str, Any]]:
    """Compare two arbitrary vector sets with emd or mmd.

    For method='emd', vectors are clustered independently with HDBSCAN
    before comparison. Supported kwargs are min_cluster_size,
    min_samples, cluster_sample_percentage, and seed.

    For method='mmd', supported kwargs are gamma, subsample_size,
    and seed.
    """
    method = method.lower()
    if method == "mmd":
        return compare_vector_sets_mmd(site_A_vectors, site_B_vectors, **kwargs)
    if method != "emd":
        raise ValueError("method must be either 'emd' or 'mmd'")

    vectors_A = _validate_vectors(site_A_vectors, "site_A_vectors")
    vectors_B = _validate_vectors(site_B_vectors, "site_B_vectors")
    min_cluster_size = kwargs.pop("min_cluster_size", 100)
    min_samples = kwargs.pop("min_samples", 10)
    cluster_sample_percentage = kwargs.pop("cluster_sample_percentage", None)
    seed = kwargs.pop("seed", 42)
    if kwargs:
        raise TypeError(f"Unexpected EMD arguments: {sorted(kwargs)}")

    labels_A, _ = cluster_aef_vectors(vectors_A, min_cluster_size, min_samples)
    labels_B, _ = cluster_aef_vectors(vectors_B, min_cluster_size, min_samples)
    return compare_vector_sets_emd(
        vectors_A,
        labels_A,
        vectors_B,
        labels_B,
        cluster_sample_percentage=cluster_sample_percentage,
        seed=seed,
    )


# ────────────────────────────────────────────────────────────────────
# High-Level Workflow: Load, Prepare, Compare
# ────────────────────────────────────────────────────────────────────


def load_aef_vectors(
    site_data_paths: Dict[str, str],
    max_vectors: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and sample AEF vectors from site rasters proportionally.

    Reads each site's ae_source.tif, drops pixels with -128 in any band,
    allocates samples proportionally to valid pixel count, and returns int8
    vectors with site labels.

    Args:
        site_data_paths: Dict mapping site names to their {site}_data paths.
        max_vectors: Total vectors to sample across all sites.
        seed: Random seed for reproducible sampling.

    Returns:
        ``(vectors_int8, site_labels)`` where vectors_int8 is (N, 64) int8
        and site_labels is (N,) with one integer label per vector encoding
        which site it came from.
    """
    rng = np.random.default_rng(seed)
    site_names = sorted(site_data_paths.keys())
    
    # Read each raster and count valid pixels
    print(f"Loading AEF rasters for {len(site_names)} site(s)...")
    site_data = []
    for site_name in site_names:
        ae_source_path = os.path.join(site_data_paths[site_name], "ae", "ae_source.tif")
        if not os.path.isfile(ae_source_path):
            raise FileNotFoundError(f"AEF raster not found: {ae_source_path}")
        
        with rasterio.open(ae_source_path) as src:
            if src.count != 64:
                raise ValueError(f"{ae_source_path}: expected 64 bands, found {src.count}")
            if src.dtypes[0] != "int8":
                raise ValueError(f"{ae_source_path}: expected int8, found {src.dtypes[0]}")
            
            # Read as (64, H, W) → (H*W, 64)
            data = src.read().reshape(64, -1).T.astype(np.int8, copy=False)
        
        # Drop pixels with -128 in any band (NoData)
        valid_mask = (data != -128).all(axis=1)
        valid_data = data[valid_mask]
        
        site_data.append({
            "name": site_name,
            "vectors": valid_data,
            "count": len(valid_data),
        })
        print(f"  {site_name}: {len(valid_data):,} valid pixels (dropped {(~valid_mask).sum():,} NoData)")
    
    # Allocate samples proportionally
    total_valid = sum(s["count"] for s in site_data)
    if total_valid == 0:
        raise ValueError("No valid pixels found in any site")
    
    actual_max = min(max_vectors, total_valid)
    print(f"Sampling {actual_max:,} vectors proportionally from {total_valid:,} total valid pixels")
    
    sampled_vectors = []
    sampled_labels = []
    
    for idx, site_info in enumerate(site_data):
        proportion = site_info["count"] / total_valid
        n_sample = int(np.round(actual_max * proportion))
        n_sample = max(1, min(n_sample, site_info["count"]))  # At least 1, at most all
        
        indices = rng.choice(site_info["count"], size=n_sample, replace=False)
        sampled_vectors.append(site_info["vectors"][indices])
        sampled_labels.append(np.full(n_sample, idx, dtype=np.int32))
        print(f"  {site_info['name']}: sampled {n_sample:,} vectors ({proportion*100:.1f}%)")
    
    vectors_int8 = np.vstack(sampled_vectors)
    site_labels = np.concatenate(sampled_labels)
    
    # Shuffle to avoid site-ordering artifacts
    shuffle_idx = rng.permutation(len(vectors_int8))
    return vectors_int8[shuffle_idx], site_labels[shuffle_idx]



def prepare_vector_set(
    site_data_paths: Dict[str, str],
    max_cluster_vectors: int,
    max_compare_vectors: int,
    min_cluster_fraction: float,
    explicit_percentage: Optional[float],
    seed: int,
) -> Dict[str, Any]:
    """Load, dequantize, cluster, and subsample a vector set.

    Returns:
        Dict with keys: vectors (float32), labels (int32), cluster_counts,
        site_names, n_clusters, sample_params.
    """
    start = time.perf_counter()
    
    # Load int8 vectors
    vectors_int8, site_labels = load_aef_vectors(site_data_paths, max_cluster_vectors, seed)
    
    # Dequantize to float32
    print(f"Dequantizing {len(vectors_int8):,} int8 vectors to float32...")
    vectors_float32 = dequantize_int8_to_float32(vectors_int8).astype(np.float32)
    
    # Cluster with size-relative threshold
    min_cluster_size = max(2, int(np.ceil(len(vectors_float32) * min_cluster_fraction)))
    print(f"Clustering with min_cluster_size={min_cluster_size} ({min_cluster_fraction*100:.1f}% of sample)")
    labels, n_clusters = cluster_aef_vectors(vectors_float32, min_cluster_size, min_samples=10)
    
    # Determine stratified subsample percentage
    if explicit_percentage is not None:
        percentage = explicit_percentage
        print(f"Using explicit cluster sample percentage: {percentage:.1f}%")
    else:
        percentage = min(100.0, (max_compare_vectors / len(vectors_float32)) * 100.0)
        print(f"Auto-calculated cluster sample percentage: {percentage:.1f}% (target {max_compare_vectors:,} vectors)")
    
    # Subsample
    vectors_sampled, labels_sampled = subsample_clusters(
        vectors_float32, labels, percentage, seed
    )
    
    elapsed = time.perf_counter() - start
    print(f"Prepared {len(vectors_sampled):,} vectors in {elapsed:.2f}s\n")
    
    return {
        "vectors": vectors_sampled,
        "labels": labels_sampled,
        "cluster_counts": _cluster_group_counts(labels_sampled),
        "site_names": sorted(site_data_paths.keys()),
        "n_clusters": n_clusters,
        "sample_params": {
            "max_cluster_vectors": max_cluster_vectors,
            "max_compare_vectors": max_compare_vectors,
            "min_cluster_fraction": min_cluster_fraction,
            "explicit_percentage": explicit_percentage,
            "seed": seed,
        },
    }


def _get_cache_path(checkpoint_path: str) -> Path:
    """Return path to aef_reference.npz in the checkpoint's version directory."""
    version_dir = Path(checkpoint_path).parents[1]
    return version_dir / "aef_reference.npz"


def compute_similarity(
    model_loc: str,
    sites: List[str],
    output_path: str,
    method: str = 'both',
    max_cluster_vectors: int = 20000,
    max_compare_vectors: int = 5000,
    min_cluster_fraction: float = 0.01,
    cluster_sample_percentage: Optional[float] = None,
    seed: int = 42,
    rebuild_reference: bool = False,
) -> str:
    """Compute AEF similarity for a list of sites.
    
    This is the core similarity computation function that can be called
    programmatically from other scripts (e.g., main.py). Each site is
    compared individually to the reference set.
    
    Parameters
    ----------
    model_loc : str
        Path to model checkpoint (.ckpt). Reference sites are loaded from
        the checkpoint's hparams.yaml.
    sites : List[str]
        List of site names to compare (e.g., ['fs_1k', 'tt_1k', 'os_1k']).
        Each site is compared separately to the reference set.
    output_path : str
        Full path for output CSV file (including filename).
    method : str, optional
        Comparison method: 'emd', 'mmd', or 'both' (default: 'both').
    max_cluster_vectors : int, optional
        Total vectors to sample before clustering (default: 20000).
    max_compare_vectors : int, optional
        Target vectors per set for comparison (default: 5000).
    min_cluster_fraction : float, optional
        HDBSCAN min_cluster_size as fraction of sample (default: 0.01).
    cluster_sample_percentage : float, optional
        Explicit stratified subsample percentage. If None, auto-calculated.
    seed : int, optional
        Random seed for reproducibility (default: 42).
    rebuild_reference : bool, optional
        Force rebuild of cached reference set (default: False).
    
    Returns
    -------
    str
        Path to the generated CSV file (same as output_path).
    
    Raises
    ------
    SystemExit
        If required files or directories are not found.
    """
    # Convert single sites to groups for processing
    site_groups = [[site] for site in sites]
    
    # Load global config
    global_vars = load_global_vars()
    project_dir = global_vars["project_dir"]
    project_parent = os.path.abspath(os.path.join(project_dir, ".."))
    
    # Load reference sites from hparams
    hparams_path = os.path.join(os.path.dirname(os.path.dirname(model_loc)), "hparams.yaml")
    if not os.path.isfile(hparams_path):
        print(f"ERROR: hparams.yaml not found at {hparams_path}")
        print(f"Expected structure: .../version_X/checkpoints/model.ckpt → .../version_X/hparams.yaml")
        sys.exit(1)
    
    hparams = load_hparams(hparams_path)
    ref_site_names = hparams.get("sites", [])
    ref_data_paths = hparams.get("data_paths", {})
    
    if not ref_site_names or not ref_data_paths:
        print(f"ERROR: hparams.yaml missing 'sites' or 'data_paths'")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print(f"Reference sites (from {hparams_path}):")
    for site in ref_site_names:
        print(f"  {site}: {ref_data_paths.get(site, 'MISSING')}")
    print(f"{'='*70}\n")
    
    # Prepare or load reference set
    cache_path = _get_cache_path(model_loc)
    cache_params = {
        "max_cluster_vectors": max_cluster_vectors,
        "seed": seed,
        "ref_sites": tuple(sorted(ref_site_names)),
    }
    
    ref_set = None
    if not rebuild_reference:
        cached_data = load_reference_cache(cache_path, cache_params)
        if cached_data is not None:
            vectors_int8, site_labels = cached_data
            print(f"Dequantizing cached reference vectors...")
            vectors_float32 = dequantize_int8_to_float32(vectors_int8).astype(np.float32)
            
            # Still need to cluster and subsample
            min_cluster_size = max(2, int(np.ceil(len(vectors_float32) * min_cluster_fraction)))
            labels, n_clusters = cluster_aef_vectors(vectors_float32, min_cluster_size, 10)
            
            if cluster_sample_percentage is not None:
                percentage = cluster_sample_percentage
            else:
                percentage = min(100.0, (max_compare_vectors / len(vectors_float32)) * 100.0)
            
            vectors_sampled, labels_sampled = subsample_clusters(vectors_float32, labels, percentage, seed)
            
            ref_set = {
                "vectors": vectors_sampled,
                "labels": labels_sampled,
                "cluster_counts": _cluster_group_counts(labels_sampled),
                "site_names": ref_site_names,
                "n_clusters": n_clusters,
                "sample_params": {
                    "max_cluster_vectors": max_cluster_vectors,
                    "max_compare_vectors": max_compare_vectors,
                    "min_cluster_fraction": min_cluster_fraction,
                    "explicit_percentage": cluster_sample_percentage,
                    "seed": seed,
                },
            }
            print(f"Prepared {len(vectors_sampled):,} reference vectors from cache\n")
    
    if ref_set is None:
        print("Preparing reference set from scratch...\n")
        ref_set = prepare_vector_set(
            ref_data_paths,
            max_cluster_vectors,
            max_compare_vectors,
            min_cluster_fraction,
            cluster_sample_percentage,
            seed,
        )
        
        # Save cache (load int8 again for storage)
        vectors_int8, site_labels = load_aef_vectors(ref_data_paths, max_cluster_vectors, seed)
        save_reference_cache(cache_path, vectors_int8, site_labels, cache_params)
    
    # Process each candidate site group
    results = []
    for group_idx, candidate_sites in enumerate(site_groups, 1):
        print(f"\n{'='*70}")
        print(f"Candidate group {group_idx}: {candidate_sites}")
        print(f"{'='*70}\n")
        
        # Build data paths for candidate sites
        cand_data_paths = {}
        for site in candidate_sites:
            site_path = os.path.join(project_parent, f"{site}_data")
            if not os.path.isdir(site_path):
                print(f"ERROR: Site data not found: {site_path}")
                sys.exit(1)
            cand_data_paths[site] = site_path
        
        # Prepare candidate set
        cand_set = prepare_vector_set(
            cand_data_paths,
            max_cluster_vectors,
            max_compare_vectors,
            min_cluster_fraction,
            cluster_sample_percentage,
            seed + group_idx,  # Different seed per group
        )
        
        # Compare
        methods_to_run = ["emd", "mmd"] if method == "both" else [method]
        
        for comp_method in methods_to_run:
            print(f"Running {comp_method.upper()} comparison...")
            
            if comp_method == "emd":
                similarity, metadata = compare_vector_sets_emd(
                    ref_set["vectors"], ref_set["labels"],
                    cand_set["vectors"], cand_set["labels"],
                    cluster_sample_percentage=None,  # Already subsampled
                    seed=seed,
                )
            else:  # mmd
                similarity, metadata = compare_vector_sets_mmd(
                    ref_set["vectors"], cand_set["vectors"],
                    subsample_size=None,  # Already subsampled
                    seed=seed,
                )
            
            results.append({
                "group_idx": group_idx,
                "candidate_sites": ", ".join(candidate_sites),
                "method": comp_method,
                "similarity": similarity,
                "similarity_std": metadata.get("similarity_std", np.nan),
                "ref_sites": ", ".join(ref_set["site_names"]),
                "ref_n_clusters": ref_set["n_clusters"],
                "ref_n_samples": len(ref_set["vectors"]),
                "cand_n_clusters": cand_set.get("n_clusters", 0),
                "cand_n_samples": len(cand_set["vectors"]),
                "distance": metadata.get("emd_distance") or metadata.get("mmd_distance"),
                "elapsed_seconds": metadata["elapsed_seconds"],
                "model_loc": model_loc,
            })
    
    # Write results
    df = pd.DataFrame(results)
    
    # Add model_name column (same for all rows)
    model_name = _extract_model_name(model_loc)
    df['model_name'] = model_name
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Write to specified path
    df.to_csv(output_path, index=False, float_format="%.6f")
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_path}")
    print(f"{'='*70}\n")
    
    return output_path


def save_reference_cache(cache_path: Path, vectors_int8: np.ndarray, 
                         site_labels: np.ndarray, params: Dict[str, Any]) -> None:
    """Save reference set to cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        vectors_int8=vectors_int8,
        site_labels=site_labels,
        **params
    )
    print(f"Saved reference cache to {cache_path}")


def load_reference_cache(cache_path: Path, expected_params: Dict[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load reference cache if parameters match."""
    if not cache_path.exists():
        return None
    
    try:
        cached = np.load(cache_path, allow_pickle=True)
        cached_params = {k: cached[k].item() for k in expected_params if k in cached}
        
        if cached_params != expected_params:
            print(f"Cache parameters mismatch. Expected: {expected_params}")
            print(f"Cached: {cached_params}")
            return None
        
        print(f"Loaded reference cache from {cache_path}")
        return cached["vectors_int8"], cached["site_labels"]
    except Exception as e:
        print(f"Failed to load cache: {e}")
        return None


# ────────────────────────────────────────────────────────────────────
# Main Entry Point
# ────────────────────────────────────────────────────────────────────


def main():
    """Command-line entry point for AEF similarity comparison."""
    parser = argparse.ArgumentParser(
        description="Compare AlphaEarth embedding distributions between site sets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare reference model's training sites to two candidate site groups
  python infer/simAE.py --model-loc ms_net/lightning_logs/.../best.ckpt \\
      --sites fs_train tt_train --sites fw_train os_train

  # Use MMD only with custom sample sizes
  python infer/simAE.py --model-loc path/to/ckpt \\
      --sites fs_train --method mmd --max-cluster-vectors 50000

Sampling Strategy:
  --max-cluster-vectors: Total vectors sampled from rasters before clustering.
                         Allocated proportionally across sites by valid pixel count.
  --max-compare-vectors: Target vector count for OT comparison after stratified
                         subsampling. Automatically calculated unless 
                         --cluster-sample-percentage is explicitly provided.
  --min-cluster-fraction: HDBSCAN min_cluster_size as a fraction of the sample
                          (default 0.01 = 1% of sampled vectors).

Default values (20k cluster, 5k compare, 1% cluster threshold) work well for
typical training sites (500k–1M pixels). Smaller --max-compare-vectors speeds
up OT at the cost of less precise similarity estimates.
        """
    )
    
    parser.add_argument(
        "--model-loc", required=True, type=str,
        help="Path to model checkpoint (.ckpt). Reference sites loaded from hparams.yaml."
    )
    parser.add_argument(
        "--sites", action="append", nargs="+", required=True,
        help="Candidate site group (repeatable). Each use defines one group to compare."
    )
    parser.add_argument(
        "--method", choices=["emd", "mmd", "both"], default="both",
        help="Comparison method: emd (Optimal Transport), mmd (Maximum Mean Discrepancy), or both."
    )
    parser.add_argument(
        "--max-cluster-vectors", type=int, default=20000,
        help="Total vectors to sample before clustering (default: 20000, proportional per site)."
    )
    parser.add_argument(
        "--max-compare-vectors", type=int, default=5000,
        help="Target vectors per set for OT comparison (default: 5000)."
    )
    parser.add_argument(
        "--cluster-sample-percentage", type=float, default=None,
        help="Explicit stratified subsample percentage. Overrides --max-compare-vectors auto-calculation."
    )
    parser.add_argument(
        "--min-cluster-fraction", type=float, default=0.01,
        help="HDBSCAN min_cluster_size as fraction of sample (default: 0.01 = 1%%)."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible sampling and clustering (default: 42)."
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Directory for output CSV (default: /project/wildfirehydro/ltiede/CHM_2/aef_similarity)."
    )
    parser.add_argument(
        "--rebuild-reference", action="store_true",
        help="Force rebuild of cached reference set even if cache exists."
    )
    
    args = parser.parse_args()
    
    # Determine output directory
    global_vars = load_global_vars()
    project_dir = global_vars["project_dir"]
    project_parent = os.path.abspath(os.path.join(project_dir, ".."))
    output_dir = args.output_dir if args.output_dir else os.path.join(project_parent, "aef_similarity")
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate timestamped filename for standalone use
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"aef_similarity_{timestamp}.csv")
    
    # Flatten site groups to single list
    sites = [site for group in args.sites for site in group]
    
    # Call core function
    result_path = compute_similarity(
        model_loc=args.model_loc,
        sites=sites,
        output_path=output_path,
        method=args.method,
        max_cluster_vectors=args.max_cluster_vectors,
        max_compare_vectors=args.max_compare_vectors,
        min_cluster_fraction=args.min_cluster_fraction,
        cluster_sample_percentage=args.cluster_sample_percentage,
        seed=args.seed,
        rebuild_reference=args.rebuild_reference,
    )
    
    print(f"Results saved to: {result_path}")


if __name__ == "__main__":
    main()


