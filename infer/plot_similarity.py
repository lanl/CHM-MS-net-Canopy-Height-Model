"""Visualization tools for AlphaEarth embedding similarity results.

Generates plots from simAE.py CSV output to visualize method agreement,
confidence, and patterns in site similarity.
"""

import argparse
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ==============================================================================
# Extensible configuration for similarity-vs-error plots
# ==============================================================================

# Attribute configuration: maps attribute names to CSV column prefixes and labels
ATTRIBUTES: Dict[str, Dict[str, str]] = {
    "height": {
        "prefix": "height",
        "label": "Tree Height (m)",
    },
    "crown": {
        "prefix": "crown_area",
        "label": "Crown Area (m²)",
    },
}


def _symmetric_error_bars(
    values: np.ndarray,
    sem_diff_values: np.ndarray,
    obs_mean_values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute symmetric error bars using sem_diff directly.
    
    Used for metrics like MBE where the uncertainty is symmetric and
    directly provided by sem_diff.
    
    Args:
        values: Metric values (not used, keeps signature consistent)
        sem_diff_values: SEM of differences (bootstrap uncertainty)
        obs_mean_values: Observed mean values (not used)
    
    Returns:
        (lower_bars, upper_bars) - symmetric
    """
    return sem_diff_values, sem_diff_values


def _relative_error_bars(
    rel_error_values: np.ndarray,
    sem_diff_values: np.ndarray,
    obs_mean_values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute error bars for relative error percentage.
    
    Convert absolute sem_diff to percentage of observed mean.
    
    Args:
        rel_error_values: Relative error percentage values (not used)
        sem_diff_values: SEM of differences (absolute units)
        obs_mean_values: Observed mean values
    
    Returns:
        (lower_bars, upper_bars) - symmetric, in percentage units
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        error = np.where(obs_mean_values > 0, (sem_diff_values / obs_mean_values) * 100.0, 0.0)
    return error, error


def _no_error_bars(
    values: np.ndarray,
    error_raw: np.ndarray,
    obs_mean_values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return zero error bars (for metrics without uncertainty estimates).
    
    Args:
        values: Metric values
        error_raw: Raw error data (not used)
        obs_mean_values: Observed mean values (not used)
    
    Returns:
        (zeros, zeros) - no error bars
    """
    zeros = np.zeros_like(values)
    return zeros, zeros


# Error metric configuration: maps metric names to their CSV columns and plotting logic
ERROR_METRICS_CONFIG: Dict[str, Dict[str, Any]] = {
    "mbe": {
        "enabled": True,
        "value_col": "mbe",
        "error_col": "sem_diff",
        "error_bar_fn": _symmetric_error_bars,
        "label": "Mean Bias Error (MBE)",
        "ylabel_full": "MBE",
        "zero_line": True,
        "y_range": None,
        "description": "Signed difference (Pred - Obs); positive = over-prediction",
        "value_format": ".2f",
    },
    "relative_error_pct": {
        "enabled": True,
        "value_col": "relative_error_pct",
        "error_col": "sem_diff",
        "error_bar_fn": _relative_error_bars,
        "label": "Relative Error",
        "ylabel_full": "Relative Error (%)",
        "zero_line": True,
        "y_range": None,
        "description": "(Pred - Obs) / Obs × 100",
        "value_format": ".1f",
    },
    "wasserstein2_normal": {
        "enabled": True,
        "value_col": "wasserstein2_normal",
        "error_col": None,
        "error_bar_fn": _no_error_bars,
        "label": "2-Wasserstein Distance",
        "ylabel_full": "2-Wasserstein Distance",
        "zero_line": False,
        "y_range": None,
        "description": "Normal approximation; 0 = identical distributions",
        "value_format": ".3f",
    },
    "bhattacharyya_coeff": {
        "enabled": True,
        "value_col": "bhattacharyya_coeff",
        "error_col": None,
        "error_bar_fn": _no_error_bars,
        "label": "Bhattacharyya Coefficient",
        "ylabel_full": "Bhattacharyya Coefficient [0-1]",
        "zero_line": False,
        "y_range": (0, 1),
        "description": "1 = identical distributions; 0 = no overlap",
        "value_format": ".3f",
    },
    "iqr_overlap": {
        "enabled": False,
        "value_col": "iqr_overlap",
        "error_col": None,
        "error_bar_fn": _no_error_bars,
        "label": "IQR Overlap (Jaccard)",
        "ylabel_full": "IQR Overlap [0-1]",
        "zero_line": False,
        "y_range": (0, 1),
        "description": "1 = identical IQRs; 0 = no overlap",
        "value_format": ".3f",
    },
    "sem_diff": {
        "enabled": False,
        "value_col": "sem_diff",
        "error_col": None,
        "error_bar_fn": _no_error_bars,
        "label": "Standard Error of Difference",
        "ylabel_full": "SEM Difference",
        "zero_line": False,
        "y_range": None,
        "description": "Propagated sampling uncertainty",
        "value_format": ".4f",
    },
}


# ==============================================================================
# Data loading and merging
# ==============================================================================

def load_similarity_results(csv_path: str) -> pd.DataFrame:
    """Load and validate similarity results CSV."""
    df = pd.read_csv(csv_path)
    
    required_cols = [
        'group_idx', 'candidate_sites', 'method', 'similarity', 
        'similarity_std', 'ref_sites'
    ]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    
    return df


def prepare_plot_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Separate EMD and MMD results and align by group."""
    emd_df = df[df['method'] == 'emd'].copy().sort_values('group_idx')
    mmd_df = df[df['method'] == 'mmd'].copy().sort_values('group_idx')
    
    if len(emd_df) != len(mmd_df):
        raise ValueError("Mismatch between EMD and MMD results. Run with --method both")
    
    return emd_df, mmd_df


def identify_training_sites(candidate_sites: List[str], ref_sites: str) -> List[bool]:
    """Determine which candidate sites were in the training set."""
    ref_set = set(s.strip() for s in ref_sites.split(','))
    
    in_training = []
    for cand in candidate_sites:
        cand_set = set(s.strip() for s in cand.split(','))
        in_training.append(bool(cand_set & ref_set))
    
    return in_training


def plot_similarity_vs_error(
    similarity_csv: Union[str, pd.DataFrame],
    treelist_csv: Union[str, pd.DataFrame],
    attribute: str = "height",
    error_metric: str = "wasserstein2_normal",
    similarity_method: str = "emd",
    model_loc: Optional[str] = None,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
    metrics_config: Optional[Dict] = None,
) -> plt.Figure:
    """Plot landscape similarity (X-axis) vs model error metrics (Y-axis).
    
    Creates a scatter plot showing the relationship between AEF similarity
    scores and tree-list evaluation errors. Each point represents one site,
    with error bars on both axes:
    
    - X-axis error bars: within-comparison heterogeneity (similarity_std)
    - Y-axis error bars: bootstrap confidence intervals from tree matching
    
    These are fundamentally different types of uncertainty and should not
    be interpreted as equivalent confidence intervals.
    
    Args:
        similarity_csv: Path to similarity CSV from simAE.py, or DataFrame
        treelist_csv: Path to treelist summary CSV from treelist_evaluation.py, or DataFrame
        attribute: Which tree attribute to plot ('height' or 'crown')
        error_metric: Which error metric to plot (key from ERROR_METRICS_CONFIG)
        similarity_method: Which similarity method to use ('emd' or 'mmd')
        model_loc: Optional model checkpoint path for validation
        output_path: Optional path to save figure
        title: Optional custom title
        figsize: Figure size in inches
        metrics_config: Optional custom metrics configuration (uses ERROR_METRICS_CONFIG if None)
        
    Returns:
        matplotlib Figure object
        
    Raises:
        ValueError: If required columns are missing, sites don't align,
                   or model_loc values don't match between inputs
    
    Notes:
        - Similarity data covers {site}_data (geojson extent)
        - Error data covers {site}_INF_data masked to observed CHM coverage
        - These spatial extents differ slightly (~0.5km larger on each side)
    """
    # Use provided config or default
    if metrics_config is None:
        metrics_config = ERROR_METRICS_CONFIG
    
    # Validate configuration
    if attribute not in ATTRIBUTES:
        raise ValueError(f"Unknown attribute '{attribute}'. Choose from: {list(ATTRIBUTES.keys())}")
    if error_metric not in metrics_config:
        raise ValueError(f"Unknown error_metric '{error_metric}'. Choose from: {list(metrics_config.keys())}")
    if not metrics_config[error_metric].get('enabled', True):
        raise ValueError(
            f"Error metric '{error_metric}' is disabled in configuration. "
            f"Enable it or choose another metric."
        )
    if similarity_method not in ["emd", "mmd"]:
        raise ValueError(f"similarity_method must be 'emd' or 'mmd', got '{similarity_method}'")
    
    # Load data
    if isinstance(similarity_csv, str):
        sim_df = pd.read_csv(similarity_csv)
    else:
        sim_df = similarity_csv.copy()
    
    if isinstance(treelist_csv, str):
        tree_df = pd.read_csv(treelist_csv)
    else:
        tree_df = treelist_csv.copy()
    
    # Filter to chosen similarity method
    sim_df = sim_df[sim_df['method'] == similarity_method].copy()
    
    if len(sim_df) == 0:
        raise ValueError(
            f"No data found for similarity method '{similarity_method}'. "
            f"Available methods: {sim_df['method'].unique()}"
        )
    
    # Check model_loc consistency
    if 'model_loc' in sim_df.columns and 'model_loc' in tree_df.columns:
        sim_models = sim_df['model_loc'].dropna().unique()
        tree_models = tree_df['model_loc'].dropna().unique()
        
        if len(sim_models) > 0 and len(tree_models) > 0:
            if not (sim_models[0] == tree_models[0]):
                raise ValueError(
                    f"Model mismatch between similarity and treelist data:\n"
                    f"  Similarity: {sim_models[0]}\n"
                    f"  Treelist:   {tree_models[0]}\n"
                    f"Both datasets must come from the same model checkpoint."
                )
            print(f"✓ Model verified: {sim_models[0]}")
    elif model_loc:
        # User provided model_loc, use it for validation
        if 'model_loc' in sim_df.columns:
            sim_models = sim_df['model_loc'].dropna().unique()
            if len(sim_models) > 0 and sim_models[0] != model_loc:
                raise ValueError(
                    f"Provided model_loc doesn't match similarity data:\n"
                    f"  Provided:   {model_loc}\n"
                    f"  Similarity: {sim_models[0]}"
                )
        if 'model_loc' in tree_df.columns:
            tree_models = tree_df['model_loc'].dropna().unique()
            if len(tree_models) > 0 and tree_models[0] != model_loc:
                raise ValueError(
                    f"Provided model_loc doesn't match treelist data:\n"
                    f"  Provided: {model_loc}\n"
                    f"  Treelist: {tree_models[0]}"
                )
    
    # Prepare column names
    attr_config = ATTRIBUTES[attribute]
    metric_config = metrics_config[error_metric]
    
    value_col = f"{attr_config['prefix']}_{metric_config['value_col']}"
    obs_mean_col = f"{attr_config['prefix']}_obs_mean"
    
    # Only construct error_col if it exists in the metric config
    if metric_config['error_col'] is not None:
        error_col = f"{attr_config['prefix']}_{metric_config['error_col']}"
        required_tree = ['site', value_col, error_col, obs_mean_col]
    else:
        error_col = None
        required_tree = ['site', value_col, obs_mean_col]
    
    # Check required columns
    required_sim = ['candidate_sites', 'similarity', 'similarity_std', 'ref_sites']
    
    missing_sim = set(required_sim) - set(sim_df.columns)
    missing_tree = set(required_tree) - set(tree_df.columns)
    
    if missing_sim:
        raise ValueError(f"Similarity CSV missing columns: {missing_sim}")
    if missing_tree:
        raise ValueError(
            f"Treelist CSV missing columns: {missing_tree}.\n"
            f"The treelist CSV may have been generated before error metrics were added.\n"
            f"Re-run treelist_evaluation.py with the same sites to regenerate it."
        )
    
    # Merge on site name (similarity's candidate_sites must match treelist's site exactly)
    sim_df['site'] = sim_df['candidate_sites'].str.strip()
    tree_df['site'] = tree_df['site'].str.strip()
    
    # Build tree columns list dynamically based on whether error column exists
    tree_cols = ['site', value_col, obs_mean_col]
    if error_col is not None:
        tree_cols.insert(2, error_col)
    
    merged = pd.merge(
        sim_df[['site', 'similarity', 'similarity_std', 'ref_sites']],
        tree_df[tree_cols],
        on='site',
        how='inner'
    )
    
    # Check for sites present in only one dataset
    sim_sites = set(sim_df['site'])
    tree_sites = set(tree_df['site'])
    
    only_sim = sim_sites - tree_sites
    only_tree = tree_sites - sim_sites
    
    if only_sim:
        print(f"Warning: {len(only_sim)} site(s) in similarity data but not in treelist data:")
        for site in sorted(only_sim):
            print(f"  - {site}")
    if only_tree:
        print(f"Warning: {len(only_tree)} site(s) in treelist data but not in similarity data:")
        for site in sorted(only_tree):
            print(f"  - {site}")
    
    if len(merged) == 0:
        raise ValueError(
            "No sites found in both datasets. Check that site names match exactly "
            "(e.g., 'fs_1k' != 'fs_train')."
        )
    
    print(f"✓ Matched {len(merged)} site(s) between similarity and treelist data")
    
    # Identify training sites
    ref_sites_str = merged['ref_sites'].iloc[0]
    ref_set = set(s.strip() for s in ref_sites_str.split(','))
    merged['in_training'] = merged['site'].isin(ref_set)
    
    # Extract plotting data
    sites = merged['site'].values
    x_values = merged['similarity'].values
    x_errors = merged['similarity_std'].values
    y_values = merged[value_col].values
    y_error_raw = merged[error_col].values if error_col is not None else np.zeros(len(merged))
    obs_mean_values = merged[obs_mean_col].values
    in_training = merged['in_training'].values
    
    # Compute error bars
    y_error_lower, y_error_upper = metric_config['error_bar_fn'](
        y_values, y_error_raw, obs_mean_values
    )
    
    # Check for points where lower bar touches zero (hollow marker)
    touches_zero = (y_values - y_error_lower) <= 1e-6
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot each site
    for i in range(len(sites)):
        # Color and marker by training status
        if in_training[i]:
            color = '#2ecc71'  # Green for training sites
            marker = 'o'
        else:
            color = '#e74c3c'  # Red for non-training sites
            marker = 's'
        
        # Hollow if touches zero
        if touches_zero[i]:
            facecolors = 'none'
            edgecolors = color
            linewidths = 2
        else:
            facecolors = color
            edgecolors = color
            linewidths = 0
        
        # Plot point with error bars
        ax.errorbar(
            x_values[i], y_values[i],
            xerr=[[x_errors[i]], [x_errors[i]]],
            yerr=[[y_error_lower[i]], [y_error_upper[i]]],
            fmt=marker,
            markersize=10,
            markerfacecolor=facecolors,
            markeredgecolor=edgecolors,
            markeredgewidth=linewidths,
            color=color,
            ecolor=color,
            capsize=5,
            capthick=2,
            alpha=0.7,
            zorder=3,
        )
        
        # Label the point
        ax.text(
            x_values[i], y_values[i],
            f"  {sites[i]}",
            fontsize=11,
            va='center',
            ha='left',
            alpha=0.85,
        )
    
    # Add zero line if configured
    if metric_config['zero_line']:
        ax.axhline(0, color='gray', linestyle='--', alpha=0.4, linewidth=1, zorder=1)
    
    # Labels and title
    method_label = "EMD (optimistic, cluster-based)" if similarity_method == "emd" else "MMD (conservative, full distribution)"
    
    ax.set_xlabel(
        f"{similarity_method.upper()} Similarity\n{method_label}",
        fontsize=12,
        fontweight='bold'
    )
    ax.set_ylabel(
        f"{metric_config['label']} - {attr_config['label']}",
        fontsize=12,
        fontweight='bold'
    )
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    else:
        # Extract model name from data
        model_name = "Unknown Model"
        if 'model_name' in sim_df.columns:
            model_names = sim_df['model_name'].dropna().unique()
            if len(model_names) > 0:
                model_name = model_names[0]
        
        metric_label = metric_config['label']
        ax.set_title(
            f"{model_name} Model Predictions\n"
            f"AEF Similarity ({similarity_method.upper()}) vs {metric_label}",
            fontsize=14,
            fontweight='bold'
        )
    
    # Set axis limits
    ax.set_xlim(-0.05, 1.05)
    
    # Set y-axis limits based on metric configuration
    if metric_config['y_range'] is not None:
        # Fixed range for normalized metrics
        ax.set_ylim(metric_config['y_range'])
    else:
        # Dynamic range for other metrics
        y_min = 0 if not metric_config['zero_line'] else None
        ax.set_ylim(bottom=y_min)
    
    # Increase tick label font sizes
    ax.tick_params(axis='both', which='major', labelsize=11)
    
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ecc71', 
               markersize=10, label='Training site', markeredgewidth=0),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#e74c3c',
               markersize=10, label='Non-training site', markeredgewidth=0),
    ]
    
    if touches_zero.any():
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
                   markeredgecolor='gray', markersize=10, markeredgewidth=2,
                   label='Error bar touches 0')
        )
    
    ax.legend(handles=legend_elements, loc='best', framealpha=0.9)
    
    # Grid
    ax.grid(True, alpha=0.3, linestyle='--', zorder=1)
    
    # Add footnote about error bars
    footnote = (
        f"X error bars: within-comparison heterogeneity (not confidence intervals)\n"
        f"Y error bars: ±SEM_diff from bootstrap (asymmetric, clipped at 0)\n"
        f"Note: Similarity covers {{site}}_data; errors cover {{site}}_INF_data (slightly different extents)"
    )
    fig.text(
        0.5, 0.01, footnote,
        ha='center', fontsize=8, style='italic', color='gray',
        wrap=True
    )
    
    plt.tight_layout(rect=[0, 0.04, 1, 1])  # Leave room for footnote
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved similarity-vs-error plot to: {output_path}")
    
    return fig


def plot_all_enabled_metrics(
    similarity_csv: Union[str, pd.DataFrame],
    treelist_csv: Union[str, pd.DataFrame],
    attribute: str = "height",
    similarity_method: str = "emd",
    output_dir: str = ".",
    metrics_config: Optional[Dict] = None,
    figsize: Tuple[int, int] = (12, 8),
) -> List[str]:
    """Generate similarity vs error plots for all enabled metrics.
    
    Convenience function to create plots for all metrics with enabled=True
    in the configuration. Useful for batch processing and comprehensive
    evaluation reports.
    
    Args:
        similarity_csv: Path to similarity CSV from simAE.py, or DataFrame
        treelist_csv: Path to treelist summary CSV from treelist_evaluation.py, or DataFrame
        attribute: Which tree attribute to plot ('height' or 'crown')
        similarity_method: Which similarity method to use ('emd' or 'mmd')
        output_dir: Directory to save output plots
        metrics_config: Optional custom metrics configuration (uses default if None)
        figsize: Figure size in inches
    
    Returns:
        List of output file paths that were successfully generated
    
    Example:
        >>> paths = plot_all_enabled_metrics(
        ...     'sim_results.csv',
        ...     'treelist_summary.csv',
        ...     attribute='height',
        ...     similarity_method='emd',
        ...     output_dir='./plots'
        ... )
        >>> print(f"Generated {len(paths)} plots")
    """
    if metrics_config is None:
        metrics_config = ERROR_METRICS_CONFIG
    
    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)
    
    # Filter to enabled metrics only
    enabled_metrics = [k for k, v in metrics_config.items() if v.get('enabled', False)]
    
    if not enabled_metrics:
        print("Warning: No metrics are enabled in configuration")
        return []
    
    print(f"Generating plots for {len(enabled_metrics)} enabled metrics:")
    for metric in enabled_metrics:
        print(f"  - {metric}: {metrics_config[metric]['label']}")
    print()
    
    output_paths = []
    
    for metric in enabled_metrics:
        output_path = os.path.join(
            output_dir, 
            f"similarity_vs_{metric}_{attribute}_{similarity_method}.png"
        )
        
        try:
            plot_similarity_vs_error(
                similarity_csv=similarity_csv,
                treelist_csv=treelist_csv,
                attribute=attribute,
                error_metric=metric,
                similarity_method=similarity_method,
                output_path=output_path,
                figsize=figsize,
                metrics_config=metrics_config,
            )
            output_paths.append(output_path)
            print(f"  Generated: {output_path}")
        except Exception as e:
            print(f"  Warning: Failed to plot {metric}: {e}")
    
    print(f"\nSuccessfully generated {len(output_paths)} of {len(enabled_metrics)} plots")
    return output_paths







def plot_method_agreement(
    emd_df: pd.DataFrame,
    mmd_df: pd.DataFrame,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 10),
) -> plt.Figure:
    """Create 2D scatter plot showing EMD vs MMD agreement.
    
    Shows where sites fall in EMD-MMD space with error bars for bootstrap
    uncertainty. Training sites vs non-training sites use different colors/markers.
    
    Args:
        emd_df: DataFrame with EMD results
        mmd_df: DataFrame with MMD results (must align with emd_df by group_idx)
        output_path: Optional path to save figure
        title: Optional custom title
        figsize: Figure size in inches
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Identify which sites were in training
    ref_sites = emd_df['ref_sites'].iloc[0]
    in_training = identify_training_sites(
        emd_df['candidate_sites'].tolist(), 
        ref_sites
    )
    
    # Extract values
    sites = emd_df['candidate_sites'].values
    emd_sim = emd_df['similarity'].values
    emd_std = emd_df['similarity_std'].values
    mmd_sim = mmd_df['similarity'].values
    mmd_std = mmd_df['similarity_std'].values
    
    # Plot each site
    training_plotted = False
    nontrain_plotted = False
    
    for i in range(len(sites)):
        # Color and marker by training status
        if in_training[i]:
            color = '#2ecc71'  # Green for training sites
            marker = 'o'
            label = 'Training sites' if not training_plotted else None
            training_plotted = True
        else:
            color = '#e74c3c'  # Red for non-training sites
            marker = 's'
            label = 'Non-training sites' if not nontrain_plotted else None
            nontrain_plotted = True
        
        # Scatter point
        ax.scatter(emd_sim[i], mmd_sim[i], 
                  s=200, alpha=0.7, color=color, marker=marker,
                  edgecolors='black', linewidths=1.5,
                  label=label, zorder=3)
        
        # Error bars (bootstrap uncertainty)
        ax.errorbar(emd_sim[i], mmd_sim[i],
                   xerr=emd_std[i], yerr=mmd_std[i],
                   fmt='none', ecolor=color, alpha=0.3,
                   capsize=4, capthick=1.5, zorder=2)
        
        # Annotate site name
        ax.annotate(sites[i], 
                   (emd_sim[i], mmd_sim[i]),
                   xytext=(8, 8), textcoords='offset points',
                   fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', 
                            facecolor=color, alpha=0.2, edgecolor='none'))
    
    # Diagonal reference line (perfect agreement)
    lims = [0, 1]
    ax.plot(lims, lims, 'k--', alpha=0.4, linewidth=2, 
            label='Perfect agreement', zorder=1)
    
    # Reference zones
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.3, linewidth=1)
    ax.axvline(0.5, color='gray', linestyle=':', alpha=0.3, linewidth=1)
    ax.axhline(0.8, color='green', linestyle=':', alpha=0.2, linewidth=1)
    ax.axvline(0.8, color='green', linestyle=':', alpha=0.2, linewidth=1)
    
    # Labels and styling
    ax.set_xlabel('EMD Similarity\\n(optimistic - cluster structure)', 
                 fontsize=12, fontweight='bold')
    ax.set_ylabel('MMD Similarity\\n(conservative - full distribution)', 
                 fontsize=12, fontweight='bold')
    
    if title is None:
        title = f'Method Agreement on Site Similarity\\nReference: {ref_sites}'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved method agreement plot to: {output_path}")
    
    return fig




def plot_similarity_with_uncertainty(
    emd_df: pd.DataFrame,
    mmd_df: pd.DataFrame,
    y_values: Optional[np.ndarray] = None,
    y_labels: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    use_method: str = 'emd',  # 'emd' or 'mmd' - determines X-axis metric and error bars
) -> plt.Figure:
    """Create similarity plot with MMD uncertainty bands (Option 1 - PLACEHOLDER).
    
    This is a placeholder structure for future implementation when Y-axis
    is determined (e.g., model error metrics like RMSE, MAE). Currently plots 
    with default ordering but ready to accept custom Y-axis values and labels.
    
    IMPORTANT: When using similarity as X-axis, use ONLY that method's error bars.
    - If use_method='emd': Use emd_df['similarity'] and emd_df['similarity_std']
    - If use_method='mmd': Use mmd_df['similarity'] and mmd_df['similarity_std']
    
    DO NOT mix EMD and MMD error bars - they come from independent bootstrap
    procedures and measure different aspects of uncertainty (cluster-based vs
    full distribution).
    
    Args:
        emd_df: DataFrame with EMD results
        mmd_df: DataFrame with MMD results
        y_values: Y-axis positions for each site (e.g., model RMSE values)
        y_labels: Labels for Y-axis ticks (if categorical, otherwise None)
        output_path: Optional path to save figure
        title: Optional custom title
        figsize: Figure size in inches
        use_method: Which similarity metric to use as X-axis ('emd' or 'mmd')
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Select which method to use for X-axis
    if use_method.lower() == 'emd':
        sim_df = emd_df
        method_label = 'EMD (optimistic - cluster structure)'
    elif use_method.lower() == 'mmd':
        sim_df = mmd_df
        method_label = 'MMD (conservative - full distribution)'
    else:
        raise ValueError(f"use_method must be 'emd' or 'mmd', got {use_method}")
    
    sites = sim_df['candidate_sites'].values
    x_values = sim_df['similarity'].values
    x_errors = sim_df['similarity_std'].values  # Use ONLY the selected method's error bars
    
    # Use default Y values if not provided (will be replaced with actual metrics)
    if y_values is None:
        y_values = np.arange(len(sites))
        y_label_text = 'Sites (Y-axis TBD - likely model error metrics)'
    else:
        y_label_text = 'Model Error Metric'
    
    if y_labels is None:
        y_labels = sites
    
    # Plot similarity as X with its own error bars
    ax.errorbar(x_values, y_values,
               xerr=x_errors,  # Use selected method's uncertainty only
               fmt='o', markersize=10, capsize=5, capthick=2,
               color='#3498db', elinecolor='#3498db', alpha=0.8,
               label=f'{use_method.upper()} similarity ± std')
    
    # Reference lines
    ax.axvline(0.8, color='green', linestyle='--', alpha=0.3, label='High similarity')
    ax.axvline(0.5, color='orange', linestyle='--', alpha=0.3, label='Moderate similarity')
    
    ax.set_yticks(y_values)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel(f'Similarity\\n{method_label}', fontsize=12, fontweight='bold')
    ax.set_ylabel(y_label_text, fontsize=12, fontweight='bold')
    ax.set_title(title or f'Site Similarity vs Model Performance ({use_method.upper()})', 
                fontsize=14, fontweight='bold')
    ax.set_xlim(-0.05, 1.05)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved similarity plot to: {output_path}")
    
    return fig


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Visualize AlphaEarth embedding similarity results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate method agreement plot (default)
  python infer/plot_similarity.py /path/to/aef_similarity.csv

  # Generate similarity-vs-error plot
  python infer/plot_similarity.py /path/to/aef_similarity.csv \\
      --plot-type error \\
      --treelist-csv /path/to/treelist_summary_model.csv \\
      --similarity-method emd \\
      --attribute height \\
      --error-metric mae

  # Specify output location
  python infer/plot_similarity.py results.csv --output-dir /path/to/figures
  
  # Custom title and size
  python infer/plot_similarity.py results.csv --title "My Analysis" --figsize 12 12
        """
    )
    
    parser.add_argument(
        'csv_path', type=str,
        help='Path to similarity results CSV from simAE.py'
    )
    parser.add_argument(
        '--plot-type', type=str, choices=['agreement', 'error'], default='agreement',
        help='Type of plot to generate: agreement (EMD vs MMD) or error (similarity vs treelist error)'
    )
    parser.add_argument(
        '--treelist-csv', type=str, default=None,
        help='Path to treelist summary CSV (required for --plot-type error)'
    )
    parser.add_argument(
        '--similarity-method', type=str, choices=['emd', 'mmd'], default='emd',
        help='Similarity method to use for error plot: emd (optimistic) or mmd (conservative). Default: emd'
    )
    parser.add_argument(
        '--attribute', type=str, choices=['height', 'crown', 'both'], default='height',
        help='Tree attribute for error plot: height, crown, or both. Default: height'
    )
    parser.add_argument(
        '--error-metric', type=str, choices=list(ERROR_METRICS_CONFIG.keys()), default='wasserstein2_normal',
        help=f'Error metric for error plot. Available: {list(ERROR_METRICS_CONFIG.keys())}. Default: wasserstein2_normal'
    )
    parser.add_argument(
        '--model-loc', type=str, default=None,
        help='Model checkpoint path for validation (optional)'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Directory for output plots (default: same as CSV location)'
    )
    parser.add_argument(
        '--title', type=str, default=None,
        help='Custom plot title'
    )
    parser.add_argument(
        '--figsize', type=float, nargs=2, default=[10, 10],
        help='Figure size in inches (width height, default: 10 10)'
    )
    parser.add_argument(
        '--show', action='store_true',
        help='Display plot interactively (in addition to saving)'
    )
    
    args = parser.parse_args()

    # Determine output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.dirname(args.csv_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Base name for outputs
    csv_stem = Path(args.csv_path).stem

    if args.plot_type == 'agreement':
        # Generate method agreement plot
        print(f"Loading results from: {args.csv_path}")
        df = load_similarity_results(args.csv_path)
        emd_df, mmd_df = prepare_plot_data(df)

        print(f"Found {len(emd_df)} site comparisons")
        print(f"Reference sites: {emd_df['ref_sites'].iloc[0]}")

        output_path = os.path.join(output_dir, f"{csv_stem}_method_agreement.png")
        fig = plot_method_agreement(
            emd_df, mmd_df,
            output_path=output_path,
            title=args.title,
            figsize=tuple(args.figsize)
        )

        if args.show:
            plt.show()
        else:
            plt.close(fig)

        print(f"\nPlot saved to: {output_path}")

    elif args.plot_type == 'error':
        # Generate similarity-vs-error plot
        if not args.treelist_csv:
            parser.error("--treelist-csv is required when --plot-type is 'error'")

        print(f"Loading similarity results from: {args.csv_path}")
        print(f"Loading treelist results from: {args.treelist_csv}")

        attributes_to_plot = ['height', 'crown'] if args.attribute == 'both' else [args.attribute]

        for attr in attributes_to_plot:
            output_suffix = f"{args.similarity_method}_{attr}_{args.error_metric}"
            output_path = os.path.join(output_dir, f"{csv_stem}_error_{output_suffix}.png")

            fig = plot_similarity_vs_error(
                similarity_csv=args.csv_path,
                treelist_csv=args.treelist_csv,
                attribute=attr,
                error_metric=args.error_metric,
                similarity_method=args.similarity_method,
                model_loc=args.model_loc,
                output_path=output_path,
                title=args.title,
                figsize=tuple(args.figsize),
            )

            if args.show:
                plt.show()
            else:
                plt.close(fig)

        print(f"\nPlot(s) saved to: {output_dir}")


if __name__ == "__main__":
    main()
