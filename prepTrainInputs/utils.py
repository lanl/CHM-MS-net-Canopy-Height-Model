"""
© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
"""

from __future__ import annotations

# Standard library
import json
import logging
import math
import multiprocessing
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import sys
import zipfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from glob import glob
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Union, Tuple
from urllib.parse import urlparse
from dataclasses import dataclass
import warnings
import stat
import traceback
from rasterio.mask import mask

# Third-party
import geopandas as gpd
import numpy as np
import pandas as pd
try:
    import pdal
    PDAL_AVAILABLE = True
except ImportError:
    PDAL_AVAILABLE = False
    pdal = None
import rasterio
import requests
from PIL import Image
from pyproj import CRS, Transformer
from rasterio.features import shapes
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import (
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
    shape,
    LineString
)
from rasterio.vrt import WarpedVRT
from shapely.ops import transform as shp_transform, unary_union, nearest_points
from shapely.wkt import loads
import shapely
# add these to your existing block
from functools import partial
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

#TODO: remove unnecessary imports




# Official USGS WESM GeoPackage (verify this URL is still current)
WESM_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/metadata/WESM.gpkg"

_EMPTY_DATES = {
    "collect_start": None, "collect_end": None, "year": None,
    "ql": None, "wesm_workunit": None, "date_source": None,
}
_YEAR_RE = re.compile(r"(?<!\d)(20[0-4]\d|199\d)(?!\d)")
_GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)




def saveRasterToUTM(rasterPath, epsg, savePath):
    """
    Reproject a raster file to the specified UTM EPSG code, always resampling to 0.5m resolution
    using bicubic interpolation. Replaces all 'no data' pixels with 0.

    Args:
        rasterPath (str): The file path of the input raster.
        epsg (int): The EPSG code of the desired UTM projection.
        savePath (str): Path to save the output raster.
    """
    start_time = time.time()
    
    with rasterio.open(rasterPath) as src:
        # Force a 0.5m resolution resampling and reprojection
        transform, width, height = calculate_default_transform(
            src.crs,
            f'EPSG:{epsg}',
            src.width,
            src.height,
            *src.bounds,
            resolution=(0.5, 0.5)
        )

        # Update metadata (set nodata to 0)
        kwargs = src.meta.copy()
        kwargs.update({
            'crs': f'EPSG:{epsg}',
            'transform': transform,
            'width': width,
            'height': height,
            'nodata': 0
        })

        with rasterio.open(savePath, 'w', **kwargs) as dst:
            for i in range(1, src.count + 1):
                data = np.empty((height, width), dtype=src.dtypes[i - 1])

                reproject(
                    source=rasterio.band(src, i),
                    destination=data,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=f'EPSG:{epsg}',
                    resampling=Resampling.cubic
                )

                # Replace nodata or NaN with 0
                if src.nodata is not None:
                    data[data == src.nodata] = 0
                data = np.nan_to_num(data, nan=0)

                dst.write(data, i)

    total_time = time.time() - start_time
    # print(f"Reprojection and resampling complete in {total_time:.2f} seconds.")

def genWKT(aoi, shp_path):
    """
    Generate a Well-Known Text (WKT) representation of the bounding box that encloses
    both an Area of Interest (AOI) and a shapefile.

    This function calculates the smallest bounding box that contains both the given AOI
    and the extent of the specified shapefile. The resulting bounding box is then
    converted to WGS84 coordinates and returned as a WKT string.

    Args:
        aoi (geopandas.GeoDataFrame): A GeoDataFrame containing the AOI geometry.
        shp_path (str): The file path to the shapefile.

    Returns:
        str: A WKT string representing the bounding box in WGS84 coordinates.
    """
    # Get the bounding box of the AOI
    aoi_bbox = aoi.total_bounds
    
    # Read the shapefile
    shp_gdf = gpd.read_file(shp_path)
    
    # Get the bounding box of the shapefile
    shp_bbox = shp_gdf.total_bounds
    shp_crs = shp_gdf.crs
    
    # Ensure both AOI and shapefile are in the same CRS
    if aoi.crs != shp_crs:
        aoi = aoi.to_crs(shp_crs)
        aoi_bbox = aoi.total_bounds
    
    # Calculate the smallest bbox that encloses both the AOI and shapefile
    min_x = min(aoi_bbox[0], shp_bbox[0]) - 512
    min_y = min(aoi_bbox[1], shp_bbox[1]) - 512
    max_x = max(aoi_bbox[2], shp_bbox[2]) + 512
    max_y = max(aoi_bbox[3], shp_bbox[3]) + 512
    
    # Create a shapely box geometry from the combined bbox
    combined_bbox = box(min_x, min_y, max_x, max_y)
    
    # Create a GeoDataFrame from the combined bbox
    gdf = gpd.GeoDataFrame(geometry=[combined_bbox], crs=shp_crs)
    
    # Convert to WGS84 (EPSG:4326) for lat/lon
    gdf_wgs84 = gdf.to_crs(epsg=4326)
    
    # Get the WKT in lat/lon
    wkt = gdf_wgs84.geometry[0].wkt
    
    return wkt

def getRasterShape(raster_path, target_resolution=200):
    """
    Downsample a raster to 100m resolution and extract its shape into a GeoDataFrame.

    Parameters:
    raster_path (str): Path to the input raster file.
    target_resolution (float): Target resolution in meters (default is 100m).

    Returns:
    geopandas.GeoDataFrame: A GeoDataFrame containing the shape of the downsampled raster.
    """
    try:
        with rasterio.open(raster_path) as src:
            # Calculate the downscaling factor
            scale_factor = target_resolution / src.res[0]
            
            # Calculate new dimensions
            new_width = int(src.width / scale_factor)
            new_height = int(src.height / scale_factor)
            
            # Resample the raster
            data = src.read(
                1,  # Read the first band
                out_shape=(new_height, new_width),
                resampling=Resampling.average
            )
            
            # Update the transform
            transform = src.transform * src.transform.scale(
                (src.width / data.shape[-1]),
                (src.height / data.shape[-2])
            )
            
            # Create a mask for valid data
            mask = data != src.nodata
            
            # Get shapes of the resampled raster
            results = (
                {'properties': {'raster_val': v}, 'geometry': s}
                for i, (s, v) in enumerate(
                    shapes(data, mask=mask, transform=transform))
            )
            
            # Convert shapes to a list
            geoms = list(results)
            
            # Create a GeoDataFrame
            gdf = gpd.GeoDataFrame.from_features(geoms)
            
            # Set the coordinate reference system (CRS) of the GeoDataFrame
            gdf.crs = src.crs
            
            return gdf
    
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        return None
    

def saveInfShape(input_path, output_path, buffer_meters=0, epsg=None):
    """
    Read an AOI (SHP/GeoJSON/anything GeoPandas reads), reproject to the REQUIRED EPSG
    (e.g., a UTM zone), make a buffered axis-aligned rectangle in that CRS,
    and save it (default: GeoJSON).

    Args:
        input_path: path to AOI vector file.
        output_path: file path (extension decides driver) or a directory.
        buffer_meters: buffer to grow the bbox (meters, since EPSG is projected).
        epsg: REQUIRED int, the target projected CRS (e.g., 32610).

    Returns:
        str: path to the saved file.
    """
    if epsg is None:
        raise ValueError("You must specify epsg (e.g., 32610 for UTM Zone 10N).")

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"AOI not found: {input_path}")

    # 1) Load and project AOI to target EPSG (meters)
    aoi = gpd.read_file(input_path)
    if aoi.empty:
        raise ValueError("AOI is empty.")
    if aoi.crs is None:
        raise ValueError("AOI has no CRS; set a CRS before running.")

    working = aoi.to_crs(epsg=epsg)

    # 2) Compute bbox and buffer in meters (axis-aligned in target CRS)
    minx, miny, maxx, maxy = working.total_bounds
    if buffer_meters:
        minx -= buffer_meters
        miny -= buffer_meters
        maxx += buffer_meters
        maxy += buffer_meters

    rect = gpd.GeoDataFrame(geometry=[box(minx, miny, maxx, maxy)], crs=working.crs)

    # 3) Decide output path/driver
    if output_path.is_dir() or output_path.suffix == "":
        output_path = output_path / f"{input_path.stem}_bbox.geojson"

    ext = output_path.suffix.lower()
    if ext in (".geojson", ".json"):
        driver = "GeoJSON"       # Note: GeoJSON spec prefers EPSG:4326; many tools still read projected.
    elif ext == ".gpkg":
        driver = "GPKG"
    elif ext == ".shp":
        driver = "ESRI Shapefile"
    else:
        driver = None  # Let Fiona guess; or set explicitly if you prefer.

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rect.to_file(output_path, driver=driver)

    return str(output_path)

def snap(x, res):
    # snap coordinate to nearest multiple of res
    return math.ceil(round(x / res) * res)

def build_train_square_near_inference(
    inference_geojson_path,
    output_geojson_path,
    num_tiles=1024,
    halo_m=16,
    res=0.5,
    epsg=None
):
    """
    Read an inference AOI, reproject to REQUIRED EPSG (meters), build a square training
    footprint sized to hold >= num_tiles tiles (256 m) with stride = 256 - 2*halo_m,
    snap to a 'res' grid, then AFTER placement expand the bbox outward by exactly
    2*STRIDE (axis-aligned), re-snap edges to 'res', and save as GeoJSON.

    Notes:
      - OUTER_BUFFER = 2*STRIDE and is applied after placement (more than num_tiles may fit).
      - Uses global snap(x, res) you already defined.
    """
    TILE = 256.0

    # --- Validate inputs
    in_path = Path(inference_geojson_path)
    out_path = Path(output_geojson_path)

    if in_path.suffix.lower() != ".geojson":
        raise ValueError("inference_geojson_path must be a .geojson file.")
    if epsg is None or not isinstance(epsg, int):
        raise ValueError("You must provide a projected EPSG integer (e.g., epsg=32610).")
    if num_tiles <= 0:
        raise ValueError("num_tiles must be >= 1")

    stride = TILE - 2 * halo_m
    if stride <= 0:
        raise ValueError("halo_m too large: stride must be positive (i.e., < 128).")
    OUTER_BUFFER = 1 * stride  # fixed outer buffer

    # --- Load inference AOI (GeoJSON), reproject to requested EPSG (meters)
    inf_gdf = gpd.read_file(in_path)
    if inf_gdf.empty:
        raise ValueError("Inference GeoJSON is empty.")
    if inf_gdf.crs is None:
        raise ValueError("Inference GeoJSON has no CRS defined.")
    inf_proj = inf_gdf.to_crs(epsg=epsg)

    # --- Center of inference bounds
    minx, miny, maxx, maxy = inf_proj.total_bounds
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0

    # Snap center to tile grid for stable tiling symmetry
    cx = snap(cx, TILE)
    cy = snap(cy, TILE)

    # Tiles per side and exact footprint side length (N×N layout)
    N = math.ceil(math.sqrt(num_tiles))
    side = TILE + (N - 1) * stride  # also equals N*TILE - 2*halo_m*(N-1)

    # Snap edges to 'res' so bounds fall on whole "pixels"
    half_px = round((side / 2.0) / res)
    half = half_px * res
    cx = snap(cx, res)
    cy = snap(cy, res)

    xmin, xmax = cx - half, cx + half
    ymin, ymax = cy - half, cy + half

    # --- Initial square footprint (pre-buffer)
    rect = box(xmin, ymin, xmax, ymax)

    # --- POST-PLACEMENT OUTER BUFFER (expand bbox by 2*STRIDE), then re-snap to res
    bxmin, bymin, bxmax, bymax = rect.bounds
    bxmin -= OUTER_BUFFER
    bymin -= OUTER_BUFFER
    bxmax += OUTER_BUFFER
    bymax += OUTER_BUFFER

    bxmin = snap(bxmin, res)
    bymin = snap(bymin, res)
    bxmax = snap(bxmax, res)
    bymax = snap(bymax, res)

    rect = box(bxmin, bymin, bxmax, bymax)
    final_side = bxmax - bxmin  # (square)

    # --- Build GeoDataFrame in the requested EPSG
    out_gdf = gpd.GeoDataFrame(
        {
            "id": [1],
            "tiles_per_side": [N],
            "tile_m": [TILE],
            "halo_m": [halo_m],
            "stride_m": [stride],
            "outer_buffer_m": [OUTER_BUFFER],
            "res": [res],
            "base_side_m": [2 * half],
            "final_side_m": [final_side],
        },
        geometry=[rect],
        crs=f"EPSG:{epsg}",
    )

    # --- Force .geojson output and write
    if out_path.suffix.lower() != ".geojson":
        out_path = out_path.with_suffix(".geojson")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_gdf.to_file(out_path, driver="GeoJSON")

    return str(out_path)


def fetch_DEM(geojson_path, save_path, api_key, demtype="COP30", buffer_m=0):
    """
    Fetch DEM data from the OpenTopography /globaldem API as a GeoTIFF,
    using the bounding box of a GeoJSON file, optionally expanded with a buffer.

    Args:
        geojson_path (str | Path): Path to a GeoJSON file defining the AOI.
        save_path (str | Path): Path to save the output GeoTIFF file.
        api_key (str): Your OpenTopography API key.
        demtype (str): DEM type to request (default="COP30").
        buffer_m (float): Buffer in meters to expand the bounding box on each side (default=512).

    Returns:
        str: Path to the saved GeoTIFF file.

    Raises:
        RuntimeError: If the request fails or returns no data.
    """
    geojson_path = Path(geojson_path)
    save_path = Path(save_path)

    if not geojson_path.exists():
        raise FileNotFoundError(f"GeoJSON not found: {geojson_path}")

    # --- Load AOI
    gdf = gpd.read_file(geojson_path)
    if gdf.empty:
        raise ValueError("GeoJSON is empty.")
    if gdf.crs is None:
        raise ValueError("GeoJSON has no CRS defined.")

    # --- Project to a meter-based CRS for buffering (Web Mercator fallback)
    gdf_m = gdf.to_crs(epsg=3857)
    minx, miny, maxx, maxy = gdf_m.total_bounds

    # --- Apply buffer in meters
    minx -= buffer_m
    miny -= buffer_m
    maxx += buffer_m
    maxy += buffer_m
    buffered = gpd.GeoDataFrame(geometry=[box(minx, miny, maxx, maxy)], crs=3857)

    # --- Convert buffered bbox back to WGS84
    buffered = buffered.to_crs(epsg=4326)
    minx, miny, maxx, maxy = buffered.total_bounds

    # --- API request
    url = "https://portal.opentopography.org/API/globaldem"
    params = {
        "demtype": demtype,
        "south": miny,
        "north": maxy,
        "west": minx,
        "east": maxx,
        "outputFormat": "GTiff",
        "API_Key": api_key,
    }

    response = requests.get(url, params=params, stream=True)

    if response.status_code == 200:
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return str(save_path)
    elif response.status_code == 204:
        raise RuntimeError("No data available for given bounding box.")
    elif response.status_code == 401:
        raise RuntimeError("Unauthorized - check your API key.")
    else:
        raise RuntimeError(f"API request failed with code {response.status_code}: {response.text}")

def _load_aoi_from_shapefile(shp_path: str) -> Dict[str, Any]:
    """
    Reads a Shapefile, unions all geometries, reprojects to WGS84, and
    returns a GeoJSON-like geometry dict suitable for STAC 'intersects'.
    """
    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        raise ValueError("AOI shapefile is empty.")
    if gdf.crs is None:
        raise ValueError("AOI shapefile has no CRS. Please define one or reproject to WGS84.")
    gdf = gdf.to_crs(4326)  # WGS84 lon/lat
    geom = unary_union(gdf.geometry)  # merge all features into one
    if geom.is_empty:
        raise ValueError("AOI geometry is empty after union.")
    return mapping(geom)  # GeoJSON geometry dict

def search_maxar_discovery_from_shapefile(
    shp_path: str,
    api_key: str,
    target_year: int,
    *,
    page_size: int = 100,
    start_date: str = "2000-01-01",
    end_date: Optional[str] = None,
    timeout: int = 120,
) -> List[Dict[str, Any]]:
    """
    Search Maxar Discovery (WV01/WV02/WV03) for scenes intersecting the AOI from a Shapefile,
    with off-nadir < 20°, and return features sorted by closeness to the target year.

    Parameters
    ----------
    shp_path : str
        Path to AOI Shapefile (.shp). Can contain multiple features; they will be merged.
    api_key : str
        Maxar API Bearer token.
    target_year : int
        Year to which results should be temporally closest (e.g., 2022).
    page_size : int
        Results per page (Discovery supports ~50-100). Default 100.
    start_date : str
        Beginning of the search window (YYYY-MM-DD). Default "2000-01-01".
    end_date : str | None
        End of the search window (YYYY-MM-DD). Defaults to today (UTC).
    timeout : int
        Per-request timeout (seconds). Default 120.

    Returns
    -------
    list[dict]
        STAC Features with two helper fields added:
          - feature["__datetime"] (datetime, UTC)
          - feature["__days_from_target"] (int)
        Sorted ascending by __days_from_target (and then by off-nadir).
    """
    DISCOVERY_URL = "https://api.maxar.com/discovery/v1/catalogs/imagery/search"
    aoi_geom = _load_aoi_from_shapefile(shp_path)

    if end_date is None:
        end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dt_range = f"{start_date}/{end_date}"

    # Fixed collections and server-side off-nadir filter
    body: Dict[str, Any] = {
        "collections": ["wv01", "wv02", "wv03"],
        "limit": page_size,
        "datetime": dt_range,
        "intersects": aoi_geom,
        "query": {
            "view:off_nadir": {"lt": 20}
        },
        "fields": {
            "include": [
                "id",
                "collection",
                "geometry",
                "bbox",
                "assets",
                "properties.datetime",
                "properties.view:off_nadir",
                "properties.eo:cloud_cover",
                "properties.gsd",
                "properties.platform",
            ]
        },
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Always enable AOI-based calculations in Discovery
    params = {"area-based-calc": "true"}

    # Page through results up to a hard cap of 100 items
    max_items = 100
    items: List[Dict[str, Any]] = []
    url = DISCOVERY_URL

    while url and len(items) < max_items:
        resp = requests.post(url, headers=headers, json=body, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

        features = data.get("features", [])
        items.extend(features)
        if len(items) >= max_items:
            items = items[:max_items]
            break

        # Follow STAC 'next' link if present
        next_url = None
        for link in data.get("links", []):
            if link.get("rel") == "next" and link.get("href"):
                next_url = link["href"]
                break
        url = next_url

        # After the first request, 'next' is a fully formed URL; clear body/params
        if url:
            body = None
            params = None

    # Sort by temporal proximity to midpoint (July 1) of target_year
    target_dt = datetime(target_year, 7, 1, tzinfo=timezone.utc)

    def _parse_iso(dt_str: str) -> datetime:
        # Robust ISO-8601 parsing without extra deps
        if dt_str.endswith("Z"):
            dt_str = dt_str[:-1] + "+00:00"
        return datetime.fromisoformat(dt_str)

    cleaned: List[Dict[str, Any]] = []
    for feat in items:
        dt_str = feat.get("properties", {}).get("datetime")
        if not dt_str:
            continue
        dt = _parse_iso(dt_str)
        days = abs((dt - target_dt).days)
        feat["__datetime"] = dt
        feat["__days_from_target"] = days
        cleaned.append(feat)

    cleaned.sort(
        key=lambda f: (
            f["__days_from_target"],
            f.get("properties", {}).get("view:off_nadir", 9999),
        )
    )

    return cleaned

def test_maxar_discovery_connection(api_key: str, timeout: int = 30) -> bool:
    """
    Quick connectivity/auth test for Maxar Discovery API.
    Calls the root catalog endpoint and checks for HTTP 200.

    Parameters
    ----------
    api_key : str
        Maxar Bearer token (or API key).
    timeout : int
        Timeout in seconds. Default 30.

    Returns
    -------
    bool
        True if connection succeeds, False otherwise.
    """
    url = "https://api.maxar.com/discovery/v1"
    headers = {
        "Authorization": f"Bearer {api_key}"
    }

    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            print("✅ Connection successful.")
            print("Catalog ID:", data.get("id"))
            # Show a few available links for confirmation
            for link in data.get("links", [])[:5]:
                print("-", link.get("title"), ":", link.get("href"))
            return True
        else:
            print(f"❌ Connection failed. Status {resp.status_code}")
            print("Response text:", resp.text[:500])
            return False
    except Exception as e:
        print("❌ Exception during request:", str(e))
        return False
    

def snap_down(v, step): return math.floor(v / step) * step
def snap_up(v, step): return math.ceil(v / step) * step

def _largest_rect_in_binary_grid(grid):
    """
    Given a binary grid (rows = Y, cols = X), find the max-area axis-aligned
    rectangle of 1's. Returns (top_row, left_col, bottom_row_excl, right_col_excl, area_cells).
    """
    if not grid or not grid[0]:
        return None
    n_rows, n_cols = len(grid), len(grid[0])
    heights = [0]*n_cols
    best = (0, 0, 0, 0, 0)  # area, top, left, bot_excl, right_excl
    for r in range(n_rows):
        # Build histogram heights
        for c in range(n_cols):
            heights[c] = heights[c] + 1 if grid[r][c] else 0

        # Largest rectangle in histogram (classic stack)
        stack = []  # (col_idx, height_start_row)
        c = 0
        while c <= n_cols:
            h = heights[c] if c < n_cols else 0
            start = c
            while stack and stack[-1][1] > h:
                idx, prev_h = stack.pop()
                width = c - (stack[-1][0] if stack else 0)
                area = prev_h * width
                # bottom row inclusive is r; top row = r - prev_h + 1
                top = r - prev_h + 1
                left = stack[-1][0] if stack else 0
                right = c
                if area > best[0]:
                    best = (area, top, left, r+1, right)
                start = idx
            if not stack or stack and stack[-1][1] < h:
                stack.append((c, h))
            c += 1
    if best[0] == 0:
        return None
    _, top, left, bot_excl, right = best
    return (top, left, bot_excl, right, best[0])

def place_train_rect_within_mask(
    inference_path,
    rough_train_path,
    output_path,
    n_tiles,
    epsg,
    buffer=16,
    res=0.5,
):
    """
    1) Find the largest axis-aligned rectangle fully inside the training AOI (aligned to STRIDE grid).
    2) Place a stride-snapped, pixel-snapped rectangle that fits >= n_tiles tiles fully inside that inner bbox.
    Saves the placed rectangle as GeoJSON (EPSG:epsg).
    """
    TILE = 256.0
    STRIDE = TILE - 2.0 * buffer
    if STRIDE <= 0:
        raise ValueError(f"Invalid buffer={buffer}. Must be <128 (so STRIDE stays positive).")

    # --- Load & project
    trn = gpd.read_file(rough_train_path).to_crs(epsg=epsg)
    inf = gpd.read_file(inference_path).to_crs(epsg=epsg)  # not strictly needed here, but kept for parity
    if trn.empty:
        raise ValueError("Rough training shape is empty.")
    trn_union = getattr(trn, "unary_union", None) or unary_union(trn.geometry.tolist())
    if trn_union.is_empty:
        raise ValueError("Training AOI is empty after reprojection.")

    # --- STRIDE-aligned grid covering the AOI bbox
    tb_minx, tb_miny, tb_maxx, tb_maxy = trn_union.bounds
    gx0 = snap_down(tb_minx, STRIDE)
    gy0 = snap_down(tb_miny, STRIDE)
    gx1 = snap_up(tb_maxx, STRIDE)
    gy1 = snap_up(tb_maxy, STRIDE)

    n_cols = int(round((gx1 - gx0) / STRIDE))
    n_rows = int(round((gy1 - gy0) / STRIDE))
    if n_cols <= 0 or n_rows <= 0:
        raise RuntimeError("Degenerate AOI bounds for grid construction.")

    # Build a binary grid: cell is 1 iff the entire STRIDE cell is covered by AOI
    grid = [[0]*n_cols for _ in range(n_rows)]
    for r in range(n_rows):
        y0 = gy0 + r * STRIDE
        y1 = y0 + STRIDE
        for c in range(n_cols):
            x0 = gx0 + c * STRIDE
            x1 = x0 + STRIDE
            cell = box(x0, y0, x1, y1)
            # covers == AOI completely covers the cell (including boundaries)
            if trn_union.covers(cell):
                grid[r][c] = 1

    # Largest rectangle of 1's (in cell units)
    rect_cells = _largest_rect_in_binary_grid(grid)
    if rect_cells is None:
        raise RuntimeError("Could not find any STRIDE-sized region fully inside the training AOI.")
    top, left, bot_excl, right, area_cells = rect_cells

    # Convert to coordinates (largest inner bbox)
    inner_minx = gx0 + left * STRIDE
    inner_miny = gy0 + top * STRIDE
    inner_maxx = gx0 + right * STRIDE
    inner_maxy = gy0 + bot_excl * STRIDE
    inner_bbox = box(inner_minx, inner_miny, inner_maxx, inner_maxy)
    inner_w = inner_maxx - inner_minx
    inner_h = inner_maxy - inner_miny

    # --- Choose (Nx, Ny): minimal area, but must FIT within inner bbox
    best = None
    max_try = max(1, int(math.ceil(math.sqrt(n_tiles)) * 3))
    for nx in range(1, max_try + 1):
        ny = math.ceil(n_tiles / nx)
        w = TILE + (nx - 1) * STRIDE
        h = TILE + (ny - 1) * STRIDE
        if w <= inner_w and h <= inner_h:
            area = w * h
            if best is None or area < best[0]:
                best = (area, nx, ny, w, h)

    if best is None:
        # Compute the maximum Nx, Ny, and total tiles that can fit within the inner box
        max_nx = int((inner_w - TILE) // STRIDE) + 1
        max_ny = int((inner_h - TILE) // STRIDE) + 1
        max_tiles = max_nx * max_ny if max_nx > 0 and max_ny > 0 else 0

        if max_tiles <= 0:
            raise RuntimeError(
                f"Inner bbox is {inner_w:.1f}×{inner_h:.1f} m. "
                f"No rectangle for n_tiles={n_tiles} (TILE=256, STRIDE={STRIDE:.1f}) fits. "
                "Reduce n_tiles or decrease buffer."
            )

        print(
            f"Requested {n_tiles} tiles cannot fit. "
            f"Reducing to max possible: {max_tiles} (Nx={max_nx}, Ny={max_ny})"
        )

        # Update n_tiles to max_tiles and retry finding best fit
        n_tiles = max_tiles

        # Re-run best-fit search using new tile count
        best = None
        max_try = max(1, int(math.ceil(math.sqrt(n_tiles)) * 3))
        for nx in range(1, max_try + 1):
            ny = math.ceil(n_tiles / nx)
            w = TILE + (nx - 1) * STRIDE
            h = TILE + (ny - 1) * STRIDE
            if w <= inner_w and h <= inner_h:
                area = w * h
                if best is None or area < best[0]:
                    best = (area, nx, ny, w, h)

        if best is None:
            raise RuntimeError(
                "Unexpected: even after adjustment, no fitting rectangle found."
            )

    _, nx, ny, req_w, req_h = best

    # --- Place the rectangle anchored at the inner bbox's SW corner (stride-aligned by construction)
    xmin = snap(inner_minx, res)
    ymin = snap(inner_miny, res)
    xmax = snap(xmin + req_w, res)
    ymax = snap(ymin + req_h, res)
    placed = box(xmin, ymin, xmax, ymax)

    print(f'placed: {placed}')

    # Final containment guard (should succeed by construction; keeps us safe with res rounding)
    if not placed.within(inner_bbox): # or not placed.within(trn_union):
        raise RuntimeError(
            "Placement failed containment after pixel snapping. "
            "Try a finer 'res' or adjust n_tiles/buffer."
        )

    # --- Save
    out_gdf = gpd.GeoDataFrame(geometry=[placed], crs=f"EPSG:{epsg}")
    out_path = Path(output_path).with_suffix(".geojson")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_gdf.to_file(out_path, driver="GeoJSON")
    return str(out_path)


def mergeTifs(inputPath, savePath, target_resolution=0.5):
    # If inputPath contains only a single zip file, unzip it and use the extracted contents
    if os.path.isdir(inputPath):
        items = [os.path.join(inputPath, item) for item in os.listdir(inputPath)]
        files = [item for item in items if os.path.isfile(item)]
        dirs = [item for item in items if os.path.isdir(item)]
        zip_files = [item for item in files if item.lower().endswith(".zip")]

        if not zip_files:
            warnings.warn(f"No zip files found in inputPath: {inputPath}")
        
        if len(zip_files) == 1 and len(files) == 1 and len(dirs) == 0:
            zip_path = zip_files[0]
            extract_dir = os.path.join(inputPath, "unzipped_contents")

            # Optional: clear old extracted contents before re-extracting
            if os.path.exists(extract_dir):
                shutil.rmtree(extract_dir)
            os.makedirs(extract_dir, exist_ok=True)

            print(f"Only zip found in inputPath. Extracting: {zip_path}")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)

            inputPath = extract_dir
            print(f"Using extracted contents from: {inputPath}")

    # Identify each subfolder within this folder
    subfolders = [f.path for f in os.scandir(inputPath) if f.is_dir()]

    os.makedirs(savePath, exist_ok=True)

    for subfolder in subfolders:
        tif_files = []
        metadata_xml = ""

        # Recursively search for all tif tiles and metadata xml in the subfolder
        for root, _, files in os.walk(subfolder):

            #if file.endswith('XML') and 'MUL' in os.path.abspath(os.path.join(root, file)): 

            for file in files:
                if file.lower().endswith(".tif") and "PAN" in root:
                    tif_files.append(os.path.join(root, file))

                if file.lower().endswith(".xml") and "PAN" in root and "tif" not in file.lower():
                    metadata_xml = os.path.join(root, file)

        if not tif_files:
            print(f"No TIF files found in the subfolder: {subfolder}")
            continue

        # Parse metadata for tile ID
        tileID = ""
        if metadata_xml:
            print(f"metadata_xml: {metadata_xml}")
            tree = ET.parse(metadata_xml)
            root = tree.getroot()
            catid_elem = root.find(".//IMD/IMAGE/CATID")
            if catid_elem is not None:
                tileID = catid_elem.text
                print(f"tileID: {tileID}")
            else:
                print("catid_elem is none!")
        else:
            print("METADATA FILE NOT FOUND")

        # Output filename
        new_savePath = os.path.join(savePath, f"{tileID}.tif")

        # Merge the TIFs
        mosaic, out_trans = merge(tif_files)

        with rasterio.open(tif_files[0]) as src:
            src_crs = src.crs
            src_dtype = src.dtypes[0]
            count = src.count

        # Calculate aligned bounds
        left, top = out_trans.c, out_trans.f
        right = left + mosaic.shape[2] * out_trans.a
        bottom = top + mosaic.shape[1] * out_trans.e

        # Align bounds to target grid
        aligned_left = np.floor(left / target_resolution) * target_resolution
        aligned_bottom = np.floor(bottom / target_resolution) * target_resolution
        aligned_right = np.ceil(right / target_resolution) * target_resolution
        aligned_top = np.ceil(top / target_resolution) * target_resolution

        # New dimensions
        dst_width = int((aligned_right - aligned_left) / target_resolution)
        dst_height = int((aligned_top - aligned_bottom) / target_resolution)

        # New transform
        dst_transform = rasterio.transform.from_origin(
            aligned_left,
            aligned_top,
            target_resolution,
            target_resolution
        )

        # Metadata for the resampled output
        dst_meta = {
            "driver": "GTiff",
            "height": dst_height,
            "width": dst_width,
            "count": count,
            "dtype": src_dtype,
            "crs": src_crs,
            "transform": dst_transform
        }

        # Prepare destination array
        dst_array = np.zeros((count, dst_height, dst_width), dtype=src_dtype)

        # Resample
        for i in range(count):
            reproject(
                source=mosaic[i],
                destination=dst_array[i],
                src_transform=out_trans,
                src_crs=src_crs,
                dst_transform=dst_transform,
                dst_crs=src_crs,
                resampling=Resampling.bilinear
            )

        # Save the aligned and resampled raster
        with rasterio.open(new_savePath, "w", **dst_meta) as dst:
            dst.write(dst_array)

        print(f"Merged and resampled TIF saved to: {new_savePath}")


def checkCRS(directory, epsg):
    """
    Checks the Coordinate Reference System (CRS) of all TIF files in a given directory.
    
    Parameters:
    directory (str): The path to the directory containing the TIF files.
    epsg (str): The expected EPSG code for the CRS.
    """
    for filename in os.listdir(directory):
        if filename.endswith(".tif") or filename.endswith(".TIF"):
            tifPath = os.path.join(directory, filename)
            with rasterio.open(tifPath) as src:
                crs = src.crs
                assert crs.is_epsg_code, "The CRS is not in EPSG format."

                actualEPSG = crs.to_epsg()
                assert str(actualEPSG) == str(epsg), f"Expected EPSG code: {epsg}, Actual EPSG code: {actualEPSG}"
                print(f"EPSG code for {filename} is correct: {actualEPSG}")

def cropTif(inputTif, shp, outputTif, epsg):
    """
    Crop a raster to the bounding box of a shapefile using rasterio.
    Uses rasterio instead of gdal_translate to avoid GDAL version conflicts.
    """
    # Load the shapefile
    lidar_shape = gpd.read_file(shp)

    # Check the CRS
    target_crs = CRS.from_epsg(int(epsg))
    if lidar_shape.crs != target_crs:
        print(f"Reprojecting from {lidar_shape.crs} to EPSG:{epsg}")
        lidar_shape = lidar_shape.to_crs(target_crs)
    else:
        print(f"Shapefile is already in EPSG:{epsg}")

    # Get the bounding box of the reprojected shapefile
    minx, miny, maxx, maxy = lidar_shape.total_bounds

    print(f'inputTif: {inputTif}')

    # Crop the raster using rasterio
    with rasterio.open(inputTif) as src:
        # Create window from bounds
        window = from_bounds(minx, miny, maxx, maxy, src.transform)
        
        # Read the data within the window
        data = src.read(window=window)
        
        # Calculate the transform for the cropped area
        transform = src.window_transform(window)
        
        # Update metadata
        profile = src.profile.copy()
        profile.update({
            'height': window.height,
            'width': window.width,
            'transform': transform
        })
        
        # Write the cropped raster
        with rasterio.open(outputTif, 'w', **profile) as dst:
            dst.write(data)
    
    print(f'Cropped raster saved to: {outputTif}')

def saveWvimgMetadata(wvimgPath, savePath, prewvimgPath):
    metadata_dict = {}

    # Walk through the directory
    for root, dirs, files in os.walk(wvimgPath):
        for file in files:
            
            # print(f"file: {file}")
            # print("file:", type(file), repr(file))
            # print("root:", type(root), repr(root))

            #if file.endswith('XML') and 'MUL' in os.path.abspath(os.path.join(root, file)):        # if we want to implement 4 channel + Pan  (5 channel total)
            if file.endswith('XML') and 'PAN' in os.path.abspath(os.path.join(root, file)):
                
                full_path = os.path.join(root, file)
                print(f"Found XML file: {full_path}")
                x_vals = []
                y_vals = []
                
                # Parse the XML file
                tree = ET.parse(full_path)
                root = tree.getroot()

                # Extract the required information
                first_line_time = root.find('.//FIRSTLINETIME').text
                date = datetime.strptime(first_line_time[:10], '%Y-%m-%d').strftime('%Y-%m-%d')

                off_nadir = float(root.find('.//MEANOFFNADIRVIEWANGLE').text)
                target_azimuth = float(root.find('.//MEANSATAZ').text)
                solar_azimuth = float(root.find('.//MEANSUNAZ').text)
                solar_elevation = float(root.find('.//MEANSUNEL').text)
                tileID = root.find('.//IMD/IMAGE/CATID').text
                print(f'tileID: {tileID}')

                # extract the bounds of the tile (UTM)
                x_vals.append(float(root.find('.//IMD/MAP_PROJECTED_PRODUCT/ULX').text))
                x_vals.append(float(root.find('.//IMD/MAP_PROJECTED_PRODUCT/URX').text))
                x_vals.append(float(root.find('.//IMD/MAP_PROJECTED_PRODUCT/LLX').text))
                x_vals.append(float(root.find('.//IMD/MAP_PROJECTED_PRODUCT/LRX').text))

                y_vals.append(float(root.find('.//IMD/MAP_PROJECTED_PRODUCT/ULY').text))
                y_vals.append(float(root.find('.//IMD/MAP_PROJECTED_PRODUCT/URY').text))
                y_vals.append(float(root.find('.//IMD/MAP_PROJECTED_PRODUCT/LLY').text))
                y_vals.append(float(root.find('.//IMD/MAP_PROJECTED_PRODUCT/LRY').text))

                min_x = min(x_vals)
                min_y = min(y_vals)
                max_x = max(x_vals)
                max_y = max(y_vals)

                # Store the information in the dictionary
                metadata_dict[tileID] = {
                    'filePath': os.path.join(prewvimgPath, f'{tileID}.tif'),
                    'date': date,
                    'offNadir': off_nadir,
                    'targetAzimuth': target_azimuth,
                    'solarAzimuth': solar_azimuth,
                    'solarElevation': solar_elevation,
                    'min_x': min_x,
                    'min_y': min_y,
                    'max_x': max_x,
                    'max_y': max_y
                }
            
    print(f"metadata_dict: {metadata_dict}")

    dir_ = os.path.dirname(savePath)
    if dir_:
        os.makedirs(dir_, exist_ok=True)

    # Save the metadata dictionary to a JSON file
    with open(savePath, 'w') as f:
        json.dump(metadata_dict, f, indent=4)


def generate_sensor_solar_tiles(metadata_json_path, output_directory):
    """
    Generate sensor and solar tiles for all elements in the metadata JSON file.
    
    :param metadata_json_path: Path to the JSON file containing metadata
    :param output_directory: Directory to save the output files
    """
    # Create 'sensor' and 'solar' subdirectories within the output directory
    sensor_dir = os.path.join(output_directory, 'sensor')
    solar_dir = os.path.join(output_directory, 'solar')
    os.makedirs(sensor_dir, exist_ok=True)
    os.makedirs(solar_dir, exist_ok=True)

    # Load metadata from file
    with open(metadata_json_path, 'r') as file:
        metadata = json.load(file)

    solar_max_global = float('-inf')
    sensor_max_global = float('-inf')

    # First pass to find global max values
    for file_path, data in metadata.items():
        _, solarNormal = getSolarNormal(data)
        _, sensorNormal = getSensorNormal(data)
        
        solar_max_global = max(solar_max_global, np.max(np.abs(solarNormal)))
        sensor_max_global = max(sensor_max_global, np.max(np.abs(sensorNormal)))

    solar_scale = solar_max_global / 128
    sensor_scale = 128 / sensor_max_global

    # Second pass to generate and save tiles
    for tileID, data in metadata.items():
        # get the tileID (key of the metadata)
        _, solarNormal = getSolarNormal(data)
        _, sensorNormal = getSensorNormal(data)

        solarNormal = (solarNormal / solar_scale + 128).astype(np.uint8)
        sensorNormal = (sensorNormal * sensor_scale + 128).astype(np.uint8)

        # Extract site name and date from file path
        site = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(data['filePath']))))
        date = datetime.strptime(data['date'], '%Y-%m-%d').strftime('%Y-%m-%d')

        # Save images in their respective subdirectories
        Image.fromarray(solarNormal).save(os.path.join(solar_dir, f"{tileID}.tif"))
        Image.fromarray(sensorNormal).save(os.path.join(sensor_dir, f"{tileID}.tif"))


def getSolarNormal(data):
    theta = data['solarElevation']
    phi = data['solarAzimuth']
    z0 = 10
    x0 = np.sqrt(z0**2 / (((np.tan(np.radians(theta)))**2) + (((np.tan(np.radians(theta)))**2) / (np.tan(np.radians(phi)))**2)))
    if phi > 180:
        x0 = x0 * -1
    y0 = x0 / np.tan(np.radians(phi))
    s = np.sqrt(x0**2 + y0**2 + z0**2)
    xn = x0 / s
    yn = y0 / s
    zn = z0 / s
    xg, yg = np.meshgrid(np.arange(-127.75, 128.25, 0.5), np.arange(-127.75, 128.25, 0.5))
    yg = np.flipud(yg)
    zg = -xn/zn * xg + -yn/zn * yg
    normal = zg
    return data, normal

def getSensorNormal(data):
    theta = 90 - data['offNadir']
    phi = (data['targetAzimuth']+180)%360
    z0 = 10
    x0 = np.sqrt(z0**2 / (((np.tan(np.radians(theta)))**2) + (((np.tan(np.radians(theta)))**2) / (np.tan(np.radians(phi)))**2)))
    if phi > 180:
        x0 = x0 * -1
    y0 = x0 / np.tan(np.radians(phi))
    s = np.sqrt(x0**2 + y0**2 + z0**2)
    xn = x0 / s
    yn = y0 / s
    zn = z0 / s
    xg, yg = np.meshgrid(np.arange(-127.75, 128.25, 0.5), np.arange(-127.75, 128.25, 0.5))
    yg = np.flipud(yg)
    zg = -xn/zn * xg + -yn/zn * yg
    normal = zg
    return data, normal

def snap(x, res):
    # snap coordinate to nearest multiple of res
    return math.ceil(round(x / res) * res)

def process_tile(tile_info, pathToRaster, outputPath, crs, tileSize, res, datatype):
    i, j, left, top, stride_x, stride_y = tile_info

    # Compute tile origin using stride (NOT tileSize)
    tile_left = left + i * stride_x
    tile_top  =  top - j * stride_y
    tile_right  = tile_left + tileSize
    tile_bottom = tile_top  - tileSize

    # Snap to the pixel grid to avoid fractional pixels
    tile_left   = snap(tile_left,   res)
    tile_right  = snap(tile_right,  res)
    tile_top    = snap(tile_top,    res)
    tile_bottom = snap(tile_bottom, res)

    bbox = f"{tile_left} {tile_bottom} {tile_right} {tile_top}"

    # Name tiles by their upper-left corner
    if datatype == 'wvimg':
        outfile = os.path.join(
            outputPath,
            f"{os.path.splitext(os.path.basename(pathToRaster))[0]}_{int(tile_left)}_{int(tile_top)}.tif"
        )
    elif datatype == 'ae':
        outfile = os.path.join(outputPath, f"{int(tile_left)}_{int(tile_top)}.tif")
    else:
        outfile = os.path.join(outputPath, f"{int(tile_left)}_{int(tile_top)}.tif")

    # keep output size fixed via bounds + res (produces 512x512 given 256m and 0.5m/px)
    projcmd = (
        f"rio warp {pathToRaster} {outfile} "
        f"--dst-crs {crs.to_string()} "
        f"--bounds {bbox} "
        f"--res {res} "
        f"--resampling cubic "
    )
    
    # Use AlphaEarth-specific compression only for AlphaEarth tiles.
    # Use tiled GeoTIFF output for DEM without changing its values or resampling.
    if datatype == 'ae':
        projcmd += "--co COMPRESS=ZSTD --co PREDICTOR=2 --co TILED=YES "
    elif datatype == 'DEM':
        projcmd += (
            "--co TILED=YES "
            "--co BLOCKXSIZE=256 "
            "--co BLOCKYSIZE=256 "
        )


    projcmd += "--overwrite"

    #devnull = open(os.devnull, 'w')
    #subprocess.call(projcmd, shell=True, stdout=devnull, stderr=devnull)

    # Execute the rio warp command with more robust error catching
    try:
        # print(f"rio warp command for {outfile}:\n{projcmd}", flush=True)
        result = subprocess.run(
            projcmd,
            shell=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # print(f"rio warp return code for {outfile}: {result.returncode}", flush=True)
        # if result.stderr and not result.stderr.startswith("WARNING:rasterio"):
        #     print(f"rio warp stderr for {outfile}:\n{result.stderr}", flush=True)
        # with rasterio.open(outfile) as warped:
        #     print(
        #         f"Output profile for {outfile}: "
        #         f"width={warped.width}, "
        #         f"height={warped.height}, "
        #         f"tiled={warped.is_tiled}, "
        #         f"blocks={warped.block_shapes}",
        #         flush=True,
        #     )
    except subprocess.CalledProcessError as e:
        print(f"Error warping {outfile}: {e}", flush=True)
        print(f"Command: {projcmd}", flush=True)
        print(f"stderr:\n{e.stderr}", flush=True)
        raise
    except OSError as e:
        print(f"OS error while running rio warp for {outfile}: {e}", flush=True)
        raise


    # Optional quality checks
    with rasterio.open(outfile) as tile:
        data = tile.read()
        nodata_value = tile.nodata
        if datatype == 'wvimg':
            nodata_value = 0

        if datatype == 'ae':
            # For AE: check NoData FRACTION instead of any-hit deletion
            # AE tiles are 64-band int8, may have nodata_value set
            if nodata_value is not None:
                nodata_pixels = (data == nodata_value).sum()
                total_pixels = data.size
                nodata_fraction = nodata_pixels / total_pixels
                
                # Configurable threshold (0.0 = current strict behavior)
                nodata_threshold = 0.0  # TODO: make this a parameter if needed
                
                if nodata_fraction > nodata_threshold:
                    print(f"Tile {os.path.basename(outfile)} has {nodata_fraction:.2%} NoData (threshold: {nodata_threshold:.2%})")
                    os.remove(outfile)
                    return False
        else:
            # Existing behavior for wvimg/dem/chm - unchanged
            if nodata_value is not None:
                contains_nodata = (data == nodata_value).any()
                if contains_nodata:
                    print(f"Tile {os.path.basename(outfile)} contains NoData ({nodata_value}).")
                    os.remove(outfile)
                    if datatype.lower() == 'chm':
                        print(f'REJECTING A CHM TILE WITH NO DATA')
                    return False

    return True

def tileRaster(
    pathToRaster: str,
    outputPath: str,
    dataType: str,
    tileSize: int = 256,
    anchors_csv: str | Path = None,
    res: float = 0.5,
):
    """
    pathToRaster: input raster
    outputPath: output folder
    dataType: 'wvimg' or 'chm'
    tileSize: width/height in meters
    anchors_csv: path to CSV with columns ["X","Y"] for NW-corner anchors (in raster CRS)
    res: target pixel size (m/px)
    """
    if anchors_csv is None:
        raise ValueError("anchors_csv is required and must point to a CSV with columns ['X','Y'].")

    anchors_csv = Path(anchors_csv)
    if not anchors_csv.exists():
        raise FileNotFoundError(f"Anchors CSV not found: {anchors_csv}")

    # Load and validate anchors
    anchors = pd.read_csv(anchors_csv)
    if not {"X", "Y"}.issubset(anchors.columns):
        raise ValueError(f"Anchors CSV must contain columns ['X','Y']; got {list(anchors.columns)}")

    # Clean up anchors a bit
    anchors = anchors[["X", "Y"]].dropna().drop_duplicates()
    anchors["X"] = anchors["X"].astype(float)
    anchors["Y"] = anchors["Y"].astype(float)

    os.makedirs(outputPath, exist_ok=True)

    # Detect number of CPU cores
    num_cores = multiprocessing.cpu_count()
    num_workers = max(1, num_cores - 2)

    with rasterio.open(pathToRaster) as src:
        src_left, src_bottom, src_right, src_top = src.bounds
        crs = src.crs

        if crs is None or getattr(crs, "is_geographic", False):
            raise ValueError("Raster must be in a projected CRS (meters).")

        # Define tiles directly from anchors
        tile_info_list = []
        for x, y in anchors[["X", "Y"]].itertuples(index=False, name=None):
            x_left   = snap(x, res)
            y_top    = snap(y, res)
            x_right  = x_left + tileSize
            y_bottom = y_top  - tileSize

            # Skip anchors that would produce a partial tile outside raster
            if (x_left < src_left) or (x_right > src_right) or (y_bottom < src_bottom) or (y_top > src_top):
                continue

            # pass (0,0,left,top,0,0) → ensures process_tile uses left/top as-is
            tile_info_list.append((0, 0, x_left, y_top, 0.0, 0.0))

    process_tile_partial = partial(
        process_tile,
        pathToRaster=pathToRaster,
        outputPath=outputPath,
        crs=crs,
        tileSize=tileSize,
        res=res,
        datatype=dataType
    )

    with multiprocessing.Pool(num_workers) as pool:
        results = pool.map(process_tile_partial, tile_info_list)

    return results


def tileAlphaEarth(
    pathToRaster: str,
    outputPath: str,
    anchors_csv: str,
    epsg: int,
    tileSize: int = 256,
    res: float = 0.5,
    resampling: str = 'cubic',
    expected_bands: int = 64
) -> None:
    """
    Tile AlphaEarth embeddings using existing tileRaster machinery.
    
    Thin wrapper that delegates to tileRaster with dataType='ae',
    then validates output tiles have correct band count.
    
    Args:
        pathToRaster: Path to native 10m AlphaEarth raster
        outputPath: Output directory for 0.5m tiles
        anchors_csv: Path to CSV with columns ["X","Y"]
        epsg: EPSG code (passed to process_tile for CRS string)
        tileSize: Tile size in meters (default 256)
        res: Target resolution in meters/pixel (default 0.5)
        resampling: Resampling method (default 'cubic')
        expected_bands: Expected band count for validation (default 64)
    """
    
    # Delegate to existing tileRaster
    tileRaster(
        pathToRaster=pathToRaster,
        outputPath=outputPath,
        dataType='ae',
        tileSize=tileSize,
        anchors_csv=anchors_csv,
        res=res
    )
    
    # Post-validation: check band count on output tiles
    output_tiles = list(Path(outputPath).glob("*.tif"))
    if not output_tiles:
        print(f"Warning: No tiles generated in {outputPath}")
        return
    
    # Spot-check first 5 tiles
    for tile in output_tiles[:5]:
        with rasterio.open(tile) as src:
            if src.count != expected_bands:
                raise ValueError(
                    f"Tile {tile.name} has {src.count} bands, expected {expected_bands}"
                )
            if src.dtypes[0] != 'int8':
                raise ValueError(
                    f"Tile {tile.name} has dtype {src.dtypes[0]}, expected int8"
                )
    
    print(f"✓ Generated {len(output_tiles)} AE tiles with {expected_bands} int8 bands each")


def findIntTiles(metadataPath, lidarShapePath, epsg):
    tiles = []

    # Load the lidar shapefile
    lidar_shape = gpd.read_file(lidarShapePath)

    # Check the CRS
    target_crs = CRS.from_epsg(int(epsg))
    if lidar_shape.crs != target_crs:
        print(f"Reprojecting from {lidar_shape.crs} to EPSG:{epsg}")
        lidar_shape = lidar_shape.to_crs(target_crs)
    else:
        print(f"Shapefile is already in EPSG:{epsg}")

    # Get the geometry of the shapefile
    lidar_geometry = lidar_shape.geometry.unary_union

    # Load metadata
    with open(metadataPath, 'r') as f:
        metadata = json.load(f)

    # Check each metadata tile for intersection with the shapefile geometry
    for tile_id, tile_data in metadata.items():
        tile_minx = tile_data["min_x"]
        tile_maxx = tile_data["max_x"]
        tile_miny = tile_data["min_y"]
        tile_maxy = tile_data["max_y"]
        print(f'Tile {tile_id} bounds: {tile_minx}, {tile_miny}, {tile_maxx}, {tile_maxy}')

        # Create a box geometry for the tile
        tile_box = box(tile_minx, tile_miny, tile_maxx, tile_maxy)

        # Check if the tile intersects with the shapefile geometry
        if lidar_geometry.intersects(tile_box):
            tiles.append(tile_id)

    return tiles

def resolveOverlaps(wvimgInfPath, metadataPath):
    # Load metadata
    with open(metadataPath, 'r') as f:
        metadata = json.load(f)

    # Create a list of tiles with their geometries and dates
    tiles = []
    for tile_id, tile_data in metadata.items():
        tile_box = box(tile_data['min_x'], tile_data['min_y'], tile_data['max_x'], tile_data['max_y'])
        tile_date = datetime.strptime(tile_data['date'], '%Y-%m-%d')
        tiles.append((tile_id, tile_box, tile_date, tile_data['filePath']))

    # Find pairs of tiles that overlap
    for tile1, tile2 in combinations(tiles, 2):
        if tile1[1].intersects(tile2[1]):
            # Determine which tile is newer
            if tile1[2] > tile2[2]:
                newer_tile, older_tile = tile1, tile2
            else:
                newer_tile, older_tile = tile2, tile1

            # Calculate the difference between the older tile and the newer tile
            difference = older_tile[1].difference(newer_tile[1])

            # If there's a difference (i.e., the older tile is not completely covered)
            if not difference.is_empty:
                # Prepare the gdalwarp command
                input_file = os.path.join(wvimgInfPath, older_tile[3])
                
                # Create a temporary file in the same directory
                output_file = input_file + '_temp.tif'
                
                # Create a WKT string for the difference geometry
                wkt = difference.wkt
                
                # Construct the gdalwarp command
                command = [
                    'gdalwarp',
                    '-cutline', wkt,
                    '-crop_to_cutline',
                    '-overwrite',
                    input_file,
                    output_file
                ]

                # Execute the gdalwarp command
                try:
                    subprocess.run(command, check=True)
                    print(f"Successfully cropped {older_tile[0]}")
                    
                    # Replace the original file with the cropped version
                    os.remove(input_file)
                    os.rename(output_file, input_file)
                    print(f"Replaced original file for {older_tile[0]}")
                except subprocess.CalledProcessError as e:
                    print(f"Error cropping {older_tile[0]}: {e}")
                    # Clean up the temporary file if an error occurred
                    if os.path.exists(output_file):
                        os.remove(output_file)
                except OSError as e:
                    print(f"Error replacing file for {older_tile[0]}: {e}")
                    # Clean up the temporary file if an error occurred
                    if os.path.exists(output_file):
                        os.remove(output_file)


def renameTiles(ms_data_path):
    wvimg_path = os.path.join(ms_data_path, "wvimg")
    dem_path = os.path.join(ms_data_path, "dem")
    lidar_path = os.path.join(ms_data_path, "chm")
    ae_path = os.path.join(ms_data_path, "ae")  # ADD AlphaEarth path

    # Helper to rename or symlink tiles in target_dir based on wvimg
    def process_against_wvimg(target_dir):
        for wvimg_file in os.listdir(wvimg_path):
            if '_' not in wvimg_file:
                print('_ not in wvimg_file')
                continue

            tile_id, rest = wvimg_file.split('_', 1)
            reference_name = f"{tile_id}_{rest}"
            # Find matching tiles in DEM or lidar that include the tile_id
            matches = [f for f in os.listdir(target_dir) if rest in f]

            for match in matches:
                match_path = os.path.join(target_dir, match)

                if not os.path.isfile(match_path):
                    continue

                underscore_count = match.count('_')

                # If not renamed: do so
                if underscore_count == 1:
                    new_name = f"{tile_id}_{match}"
                    new_path = os.path.join(target_dir, new_name)
                    os.rename(match_path, new_path)

                # If already renamed: make symlink to avoid duplicates
                elif underscore_count >= 2:
                    existing_file = match_path
                    base_name = '_'.join(match.split('_')[1:])
                    symlink_name = os.path.join(target_dir, f"{tile_id}_{base_name}")
                    if not os.path.exists(symlink_name):
                        # Create relative symlink
                        link_target = os.path.relpath(existing_file, os.path.dirname(symlink_name))
                        os.symlink(link_target, symlink_name)

    # Process DEM and lidar using wvimg as reference
    process_against_wvimg(dem_path)
    # Only rename lidar data if it exists (not inference
    if os.path.isdir(lidar_path):
        process_against_wvimg(lidar_path)
    # Process AlphaEarth if it exists
    if os.path.isdir(ae_path):
        # process non-PCA constructed tifs (may deprecate or rework)
        process_against_wvimg(ae_path)
        # process all other PCA constructed tifs
        for paths in os.listdir(ae_path) :
            if re.search(r"\d+d$", paths) and os.path.isdir(os.path.join(ae_path, paths)) :
                process_against_wvimg(os.path.join(ae_path, paths))

    # # Clean up any files in DEM and lidar that don't have exactly 2 underscores
    # for cleanup_dir in [dem_path, lidar_path]:
    #     for fname in os.listdir(cleanup_dir):
    #         full_path = os.path.join(cleanup_dir, fname)
    #         if os.path.isfile(full_path) and fname.count('_') != 2:
    #             os.remove(full_path)

def makeLists(base_dir: str, site, random_seed=42):
    """
    Args:
        base_dir: Base directory containing subdirectories
        site: Site name for output files
        random_seed: Seed for random number generator (default=42)
    """
    # Define the subdirectories
    subdirs = ['dem', 'chm', 'wvimg']
    
    # Conditionally include 'ae' if the directory exists and has tiles
    ae_path = os.path.join(base_dir, 'ae')
    if os.path.isdir(ae_path):
        ae_tiles = [f for f in os.listdir(ae_path) 
                    if f.lower().endswith('.tif') and not f.lower().endswith('.tif.aux.xml')]
        if ae_tiles:
            subdirs.append('ae')
            print(f"Including 'ae' in dataset intersection ({len(ae_tiles)} tiles found)")
    
    # Get the set of files for each subdirectory
    file_sets = []
    for subdir in subdirs:
        path = os.path.join(base_dir, subdir)
        if os.path.isdir(path):
            files = set(f for f in os.listdir(path) 
                        if f.lower().endswith('.tif') and not f.lower().endswith('.tif.aux.xml'))
            file_sets.append(files)
    
    # Find the intersection of all file sets
    common_files = set.intersection(*file_sets)
    
    # IMPORTANT: Sort first to ensure consistent order, THEN shuffle
    common_files_list = sorted(list(common_files))
    print(f'size of set intersection: {len(common_files_list)}')
    
    # Set random seed and shuffle
    random.seed(random_seed)
    random.shuffle(common_files_list)
    
    # Calculate split sizes
    total_files = len(common_files_list)
    train_size = int(0.7 * total_files)
    val_size = int(0.15 * total_files)
    
    # Split the files
    train_files = common_files_list[:train_size]
    val_files = common_files_list[train_size:train_size+val_size]
    test_files = common_files_list[train_size+val_size:]
    
    # Write to output files
    write_to_file(train_files, os.path.join(base_dir, f'{site}_trainlist.txt'))
    write_to_file(val_files, os.path.join(base_dir, f'{site}_vallist.txt'))
    write_to_file(test_files, os.path.join(base_dir, f'{site}_testlist.txt'))

def write_to_file(file_list: List[str], output_file: str):
    with open(output_file, 'w') as f:
        for file_name in file_list:
            f.write(f"{file_name}\n")

def get_max_difference_in_dir(tif_dir):
    max_diff = -np.inf
    max_file = None

    for filename in os.listdir(tif_dir):
        if filename.lower().endswith(".tif"):
            filepath = os.path.join(tif_dir, filename)
            try:
                with rasterio.open(filepath) as src:
                    data = src.read(1, masked=True)
                    if data.mask.all():
                        continue
                    local_max = data.max()
                    local_min = data.min()
                    diff = local_max - local_min
                    if diff > max_diff:
                        max_diff = diff
                        max_file = filename
            except Exception as e:
                print(f"Error reading {filename}: {e}")

    return max_diff, max_file


def normalize_and_save_tile(src_path, dst_path, global_max_range):
    with rasterio.open(src_path) as src:
        profile = src.profile
        data = src.read(1, masked=True)

        if data.mask.all():
            return None, None

        local_min = data.min()
        local_max = data.max()
        local_range = local_max - local_min
        midpoint = (local_min + local_max) / 2.0

        # Each pixel is shifted based on deviation from midpoint
        scale = 127.0 / (global_max_range / 2.0)  # 127 steps from midpoint to either edge

        # Shift values so midpoint = 128
        pixel_data = 128 + ((data - midpoint) * scale)

        # Clip and convert to uint8
        pixel_data = np.clip(pixel_data, 0, 255).astype(np.uint8)

        # Update profile for uint8 image
        profile.update(dtype=rasterio.uint8, count=1, nodata=0)

        with rasterio.open(dst_path, 'w', **profile) as dst:
            dst.write(pixel_data.filled(0), 1)

        return local_range, os.path.basename(dst_path)
    

def normDEMs(src_path, dst_path):
    global_max_range, max_range_file = get_max_difference_in_dir(src_path)

    for filename in os.listdir(src_path):
        if filename.lower().endswith(".tif"):
            src_tif_path = os.path.join(src_path, filename)
            dst_tif_path = os.path.join(dst_path, filename)
            try:
                diff, norm_file = normalize_and_save_tile(src_tif_path, dst_tif_path, global_max_range)
            except Exception as e:
                print(f"Error normalizing {filename}: {e}")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _name_keys(s: Any) -> List[str]:
    """Normalized match keys; also strips a trailing 'LAS<year>' delivery suffix."""
    k = _norm_key(s)
    if not k:
        return []
    return list({k, re.sub(r"las\d{4}$", "", k)} - {""})


def _norm_key(s: Any) -> Optional[str]:
    """Normalize a project/workunit name for matching."""
    if not isinstance(s, str) or not s.strip():
        return None
    s = re.sub(r"^usgs_lpc_", "", s.strip().lower())
    return re.sub(r"[^a-z0-9]+", "", s) or None


def _dates_info(start, end, source, ql=None, workunit=None) -> Dict[str, Any]:
    """Build the standard date dict. `year` = year of the latest collection."""
    start = pd.to_datetime(start, errors="coerce")
    end = pd.to_datetime(end, errors="coerce")
    ref = end if pd.notna(end) else start
    return {
        "collect_start": start.date().isoformat() if pd.notna(start) else None,
        "collect_end": end.date().isoformat() if pd.notna(end) else None,
        "year": int(ref.year) if pd.notna(ref) else None,
        "ql": ql,
        "wesm_workunit": workunit,
        "date_source": source,
    }


def _load_wesm(wesm, bounds) -> gpd.GeoDataFrame:
    """
    Load WESM restricted to a bounding box (EPSG:4326 bounds).
    `wesm` may be a local path, a URL, or an already-loaded GeoDataFrame.
    """
    if isinstance(wesm, gpd.GeoDataFrame):
        g = wesm.copy()
    else:
        src = str(wesm)
        if src.startswith(("http://", "https://")):
            src = "/vsicurl/" + src          # range-reads; no full download
        bbox = gpd.GeoSeries([box(*bounds)], crs=4326)
        g = gpd.read_file(src, bbox=bbox)

    g.columns = [c.lower() for c in g.columns]
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    g["geometry"] = g.geometry.make_valid()
    g = g.to_crs(4326)

    for c in ("collect_start", "collect_end"):
        g[c] = pd.to_datetime(g.get(c), errors="coerce")
    return g.reset_index(drop=True)


def _build_wesm_lookup(wesm_gdf: gpd.GeoDataFrame) -> Dict[str, set]:
    """Map normalized names (workunit, project, LPC folder) -> WESM row indices."""
    lookup: Dict[str, set] = {}
    for i, row in wesm_gdf.iterrows():
        raw = [row.get("workunit"), row.get("project")]
        link = row.get("lpc_link")
        if isinstance(link, str) and link:
            raw.append(urlparse(link).path.rstrip("/").split("/")[-1])
        for r in raw:
            for k in _name_keys(r):
                lookup.setdefault(k, set()).add(i)
    return lookup


def _from_wesm(name, resource_geom, aoi_geom, wesm_gdf, lookup,
               min_aoi_frac=0.05) -> Optional[Dict[str, Any]]:
    """
    Pick the single WESM work unit that (a) covers the AOI and
    (b) belongs to this EPT resource. Dates come from that one unit only.
    """
    aoi_p = gpd.GeoSeries([aoi_geom], crs=4326).to_crs(6933).iloc[0]
    if aoi_p.area == 0:                       # point/line AOI
        aoi_p = aoi_p.buffer(1)

    cand = wesm_gdf[wesm_gdf.intersects(aoi_geom)].copy()
    if cand.empty:
        return None
    cand_p = cand.to_crs(6933).geometry
    cand["_aoi_frac"] = cand_p.intersection(aoi_p).area / aoi_p.area
    cand = cand[cand["_aoi_frac"] >= min_aoi_frac]
    if cand.empty:
        return None

    named_idx = {i for k in _name_keys(name) for i in lookup.get(k, ())}
    named = cand[cand.index.isin(named_idx)]
    if not named.empty:
        pool, source = named.copy(), "WESM:name+AOI"
        pool["_res_frac"] = 1.0
    else:
        res_p = gpd.GeoSeries([resource_geom], crs=4326).to_crs(6933).iloc[0]
        cp = cand.to_crs(6933).geometry
        cand["_res_frac"] = cp.intersection(res_p).area / cp.area
        pool = cand[cand["_res_frac"] >= 0.5].copy()
        source = "WESM:spatial+AOI"
        if pool.empty:
            return None                       # don't guess; let fallbacks run

    pool["_score"] = pool["_aoi_frac"] * pool["_res_frac"]
    best = pool.loc[pool["_score"].idxmax()]

    info = _dates_info(best["collect_start"], best["collect_end"], source,
                       ql=best.get("ql"), workunit=best.get("workunit"))
    info["wesm_aoi_coverage"] = round(float(best["_aoi_frac"]), 2)
    info["n_units_in_aoi"] = len(pool)
    info["years_in_aoi"] = sorted({int(y) for y in pool["collect_end"].dt.year.dropna()})
    return info


def _gps_to_dt(t: Optional[float]) -> Optional[datetime]:
    """Adjusted Standard GPS Time -> UTC datetime. Week-seconds can't be dated."""
    if t is None or t <= 604_800:
        return None
    if t < 1e9:
        t += 1e9
    return _GPS_EPOCH + timedelta(seconds=float(t))


def _from_ept_gps(url: Optional[str], timeout: int = 20) -> Optional[Dict[str, Any]]:
    """One small request: read GpsTime min/max from ept.json schema stats."""
    if not url:
        return None
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        schema = r.json().get("schema", [])
    except Exception:
        return None
    for dim in schema:
        if dim.get("name") == "GpsTime":
            d0, d1 = _gps_to_dt(dim.get("minimum")), _gps_to_dt(dim.get("maximum"))
            now = datetime.now(timezone.utc).year
            if d0 and d1 and 2000 <= d0.year <= now and 2000 <= d1.year <= now:
                return _dates_info(d0, d1, "ept.json:GpsTime")
    return None


def _from_name(name: Optional[str]) -> Optional[Dict[str, Any]]:
    years = sorted({int(y) for y in _YEAR_RE.findall(name or "")})
    if not years:
        return None
    out = dict(_EMPTY_DATES)
    out.update(year=years[-1], date_source="name")
    return out


def _ept_crs(meta: dict) -> Optional[CRS]:
    srs = meta.get("srs", {}) or {}
    if srs.get("wkt"):
        return CRS.from_wkt(srs["wkt"])
    if srs.get("authority") and srs.get("horizontal"):
        return CRS.from_user_input(f'{srs["authority"]}:{srs["horizontal"]}')
    return None


def _sample_locations(aoi_geom, mode="corners", inset=0.05):
    """(lon, lat) sample points from the AOI bbox; corners are inset slightly."""
    minx, miny, maxx, maxy = aoi_geom.bounds
    dx, dy = (maxx - minx) * inset, (maxy - miny) * inset
    center = ((minx + maxx) / 2, (miny + maxy) / 2)
    corners = [(minx + dx, miny + dy), (minx + dx, maxy - dy),
               (maxx - dx, miny + dy), (maxx - dx, maxy - dy)]
    pts = {"center": [center], "corners": corners, "all": [center] + corners}[mode]
    return list(dict.fromkeys(pts))           # dedupe (point AOIs collapse to one)


def _gps_to_datetimes(t) -> pd.DatetimeIndex:
    """Adjusted/standard GPS seconds -> DatetimeIndex (week-seconds are dropped)."""
    t = np.asarray(t, dtype="float64")
    t = t[t > 604_800]
    if t.size == 0:
        return pd.DatetimeIndex([])
    t = np.where(t < 1e9, t + 1e9, t)         # adjusted -> standard GPS time
    dt = pd.to_datetime(t, unit="s", origin=pd.Timestamp("1980-01-06"))
    return dt[(dt.year >= 2000) & (dt.year <= datetime.now().year)]


def _read_gps_window(url, x, y, half, resolution):
    """GpsTime array for a small window. Empty array = no points; None = error."""
    import pdal
    opts = {"type": "readers.ept", "filename": url,
            "bounds": f"([{x - half},{x + half}],[{y - half},{y + half}])"}
    if resolution:
        opts["resolution"] = resolution
    try:
        pipe = pdal.Pipeline(json.dumps([opts]))
        if pipe.execute() == 0:
            return np.array([])
        return pipe.arrays[0]["GpsTime"]
    except Exception:
        return None


def _from_ept_samples(url, aoi_geom_4326, mode="corners", window_m=20.0,
                      resolution=2.0, timeout=30) -> Optional[Dict[str, Any]]:
    """
    Sample a few tiny windows inside the AOI bbox. Returns dates from the
    points themselves plus coverage diagnostics, or None if nothing could be read.
    """
    try:
        meta = requests.get(url, timeout=timeout).json()
        crs = _ept_crs(meta)
        if crs is None:
            return None
        tf = Transformer.from_crs(4326, crs, always_xy=True)
        half = (window_m / 2) / 111_000 if crs.is_geographic else \
               (window_m / 2) / (crs.axis_info[0].unit_conversion_factor or 1.0)
    except Exception:
        return None

    locs = _sample_locations(aoi_geom_4326, mode)
    with_points, failed, dated = 0, 0, []
    for lon, lat in locs:
        x, y = tf.transform(lon, lat)
        t = _read_gps_window(url, x, y, half, resolution)
        if t is None:
            failed += 1
        elif t.size > 0:
            with_points += 1
            dt = _gps_to_datetimes(t)
            if len(dt):
                dated.append(dt)

    if failed == len(locs):                   # nothing readable: let fallbacks run
        return None

    info = dict(_EMPTY_DATES)
    if dated:
        allt = pd.DatetimeIndex(np.concatenate([d.values for d in dated]))
        info = _dates_info(allt.min(), allt.max(), "EPT:GpsTime(samples)")
        info["sampled_years"] = sorted({int(y) for y in allt.year})
    info.update(samples_with_points=with_points, samples_total=len(locs),
                samples_failed=failed, covers_aoi=(with_points == len(locs)))
    return info


# ----------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------
def findLidarResourcesWESM(
    train_shp: str | Path,
    catalog_geojson: str | Path | dict,
    return_full: bool = False,
    verbose: bool = False,
    include_dates: bool = True,
    wesm: Union[str, Path, gpd.GeoDataFrame, None] = WESM_URL,
    ept_fallback: bool = True,
    sample_points: Optional[str] = "corners",       # "center" | "corners" | "all" | None
    min_overlap: float = 0.01,
) -> List[Union[str, Dict[str, Any]]]:
    """
    Search a catalog GeoJSON (FeatureCollection) for resources whose
    geometries intersect the AOI. No name/state filtering is applied.

    Parameters
    ----------
    train_shp : path to AOI vector (any format readable by GeoPandas)
    catalog_geojson : path to the catalog GeoJSON *or* an already-loaded dict
    return_full : if True, return list of dicts; else list of URLs
    verbose : print a few debug lines
    include_dates : (return_full only) attach acquisition dates/year
    wesm : USGS WESM GeoPackage as a local path (fastest), URL, or GeoDataFrame.
           Set to None to skip WESM.
    ept_fallback : for resources WESM can't date, read GpsTime stats from ept.json

    Returns
    -------
    List[str]            (URLs) if return_full=False (default)
    List[Dict[str, Any]] if return_full=True, with keys:
        name, url, id, count, bounds,
        collect_start, collect_end  (ISO dates or None),
        year                        (year of latest collection, or None),
        ql                          (lidar quality level(s) from WESM, if matched),
        wesm_workunit               (matched WESM work unit(s), for traceability),
        date_source                 ('WESM:name' | 'WESM:spatial' |
                                     'ept.json:GpsTime' | 'name' | None)
    """

    # --- 1) Load AOI and normalize to EPSG:4326
    aoi = gpd.read_file(train_shp)
    if aoi.crs is None:
        raise ValueError("AOI has no CRS defined. Set it (aoi.set_crs) before running.")
    aoi_4326 = aoi.to_crs(4326)
    aoi_union = aoi_4326.union_all() if hasattr(aoi_4326, "union_all") else aoi_4326.unary_union

    # --- 2) Load the catalog GeoJSON (path or preloaded dict)
    if isinstance(catalog_geojson, (str, Path)):
        with open(catalog_geojson, "r") as f:
            obj = json.load(f)
    elif isinstance(catalog_geojson, dict):
        obj = catalog_geojson
    else:
        raise TypeError("catalog_geojson must be a path or a dict-like object.")

    if not isinstance(obj, dict) or obj.get("type") != "FeatureCollection":
        raise ValueError("Catalog must be a GeoJSON FeatureCollection.")

    feats = []
    for ft in obj.get("features", []):
        geom = ft.get("geometry")
        props = ft.get("properties", {}) or {}
        if not geom:
            continue
        try:
            shp = shape(geom)
            if shp.is_empty:
                continue
            feats.append({
                "name": props.get("name"),
                "url": props.get("url"),
                "id": props.get("id"),
                "count": props.get("count"),
                "geometry": shp,
            })
        except Exception:
            continue

    if not feats:
        return []

    gdf = gpd.GeoDataFrame(feats, geometry="geometry", crs=4326)

    # --- 3) Spatial prefilter via bbox index, then exact intersects
    try:
        idx = gdf.sindex.query(aoi_union, predicate="intersects")
        candidates = gdf.iloc[idx]
    except Exception:
        aoi_bbox_poly = box(*aoi_union.bounds)
        candidates = gdf[gdf.intersects(aoi_bbox_poly)]

    hits = candidates[candidates.intersects(aoi_union)]
    if hits.empty:
        return []

    # --- 3b) Fraction of the AOI covered by each resource footprint (equal-area CRS)
    aoi_p = gpd.GeoSeries([aoi_union], crs=4326).to_crs(6933).iloc[0]
    if aoi_p.area == 0:                        # point/line AOI
        aoi_p = aoi_p.buffer(1)

    hits = hits.copy()
    hits_p = hits.geometry.make_valid().to_crs(6933)
    hits["aoi_coverage"] = hits_p.intersection(aoi_p).area / aoi_p.area

    hits = hits[hits["aoi_coverage"] >= min_overlap]
    if hits.empty:
        return []

    if verbose:
        print(f"AOI bounds: {aoi_union.bounds}")
        print(f"Found {len(hits)} intersecting resources in catalog.")
        print(hits[["name", "url"]].head())

    if not return_full:
        return hits["url"].dropna().tolist()

    # --- 4) Date resolution (only for the resources that intersect the AOI)
    wesm_gdf, lookup = None, {}
    if include_dates and wesm is not None:
        try:
            wesm_gdf = _load_wesm(wesm, aoi_union.bounds)
            lookup = _build_wesm_lookup(wesm_gdf)
            if verbose:
                print(f"Loaded {len(wesm_gdf)} WESM work units in AOI region.")
        except Exception as e:
            if verbose:
                print(f"WESM load failed ({e}); using fallbacks only.")
            wesm_gdf = None

    out = []
    for _, r in hits.iterrows():
        minx, miny, maxx, maxy = r.geometry.bounds
        resource = {
            "name": r["name"],
            "url": r["url"],
            "id": r["id"],
            "count": r["count"],
            "bounds": (minx, miny, maxx, maxy),
            "aoi_coverage": round(float(r["aoi_coverage"]), 3),
            "footprint": r.geometry,
        }

        if include_dates:
            samp = (_from_ept_samples(r["url"], aoi_union, mode=sample_points)
                    if sample_points else None)

            no_data_here = (samp is not None and samp["samples_with_points"] == 0
                            and samp["samples_failed"] == 0)

            if samp and (samp.get("year") or no_data_here):
                info = samp                    # dates from points, or confirmed no data
            else:
                # GpsTime unusable or read failed: WESM, then ept.json, then name
                info = None
                if wesm_gdf is not None and not wesm_gdf.empty:
                    info = _from_wesm(r["name"], r.geometry, aoi_union, wesm_gdf, lookup)
                if info is None and ept_fallback:
                    info = _from_ept_gps(r["url"])
                if info is None:
                    info = _from_name(r["name"])
                if info and samp:              # keep the coverage diagnostics
                    info.update({k: samp[k] for k in
                                 ("samples_with_points", "samples_total",
                                  "samples_failed", "covers_aoi")})
            resource.update(info or _EMPTY_DATES)

        out.append(resource)

    if verbose and include_dates:
        print(pd.Series([o["date_source"] for o in out]).value_counts(dropna=False))

    return out



def genTileAnchors(
    shp_path: str,
    out_path: str | Path,
    *,
    buffer: int = 16,
    margin: int = 256,
    target_epsg: int | None = None,
    include_boundary: bool = True,
) -> None:
    """
    Create a grid of snapped points inside a polygonal area and write them to `out_path`.

    Grid points are placed at coordinates divisible by `spacing = 256 - 2*buffer`
    (e.g., spacing=224 for buffer=16), and only if they are at least 256 meters
    away from the AOI boundary (i.e., inside AOI buffered inward by 256).

    Parameters
    ----------
    shp_path : str
        Path to the AOI vector (anything GeoPandas can read). Geometry must be polygonal.
    out_path : str | Path
        Output file path. Extension determines format:
          - .csv -> CSV with columns X,Y
          - .geojson/.json/.gpkg/.shp -> vector points with CRS
    buffer : int
        Tile halo in meters (per edge). spacing = 256 - 2*buffer. Default 16.
    target_epsg : int | None
        If provided, AOI is reprojected before gridding.
    include_boundary : bool
        If True, include points on the *inner eroded* boundary (the 256m-inset edge).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()

    # --- Compute spacing and margin-to-edge
    spacing = 256 - 2 * buffer
    if spacing <= 0:
        raise ValueError(f"Buffer too large ({buffer}); spacing must stay positive.")

    # --- Load AOI
    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        if ext == ".csv":
            pd.DataFrame(columns=["X", "Y"]).to_csv(out_path, index=False)
        elif ext in (".geojson", ".json"):
            out_path.write_text('{"type":"FeatureCollection","features":[]}')  # minimal FC
        return

    # Optional reprojection
    if target_epsg:
        gdf = gdf.to_crs(epsg=target_epsg)

    # Require projected CRS (meters)
    if gdf.crs is None or getattr(gdf.crs, "is_geographic", False):
        raise ValueError(
            "Input must be in a projected CRS (meters). "
            "Use target_epsg (e.g., 32617) or reproject before calling."
        )

    # Union geometry
    geom = gdf.unary_union
    if geom.is_empty:
        if ext == ".csv":
            pd.DataFrame(columns=["X", "Y"]).to_csv(out_path, index=False)
        elif ext in (".geojson", ".json"):
            out_path.write_text('{"type":"FeatureCollection","features":[]}') 
        return

    # --- Erode AOI by fixed 256m margin
    inner = geom.buffer(-margin)
    try:
        inner = inner.buffer(0)  # clean artifacts
    except Exception:
        pass

    if inner.is_empty:
        # Nothing remains after erosion → no anchors
        if ext == ".csv":
            pd.DataFrame(columns=["X", "Y"]).to_csv(out_path, index=False)
        elif ext in (".geojson", ".json"):
            out_path.write_text('{"type":"FeatureCollection","features":[]}') 
        return

    # --- Generate a global spacing grid (coordinates divisible by `spacing`)
    # Use inner bounds to limit the loops, but every candidate coord is k*spacing.
    minx, miny, maxx, maxy = inner.bounds

    # k ranges so that x = k*spacing spans [minx, maxx]
    kx0 = int(np.ceil(minx / spacing))
    kx1 = int(np.floor(maxx / spacing))
    ky0 = int(np.ceil(miny / spacing))
    ky1 = int(np.floor(maxy / spacing))

    if kx1 < kx0 or ky1 < ky0:
        if ext == ".csv":
            pd.DataFrame(columns=["X", "Y"]).to_csv(out_path, index=False)
        elif ext in (".geojson", ".json"):
            out_path.write_text('{"type":"FeatureCollection","features":[]}') 
        return

    xs = (np.arange(kx0, kx1 + 1, dtype=np.int64) * spacing).astype(float)
    ys = (np.arange(ky0, ky1 + 1, dtype=np.int64) * spacing).astype(float)

    # Mesh → coords (all coords are multiples of spacing by construction)
    X, Y = np.meshgrid(xs, ys)
    coords = np.column_stack((X.ravel(), Y.ravel()))

    # --- Keep only points inside the 256m-eroded AOI
    pts = gpd.GeoSeries(gpd.points_from_xy(coords[:, 0], coords[:, 1]), crs=gdf.crs)

    mask = None
    try:
        # shapely >= 2 vectorized
        if hasattr(shapely, "covers"):
            mask = shapely.covers(inner, pts.array) if include_boundary else shapely.contains(inner, pts.array)
    except Exception:
        pass
    if mask is None:
        # Fallback predicates
        mask = pts.within(inner) | pts.touches(inner) if include_boundary else pts.within(inner)

    inside = coords[mask]
    if inside.size == 0:
        if ext == ".csv":
            pd.DataFrame(columns=["X", "Y"]).to_csv(out_path, index=False)
        elif ext in (".geojson", ".json"):
            out_path.write_text('{"type":"FeatureCollection","features":[]}') 
        return

    # --- Write outputs
    if ext == ".csv":
        pd.DataFrame(inside, columns=["X", "Y"]).to_csv(out_path, index=False)
    else:
        anchors_gdf = gpd.GeoDataFrame(
            {"X": inside[:, 0], "Y": inside[:, 1]},
            geometry=gpd.points_from_xy(inside[:, 0], inside[:, 1]),
            crs=gdf.crs,
        )
        if ext in (".geojson", ".json"):
            anchors_gdf.to_file(out_path, driver="GeoJSON")
        elif ext == ".gpkg":
            anchors_gdf.to_file(out_path, driver="GPKG", layer=out_path.stem)
        elif ext == ".shp":
            anchors_gdf.to_file(out_path, driver="ESRI Shapefile")
        else:
            anchors_gdf.to_file(out_path.with_suffix(".geojson"), driver="GeoJSON")

@dataclass(frozen=True)
class WorkerCfg:
    epsg: int
    ept_urls: Tuple[str, ...]
    output_dir: str
    tmp_laz_dir: str
    start_date: str
    end_date: str
    r_script_path: Optional[str] = None   # None => skip R entirely
    run_r: bool = False                   # default: LAZ-only mode
    r_timeout_sec: int = 600
    size_threshold_bytes: int = 3 * 1024  # skip tiny files
    buf: float = 20.0
    tile_size: float = 256.0
    resolution: float = 1.0


# --------------------------------
# Small helpers (pure functions)
# --------------------------------
def _normalize_url(u: str) -> str:
    return u if u.startswith("http") else f"https://{u}"


def _expected_tif_path(output_dir: str, x: float, y: float) -> str:
    return os.path.join(output_dir, f"{int(x)}_{int(y)}.tif")


def _choose_laz(laz_candidates: Dict[str, str]) -> str:
    # Deterministic pick: latest in lexical order by EPT key
    if len(laz_candidates) == 1:
        return next(iter(laz_candidates.values()))
    return sorted(laz_candidates.items(), key=lambda kv: kv[0])[-1][1]


# --------------------------------
# PDAL fetcher (runs in subprocess)
# --------------------------------
def laz(
    x: float,
    y: float,
    epsg: int,
    url: str,
    out_dir: str = ".",
    buf: float = 20.0,
    tile_size: float = 256.0,
    resolution: float = 1.0,
) -> str:
    """
    Fetch a buffered LAZ for a 256x256 m tile whose UPPER-LEFT is (x, y) in UTM.
    """
    if not PDAL_AVAILABLE:
        raise ImportError(
            "PDAL is required for LiDAR processing but is not installed. "
            "Install it with: conda install -c conda-forge pdal python-pdal"
        )
    
    utm = f"EPSG:{epsg}"
    ept_crs = "EPSG:3857"

    tile_utm = box(x, y - tile_size, x + tile_size, y)
    tile_utm_buf = gpd.GeoSeries([tile_utm], crs=utm).buffer(buf).iloc[0]

    tile_3857 = (
        gpd.GeoSeries([tile_utm], crs=utm)
        .to_crs(ept_crs)
        .buffer(buf)
        .iloc[0]
    )

    site_name = os.path.basename(os.path.dirname(urlparse(url).path)) or "ept"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    filename = os.path.abspath(os.path.join(out_dir, f"{int(x)}_{int(y)}_{site_name}.laz"))

    pipeline = {
        "pipeline": [
            {
                "type": "readers.ept",
                "filename": str(url),
                "polygon": tile_3857.wkt,
                "resolution": resolution,
            },
            {
                "type": "filters.range",
                "limits": "Classification![7:7],Classification![18:18]",
            },
            {"type": "filters.reprojection", "out_srs": utm},
            {"type": "filters.crop", "polygon": tile_utm_buf.wkt},
            {"type": "writers.las", "compression": "laszip", "filename": filename},
        ]
    }

    pdal.Pipeline(json.dumps(pipeline)).execute_streaming(chunk_size=1_000_000)
    return filename


# --------------------------------
# Worker (must be top-level & picklable)
# --------------------------------
def _worker_point(args: Tuple[WorkerCfg, float, float]) -> Tuple[Tuple[float, float], str, Optional[str]]:
    """
    Returns ((x,y), status, message_or_path)
    status: "done" | "skip" | "error"
    message_or_path: reason (skip/error) OR chosen laz path (done)
    """
    cfg, x, y = args
    try:
        # print(f"[START] Point ({x:.2f}, {y:.2f})", flush=True)
        laz_candidates: Dict[str, str] = {}

        for ept in cfg.ept_urls:
            try:
                p = laz(
                    x=x, y=y, epsg=cfg.epsg, url=ept,
                    out_dir=cfg.tmp_laz_dir, buf=cfg.buf,
                    tile_size=cfg.tile_size, resolution=cfg.resolution
                )
                size = os.path.getsize(p)
                if size > cfg.size_threshold_bytes:
                    laz_candidates[ept] = p
                    # print(f"[FETCHED] {os.path.basename(p)} ({size} bytes)", flush=True)
                else:
                    os.remove(p)
                    # print(f"[EMPTY] Removed {os.path.basename(p)}", flush=True)
            except Exception as e:
                print(f"[ERROR] Fetch failed at ({x:.2f}, {y:.2f}) from {ept}: {e}", flush=True)

        if not laz_candidates:
            msg = f"No valid LAZ for ({x:.2f}, {y:.2f})"
            # print(f"[SKIP] {msg}", flush=True)
            return ((x, y), "skip", msg)

        chosen_laz = _choose_laz(laz_candidates)
        # print(f"[CHOSEN] {os.path.basename(chosen_laz)}", flush=True)

        try:
            proc = subprocess.run(
                [
                    "Rscript", "--vanilla", "R_chm_cli.R",
                    "chm_create",
                    "--las", chosen_laz,
                    "--epsg", str(cfg.epsg),
                    "--outdir", cfg.output_dir,
                ],
                text=True,
                check=False,
                capture_output=True,
                timeout=cfg.r_timeout_sec,
            )
            if proc.returncode != 0:
                print(f"[R ERROR] {proc.stderr.strip()}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[R TIMEOUT] ({x:.2f},{y:.2f}) exceeded {cfg.r_timeout_sec}s", flush=True)
        except Exception as e:
            print(f"[R FATAL] ({x:.2f},{y:.2f}): {e}", flush=True)

        # Cleanup any extra candidates (keep the chosen)
        for ept, p in laz_candidates.items():
            if p != chosen_laz:
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except Exception as ce:
                    print(f"[WARN] Could not remove {p}: {ce}", flush=True)

        # print(f"[DONE] Point ({x:.2f}, {y:.2f})", flush=True)
        return ((x, y), "done", chosen_laz)

    except Exception as e:
        tb = traceback.format_exc(limit=4)
        msg = f"Unhandled error at ({x:.2f},{y:.2f}): {e}\n{tb}"
        print(f"[FATAL] {msg}", flush=True)
        return ((x, y), "error", msg)


# --------------------------------
# Public API
# --------------------------------
def generate_chm_tiles(
    epsg: int,
    ept_urls: Iterable[str],
    points_df: pd.DataFrame,
    output_dir: str,
    r_script_path: Optional[str],  # keep in signature; pass None to skip
    *,
    run_r: bool = False,                 # default LAZ-only mode
    max_workers: Optional[int] = None,   # None => conservative default
    r_timeout_sec: int = 600,
    size_threshold_bytes: int = 3 * 1024,
    buf: float = 20.0,
    tile_size: float = 256.0,
    resolution: float = 1.0,
    start_date: str = "2000-01-01",
    end_date: str = "2025-01-01",
) -> List[Tuple[Tuple[float, float], str, Optional[str]]]:
    """
    Stable, process-based version.
    LAZ-only by default (run_r=False). Returns a list of per-point results:
    [ ((x,y), status, message_or_path), ... ]
    """
    output_dir = os.path.abspath(output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    tmp_laz_dir = os.path.join(output_dir, "_laz_tmp")
    Path(tmp_laz_dir).mkdir(parents=True, exist_ok=True)

    urls = tuple(_normalize_url(u) for u in ept_urls)

    # Conservative worker count (avoid I/O thrash)
    if max_workers is None:
        cores = mp.cpu_count()
        max_workers = max(1, min(6, cores // 3))  # e.g., 2 on 6 cores, 4 on 16 cores

    cfg = WorkerCfg(
        epsg=epsg,
        ept_urls=urls,
        output_dir=output_dir,
        tmp_laz_dir=tmp_laz_dir,
        start_date=start_date,
        end_date=end_date,
        r_script_path=r_script_path,
        run_r=run_r,
        r_timeout_sec=r_timeout_sec,
        size_threshold_bytes=size_threshold_bytes,
        buf=buf,
        tile_size=tile_size,
        resolution=resolution,
    )

    records = points_df[["X", "Y"]].dropna().to_records(index=False)
    tasks = [(cfg, float(x), float(y)) for (x, y) in records]

    results: List[Tuple[Tuple[float, float], str, Optional[str]]] = []

    # Use "spawn" for safety across platforms and C++ libs
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        futs = [ex.submit(_worker_point, t) for t in tasks]
        for fut in as_completed(futs):
            try:
                res = fut.result()  # surfaces exceptions from the worker
                results.append(res)
            except Exception as e:
                # This is extremely rare because _worker_point catches most errors
                results.append(((math.nan, math.nan), "error", f"Executor error: {e}"))

    return results

    
def createLidarData(train_shp, catalog_geojson, epsg, lidarTilesPath,
                    anchors_csv, pathToRScript, pathToWESM):

    lidarScans = findLidarResourcesWESM(
        train_shp=train_shp,
        catalog_geojson=catalog_geojson,
        return_full=True,
        wesm=pathToWESM,
        sample_points="corners",
        verbose=True,
    )

    if not lidarScans:
        raise ValueError("No LiDAR datasets intersect the training area.")

    # Summary table of everything that intersects the AOI
    df = pd.DataFrame(lidarScans)
    cols = [c for c in ["name", "year", "aoi_coverage", "collect_start", "collect_end",
                        "ql", "date_source"] if c in df.columns]
    print(df[cols].to_string(index=False))

    # Newest year whose resources jointly cover >= 90% of the AOI
    print("\nCoverage by capture window:")
    selected_scans, alignmentYear, coverage = select_scans_for_aoi(
        lidarScans, train_shp,
        min_coverage=0.90,
        allow_partial=True,
        min_fallback_coverage=0.50,
    )

    sel_years = sorted({_scan_year(s) for s in selected_scans})
    print(f"\nSelected capture {sel_years[0]}-{sel_years[-1]} "
          f"({coverage:.1%} AOI coverage), {len(selected_scans)} dataset(s):")
    for s in selected_scans:
        print(f"  - {s.get('name') or s.get('url')} "
              f"[{s.get('aoi_coverage'):.0%} of AOI, "
              f"{s.get('collect_start')} to {s.get('collect_end')}, {s.get('date_source')}]")

    # URLs for the downloader
    lidar_urls = [s["url"] for s in selected_scans if s.get("url")]
    if not lidar_urls:
        raise ValueError("Selected LiDAR datasets have no usable URLs.")

    # Generate CHM tiles using the year-filtered URLs
    anchors = pd.read_csv(anchors_csv)
    generate_chm_tiles(
        epsg=epsg,
        ept_urls=lidar_urls,
        points_df=anchors,
        output_dir=lidarTilesPath,
        r_script_path=pathToRScript,
    )

    return lidarScans, alignmentYear


def select_scans_for_aoi(
    scans,
    train_shp,
    min_coverage=0.90,           # a year qualifies if its best single dataset reaches this
    allow_partial=True,          # fall back to the best available if no year qualifies
    min_fallback_coverage=0.50,  # ...but never accept less than this
    verbose=True,
):
    """
    Newest year first: in the first year where one dataset covers >= min_coverage
    of the AOI, return the dataset with the most coverage.

    If no year qualifies, fall back to the single dataset with the highest
    coverage (ties -> newer), provided it reaches min_fallback_coverage.

    Returns ([scan], year, coverage_fraction).
    """
    aoi = gpd.read_file(train_shp).to_crs(6933)
    aoi_p = aoi.union_all() if hasattr(aoi, "union_all") else aoi.unary_union
    if aoi_p.area == 0:                                   # point/line AOI
        aoi_p = aoi_p.buffer(1)

    # ---- Usable scans: dated, with a footprint, with points at the site
    usable = []                                           # (year, coverage, scan)
    for s in scans:
        y = _scan_year(s)
        if y is None or s.get("footprint") is None:
            continue
        if s.get("samples_with_points", 1) == 0:          # sampled, but no points here
            continue
        fp = (gpd.GeoSeries([s["footprint"]], crs=4326)
              .make_valid().to_crs(6933).iloc[0].intersection(aoi_p))
        cov = fp.area / aoi_p.area
        if cov > 0:
            usable.append((y, cov, s))

    if not usable:
        raise ValueError("No dated LiDAR scans with coverage of the AOI were found.")

    def best_of(items):
        # most coverage; near-ties (same 2 decimals) go to the later collect_end
        return max(items, key=lambda u: (round(u[1], 2), u[2].get("collect_end") or ""))

    # ---- Newest year whose best dataset reaches min_coverage
    for y in sorted({u[0] for u in usable}, reverse=True):
        year_items = [u for u in usable if u[0] == y]
        _, cov, s = best_of(year_items)
        if verbose:
            print(f"  year {y}: best is {s.get('name')} at {cov:.1%} of AOI")
        if cov >= min_coverage:
            return [s], y, cov

    # ---- Fallback: highest coverage overall (ties -> newer year)
    y, cov, s = max(usable, key=lambda u: (round(u[1], 2), u[0]))
    if not allow_partial or cov < min_fallback_coverage:
        raise ValueError(
            f"No single LiDAR dataset reaches {min_coverage:.0%} AOI coverage, and the "
            f"best available ({cov:.0%}) is below the fallback minimum "
            f"({min_fallback_coverage:.0%})."
        )

    print(f"\n[WARNING] No dataset reaches {min_coverage:.0%} of the AOI. "
          f"Falling back to the best available: {s.get('name')} ({y}), {cov:.1%} coverage.")
    return [s], y, cov



def _scan_year(scan):
    """Return the scan's acquisition year as an int, or None if unavailable."""
    if not isinstance(scan, dict):
        return None
    year = scan.get("year")
    if year is None:
        return None
    try:
        if isinstance(year, float) and math.isnan(year):
            return None
        return int(year)
    except (TypeError, ValueError):
        return None


def get_alignment_year(lidarScans):
    """
    Return the most recent acquisition year among the provided LiDAR scans,
    using the 'year' field produced by findLidarResourcesWESM().
    Raises ValueError if none of the scans has a usable year.
    """
    if not lidarScans:
        raise ValueError("No LiDAR scans provided.")

    years = []
    for scan in lidarScans:
        if not isinstance(scan, dict):
            print(f"Warning: Expected LiDAR metadata record, got: {scan}")
            continue

        name = scan.get("name") or scan.get("url") or "<unnamed LiDAR dataset>"
        year = _scan_year(scan)

        if year is None:
            print(f"Lidar data exists: {name}; capture date: unavailable")
            continue

        years.append(year)
        print(
            f"Lidar data exists: {name}; year: {year} "
            f"({scan.get('collect_start')} to {scan.get('collect_end')}; "
            f"source: {scan.get('date_source')})"
        )

    if not years:
        raise ValueError(
            "None of the intersecting LiDAR datasets has an acquisition date. "
            "Check WESM matching (date_source) or supply a year manually."
        )

    alignment_year = max(years)
    print(f"Using maximum LiDAR year: {alignment_year}")
    return alignment_year

def merge_chm_tiles(
    input_folder: str,
    output_tif: str,
    b: float = 16.0,      # meters: feather fully "on" by b meters from an edge
    c: float = None,       # meters: fully "off" within c meters of an edge
    nodata: float = -9999 # output nodata
):
    """
    Merge georeferenced CHM tiles with edge feathering:
      - weight = 0 for pixels within c meters of any tile edge
      - weight ramps linearly 0→1 between c and b meters from the edge
      - weight = 1 for pixels ≥ b meters from every edge
    Overlaps are blended by weighted mean.

    Assumes all inputs share CRS and pixel size (square pixels).
    """

    if c is None:
        c = b / 4.0

    tif_paths = sorted(glob(os.path.join(input_folder, "*.tif")))
    if not tif_paths:
        raise ValueError(f"No GeoTIFFs found in {input_folder}")

    # Read base metadata
    with rasterio.open(tif_paths[0]) as ds0:
        crs = ds0.crs
        resx = abs(ds0.transform.a)
        resy = abs(ds0.transform.e)
        if not np.isclose(resx, resy):
            raise ValueError("Non-square pixels not supported.")
        px = resx  # meters per pixel

    # Validate consistency
    for p in tif_paths[1:]:
        with rasterio.open(p) as d:
            if d.crs != crs:
                raise ValueError(f"CRS mismatch: {p}")
            if not (np.isclose(abs(d.transform.a), resx) and np.isclose(abs(d.transform.e), resy)):
                raise ValueError(f"Resolution mismatch: {p}")

    # Union bounds
    def _bounds(path):
        with rasterio.open(path) as d:
            return d.bounds
    bounds_list = [_bounds(p) for p in tif_paths]
    minx = min(b.left for b in bounds_list)
    miny = min(b.bottom for b in bounds_list)
    maxx = max(b.right for b in bounds_list)
    maxy = max(b.top for b in bounds_list)

    width  = int(np.ceil((maxx - minx) / px))
    height = int(np.ceil((maxy - miny) / px))
    out_transform = from_origin(minx, maxy, px, px)

    sum_arr = np.zeros((height, width), dtype=np.float64)
    wsum_arr = np.zeros((height, width), dtype=np.float64)

    # Precompute denominator for ramp (avoid divide-by-zero)
    ramp_den = max(1e-6, (b - c))

    for path in tif_paths:
        with rasterio.open(path) as d:
            tile = d.read(1).astype(np.float64)

            # Map to output window
            win: Window = from_bounds(*d.bounds, transform=out_transform, width=width, height=height)
            win = win.round_offsets().round_lengths()
            r0, c0 = int(win.row_off), int(win.col_off)
            h, w = int(win.height), int(win.width)

            r1 = min(r0 + h, height)
            c1 = min(c0 + w, width)
            tile = tile[: (r1 - r0), : (c1 - c0)]

            th, tw = tile.shape

            # Distance-to-nearest-edge (in meters) at each pixel
            rr = np.minimum(np.arange(th), np.arange(th)[::-1])  # pixels to top/bottom
            cc = np.minimum(np.arange(tw), np.arange(tw)[::-1])  # pixels to left/right
            dist_edge_px = np.minimum(rr[:, None], cc[None, :]).astype(np.float64)
            dist_edge_m = dist_edge_px * px

            # Feathered weights: 0 (<=c), linear to 1 (>=b)
            w = (dist_edge_m - c) / ramp_den
            np.clip(w, 0.0, 1.0, out=w)

            # Respect source nodata if present
            if d.nodata is not None:
                w = np.where(tile == d.nodata, 0.0, w)

            # Accumulate
            sum_arr[r0:r1, c0:c1] += tile * w
            wsum_arr[r0:r1, c0:c1] += w

    # Final mosaic (weighted mean), else nodata
    out = np.full((height, width), nodata, dtype=np.float32)
    mask = wsum_arr > 0
    out[mask] = (sum_arr[mask] / wsum_arr[mask]).astype(np.float32)

    os.makedirs(os.path.dirname(output_tif), exist_ok=True)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "height": height,
        "width": width,
        "crs": crs,
        "transform": out_transform,
        "compress": "lzw",
        "nodata": nodata,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(out, 1)

    return output_tif

def merge_tiles_with_avg_height_feathered(
    input_folder: str,
    output_tif: str,
    threshold: float = 2.0,  # keep only pixels > threshold when computing each tile's average
    b: float = 16.0,         # meters: weight ramps up to 1 by this distance from edges
    c: float = None,          # meters: completely discard within this distance of edges
    nodata: float = -9999.0, # output NoData
    exclude_edges_in_average: bool = True  # ignore the outer c m when computing per-tile averages
):
    """
    Build a mosaic where each tile is represented by its own average CHM height
    (computed over pixels > `threshold`). The per-tile constant images are
    feather-blended across overlaps using the same c→b ramp as before.

    If `exclude_edges_in_average` is True, pixels within `c` meters of any tile edge
    are NOT used when computing each tile's average (to avoid edge artifacts).
    """

    if c is None:
        c = b / 4.0

    tif_paths = sorted(glob(os.path.join(input_folder, "*.tif")))
    if not tif_paths:
        raise ValueError(f"No GeoTIFFs found in {input_folder}")

    # Read base metadata
    with rasterio.open(tif_paths[0]) as ds0:
        crs = ds0.crs
        resx = abs(ds0.transform.a)
        resy = abs(ds0.transform.e)
        if not np.isclose(resx, resy):
            raise ValueError("Non-square pixels not supported.")
        px = resx  # meters per pixel

    # Validate consistency
    for p in tif_paths[1:]:
        with rasterio.open(p) as d:
            if d.crs != crs:
                raise ValueError(f"CRS mismatch: {p}")
            if not (np.isclose(abs(d.transform.a), resx) and np.isclose(abs(d.transform.e), resy)):
                raise ValueError(f"Resolution mismatch: {p}")

    # Union bounds
    def _bounds(path):
        with rasterio.open(path) as d:
            return d.bounds
    bounds_list = [_bounds(p) for p in tif_paths]
    minx = min(bd.left for bd in bounds_list)
    miny = min(bd.bottom for bd in bounds_list)
    maxx = max(bd.right for bd in bounds_list)
    maxy = max(bd.top for bd in bounds_list)

    width  = int(np.ceil((maxx - minx) / px))
    height = int(np.ceil((maxy - miny) / px))
    out_transform = from_origin(minx, maxy, px, px)

    # Accumulators for feather-blended mosaic of constant tiles
    sum_arr = np.zeros((height, width), dtype=np.float64)
    wsum_arr = np.zeros((height, width), dtype=np.float64)

    ramp_den = max(1e-6, (b - c))  # avoid div-by-zero

    for path in tif_paths:
        with rasterio.open(path) as d:
            tile = d.read(1).astype(np.float64)
            th, tw = tile.shape

            # Build mask for averaging: > threshold, not nodata, and (optionally) not in the outer c m ring
            avg_mask = (tile > threshold)
            if d.nodata is not None:
                avg_mask &= (tile != d.nodata)

            if exclude_edges_in_average and c > 0:
                rr = np.minimum(np.arange(th), np.arange(th)[::-1])
                cc = np.minimum(np.arange(tw), np.arange(tw)[::-1])
                dist_edge_px = np.minimum(rr[:, None], cc[None, :]).astype(np.float64)
                dist_edge_m = dist_edge_px * px
                avg_mask &= (dist_edge_m >= c)

            # Compute per-tile average height
            if not np.any(avg_mask):
                # No valid data > threshold: skip this tile entirely
                continue
            tile_avg = float(tile[avg_mask].mean())

            # Create a constant-image tile filled with tile_avg
            const_tile = np.full_like(tile, tile_avg, dtype=np.float64)

            # Feathering weights for blending this tile into the mosaic
            rr = np.minimum(np.arange(th), np.arange(th)[::-1])
            cc = np.minimum(np.arange(tw), np.arange(tw)[::-1])
            dist_edge_px = np.minimum(rr[:, None], cc[None, :]).astype(np.float64)
            dist_edge_m = dist_edge_px * px
            w = (dist_edge_m - c) / ramp_den
            np.clip(w, 0.0, 1.0, out=w)

            # Respect source nodata: give weight 0 where nodata OR <= threshold (optional)
            # (We generally let the whole tile contribute, but you could zero out <=threshold if desired.)
            if d.nodata is not None:
                w = np.where(tile == d.nodata, 0.0, w)

            # Map to output window
            win: Window = from_bounds(*d.bounds, transform=out_transform, width=width, height=height)
            win = win.round_offsets().round_lengths()
            r0, c0 = int(win.row_off), int(win.col_off)
            h, w_cols = int(win.height), int(win.width)
            r1, c1 = min(r0 + h, height), min(c0 + w_cols, width)

            const_tile = const_tile[: (r1 - r0), : (c1 - c0)]
            w = w[: (r1 - r0), : (c1 - c0)]

            # Accumulate
            sum_arr[r0:r1, c0:c1] += const_tile * w
            wsum_arr[r0:r1, c0:c1] += w

    # Final blended mosaic
    out = np.full((height, width), nodata, dtype=np.float32)
    mask = wsum_arr > 0
    out[mask] = (sum_arr[mask] / wsum_arr[mask]).astype(np.float32)

    os.makedirs(os.path.dirname(output_tif), exist_ok=True)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "height": height,
        "width": width,
        "crs": crs,
        "transform": out_transform,
        "compress": "lzw",
        "nodata": nodata,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(out, 1)

    return output_tif

def makeInfList(base_dir: str, site):
    # Define the subdirectories
    # subdirs = ['dem', 'wvimg', 'lidar']
    subdirs = ['dem', 'chm', 'wvimg']
    
    # Conditionally include 'ae' if the directory exists and has tiles
    ae_path = os.path.join(base_dir, 'ae')
    if os.path.isdir(ae_path):
        ae_tiles = [f for f in os.listdir(ae_path) 
                    if f.lower().endswith('.tif') and not f.lower().endswith('.tif.aux.xml')]
        if ae_tiles:
            subdirs.append('ae')
            print(f"Including 'ae' in inference intersection ({len(ae_tiles)} tiles found)")
    
    # Get the set of files for each subdirectory
    file_sets = []
    for subdir in subdirs:
        path = os.path.join(base_dir, subdir)
        if os.path.isdir(path):
            files = set(f for f in os.listdir(path) 
                        if f.lower().endswith('.tif') and not f.lower().endswith('.tif.aux.xml'))
            file_sets.append(files)
    
    # Find the intersection of all file sets
    common_files = set.intersection(*file_sets)
    common_files_list = list(common_files)
    
    # Write to output files
    write_to_file(common_files_list, os.path.join(base_dir, f'{site}_inflist.txt'))

def genTreelist(tifPath, pathToRScript, rdsPath=None, epsg=None, filename = 'treelist.csv'):
    outdir = os.path.dirname(tifPath)
    treelist_csv = os.path.join(outdir, filename)
    min_height = 4
    min_crown_area = 10

    print('Beginning "treelist" R subprocess...', flush=True)
    proc = subprocess.run(
        [
            "Rscript", "--vanilla",
            pathToRScript,
            "treelist",
            "--chm", tifPath,
            "--outdir", outdir,
            "--min_height", str(min_height),
            "--min_crown_area", str(min_crown_area),
        ],
        check=False
    )
    print(
        f'R subprocess completed with exit code {proc.returncode}',
        flush=True
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Rscript failed with exit code {proc.returncode}"
        )

    if filename != 'treelist.csv':
        os.rename(os.path.join(outdir, 'treelist.csv'), treelist_csv)

    # accept any number of crown files
    crown_pattern = os.path.join(outdir, 'final_detected_crowns_*.gpkg')
    crown_files = sorted(glob(crown_pattern))
    if not crown_files:
        fallback = os.path.join(outdir, 'final_detected_crowns.gpkg')
        if os.path.exists(fallback):
            crown_files = [fallback]
            print(f"Using fallback crown file: {fallback}")
        else:
            raise FileNotFoundError(
                f"Could not find any crown GPKG files in {outdir}"
            )

    print(f"Using {len(crown_files)} crown file(s):")
    for path in crown_files:
        print(f"  {path}")


    #TODO: Add col for crown radius derived from crown area

    # Add additional attributes with cloud2trees
    #df = trivHMD(treelistCSV=treelist_csv, crownsGPKG=crowns_gpkg, chm_raster=tifPath)
    print("Creating treelist df")
    df = trivHMD(
        treelistCSV=treelist_csv,
        crownsGPKG=crown_files,
        chm_raster=tifPath
    )
    df.to_csv(treelist_csv)

    # If we don't have rds data, add the hmd with a trivial hmd method
    if rdsPath != None and epsg != None:
        print('Beginning "cbh" R subprocess...')
        proc = subprocess.run(
            [
                "Rscript", "--vanilla",
                pathToRScript,
                "cbh",
                "--csv", treelist_csv,
                "--model", rdsPath,
                "--epsg", str(epsg)
            ],
            check=False,
        )
        print(
            f'R subprocess completed with exit code {proc.returncode}',
            flush=True
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Rscript failed with exit code {proc.returncode}"
            )

def trivHMD(
    treelistCSV: str,
    #crownsGPKG: str,
    crownsGPKG: list[str],          # <--- modified to accept multiple crown .gpkg files
    chm_raster: str,
    tree_id_col: str = "treeID",
    tree_x_col: str = "tree_x",
    tree_y_col: str = "tree_y",
    densify_step: float = 0.25,
    hmd_col: str = "HMD_m",
    furthest_x_col: str = "HMD_x",
    furthest_y_col: str = "HMD_y",
    crown_join_key: str = None,
    search_tolerance: float = 2.0
):
    def _densify(ls: LineString, step: float) -> LineString:
        if step <= 0 or ls.length == 0:
            return ls
        L = ls.length
        n = max(1, int(math.ceil(L / step)))
        pts = [ls.interpolate(i * L / n) for i in range(n + 1)]
        return LineString(pts)

    def _furthest_point(tree_pt: Point, poly, step: float) -> Point:
        boundary = poly.boundary
        if boundary.geom_type == "MultiLineString":
            coords = [xy for seg in boundary.geoms for xy in _densify(seg, step).coords]
        else:
            coords = list(_densify(boundary, step).coords)
        max_d, max_xy = -1, None
        for x, y in coords:
            d = tree_pt.distance(Point(x, y))
            if d > max_d:
                max_d, max_xy = d, (x, y)
        return Point(max_xy)

    def _sample_chm(x: float, y: float, chm_path: str, dst_crs) -> float | None:
        with rasterio.open(chm_path) as src:
            if src.crs is None or (dst_crs is not None and src.crs == dst_crs):
                sampler = src
            else:
                sampler = WarpedVRT(src, crs=dst_crs)
            val = list(sampler.sample([(x, y)]))[0][0]
            if src.nodata is not None and val == src.nodata:
                return None
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                return None
            return float(val)

    # --- Load data ---
    df = pd.read_csv(treelistCSV)
    #crowns = gpd.read_file(crownsGPKG)

    # Load all crown GPKGs
    #crown_gdfs = [gpd.read_file(path) for path in crownsGPKG]

    crown_gdfs = []
    for path in crownsGPKG:
        gdf = gpd.read_file(path)
        gdf["_source_file"] = os.path.basename(path)
        crown_gdfs.append(gdf)

    # Check that all crown files have a CRS
    for path, gdf in zip(crownsGPKG, crown_gdfs):
        if gdf.crs is None:
            raise ValueError(f"Crown file has no CRS: {path}")
    # Make sure all crown files use the same CRS
    reference_crs = crown_gdfs[0].crs
    for path, gdf in zip(crownsGPKG, crown_gdfs):
        if gdf.crs != reference_crs:
            raise ValueError(
                f"CRS mismatch:\n"
                f"Reference CRS: {reference_crs}\n"
                f"File: {path}\n"
                f"File CRS: {gdf.crs}"
            )
    # Combine all crown files into one GeoDataFrame
    crowns = gpd.GeoDataFrame(
        pd.concat(crown_gdfs, ignore_index=True),
        crs=reference_crs
    )
    print(f"Trees in treelist: {len(df)}")
    print(f"Total crowns loaded: {len(crowns)}")

    if crowns.empty or crowns.geometry.is_empty.all():
        raise ValueError("No valid crown polygons found.")
    if crowns.crs is None:
        raise ValueError("Crowns layer has no CRS.")

    crowns = crowns[[crowns.geometry.name, "_source_file"]].copy()

    gdf_trees = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[tree_x_col], df[tree_y_col]),
        crs=crowns.crs
    )

    # --- Match trees to crowns ---
    pip = gpd.sjoin(gdf_trees, crowns, how="left", predicate="within")
    pip["_tree_index"] = pip.index
    pip = pip.reset_index(drop=True)

    print(f"Trees before spatial join: {len(gdf_trees)}")
    print(f"Rows after spatial join: {len(pip)}")
    print(f"Extra rows from spatial join: {len(pip) - len(gdf_trees)}")

    # If a tree falls within multiple crowns, keep the smallest
    # crown containing that tree. This only affects duplicate matches.
    #pip["_tree_index"] = pip.index

    match_counts = pip["_tree_index"].value_counts()
    duplicate_tree_indices = match_counts[match_counts > 1]

    print(f"Trees matching multiple crowns: {len(duplicate_tree_indices)}")

    if not duplicate_tree_indices.empty:
        print("WARNING: resolving duplicate tree/crown matches.")

        crowns["_area"] = crowns.geometry.area

        keep_rows = []

        for tree_idx, group in pip.groupby("_tree_index"):

            if len(group) == 1:
                keep_rows.append(group.index[0])
                continue

            valid = group[group["index_right"].notna()]

            if valid.empty:
                keep_rows.append(group.index[0])
                continue

            crown_areas = valid["index_right"].astype(int).map(
                crowns["_area"]
            )

            best_row_idx = crown_areas.idxmin()
            best_row = valid.loc[best_row_idx]

            keep_rows.append(best_row_idx)

            crown_idx = int(best_row["index_right"])

            print(
                f"Tree {gdf_trees.loc[tree_idx, tree_id_col]}: "
                f"{len(valid)} crown matches -> "
                f"keeping crown {crown_idx} "
                f"(area={crowns.iloc[crown_idx]['_area']:.2f} m²)"
            )

        pip = pip.loc[keep_rows].copy()

        print(f"Rows after duplicate resolution: {len(pip)}")

        pip.drop(columns=["_tree_index"], inplace=True)
        crowns.drop(columns=["_area"], inplace=True)

    if len(pip) != len(gdf_trees):
        raise RuntimeError(
            f"Expected {len(gdf_trees)} rows after crown matching, "
            f"but got {len(pip)}."
        )
    print("Spacially joining nearest")
    
    unmatched = pip[pip.index_right.isna()].copy()
    if not unmatched.empty:
        nearest = gpd.sjoin_nearest(
            unmatched.drop(columns=["index_right"]),
            crowns,
            how="left",
            max_distance=search_tolerance,
            distance_col="_nn_dist"
        )
        pip.update(nearest)

    out = pip.copy()
    out[hmd_col] = pd.NA
    # (We’ll compute HMD_x/y internally, but won’t return them if you don’t want them)
    out[furthest_x_col] = pd.NA
    out[furthest_y_col] = pd.NA

    # --- Compute HMD ---
    print("Computing HMD")
    for idx, row in out.iterrows():
        crown_idx = row.get("index_right")
        if pd.isna(crown_idx):
            continue
        crown_geom = crowns.geometry.iloc[int(crown_idx)]
        tree_pt = row.geometry
        if crown_geom is None or crown_geom.is_empty or tree_pt is None:
            continue
        try:
            far_pt = _furthest_point(tree_pt, crown_geom, densify_step)
            out.at[idx, furthest_x_col] = far_pt.x
            out.at[idx, furthest_y_col] = far_pt.y
            h = _sample_chm(far_pt.x, far_pt.y, chm_raster, crowns.crs)
            out.at[idx, hmd_col] = float(h) if h is not None else pd.NA
        except Exception:
            continue

    # --- Return only desired columns ---
    desired_cols = ["treeID", "tree_height_m", "tree_x", "tree_y", "crown_area_m2", hmd_col]
    # Build from original CSV columns to avoid _left/_right, then add HMD from out
    final = df.copy()
    final[hmd_col] = out[hmd_col].values  # align by index
    final = final[desired_cols]           # NEW: select exactly what you want
    final.index.name = "index"
    return final

def filter_trees_and_crowns(treelist_csv, crowns_gpkg, crowns_layer=None, min_area=4.0):
    # --- Load treelist ---
    df = pd.read_csv(treelist_csv)

    # Filter by crown area
    df_filtered = df[df["crown_area_m2"] >= min_area].copy()

    # Overwrite treelist CSV
    df_filtered.to_csv(treelist_csv, index=False)

    # --- Load crowns ---
    crowns = gpd.read_file(crowns_gpkg, layer=crowns_layer)

    # Build GeoDataFrame of tree tops (from filtered treelist)
    gdf_trees = gpd.GeoDataFrame(
        df_filtered,
        geometry=gpd.points_from_xy(df_filtered["tree_x"], df_filtered["tree_y"]),
        crs=crowns.crs,
    )

    # Spatial join: keep only crowns that contain the filtered trees
    joined = gpd.sjoin(crowns, gdf_trees, how="inner", predicate="contains")

    # Keep only the crown geometries
    crowns_filtered = crowns.loc[joined.index]

    # Overwrite the crowns GPKG
    crowns_filtered.to_file(crowns_gpkg, driver="GPKG", layer=crowns_layer or "crowns")

    return df_filtered, crowns_filtered

def remove_rasters_with_nodata(folder_path, dry_run=True, extensions=(".tif", ".tiff")):
    """
    Scans a folder for raster files and removes those containing any 'no data' pixels.
    Handles both numeric and NaN nodata definitions.
    
    Parameters
    ----------
    folder_path : str
        Path to folder containing raster tiles.
    dry_run : bool, optional
        If True, only prints which files would be deleted. If False, actually deletes them.
    extensions : tuple, optional
        File extensions to check (default: .tif, .tiff).
    """
    total_rasters = 0
    to_delete = []

    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(extensions):
                total_rasters += 1
                raster_path = os.path.join(root, file)

                try:
                    with rasterio.open(raster_path) as src:
                        data = src.read(1)
                        nodata_val = src.nodata

                        # Handle both numeric and NaN nodata properly
                        if nodata_val is None:
                            nodata_mask = np.isnan(data)
                        elif np.isnan(nodata_val):
                            nodata_mask = np.isnan(data)
                        else:
                            nodata_mask = (data == nodata_val)

                        if np.any(nodata_mask):
                            to_delete.append(raster_path)

                except Exception as e:
                    print(f"⚠️ Could not read {raster_path}: {e}")

    # --- Perform or simulate deletion ---
    if dry_run:
        print(f"🔎 Dry run: Found {len(to_delete)} rasters with no-data pixels (out of {total_rasters}).")
        for path in to_delete:
            print(f" - {path}")
    else:
        deleted = 0
        for path in to_delete:
            try:
                os.remove(path)
                deleted += 1
            except Exception as e:
                print(f"❌ Could not delete {path}: {e}")
        print(f"🗑️ Deleted {deleted}/{len(to_delete)} rasters with no-data pixels.")
        print(f"✅ Remaining rasters: {total_rasters - deleted}")

    return to_delete

def scale_tif(
    geojson_path: str,
    input_lidar_tifs_folder_path: str,
    pred_lidar_tif_path: str,
    output_path: str = None,
    option: str = "mean",
    tile_size: int = 224
) -> np.ndarray:
    """
    Post-process neural network LiDAR prediction by scaling it to match 
    the statistical distribution of the input tiles.
    
    Parameters:
    -----------
    geojson_path : str
        Path to GeoJSON defining the area of interest (in UTM coordinates)
    input_lidar_tifs_folder_path : str
        Path to folder containing the original input LiDAR tiles (tiles named as *_x_y.tif)
    pred_lidar_tif_path : str
        Path to the neural network's predicted LiDAR output
    output_path : str, optional
        Path to save the scaled output. If None, only returns the array.
    option : str
        Scaling method - either "mean" or "max"
    tile_size : int
        Size of tiles (default: 224)
    
    Returns:
    --------
    scaled_prediction : np.ndarray
        The NN prediction scaled to match input statistics
    """
    
    print("=" * 60)
    print("Post-processing NN LiDAR Prediction")
    print("=" * 60)
    
    # 1. Load GeoJSON and find center
    gdf = gpd.read_file(geojson_path)
    center = gdf.geometry.centroid.iloc[0]
    center_x, center_y = center.x, center.y
    print(f"\nArea of interest center: ({center_x:.2f}, {center_y:.2f})")
    
    # 2. Find 4 closest tile coordinates (divisible by tile_size)
    base_x = int(center_x // tile_size) * tile_size
    base_y = int(center_y // tile_size) * tile_size
    
    tile_coords = [
        (base_x, base_y),
        (base_x + tile_size, base_y),
        (base_x, base_y + tile_size),
        (base_x + tile_size, base_y + tile_size)
    ]
    print(f"Reference tile coordinates: {tile_coords}")
    
    # 3. Find the corresponding input tile files
    folder = Path(input_lidar_tifs_folder_path)
    tile_paths = []
    
    for x, y in tile_coords:
        pattern = f"*_{x}_{y}.tif"
        matching_files = list(folder.glob(pattern))
        
        if matching_files:
            tile_paths.append(str(matching_files[0]))
        else:
            print(f"⚠️  Warning: No file found for tile ({x}, {y})")
    
    if len(tile_paths) == 0:
        raise FileNotFoundError(
            f"No matching input tile files found in {input_lidar_tifs_folder_path}!"
        )
    
    print(f"\nFound {len(tile_paths)} input tiles:")
    for path in tile_paths:
        print(f"  - {Path(path).name}")
    
    # 4. Calculate statistics from the input tiles
    input_means = []
    input_maxs = []
    
    for tile_path in tile_paths:
        with rasterio.open(tile_path) as src:
            data = src.read(1)
            # Filter out nodata values
            valid_data = data[data != src.nodata] if src.nodata is not None else data
            valid_data = valid_data[~np.isnan(valid_data)]
            
            if len(valid_data) > 0:
                tile_mean = np.mean(valid_data)
                tile_max = np.max(valid_data)
                input_means.append(tile_mean)
                input_maxs.append(tile_max)
                print(f"    {Path(tile_path).name}: mean={tile_mean:.2f}, max={tile_max:.2f}")
    
    # 5. Aggregate statistics across input tiles
    avg_input_mean = np.mean(input_means)
    avg_input_max = np.max(input_maxs)
    
    print(f"\nInput tiles aggregated stats:")
    print(f"  - Mean height: {avg_input_mean:.2f}")
    print(f"  - Max height: {avg_input_max:.2f}")
    
    # 6. Load NN prediction and calculate its statistics
    with rasterio.open(pred_lidar_tif_path) as src:
        pred_data = src.read(1)
        pred_profile = src.profile.copy()
        pred_nodata = src.nodata
        
        # Filter out nodata values
        valid_pred = pred_data[pred_data != pred_nodata] if pred_nodata is not None else pred_data
        valid_pred = valid_pred[~np.isnan(valid_pred)]
        
        pred_mean = np.mean(valid_pred)
        pred_max = np.max(valid_pred)
    
    print(f"\nNN prediction stats:")
    print(f"  - Mean height: {pred_mean:.2f}")
    print(f"  - Max height: {pred_max:.2f}")
    
    # 7. Calculate scale factor
    if option.lower() == "mean":
        scale_factor = avg_input_mean / pred_mean
        print(f"\nScaling by MEAN ratio: {scale_factor:.4f}")
    elif option.lower() == "max":
        scale_factor = avg_input_max / pred_max
        print(f"\nScaling by MAX ratio: {scale_factor:.4f}")
    else:
        raise ValueError(f"Invalid option '{option}'. Must be 'mean' or 'max'.")
    
    # 8. Apply scaling to NN prediction, preserving NoData values
    # CRITICAL FIX: Don't scale NoData pixels, as this creates large negative values
    # that are no longer recognized as NoData (e.g., -9999 * 0.5 = -4999.5)
    if pred_nodata is not None:
        scaled_prediction = np.where(
            pred_data == pred_nodata,
            pred_nodata,
            pred_data * scale_factor
        )
    else:
        scaled_prediction = pred_data * scale_factor
    #scaled_prediction = pred_data
    
    # Calculate scaled statistics for verification
    valid_scaled = scaled_prediction[scaled_prediction != pred_nodata] if pred_nodata is not None else scaled_prediction
    valid_scaled = valid_scaled[~np.isnan(valid_scaled)]
    print(f"\nScaled prediction stats:")
    print(f"  - Mean height: {np.mean(valid_scaled):.2f}")
    print(f"  - Max height: {np.max(valid_scaled):.2f}")
    
    # 9. Save if output path is provided
    if output_path:
        with rasterio.open(output_path, 'w', **pred_profile) as dst:
            dst.write(scaled_prediction, 1)
        print(f"\n✓ Saved scaled prediction to: {output_path}")
    
    print("\n" + "=" * 60)
    print(f"✓ Post-processing complete! Scale factor: {scale_factor:.4f}")
    print("=" * 60)
    

def order_sites(sites):
    """
    Order sites in alphabetical order, returns a string of combined site names

    Parameters
    ----------
    sites : list
        List of site codes

    Returns
    -------
    str
        Underscore-separated site names in alphabetical order
    """
    sites_ordered = sorted(sites, key=str.lower)
    return "_".join(sites_ordered)


def get_pca_dims(channels):

    pca_dims = []

    for channel in channels :
        if match := re.match(r"base-ae-(\d+)$", channel) :
            dim = match.group(1)
            pca_dims.append(int(dim))

    return pca_dims


def crop_to_aoi(input_tif: str, aoi_geojson: str, output_tif: str, epsg: int) -> str:
    """
    Crop (mask) a raster so that only the area inside the original AOI polygon
    is kept.  Pixels outside the polygon are set to the raster's nodata value.

    Parameters
    ----------
    input_tif : str
        Path to the merged CHM raster.
    aoi_geojson : str
        Path to the original AOI file
    output_tif : str
        Destination raster - will have the same CRS, resolution, dtype as the
        input but only the polygon interior will contain data.
    epsg : int
        Target EPSG.  The AOI will be re-projected
        to this CRS if it is not already.

    Returns
    -------
    str
        The path to the newly written raster (identical to ``output_tif``).
    """

    # -----------------------------------------------------------------
    # Load AOI and ensure it is in the same projected CRS as the raster
    # -----------------------------------------------------------------
    aoi = gpd.read_file(aoi_geojson)
    target_crs = CRS.from_epsg(int(epsg))

    if aoi.crs != target_crs:
        aoi = aoi.to_crs(target_crs)

    # -----------------------------------------------------------------
    # Mask the raster with the polygon geometry
    # -----------------------------------------------------------------
    with rasterio.open(input_tif) as src:
        # ``mask`` returns a masked array and the new affine transform
        out_image, out_transform = mask(
            src,
            aoi.geometry,
            crop=True,                 # crop to the smallest window that contains the polygon
            nodata=src.nodata,
            all_touched=False          # only pixels whose centre falls inside are kept
        )

        # Preserve the original metadata but replace size/transform
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
                "compress": "lzw",
            }
        )

    # -----------------------------------------------------------------
    # Write the masked raster
    # -----------------------------------------------------------------
    with rasterio.open(output_tif, "w", **out_meta) as dst:
        dst.write(out_image)

    print(f"Masked raster saved to: {output_tif}")
    return output_tif


def getWvimgYear(metadataPath) :
    # Extract year from wvimg metadata for AlphaEarth alignment
    with open(metadataPath, 'r') as f:
        metadata = json.load(f)
    # Get the first tile's date and extract the year
    first_tile = next(iter(metadata.values()))
    date_str = first_tile['date']  # Format: 'YYYY-MM-DD'
    year = float(date_str.split('-')[0])
    return year


# ────────────────────────────────────────────────────────────────────
# Utility Functions: De-quantization and Re-quantization
# ────────────────────────────────────────────────────────────────────

def dequantize_int8_to_float32(data_int8: np.ndarray) -> np.ndarray:
    """
    De-quantize int8 AE embeddings to float32 in [-1, 1] range.
    
    This reverses Google's quantization: int8 = sign(x) * sqrt(|x|) * 127.5
    Formula from ms_net/pore_utils_2D.py line 680.
    
    Args:
        data_int8: Array of int8 values, shape (bands, height, width) or (bands, n_pixels)
        
    Returns:
        Array of float32 values in [-1, 1] range, same shape as input
        
    Example:
        >>> int8_data = np.array([64, -32, 0], dtype='int8')
        >>> float_data = dequantize_int8_to_float32(int8_data)
        >>> # Returns approximately [0.252, -0.063, 0.0]
    """
    # Cast to float32 for computation
    data_float = data_int8.astype(np.float32)
    
    # De-quantize: ((x / 127.5) ** 2) * sign(x)
    # From ms_net/pore_utils_2D.py line 680
    dequantized = ((data_float / 127.5) ** 2) * np.sign(data_float)
    
    return dequantized


def quantize_float32_to_int8(data_float32: np.ndarray) -> np.ndarray:
    """
    Quantize float32 embeddings in [-1, 1] to int8 for storage.
    
    This applies Google's quantization: int8 = sign(x) * sqrt(|x|) * 127.5
    Formula from prepTrainInputs/rasterAE.py line 204.
    
    Args:
        data_float32: Array of float32 values in [-1, 1], shape (bands, height, width)
        
    Returns:
        Array of int8 values, same shape as input
        
    Example:
        >>> float_data = np.array([0.25, -0.0625, 0.0], dtype='float32')
        >>> int8_data = quantize_float32_to_int8(float_data)
        >>> # Returns approximately [63, -32, 0]
    """
    # Quantize: sign(x) * sqrt(|x|) * 127.5
    # From rasterAE.py line 204
    quantized = np.round(
        np.sign(data_float32) * np.sqrt(np.abs(data_float32)) * 127.5
    ).astype('int8')
    
    return quantized


def compute_aef_statistics(
    source_raster_path: str,
    output_csv_path: str,
) -> pd.DataFrame:
    """Compute per-band statistics for a native AlphaEarth raster.

    The source raster is expected to contain the 64 int8 AlphaEarth bands.
    The ``-128`` value used by AlphaEarth as NoData is excluded before
    dequantization.  Valid values are dequantized with
    :func:`dequantize_int8_to_float32` and then represented as float16 before
    calculating the statistics.

    The output CSV deliberately contains only the requested columns:
    ``AEF_INDEX``, ``AEF_MEAN``, ``AEF_MEDIAN``, and ``AEF_STD``.

    Args:
        source_raster_path: Path to the native 64-band AlphaEarth raster.
        output_csv_path: Path at which to write the statistics CSV.

    Returns:
        A DataFrame containing one row for each AlphaEarth band (A00-A63).

    Raises:
        FileNotFoundError: If ``source_raster_path`` does not exist.
        ValueError: If the raster does not contain 64 int8 bands.
    """
    if not os.path.isfile(source_raster_path):
        raise FileNotFoundError(f"Source AlphaEarth raster not found: {source_raster_path}")

    nodata_value = -128
    statistics = []

    with rasterio.open(source_raster_path) as src:
        if src.count != 64:
            raise ValueError(
                f"Expected 64 AlphaEarth bands in {source_raster_path}; found {src.count}"
            )
        if any(dtype != "int8" for dtype in src.dtypes):
            raise ValueError(
                f"Expected int8 AlphaEarth bands in {source_raster_path}; "
                f"found {src.dtypes}"
            )

        for band_number in range(1, 65):
            band_int8 = src.read(band_number)
            valid_mask = (band_int8 != nodata_value) & np.isfinite(band_int8)

            # Keep the dequantized representation at the requested precision.
            band_float16 = dequantize_int8_to_float32(band_int8).astype(np.float16)
            valid_values = band_float16[valid_mask]
            valid_values = valid_values[np.isfinite(valid_values)]

            if valid_values.size == 0:
                mean_value = median_value = std_value = np.nan
            else:
                # Use float32 for reductions so float16 input does not cause
                # unnecessary overflow/rounding in the accumulations.
                mean_value = float(np.mean(valid_values, dtype=np.float32))
                median_value = float(np.median(valid_values))
                std_value = float(np.std(valid_values, dtype=np.float32))

            statistics.append({
                "AEF_INDEX": f"A{band_number - 1:02d}",
                "AEF_MEAN": mean_value,
                "AEF_MEDIAN": median_value,
                "AEF_STD": std_value,
            })

    statistics_df = pd.DataFrame(
        statistics,
        columns=["AEF_INDEX", "AEF_MEAN", "AEF_MEDIAN", "AEF_STD"],
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
    statistics_df.to_csv(output_csv_path, index=False)
    return statistics_df