"""Stage 2: Geospatial processing, multi-sensor fusion, classification, and visualization.

Reads raw datasets from data/raw/ and produces:
  - data/processed/queens_campus_grid.npz  (aligned 2D arrays ready for Stage 3)
  - data/processed/queens_summary.json     (dataset & class distribution metadata)
  - outputs/figures/queens_stage2_dashboard.png  (6-panel GIS + remote sensing dashboard)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine, from_bounds
from rasterio.warp import reproject

from .config import (
    CLASS_BARE,
    CLASS_BUILDING,
    CLASS_COLORS_HEX,
    CLASS_GRASS,
    CLASS_NAMES,
    CLASS_ROAD,
    CLASS_SPORTS_FIELD,
    CLASS_TREES,
    CLASS_WALKWAY,
    CLASS_WATER,
    DATA_PROCESSED_DIR,
    DEFAULT_CONFIG,
    FIGURES_DIR,
    RegionConfig,
)


def _reproject_to_grid(
    src_path: Path,
    dst_crs: str,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Reproject all bands of a GeoTIFF onto the master grid as float32 with NaN for nodata."""
    with rasterio.open(src_path) as src:
        out = np.full((src.count, dst_shape[0], dst_shape[1]), np.nan, dtype=np.float32)
        for band_idx in range(1, src.count + 1):
            src_arr = src.read(band_idx).astype(np.float32)
            if src.nodata is not None:
                src_arr[src_arr == src.nodata] = np.nan
            reproject(
                source=src_arr,
                destination=out[band_idx - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=resampling,
            )
    return out


def _fill_nans(arr: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    """Fill isolated NaN pixels using neighbor averaging, falling back to median."""
    out = arr.copy()
    mask = np.isnan(out)
    if not mask.any():
        return out
    med = float(np.nanmedian(out)) if not np.all(mask) else fallback
    # Quick iterative 4-neighbor fill for small gaps
    for _ in range(5):
        mask = np.isnan(out)
        if not mask.any():
            break
        padded = np.pad(out, 1, mode="edge")
        neighbors = np.stack(
            [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]],
            axis=0,
        )
        with np.errstate(all="ignore"):
            mean_nb = np.nanmean(neighbors, axis=0)
        fillable = mask & ~np.isnan(mean_nb)
        out[fillable] = mean_nb[fillable]
    out[np.isnan(out)] = med
    return out


def _median_filter_inside_mask(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply an edge-preserving 3x3 median filter strictly inside a boolean mask.

    Unlike a 3x3 mean filter, median filtering removes isolated 1-pixel LiDAR spikes
    (such as overhanging tree branches on roof edges) without blurring sharp building
    corners or clock towers.
    """
    out = values.copy()
    if not mask.any():
        return out
    masked_vals = np.where(mask, values, np.nan).astype(np.float32)
    padded = np.pad(masked_vals, 1, mode="constant", constant_values=np.nan)
    h, w = values.shape
    neighbors = np.empty((9, h, w), dtype=np.float32)
    k = 0
    for dy in range(3):
        for dx in range(3):
            neighbors[k] = padded[dy : dy + h, dx : dx + w]
            k += 1
    # Compute nanmedian only on pixels inside mask for speed
    mask_cols = neighbors[:, mask]
    out[mask] = np.nanmedian(mask_cols, axis=0)
    return out


def _grade_road_surface(
    dtm: np.ndarray,
    road_mask: np.ndarray,
    passes: int = 4,
    radius: int = 2,
) -> np.ndarray:
    """Smooth high-frequency LiDAR bumps strictly along roads/walkways via iterated masked averaging.

    Iterating a 5x5 uniform box filter 4 times approximates a Gaussian low-pass filter
    along the road network: it preserves real hill grades (like University Avenue) while
    eliminating jagged 1-block rounding ridges caused by curb or vehicle LiDAR artifacts.
    """
    out = dtm.astype(np.float32).copy()
    if not road_mask.any():
        return out
    h, w = dtm.shape
    mask_f = road_mask.astype(np.float32)
    for _ in range(passes):
        pv = np.pad(out * mask_f, radius, mode="constant", constant_values=0.0)
        pm = np.pad(mask_f, radius, mode="constant", constant_values=0.0)
        acc_v = np.zeros((h, w), dtype=np.float32)
        acc_w = np.zeros((h, w), dtype=np.float32)
        for dy in range(2 * radius + 1):
            for dx in range(2 * radius + 1):
                acc_v += pv[dy : dy + h, dx : dx + w]
                acc_w += pm[dy : dy + h, dx : dx + w]
        valid = road_mask & (acc_w > 0)
        out[valid] = acc_v[valid] / acc_w[valid]
    return out


def _count_road_steps(ground_y: np.ndarray, road_mask: np.ndarray) -> int:
    """Count adjacent road-to-road pixel pairs with an elevation jump (roughness metric)."""
    horiz = road_mask[:, :-1] & road_mask[:, 1:] & (ground_y[:, :-1] != ground_y[:, 1:])
    vert = road_mask[:-1, :] & road_mask[1:, :] & (ground_y[:-1, :] != ground_y[1:, :])
    return int(horiz.sum() + vert.sum())


def _detect_crosswalks_and_orientation(
    roads_mask: np.ndarray,
    walkways_mask: np.ndarray,
    buildings_mask: np.ndarray,
    water_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect road/walkway intersections (crosswalks) and local road orientation.

    Returns:
        crosswalk_mask: bool array where a footpath crosses a road surface.
        road_is_ns: bool array, True where the road runs predominantly North-South
            (so zebra stripes alternate across X, parallel to traffic).
    """
    crosswalk_mask = roads_mask & walkways_mask & ~buildings_mask & ~water_mask
    h, w = roads_mask.shape
    road_is_ns = np.zeros((h, w), dtype=bool)
    if not crosswalk_mask.any():
        return crosswalk_mask, road_is_ns

    # Compare 9-pixel vertical vs horizontal road span to infer local street direction
    r_f = roads_mask.astype(np.int16)
    pad = 4
    pr = np.pad(r_f, pad, mode="constant", constant_values=0)
    vert_span = np.zeros((h, w), dtype=np.int16)
    horiz_span = np.zeros((h, w), dtype=np.int16)
    for k in range(2 * pad + 1):
        vert_span += pr[k : k + h, pad : pad + w]
        horiz_span += pr[pad : pad + h, k : k + w]
    road_is_ns = vert_span >= horiz_span
    return crosswalk_mask, road_is_ns


def _detect_building_entrances(
    buildings_mask: np.ndarray,
    walkways_mask: np.ndarray,
    structure_height: np.ndarray,
    min_spacing_blocks: float = 10.0,
) -> list[dict[str, Any]]:
    """Find real campus building entrances where footpaths meet exterior walls.

    Returns a spatially thinned list of dicts: {x, z, facing} where `facing` is
    the cardinal direction pointing outward from the building toward the walkway.
    """
    h, w = buildings_mask.shape
    if not buildings_mask.any() or not walkways_mask.any():
        return []

    pb = np.pad(buildings_mask, 1, mode="constant", constant_values=False)
    is_exterior = buildings_mask & ~(
        pb[:-2, 1:-1] & pb[2:, 1:-1] & pb[1:-1, :-2] & pb[1:-1, 2:]
    )
    pw = np.pad(walkways_mask, 1, mode="constant", constant_values=False)
    # Cardinal neighbors that are walkways (order: N=-Z, S=+Z, E=+X, W=-X)
    touch_n = is_exterior & (structure_height >= 4) & pw[:-2, 1:-1]
    touch_s = is_exterior & (structure_height >= 4) & pw[2:, 1:-1]
    touch_e = is_exterior & (structure_height >= 4) & pw[1:-1, 2:]
    touch_w = is_exterior & (structure_height >= 4) & pw[1:-1, :-2]
    any_touch = touch_n | touch_s | touch_e | touch_w

    zs, xs = np.nonzero(any_touch)
    if len(zs) == 0:
        return []

    # Prefer wall pixels with the most neighboring walkway pixels (center of footpath approach)
    pw_int = pw.astype(np.int16)
    w_score = (
        pw_int[:-2, :-2] + pw_int[:-2, 1:-1] + pw_int[:-2, 2:]
        + pw_int[1:-1, :-2] + pw_int[1:-1, 2:]
        + pw_int[2:, :-2] + pw_int[2:, 1:-1] + pw_int[2:, 2:]
    )
    order = np.argsort(-w_score[zs, xs], kind="stable")

    selected: list[dict[str, Any]] = []
    min_dist_sq = min_spacing_blocks ** 2
    for idx in order:
        z, x = int(zs[idx]), int(xs[idx])
        if any((x - e["x"]) ** 2 + (z - e["z"]) ** 2 < min_dist_sq for e in selected):
            continue
        if touch_n[z, x]:
            facing = "north"
        elif touch_s[z, x]:
            facing = "south"
        elif touch_e[z, x]:
            facing = "east"
        else:
            facing = "west"
        selected.append({"x": x, "z": z, "facing": facing})
    return selected


def _extract_landmarks(
    cfg: RegionConfig,
    buildings_gdf: gpd.GeoDataFrame,
    landuse_gdf: gpd.GeoDataFrame,
    ground_y: np.ndarray,
    roof_top_y: np.ndarray,
    min_spacing_blocks: float = 32.0,
    max_labels: int = 24,
) -> list[dict[str, Any]]:
    """Select well-spaced major OSM campus landmarks (buildings, fields, parks) for 3D labels."""
    minx, miny, maxx, maxy = cfg.utm_bounds()
    h, w = ground_y.shape
    margin = 14
    candidates: list[dict[str, Any]] = []

    def _add_candidate(geom: Any, name: str, kind: str) -> None:
        if geom is None or geom.is_empty:
            return
        pt = geom.representative_point()
        mx = int(round((pt.x - minx) / cfg.resolution_m))
        mz = int(round((maxy - pt.y) / cfg.resolution_m))
        if not (margin <= mx < w - margin and margin <= mz < h - margin):
            return
        # Float label cleanly above the tallest point in a small patch around the landmark
        y0, y1 = max(0, mz - 6), min(h, mz + 7)
        x0, x1 = max(0, mx - 6), min(w, mx + 7)
        if kind == "building":
            top_y = float(np.maximum(ground_y[y0:y1, x0:x1], roof_top_y[y0:y1, x0:x1]).max())
            bldg_h = max(4.0, top_y - float(ground_y[mz, mx]))
            label_y = round(top_y + 8.0, 1)
            prominence = float(geom.area) * bldg_h
        else:
            label_y = round(float(ground_y[mz, mx]) + 10.0, 1)
            prominence = float(geom.area) * 4.0
        candidates.append(
            {
                "name": name,
                "kind": kind,
                "x": mx + 0.5,
                "y": label_y,
                "z": mz + 0.5,
                "prominence": prominence,
            }
        )

    if not buildings_gdf.empty and "name" in buildings_gdf.columns:
        for _, row in buildings_gdf.iterrows():
            nm = str(row.get("name", "") or "").strip()
            if not nm or "parking" in nm.lower() or "garage" in nm.lower():
                continue
            _add_candidate(row.geometry, nm, "building")

    if not landuse_gdf.empty and "name" in landuse_gdf.columns:
        for _, row in landuse_gdf.iterrows():
            nm = str(row.get("name", "") or "").strip()
            amenity = str(row.get("amenity", "") or "").lower()
            if not nm or amenity == "parking" or "parking" in nm.lower() or "garage" in nm.lower():
                continue
            leisure = str(row.get("leisure", "") or "").lower()
            kind = "field" if leisure in ("pitch", "stadium", "playground") else "park"
            _add_candidate(row.geometry, nm, kind)

    # Deduplicate by name (keep highest 3D prominence) and sort descending
    best_by_name: dict[str, dict[str, Any]] = {}
    for c in candidates:
        prev = best_by_name.get(c["name"])
        if prev is None or c["prominence"] > prev["prominence"]:
            best_by_name[c["name"]] = c
    ordered = sorted(best_by_name.values(), key=lambda c: c["prominence"], reverse=True)

    # Greedy spatial de-cluttering so labels never overlap in mid-air
    selected: list[dict[str, Any]] = []
    min_dist_sq = min_spacing_blocks ** 2
    for cand in ordered:
        if len(selected) >= max_labels:
            break
        too_close = any(
            (cand["x"] - s["x"]) ** 2 + (cand["z"] - s["z"]) ** 2 < min_dist_sq
            for s in selected
        )
        if not too_close:
            selected.append(
                {
                    "name": cand["name"],
                    "kind": cand["kind"],
                    "x": cand["x"],
                    "y": cand["y"],
                    "z": cand["z"],
                }
            )
    return selected


def _load_osm_layer(raw_dir: Path, filename: str, utm_crs: str) -> gpd.GeoDataFrame:
    path = raw_dir / filename
    if not path.exists():
        return gpd.GeoDataFrame({"geometry": []}, crs=utm_crs)
    gdf = gpd.read_file(path)
    if gdf.empty:
        return gpd.GeoDataFrame({"geometry": []}, crs=utm_crs)
    return gdf.to_crs(utm_crs)


def _parse_building_height_fallback(row: Any) -> float:
    """Estimate building height from OSM tags when LiDAR nDSM is missing/low."""
    raw_h = str(row.get("height", "") or "").strip().lower().replace("m", "").strip()
    try:
        h = float(raw_h)
        if 2.5 <= h <= 80.0:
            return h
    except ValueError:
        pass
    raw_lvl = str(row.get("levels", "") or "").strip()
    try:
        lvls = float(raw_lvl)
        if 1.0 <= lvls <= 25.0:
            return lvls * 3.8
    except ValueError:
        pass
    return 10.0


# Reference sRGB [0..1] colors for nearest-neighbor architectural palette matching
WALL_PALETTE_RGB = np.array(
    [
        [0.87, 0.84, 0.67],  # 0: Limestone / smooth_sandstone
        [0.59, 0.38, 0.33],  # 1: Historic red brick / bricks
        [0.49, 0.49, 0.45],  # 2: Modern concrete / light_gray_concrete
        [0.60, 0.37, 0.26],  # 3: Warm brownstone / terracotta
        [0.48, 0.47, 0.48],  # 4: Ashlar stone / stone_bricks
        [0.81, 0.84, 0.84],  # 5: Pale modern / white_concrete
    ],
    dtype=np.float32,
)

ROOF_PALETTE_RGB = np.array(
    [
        [0.21, 0.21, 0.23],  # 0: Dark slate / deepslate_tiles
        [0.52, 0.53, 0.52],  # 1: Light concrete / polished_andesite
        [0.59, 0.38, 0.33],  # 2: Red tile / bricks
        [0.32, 0.64, 0.52],  # 3: Oxidized copper / oxidized_copper
    ],
    dtype=np.float32,
)

STYLE_UNSET = 255


def _parse_css_rgb(color_str: Any) -> np.ndarray | None:
    """Parse an OSM colour string (CSS name or #hex) into float32 [r, g, b] in [0, 1]."""
    raw = str(color_str or "").strip().lower().replace("_", "").replace(" ", "")
    if not raw:
        return None
    raw = raw.replace("grey", "gray")
    try:
        return np.array(mcolors.to_rgb(raw), dtype=np.float32)
    except ValueError:
        return None


def _nearest_palette_index(rgb: np.ndarray, palette_rgb: np.ndarray) -> int:
    """Return index of closest palette block by Euclidean RGB distance."""
    dists = np.sum((palette_rgb - rgb[None, :]) ** 2, axis=1)
    return int(np.argmin(dists))


def _parse_min_height_m(row: Any) -> float:
    """Parse OSM min_height or building:min_level into meters above ground (0.0 if grounded)."""
    raw_mh = str(row.get("min_height", "") or "").strip().lower().replace("m", "").strip()
    try:
        mh = float(raw_mh)
        if 0.5 <= mh <= 50.0:
            return mh
    except ValueError:
        pass
    raw_ml = str(row.get("min_level", "") or "").strip()
    try:
        ml = float(raw_ml)
        if 0.5 <= ml <= 15.0:
            return ml * 3.8
    except ValueError:
        pass
    return 0.0


def _explicit_wall_style(row: Any) -> int:
    """Resolve wall palette ID from explicit OSM colour/material tags, or STYLE_UNSET."""
    rgb = _parse_css_rgb(row.get("colour", ""))
    if rgb is not None:
        return _nearest_palette_index(rgb, WALL_PALETTE_RGB)
    mat = str(row.get("material", "") or "").lower()
    if "brick" in mat:
        return 1
    if "limestone" in mat or "sandstone" in mat:
        return 0
    if "terracotta" in mat or "wood" in mat or "timber" in mat or "brownstone" in mat:
        return 3
    if "concrete" in mat or "glass" in mat or "metal" in mat or "steel" in mat:
        return 2
    if "stone" in mat or "granite" in mat:
        return 4
    if "plaster" in mat or "stucco" in mat or "marble" in mat:
        return 5
    return STYLE_UNSET


def _explicit_roof_style(row: Any) -> int:
    """Resolve roof palette ID from explicit OSM roof_colour/roof_material tags, or STYLE_UNSET."""
    rgb = _parse_css_rgb(row.get("roof_colour", ""))
    if rgb is not None:
        return _nearest_palette_index(rgb, ROOF_PALETTE_RGB)
    mat = str(row.get("roof_material", "") or "").lower()
    if "copper" in mat:
        return 3
    if "tile" in mat or "clay" in mat or "brick" in mat or "terracotta" in mat:
        return 2
    if "concrete" in mat or "gravel" in mat or "metal" in mat or "zinc" in mat:
        return 1
    if "slate" in mat or "tar" in mat or "bitumen" in mat or "shingle" in mat or "asphalt" in mat:
        return 0
    return STYLE_UNSET


def _infer_styles_from_sentinel2(
    building_id_grid: np.ndarray,
    building_style: np.ndarray,
    roof_style: np.ndarray,
    red: np.ndarray,
    green: np.ndarray,
    blue: np.ndarray,
    ndvi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fill unset building wall & roof palettes from real Sentinel-2 RGB reflectance per building.

    Replaces arbitrary ID hashing with spectral reflectance analysis: for each building
    without explicit OSM colour/material tags, samples its median Sentinel-2 RGB,
    normalizes across the scene's built-up reflectance range, and maps to the closest
    architectural wall and roof palette.
    """
    b_mask = building_id_grid > 0
    if not b_mask.any():
        return building_style, roof_style, 0

    lo = float(np.percentile(np.concatenate([red[b_mask], green[b_mask], blue[b_mask]]), 5))
    hi = float(np.percentile(np.concatenate([red[b_mask], green[b_mask], blue[b_mask]]), 95))
    span = max(hi - lo, 1e-6)
    r_n = np.clip((red - lo) / span, 0.0, 1.0)
    g_n = np.clip((green - lo) / span, 0.0, 1.0)
    b_n = np.clip((blue - lo) / span, 0.0, 1.0)

    out_wall = building_style.copy()
    out_roof = roof_style.copy()
    inferred_count = 0

    for bid in np.unique(building_id_grid[b_mask]):
        px = building_id_grid == bid
        need_wall = (out_wall[px] == STYLE_UNSET).any()
        need_roof = (out_roof[px] == STYLE_UNSET).any()
        if not need_wall and not need_roof:
            continue

        mr = float(np.median(r_n[px]))
        mg = float(np.median(g_n[px]))
        mb = float(np.median(b_n[px]))
        mndvi = float(np.median(ndvi[px]))
        rgb_vec = np.array([mr, mg, mb], dtype=np.float32)
        brightness = (mr + mg + mb) / 3.0
        warmth = mr - mb

        if need_wall:
            if warmth > 0.12 and mr > mg + 0.03:
                w_style = 1 if brightness < 0.55 else 3  # red brick vs warm terracotta
            elif brightness > 0.76 and abs(warmth) < 0.09:
                w_style = 5  # crisp pale/white modern facade
            elif brightness >= 0.42 and warmth >= 0.0:
                w_style = 0  # warm pale limestone / sandstone
            elif brightness < 0.34:
                w_style = 4  # dark ashlar stone
            else:
                w_style = 2  # modern gray concrete
            out_wall[px & (out_wall == STYLE_UNSET)] = w_style

        if need_roof:
            if mg > mr + 0.04 and mg > mb + 0.04 and mndvi < 0.25:
                r_style = 3  # weathered copper patina
            elif warmth > 0.14 and mr > mg + 0.04:
                r_style = 2  # red clay / brick tile
            elif brightness >= 0.56:
                r_style = 1  # light concrete / gravel flat roof
            else:
                r_style = _nearest_palette_index(rgb_vec, ROOF_PALETTE_RGB[:2])
            out_roof[px & (out_roof == STYLE_UNSET)] = r_style

        inferred_count += 1

    out_wall[out_wall == STYLE_UNSET] = 0
    out_roof[out_roof == STYLE_UNSET] = 0
    return out_wall, out_roof, inferred_count


def _hillshade(elev: np.ndarray, azimuth_deg: float = 315.0, altitude_deg: float = 45.0) -> np.ndarray:
    """Compute a simple Lambertian hillshade array in [0, 1] for crisp terrain visualization."""
    gy, gx = np.gradient(elev)
    slope = np.pi / 2.0 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = np.deg2rad(azimuth_deg)
    alt = np.deg2rad(altitude_deg)
    shaded = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip((shaded + 1.0) / 2.0, 0.0, 1.0)


def _compute_mc_preview_rgb(
    surface_class: np.ndarray,
    dtm: np.ndarray,
    ndsm: np.ndarray,
    structure_height: np.ndarray,
) -> np.ndarray:
    """Build a shaded top-down RGB preview image in [0, 1] used for both dashboard and world icon."""
    mc_rgb = np.zeros((*surface_class.shape, 3), dtype=np.float32)
    for cid, hex_col in CLASS_COLORS_HEX.items():
        mc_rgb[surface_class == cid] = mcolors.to_rgb(hex_col)
    total_elev = dtm + np.where(surface_class == CLASS_BUILDING, structure_height, 0.0)
    total_elev += np.where(surface_class == CLASS_TREES, np.minimum(ndsm, 12.0) * 0.5, 0.0)
    shade = 0.65 + 0.45 * _hillshade(total_elev, azimuth_deg=315, altitude_deg=50)
    return np.clip(mc_rgb * shade[..., None], 0.0, 1.0)


def _save_world_icon(mc_shaded: np.ndarray, icon_path: Path) -> None:
    """Save a crisp 64x64 Minecraft Singleplayer world icon PNG from the top-down preview."""
    img_u8 = np.clip(np.round(mc_shaded * 255.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(img_u8, mode="RGB").resize((64, 64), Image.Resampling.LANCZOS)
    img.save(icon_path, format="PNG")


def _render_dashboard(
    cfg: RegionConfig,
    rgb: np.ndarray,
    ndvi: np.ndarray,
    dtm: np.ndarray,
    ndsm: np.ndarray,
    surface_class: np.ndarray,
    mc_shaded: np.ndarray,
    has_lidar_dsm: bool,
    out_path: Path,
) -> None:
    """Render a 6-panel GIS + remote sensing + Minecraft preview dashboard."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.5), dpi=180)
    fig.suptitle(
        f"EarthCraft Stage 2 — {cfg.name} ({cfg.grid_width}×{cfg.grid_height} blocks @ {cfg.resolution_m}m/block)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # 1. True-color Sentinel-2 RGB
    ax = axes[0, 0]
    p2, p98 = np.percentile(rgb, (2, 98))
    rgb_disp = np.clip((rgb - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)
    ax.imshow(rgb_disp)
    ax.set_title("1. Sentinel-2 True Color (10m resampled)", fontsize=11, fontweight="bold")
    ax.axis("off")

    # 2. NDVI
    ax = axes[0, 1]
    im_ndvi = ax.imshow(ndvi, cmap="RdYlGn", vmin=-0.3, vmax=0.8)
    ax.set_title("2. Vegetation Index (NDVI)", fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.colorbar(im_ndvi, ax=ax, fraction=0.046, pad=0.04, label="NDVI")

    # 3. Bare-earth DTM with hillshade
    ax = axes[0, 2]
    hs = _hillshade(dtm * 2.5)
    im_dtm = ax.imshow(dtm, cmap="terrain")
    ax.imshow(hs, cmap="gray", alpha=0.35)
    elev_title = "3. NRCan 1m LiDAR Ground Elevation (DTM)" if has_lidar_dsm else "3. Copernicus Global Elevation (DEM)"
    ax.set_title(elev_title, fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.colorbar(im_dtm, ax=ax, fraction=0.046, pad=0.04, label="Meters ASL")

    # 4. Normalized DSM (height above ground: buildings & trees)
    ax = axes[1, 0]
    im_ndsm = ax.imshow(np.clip(ndsm, 0, 35), cmap="magma")
    ndsm_title = "4. Height Above Ground (nDSM = DSM − DTM)" if has_lidar_dsm else "4. Structure Height Model (OSM + NDVI)"
    ax.set_title(ndsm_title, fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.colorbar(im_ndsm, ax=ax, fraction=0.046, pad=0.04, label="Height (m)")

    # 5. Classified land cover
    ax = axes[1, 1]
    class_ids = sorted(CLASS_NAMES.keys())
    cmap_lc = mcolors.ListedColormap([CLASS_COLORS_HEX[c] for c in class_ids])
    norm_lc = mcolors.BoundaryNorm([c - 0.5 for c in class_ids] + [class_ids[-1] + 0.5], len(class_ids))
    ax.imshow(surface_class, cmap=cmap_lc, norm=norm_lc, interpolation="nearest")
    ax.set_title("5. Fused Land-Cover Classification", fontsize=11, fontweight="bold")
    ax.axis("off")
    handles = [Patch(facecolor=CLASS_COLORS_HEX[c], edgecolor="#333333", label=CLASS_NAMES[c]) for c in class_ids]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5, framealpha=0.9, ncol=2)

    # 6. Top-down shaded Minecraft preview
    ax = axes[1, 2]
    ax.imshow(mc_shaded, interpolation="nearest")
    ax.set_title("6. Shaded Top-Down Minecraft Preview", fontsize=11, fontweight="bold")
    ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_stage2(cfg: RegionConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    """Run Stage 2: align all datasets, compute indices, classify land cover, and render dashboard."""
    print(f"=== Stage 2: Geospatial Processing & Feature Fusion ({cfg.name}) ===")
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    width, height = cfg.grid_width, cfg.grid_height
    minx, miny, maxx, maxy = cfg.utm_bounds()
    master_transform = from_bounds(minx, miny, maxx, maxy, width, height)
    grid_shape = (height, width)
    raw_dir = cfg.raw_dir

    elev_meta_path = raw_dir / "elevation_meta.json"
    has_lidar_dsm = True
    if elev_meta_path.exists():
        has_lidar_dsm = bool(json.loads(elev_meta_path.read_text()).get("has_lidar_dsm", True))

    # 1. Load & align rasters to master grid
    print(f"  [Align] Projecting DTM, DSM, and Sentinel-2 onto {width}x{height} {cfg.utm_crs} grid ({cfg.resolution_m}m/px)...")
    dtm = _fill_nans(
        _reproject_to_grid(raw_dir / "hrdem_dtm.tif", cfg.utm_crs, master_transform, grid_shape)[0],
        fallback=82.0,
    )
    dsm = _fill_nans(
        _reproject_to_grid(raw_dir / "hrdem_dsm.tif", cfg.utm_crs, master_transform, grid_shape)[0],
        fallback=82.0,
    )
    s2 = _reproject_to_grid(raw_dir / "sentinel2_bands.tif", cfg.utm_crs, master_transform, grid_shape)
    blue = _fill_nans(s2[0])
    green = _fill_nans(s2[1])
    red = _fill_nans(s2[2])
    nir = _fill_nans(s2[3])
    swir1 = _fill_nans(s2[4])

    # 2. Remote sensing indices & LiDAR height above ground (nDSM)
    print("  [Remote Sensing] Computing NDVI, NDWI, NDBI, and height above ground (nDSM)...")
    ndvi = (nir - red) / (nir + red + 1e-6)
    ndwi = (green - nir) / (green + nir + 1e-6)
    ndbi = (swir1 - nir) / (swir1 + nir + 1e-6)
    ndsm = np.clip(dsm - dtm, 0.0, 80.0)

    # 3. Rasterize OSM vector layers onto the exact same master grid
    print("  [Vectors] Rasterizing OpenStreetMap buildings, building:parts, roads, walkways, water, and fields...")
    buildings_gdf = _load_osm_layer(raw_dir, "osm_buildings.geojson", cfg.utm_crs)
    parts_gdf = _load_osm_layer(raw_dir, "osm_building_parts.geojson", cfg.utm_crs)
    roads_gdf = _load_osm_layer(raw_dir, "osm_roads.geojson", cfg.utm_crs)
    water_gdf = _load_osm_layer(raw_dir, "osm_water.geojson", cfg.utm_crs)
    landuse_gdf = _load_osm_layer(raw_dir, "osm_landuse.geojson", cfg.utm_crs)

    building_id_grid = np.zeros(grid_shape, dtype=np.int32)
    building_style = np.full(grid_shape, STYLE_UNSET, dtype=np.uint8)
    roof_style = np.full(grid_shape, STYLE_UNSET, dtype=np.uint8)
    building_fallback_h = np.zeros(grid_shape, dtype=np.float32)
    building_min_h_m = np.zeros(grid_shape, dtype=np.float32)
    grounded_bldg_mask = np.zeros(grid_shape, dtype=bool)
    osm_tagged_count = 0

    if not buildings_gdf.empty:
        b_shapes = [(geom, idx + 1) for idx, geom in enumerate(buildings_gdf.geometry) if geom is not None]
        if b_shapes:
            building_id_grid = rasterize(
                b_shapes, out_shape=grid_shape, transform=master_transform, fill=0, dtype=np.int32
            )
            w_shapes, r_shapes, h_shapes, mh_shapes = [], [], [], []
            for _, row in buildings_gdf.iterrows():
                if row.geometry is None:
                    continue
                ws = _explicit_wall_style(row)
                rs = _explicit_roof_style(row)
                if ws != STYLE_UNSET:
                    w_shapes.append((row.geometry, ws))
                    osm_tagged_count += 1
                if rs != STYLE_UNSET:
                    r_shapes.append((row.geometry, rs))
                h_shapes.append((row.geometry, _parse_building_height_fallback(row)))
                mh_shapes.append((row.geometry, _parse_min_height_m(row)))
            if w_shapes:
                building_style = rasterize(
                    w_shapes, out_shape=grid_shape, transform=master_transform, fill=STYLE_UNSET, dtype=np.uint8
                )
            if r_shapes:
                roof_style = rasterize(
                    r_shapes, out_shape=grid_shape, transform=master_transform, fill=STYLE_UNSET, dtype=np.uint8
                )
            building_fallback_h = rasterize(
                h_shapes, out_shape=grid_shape, transform=master_transform, fill=0.0, dtype=np.float32
            )
            building_min_h_m = rasterize(
                mh_shapes, out_shape=grid_shape, transform=master_transform, fill=0.0, dtype=np.float32
            )
            grounded_bldg_mask = (building_id_grid > 0) & (building_min_h_m < 0.5)

    # Layer OSM `building:part` polygons (towers, wings, raised skybridges with min_height > 0)
    parts_count = 0
    if not parts_gdf.empty:
        base_id_offset = int(building_id_grid.max()) + 1
        for p_idx, row in parts_gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            part_mask = (
                rasterize([(geom, 1)], out_shape=grid_shape, transform=master_transform, fill=0, dtype=np.uint8) > 0
            )
            if not part_mask.any():
                continue
            parts_count += 1
            building_id_grid[part_mask] = base_id_offset + int(p_idx)
            ws = _explicit_wall_style(row)
            rs = _explicit_roof_style(row)
            if ws != STYLE_UNSET:
                building_style[part_mask] = ws
                osm_tagged_count += 1
            if rs != STYLE_UNSET:
                roof_style[part_mask] = rs
            part_h = _parse_building_height_fallback(row)
            building_fallback_h[part_mask] = np.maximum(building_fallback_h[part_mask], part_h)
            part_mh = _parse_min_height_m(row)
            if part_mh >= 0.5:
                # Only suspend pixels that are NOT already sitting on a grounded base building!
                suspended = part_mask & ~grounded_bldg_mask
                building_min_h_m[suspended] = part_mh
            else:
                grounded_bldg_mask[part_mask] = True
                building_min_h_m[part_mask] = 0.0

    buildings_mask = building_id_grid > 0
    skybridge_mask = buildings_mask & (building_min_h_m >= 0.5)
    grounded_buildings = buildings_mask & ~skybridge_mask

    # Resolve unset building wall & roof styles via real Sentinel-2 RGB reflectance (no ID hashing!)
    building_style, roof_style, s2_inferred_count = _infer_styles_from_sentinel2(
        building_id_grid, building_style, roof_style, red, green, blue, ndvi
    )
    print(
        f"  [Architecture] Styled buildings via {osm_tagged_count} OSM tags + "
        f"{s2_inferred_count} Sentinel-2 RGB matches ({parts_count} building:parts, "
        f"{int(skybridge_mask.sum())} elevated/overhang pixels)"
    )

    # Roads & walkways buffered by type
    road_geoms = []
    walkway_geoms = []
    if not roads_gdf.empty:
        major_hw = {"primary", "secondary", "tertiary", "trunk"}
        street_hw = {"residential", "unclassified", "living_street"}
        service_hw = {"service"}
        walk_hw = {"footway", "path", "pedestrian", "cycleway", "steps"}
        for _, row in roads_gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            hw = str(row.get("highway", ""))
            if hw in major_hw:
                road_geoms.append((geom.buffer(4.5), 1))
            elif hw in street_hw:
                road_geoms.append((geom.buffer(3.5), 1))
            elif hw in service_hw:
                road_geoms.append((geom.buffer(2.2), 1))
            elif hw in walk_hw:
                walkway_geoms.append((geom.buffer(1.4), 1))

    roads_mask = (
        rasterize(road_geoms, out_shape=grid_shape, transform=master_transform, fill=0, dtype=np.uint8) > 0
        if road_geoms
        else np.zeros(grid_shape, dtype=bool)
    )
    walkways_mask = (
        rasterize(walkway_geoms, out_shape=grid_shape, transform=master_transform, fill=0, dtype=np.uint8) > 0
        if walkway_geoms
        else np.zeros(grid_shape, dtype=bool)
    )

    # Water polygons from OSM
    water_polys = []
    if not water_gdf.empty:
        for _, row in water_gdf.iterrows():
            geom = row.geometry
            if geom is not None and geom.geom_type in ("Polygon", "MultiPolygon"):
                water_polys.append((geom, 1))
    osm_water_mask = (
        rasterize(water_polys, out_shape=grid_shape, transform=master_transform, fill=0, dtype=np.uint8) > 0
        if water_polys
        else np.zeros(grid_shape, dtype=bool)
    )

    # Sports fields, parks/lawns, parking from OSM
    sports_geoms, park_geoms, parking_geoms = [], [], []
    if not landuse_gdf.empty:
        for _, row in landuse_gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            leisure = str(row.get("leisure", "") or "")
            landuse = str(row.get("landuse", "") or "")
            natural = str(row.get("natural", "") or "")
            amenity = str(row.get("amenity", "") or "")
            if leisure in ("pitch", "stadium", "playground"):
                sports_geoms.append((geom, 1))
            elif leisure in ("park", "garden") or landuse in ("grass", "recreation_ground", "village_green", "forest") or natural in ("wood", "grassland"):
                park_geoms.append((geom, 1))
            elif amenity == "parking":
                name_low = str(row.get("name", "") or "").lower()
                parking_type = str(row.get("parking", "") or "").lower()
                layer_raw = str(row.get("layer", "") or "").strip()
                is_underground = (
                    "garage" in name_low
                    or parking_type == "underground"
                    or layer_raw.startswith("-")
                )
                if not is_underground:
                    parking_geoms.append((geom, 1))

    sports_mask = (
        rasterize(sports_geoms, out_shape=grid_shape, transform=master_transform, fill=0, dtype=np.uint8) > 0
        if sports_geoms
        else np.zeros(grid_shape, dtype=bool)
    )
    park_mask = (
        rasterize(park_geoms, out_shape=grid_shape, transform=master_transform, fill=0, dtype=np.uint8) > 0
        if park_geoms
        else np.zeros(grid_shape, dtype=bool)
    )
    parking_mask = (
        rasterize(parking_geoms, out_shape=grid_shape, transform=master_transform, fill=0, dtype=np.uint8) > 0
        if parking_geoms
        else np.zeros(grid_shape, dtype=bool)
    )

    # 4. Multi-source land-cover classification
    print("  [Classify] Fusing spectral indices + LiDAR nDSM + OSM features into land-cover classes...")
    # Estimate Lake Ontario shoreline elevation from OSM water + low-DTM NDWI water pixels
    spectral_water = (ndwi > 0.10) & (ndsm < 1.5) & (dtm < np.percentile(dtm, 15))
    water_seed = osm_water_mask | spectral_water
    if water_seed.any():
        water_level_m = float(np.percentile(dtm[water_seed], 50))
    else:
        water_level_m = float(np.min(dtm)) - 0.5

    # Combine OSM water with shoreline DTM/NDWI water detection
    water_mask = (
        osm_water_mask
        | ((ndwi > 0.12) & (dtm <= water_level_m + 1.5) & (ndsm < 1.5))
        | ((dtm <= water_level_m + 0.35) & (ndsm < 0.8) & ~buildings_mask & ~roads_mask)
    )

    surface_class = np.full(grid_shape, CLASS_BARE, dtype=np.uint8)
    # Vegetation via NDVI or OSM green space
    veg_mask = (ndvi >= 0.28) | park_mask
    surface_class[veg_mask] = CLASS_GRASS
    # Tree canopy: LiDAR nDSM >= 3m where available, else dense NDVI >= 0.55 for global Copernicus mode
    if has_lidar_dsm:
        tree_mask = ((ndvi >= 0.22) | park_mask) & (ndsm >= 3.0) & ~buildings_mask & ~roads_mask & ~sports_mask
    else:
        tree_mask = (ndvi >= 0.55) & ~buildings_mask & ~roads_mask & ~sports_mask
    surface_class[tree_mask] = CLASS_TREES
    # Detect street-level crosswalk intersections before roads_mask overwrites walkways_mask
    crosswalk_mask, road_is_ns = _detect_crosswalks_and_orientation(
        roads_mask, walkways_mask, grounded_buildings, water_mask
    )

    # Explicit campus features layered by priority
    # Surface parking only where satellite NDVI confirms impervious surface (avoids underground garages!)
    surface_class[parking_mask & (ndvi < 0.30)] = CLASS_ROAD
    surface_class[sports_mask] = CLASS_SPORTS_FIELD
    surface_class[walkways_mask] = CLASS_WALKWAY
    surface_class[roads_mask] = CLASS_ROAD
    # Grounded buildings take ground surface; skybridges/overhangs preserve road/walkway underneath!
    surface_class[grounded_buildings] = CLASS_BUILDING
    surface_class[water_mask] = CLASS_WATER

    # 5. Grade roads/walkways smoothly & normalize elevations to Minecraft block coordinates
    print("  [Normalize] Grading road surfaces and mapping real-world meters to Minecraft Y-levels...")
    road_grade_mask = (surface_class == CLASS_ROAD) | (surface_class == CLASS_WALKWAY)
    raw_ground_y = np.round(cfg.mc_sea_level + (dtm - water_level_m) * cfg.vertical_exaggeration).astype(np.int16)
    steps_before = _count_road_steps(raw_ground_y, road_grade_mask)

    dtm_graded = _grade_road_surface(dtm, road_grade_mask, passes=4, radius=2)
    ground_y = np.round(cfg.mc_sea_level + (dtm_graded - water_level_m) * cfg.vertical_exaggeration).astype(np.int16)
    ground_y = np.clip(ground_y, cfg.min_world_y + 12, cfg.max_world_y - 90)
    steps_after = _count_road_steps(ground_y, road_grade_mask)
    road_drift_m = float(np.abs(dtm_graded[road_grade_mask] - dtm[road_grade_mask]).mean()) if road_grade_mask.any() else 0.0
    if steps_before > 0:
        pct_drop = 100.0 * (steps_before - steps_after) / steps_before
        print(
            f"  [Roads] Smoothed road/walkway grades: {steps_before:,} -> {steps_after:,} elevation steps "
            f"({pct_drop:.1f}% reduction, mean drift {road_drift_m:.2f}m)"
        )

    # Carve subtle lakebed depth under water
    ground_y[water_mask] = cfg.mc_sea_level - 3

    # Real LiDAR building heights: edge-preserving 3x3 median filter on absolute roof elevation
    # Filtering absolute DSM (not relative nDSM) preserves true horizontal roofs even on sloped hills!
    raw_roof_elev = np.where(buildings_mask, dsm, 0.0)
    clean_roof_elev = _median_filter_inside_mask(raw_roof_elev, buildings_mask)
    clean_bldg_h = np.where(buildings_mask, np.maximum(0.0, clean_roof_elev - dtm), 0.0)

    # Where LiDAR height is unexpectedly low inside a building footprint, use OSM tag fallback
    effective_bldg_h = np.where(
        buildings_mask,
        np.where(clean_bldg_h >= 3.0, clean_bldg_h, building_fallback_h),
        0.0,
    )
    effective_bldg_h = np.clip(effective_bldg_h * cfg.vertical_exaggeration, 0.0, 65.0)
    structure_height = np.round(effective_bldg_h).astype(np.int16)

    # Keep sub-meter floating-point roof elevation in Minecraft Y coordinates for Stage 3 stairs/slabs
    roof_top_y = np.where(
        buildings_mask,
        cfg.mc_sea_level + (dtm + (effective_bldg_h / max(cfg.vertical_exaggeration, 1e-6)) - water_level_m) * cfg.vertical_exaggeration,
        0.0,
    ).astype(np.float32)
    # Ensure roof is at least 3 blocks above integer ground_y on every building pixel
    roof_top_y = np.where(
        buildings_mask,
        np.maximum(roof_top_y, ground_y.astype(np.float32) + 3.0),
        0.0,
    ).astype(np.float32)
    # Minimum building extrusion elevation (0 for grounded buildings; >0 for skybridges & overhangs)
    building_min_height = np.where(
        buildings_mask,
        np.round(np.clip(building_min_h_m * cfg.vertical_exaggeration, 0.0, 40.0)),
        0,
    ).astype(np.int16)
    # Ensure elevated parts still have at least 3 blocks of vertical thickness above their min_height
    roof_top_y = np.where(
        skybridge_mask,
        np.maximum(roof_top_y, ground_y.astype(np.float32) + building_min_height.astype(np.float32) + 3.0),
        roof_top_y,
    ).astype(np.float32)
    structure_height = np.where(
        skybridge_mask,
        np.maximum(structure_height, building_min_height + 3),
        structure_height,
    ).astype(np.int16)

    # Also store tree height (in blocks) on CLASS_TREES pixels
    est_tree_m = ndsm if has_lidar_dsm else np.where(surface_class == CLASS_TREES, 6.0 + 6.0 * np.clip(ndvi - 0.5, 0.0, 0.4), 0.0)
    tree_height = np.where(
        surface_class == CLASS_TREES,
        np.round(np.clip(est_tree_m * cfg.vertical_exaggeration, 4.0, 18.0)),
        0,
    ).astype(np.int16)

    # Render top-down preview & 64x64 Minecraft world icon
    mc_shaded = _compute_mc_preview_rgb(surface_class, dtm, ndsm, structure_height)
    icon_path = DATA_PROCESSED_DIR / f"{cfg.slug}_icon.png"
    _save_world_icon(mc_shaded, icon_path)

    # Detect real building entrances where campus walkways meet grounded exterior walls
    entrances = _detect_building_entrances(grounded_buildings, walkways_mask, structure_height)
    entrances_path = DATA_PROCESSED_DIR / f"{cfg.slug}_entrances.json"
    entrances_path.write_text(json.dumps(entrances, indent=2))
    print(
        f"  [Street Details] Detected {int(crosswalk_mask.sum()):,} crosswalk pixels and "
        f"{len(entrances)} walkway-to-building entrances"
    )

    # Extract de-cluttered OSM landmark labels for Stage 3 floating 3D text_display entities
    landmarks = _extract_landmarks(cfg, buildings_gdf, landuse_gdf, ground_y, roof_top_y)
    landmarks_path = DATA_PROCESSED_DIR / f"{cfg.slug}_landmarks.json"
    landmarks_path.write_text(json.dumps(landmarks, indent=2))
    print(f"  [Landmarks] Selected {len(landmarks)} non-overlapping campus labels -> {landmarks_path.name}")

    # 6. Save processed arrays & summary stats
    grid_path = DATA_PROCESSED_DIR / f"{cfg.slug}_grid.npz"
    np.savez_compressed(
        grid_path,
        ground_y=ground_y,
        surface_class=surface_class,
        structure_height=structure_height,
        roof_top_y=roof_top_y,
        building_min_height=building_min_height,
        tree_height=tree_height,
        building_style=building_style,
        roof_style=roof_style,
        building_id=building_id_grid,
        crosswalk_mask=crosswalk_mask,
        road_is_ns=road_is_ns,
        dtm=dtm.astype(np.float32),
        ndsm=ndsm.astype(np.float32),
        ndvi=ndvi.astype(np.float32),
        ndwi=ndwi.astype(np.float32),
        ndbi=ndbi.astype(np.float32),
    )

    total_px = int(surface_class.size)
    class_pct = {
        CLASS_NAMES[cid]: round(100.0 * float((surface_class == cid).sum()) / total_px, 2)
        for cid in sorted(CLASS_NAMES.keys())
    }
    summary = {
        "region": cfg.name,
        "crs": cfg.utm_crs,
        "grid_shape": [height, width],
        "resolution_m": cfg.resolution_m,
        "water_level_m_asl": round(water_level_m, 2),
        "dtm_range_m": [round(float(dtm.min()), 2), round(float(dtm.max()), 2)],
        "ground_y_range": [int(ground_y.min()), int(ground_y.max())],
        "max_building_height_blocks": int(structure_height.max()),
        "osm_building_count": int(len(buildings_gdf)),
        "osm_building_part_count": parts_count,
        "elevated_overhang_pixels": int(skybridge_mask.sum()),
        "road_steps_before_grading": steps_before,
        "road_steps_after_grading": steps_after,
        "road_grading_mean_drift_m": round(road_drift_m, 3),
        "crosswalk_pixels": int(crosswalk_mask.sum()),
        "building_entrance_count": len(entrances),
        "landmark_label_count": len(landmarks),
        "class_distribution_pct": class_pct,
    }
    summary_path = DATA_PROCESSED_DIR / f"{cfg.slug}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    # 7. Render 6-panel Matplotlib dashboard
    rgb = np.stack([red, green, blue], axis=-1)
    dashboard_path = FIGURES_DIR / f"{cfg.slug}_stage2_dashboard.png"
    print(f"  [Visualize] Rendering 6-panel analysis dashboard to {dashboard_path.name}...")
    ndsm_vis = ndsm if has_lidar_dsm else np.maximum(structure_height.astype(np.float32), tree_height.astype(np.float32))
    _render_dashboard(cfg, rgb, ndvi, dtm, ndsm_vis, surface_class, mc_shaded, has_lidar_dsm, dashboard_path)

    print(f"  [Done] Saved {grid_path.name}, {icon_path.name}, and {dashboard_path.name}")
    print("  [Summary] Land-cover mix:", ", ".join(f"{k}: {v}%" for k, v in class_pct.items() if v > 0))
    return {"grid_path": grid_path, "icon_path": icon_path, "summary": summary, "dashboard_path": dashboard_path}
