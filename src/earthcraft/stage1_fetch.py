"""Stage 1: Programmatically fetch real-world geospatial datasets for Queen's University campus.

Datasets retrieved and saved into data/raw/:
  1. NRCan HRDEM 1m LiDAR DTM & DSM (Cloud-Optimized GeoTIFFs via Geo.ca STAC)
  2. Sentinel-2 L2A Multispectral (B02 Blue, B03 Green, B04 Red, B08 NIR, B11 SWIR1 via Earth Search STAC)
  3. OpenStreetMap vector layers (buildings, roads/walkways, water, landuse/sports fields via Overpass API)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
import requests
from shapely.geometry import LineString, Polygon, mapping, shape
from shapely.ops import polygonize

from .config import DATA_RAW_DIR, DEFAULT_CONFIG, RegionConfig

NRCAN_STAC_URL = "https://datacube.services.geo.ca/stac/api/search"
EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1/search"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


def _ensure_dirs() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)


def _clip_cog_to_utm(
    href: str,
    out_path: Path,
    utm_crs: str,
    utm_bounds: tuple[float, float, float, float],
    resolution_m: float,
    resampling: Resampling = Resampling.bilinear,
) -> Path:
    """Stream only the AOI window from a remote Cloud-Optimized GeoTIFF and save in UTM."""
    minx, miny, maxx, maxy = utm_bounds
    width = int(round((maxx - minx) / resolution_m))
    height = int(round((maxy - miny) / resolution_m))
    dst_transform = from_bounds(minx, miny, maxx, maxy, width, height)

    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "1",
    }

    with rasterio.Env(**gdal_env):
        with rasterio.open(href) as src:
            vrt_options = {
                "crs": utm_crs,
                "transform": dst_transform,
                "width": width,
                "height": height,
                "resampling": resampling,
            }
            with WarpedVRT(src, **vrt_options) as vrt:
                data = vrt.read()
                profile = vrt.profile.copy()
                profile.update(
                    driver="GTiff",
                    compress="deflate",
                    tiled=True,
                )
                with rasterio.open(out_path, "w", **profile) as dst:
                    dst.write(data)
    return out_path


def fetch_hrdem(cfg: RegionConfig = DEFAULT_CONFIG, force: bool = False) -> dict[str, Path]:
    """Fetch 1-meter LiDAR DTM (bare earth) and DSM (surface) from NRCan HRDEM STAC."""
    _ensure_dirs()
    dtm_path = DATA_RAW_DIR / "hrdem_dtm.tif"
    dsm_path = DATA_RAW_DIR / "hrdem_dsm.tif"

    if not force and dtm_path.exists() and dsm_path.exists():
        print("  [HRDEM] Using cached DTM & DSM in data/raw/")
        return {"dtm": dtm_path, "dsm": dsm_path}

    bbox_wgs = list(cfg.wgs84_bounds(pad_m=50.0))
    print(f"  [HRDEM] Searching NRCan 1m LiDAR mosaic for {cfg.name}...")
    resp = requests.post(
        NRCAN_STAC_URL,
        json={"collections": ["hrdem-mosaic-1m"], "bbox": bbox_wgs, "limit": 5},
        timeout=30,
    )
    resp.raise_for_status()
    features = resp.json().get("features", [])
    if not features:
        raise RuntimeError(f"No HRDEM 1m tiles found for bbox {bbox_wgs}")

    feature = features[0]
    assets = feature["assets"]
    dtm_href = assets["dtm"]["href"]
    dsm_href = assets["dsm"]["href"]
    print(f"  [HRDEM] Found tile '{feature['id']}', clipping 1m DTM and DSM...")

    utm_bounds = cfg.utm_bounds()
    _clip_cog_to_utm(dtm_href, dtm_path, cfg.utm_crs, utm_bounds, resolution_m=1.0)
    _clip_cog_to_utm(dsm_href, dsm_path, cfg.utm_crs, utm_bounds, resolution_m=1.0)
    print(f"  [HRDEM] Saved {dtm_path.name} and {dsm_path.name}")
    return {"dtm": dtm_path, "dsm": dsm_path}


def fetch_sentinel2(cfg: RegionConfig = DEFAULT_CONFIG, force: bool = False) -> Path:
    """Fetch cloud-free Sentinel-2 L2A bands (Blue, Green, Red, NIR, SWIR1) via Earth Search STAC."""
    _ensure_dirs()
    s2_path = DATA_RAW_DIR / "sentinel2_bands.tif"
    meta_path = DATA_RAW_DIR / "sentinel2_meta.json"

    if not force and s2_path.exists():
        print("  [Sentinel-2] Using cached bands in data/raw/")
        return s2_path

    bbox_wgs = list(cfg.wgs84_bounds(pad_m=100.0))
    print(f"  [Sentinel-2] Searching Earth Search STAC ({cfg.s2_date_range}, cloud < {cfg.s2_max_cloud_cover}%)...")
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox_wgs,
        "datetime": cfg.s2_date_range,
        "query": {"eo:cloud_cover": {"lt": cfg.s2_max_cloud_cover}},
        "limit": 20,
    }
    resp = requests.post(EARTH_SEARCH_STAC_URL, json=payload, timeout=30)
    if not resp.ok:
        raise RuntimeError(f"Earth Search STAC error {resp.status_code}: {resp.text[:300]}")
    features = resp.json().get("features", [])
    if not features:
        raise RuntimeError("No cloud-free Sentinel-2 L2A scenes found for Queen's University.")

    # Prefer summer peak-green months (June-August) with lowest cloud cover
    def _scene_rank(feat: dict[str, Any]) -> tuple[int, float]:
        dt = feat["properties"].get("datetime", "")
        month = int(dt[5:7]) if len(dt) >= 7 else 1
        in_summer = 0 if month in (6, 7, 8) else 1
        cloud = float(feat["properties"].get("eo:cloud_cover", 100.0))
        return (in_summer, cloud)

    features.sort(key=_scene_rank)
    best = features[0]
    scene_id = best["id"]
    scene_dt = best["properties"].get("datetime", "unknown")
    scene_cloud = best["properties"].get("eo:cloud_cover", -1)
    print(f"  [Sentinel-2] Selected '{scene_id}' ({scene_dt[:10]}, cloud={scene_cloud:.2f}%)")

    band_keys = ["blue", "green", "red", "nir", "swir16"]
    minx, miny, maxx, maxy = cfg.utm_bounds()
    # Keep native 10m resolution in raw storage (fast, faithful to sensor)
    res = 10.0
    width = int(round((maxx - minx) / res))
    height = int(round((maxy - miny) / res))
    dst_transform = from_bounds(minx, miny, maxx, maxy, width, height)

    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "1",
    }

    stacked = np.zeros((len(band_keys), height, width), dtype=np.float32)
    with rasterio.Env(**gdal_env):
        for i, bkey in enumerate(band_keys):
            href = best["assets"][bkey]["href"]
            with rasterio.open(href) as src:
                with WarpedVRT(
                    src,
                    crs=cfg.utm_crs,
                    transform=dst_transform,
                    width=width,
                    height=height,
                    resampling=Resampling.bilinear,
                ) as vrt:
                    stacked[i] = vrt.read(1).astype(np.float32)

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(band_keys),
        "dtype": "float32",
        "crs": cfg.utm_crs,
        "transform": dst_transform,
        "compress": "deflate",
    }
    with rasterio.open(s2_path, "w", **profile) as dst:
        dst.write(stacked)
        for i, bkey in enumerate(band_keys, start=1):
            dst.set_band_description(i, bkey)

    meta_path.write_text(
        json.dumps(
            {
                "scene_id": scene_id,
                "datetime": scene_dt,
                "cloud_cover": scene_cloud,
                "bands": band_keys,
            },
            indent=2,
        )
    )
    print(f"  [Sentinel-2] Saved {s2_path.name} ({width}x{height} @ 10m, 5 bands)")
    return s2_path


def _fetch_osm_map_api(west: float, south: float, east: float, north: float) -> dict[str, Any]:
    """Fast fallback: OSM API v0.6 /map.json returns all elements in a small bbox in ~1s."""
    url = f"https://api.openstreetmap.org/api/0.6/map.json?bbox={west:.6f},{south:.6f},{east:.6f},{north:.6f}"
    resp = requests.get(
        url,
        headers={"User-Agent": "EarthCraft-QueensGIS/1.0", "Accept": "application/json"},
        timeout=30,
    )
    resp.raise_for_status()
    raw = resp.json()
    # Build node lookup so ways have inline geometry matching Overpass `out body geom` format
    nodes: dict[int, dict[str, float]] = {}
    for el in raw.get("elements", []):
        if el.get("type") == "node":
            nodes[el["id"]] = {"lat": el["lat"], "lon": el["lon"]}
    ways_by_id: dict[int, list[dict[str, float]]] = {}
    enriched: list[dict[str, Any]] = []
    for el in raw.get("elements", []):
        if el.get("type") == "way":
            geom = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            ways_by_id[el["id"]] = geom
            if "tags" in el:
                el_copy = dict(el)
                el_copy["geometry"] = geom
                enriched.append(el_copy)
    for el in raw.get("elements", []):
        if el.get("type") == "relation" and "tags" in el:
            el_copy = dict(el)
            members = []
            for m in el.get("members", []):
                m_copy = dict(m)
                if m.get("type") == "way" and m.get("ref") in ways_by_id:
                    m_copy["geometry"] = ways_by_id[m["ref"]]
                members.append(m_copy)
            el_copy["members"] = members
            enriched.append(el_copy)
    return {"elements": enriched}


def _query_overpass(query: str, bbox_wgs: tuple[float, float, float, float]) -> dict[str, Any]:
    errors: list[str] = []
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(
                url,
                data={"data": query},
                headers={
                    "User-Agent": "EarthCraft-QueensGIS/1.0",
                    "Accept": "application/json",
                },
                timeout=25,
            )
            if not resp.ok:
                errors.append(f"{url} -> HTTP {resp.status_code}")
                continue
            return resp.json()
        except Exception as err:
            errors.append(f"{url} -> {err}")

    # Fast fallback to OSM API v0.6 /map.json for small campus-sized AOIs
    print("  [OSM] Overpass busy; falling back to OSM API v0.6 /map.json...")
    try:
        return _fetch_osm_map_api(*bbox_wgs)
    except Exception as err:
        errors.append(f"OSM API v0.6 -> {err}")
    raise RuntimeError("All OSM endpoints failed:\n  " + "\n  ".join(errors))


def _extract_polygon_from_geom(geom_pts: list[dict[str, float]]) -> Polygon | None:
    if len(geom_pts) < 4:
        return None
    coords = [(p["lon"], p["lat"]) for p in geom_pts]
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    poly = Polygon(coords)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or not isinstance(poly, Polygon):
        return None
    return poly


def _extract_multipolygon_from_relation(el: dict[str, Any]) -> list[Polygon]:
    outer_lines = []
    inner_lines = []
    for member in el.get("members", []):
        if member.get("type") != "way" or "geometry" not in member:
            continue
        pts = [(p["lon"], p["lat"]) for p in member["geometry"]]
        if len(pts) < 2:
            continue
        line = LineString(pts)
        if member.get("role") == "inner":
            inner_lines.append(line)
        else:
            outer_lines.append(line)

    outers = list(polygonize(outer_lines))
    inners = list(polygonize(inner_lines)) if inner_lines else []
    results: list[Polygon] = []
    for outer in outers:
        poly = outer
        for hole in inners:
            if poly.contains(hole):
                poly = poly.difference(hole)
        if not poly.is_empty:
            if isinstance(poly, Polygon):
                results.append(poly)
            elif hasattr(poly, "geoms"):
                results.extend(g for g in poly.geoms if isinstance(g, Polygon))
    return results


def fetch_osm(cfg: RegionConfig = DEFAULT_CONFIG, force: bool = False) -> dict[str, Path]:
    """Fetch OpenStreetMap buildings, roads/walkways, water, and landuse polygons for Queen's."""
    _ensure_dirs()
    out_paths = {
        "buildings": DATA_RAW_DIR / "osm_buildings.geojson",
        "roads": DATA_RAW_DIR / "osm_roads.geojson",
        "water": DATA_RAW_DIR / "osm_water.geojson",
        "landuse": DATA_RAW_DIR / "osm_landuse.geojson",
    }

    if not force and all(p.exists() for p in out_paths.values()):
        print("  [OSM] Using cached GeoJSON layers in data/raw/")
        return out_paths

    west, south, east, north = cfg.wgs84_bounds(pad_m=80.0)
    bbox_str = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    print(f"  [OSM] Querying Overpass API for Queen's campus features...")

    # Note: omit relation["natural"="water"] so Overpass doesn't download all of Lake Ontario
    query = f"""
    [out:json][timeout:20];
    (
      way["building"]({bbox_str});
      relation["building"]({bbox_str});
      way["highway"]({bbox_str});
      way["natural"="water"]({bbox_str});
      way["natural"="coastline"]({bbox_str});
      way["leisure"~"pitch|park|garden|playground|stadium"]({bbox_str});
      way["landuse"~"grass|meadow|recreation_ground|forest|village_green"]({bbox_str});
      way["natural"~"wood|scrub|grassland"]({bbox_str});
      way["amenity"="parking"]({bbox_str});
    );
    out body geom;
    """
    data = _query_overpass(query, (west, south, east, north))

    buildings_rows: list[dict[str, Any]] = []
    roads_rows: list[dict[str, Any]] = []
    water_rows: list[dict[str, Any]] = []
    landuse_rows: list[dict[str, Any]] = []

    for el in data.get("elements", []):
        tags = el.get("tags", {})
        etype = el.get("type")

        # Buildings (polygons & multipolygons)
        if "building" in tags:
            polys = []
            if etype == "way" and "geometry" in el:
                p = _extract_polygon_from_geom(el["geometry"])
                if p is not None:
                    polys.append(p)
            elif etype == "relation":
                polys.extend(_extract_multipolygon_from_relation(el))

            for p in polys:
                buildings_rows.append(
                    {
                        "osm_id": el.get("id"),
                        "name": tags.get("name", ""),
                        "building": tags.get("building", "yes"),
                        "levels": tags.get("building:levels", ""),
                        "height": tags.get("height", ""),
                        "material": tags.get("building:material", ""),
                        "geometry": p,
                    }
                )
            continue

        # Roads & walkways (linestrings)
        if "highway" in tags and etype == "way" and "geometry" in el:
            pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if len(pts) >= 2:
                roads_rows.append(
                    {
                        "osm_id": el.get("id"),
                        "name": tags.get("name", ""),
                        "highway": tags.get("highway", ""),
                        "surface": tags.get("surface", ""),
                        "geometry": LineString(pts),
                    }
                )
            continue

        # Water features
        if tags.get("natural") in ("water", "coastline"):
            if tags.get("natural") == "coastline" and etype == "way" and "geometry" in el:
                pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
                if len(pts) >= 2:
                    water_rows.append(
                        {
                            "osm_id": el.get("id"),
                            "kind": "coastline",
                            "geometry": LineString(pts),
                        }
                    )
            else:
                polys = []
                if etype == "way" and "geometry" in el:
                    p = _extract_polygon_from_geom(el["geometry"])
                    if p is not None:
                        polys.append(p)
                elif etype == "relation":
                    polys.extend(_extract_multipolygon_from_relation(el))
                for p in polys:
                    water_rows.append(
                        {
                            "osm_id": el.get("id"),
                            "kind": "water",
                            "geometry": p,
                        }
                    )
            continue

        # Sports fields, parks, grass, woods, parking
        if any(k in tags for k in ("leisure", "landuse", "natural", "amenity")):
            if etype == "way" and "geometry" in el:
                p = _extract_polygon_from_geom(el["geometry"])
                if p is not None:
                    landuse_rows.append(
                        {
                            "osm_id": el.get("id"),
                            "name": tags.get("name", ""),
                            "leisure": tags.get("leisure", ""),
                            "landuse": tags.get("landuse", ""),
                            "natural": tags.get("natural", ""),
                            "amenity": tags.get("amenity", ""),
                            "geometry": p,
                        }
                    )

    def _save_gdf(rows: list[dict[str, Any]], path: Path) -> None:
        if rows:
            gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326").to_crs(cfg.utm_crs)
        else:
            gdf = gpd.GeoDataFrame({"geometry": []}, crs=cfg.utm_crs)
        gdf.to_file(path, driver="GeoJSON")

    _save_gdf(buildings_rows, out_paths["buildings"])
    _save_gdf(roads_rows, out_paths["roads"])
    _save_gdf(water_rows, out_paths["water"])
    _save_gdf(landuse_rows, out_paths["landuse"])

    print(
        f"  [OSM] Saved {len(buildings_rows)} buildings, {len(roads_rows)} roads/paths, "
        f"{len(water_rows)} water features, {len(landuse_rows)} landuse polygons"
    )
    return out_paths


def run_stage1(cfg: RegionConfig = DEFAULT_CONFIG, force: bool = False) -> dict[str, Any]:
    """Run all Stage 1 data fetches."""
    print(f"=== Stage 1: Fetching Real-World Geospatial Data ({cfg.name}) ===")
    hrdem = fetch_hrdem(cfg, force=force)
    s2 = fetch_sentinel2(cfg, force=force)
    osm = fetch_osm(cfg, force=force)
    return {"hrdem": hrdem, "sentinel2": s2, "osm": osm}
