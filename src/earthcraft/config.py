"""Central configuration for the EarthCraft pipeline (defaults to Queen's University, Kingston, ON)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from pyproj import Transformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MINECRAFT_OUT_DIR = PROJECT_ROOT / "outputs" / "minecraft"


def slugify(text: str) -> str:
    """Convert a human-readable place name into a clean filesystem/world slug."""
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return s or "earthcraft_region"


def utm_crs_for_latlon(lat: float, lon: float) -> str:
    """Return the WGS84 UTM EPSG code (true meters) for any (lat, lon) on Earth."""
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 if lat >= 0 else 32700) + zone
    return f"EPSG:{epsg}"


@dataclass(frozen=True)
class RegionConfig:
    """Geographic region and Minecraft mapping settings."""

    name: str = "Queen's University Campus, Kingston, ON"
    slug: str = "queens_campus"

    # Center point covering Grant Hall, Tindall Field, Nixon Field, & University Ave
    center_lat: float = 44.2252
    center_lon: float = -76.4955

    # Target projected CRS (auto-computed from lat/lon if left empty)
    utm_crs: str = ""

    # Physical footprint in meters (width_m x height_m) and block resolution (meters per Minecraft block)
    # 512m x 512m at 1.0 m/block -> 512x512 blocks (32x32 chunks, fits cleanly in 1 Anvil region!)
    width_m: int = 512
    height_m: int = 512
    resolution_m: float = 1.0

    # Vertical mapping: local water/low elevation -> Minecraft sea level (Y = 62)
    mc_sea_level: int = 62
    vertical_exaggeration: float = 1.0
    max_world_y: int = 319
    min_world_y: int = -64

    # Remote sensing search window (summer leaf-on scenes for crisp NDVI)
    s2_date_range: str = "2024-06-01T00:00:00Z/2025-09-30T23:59:59Z"
    s2_max_cloud_cover: int = 15

    def __post_init__(self) -> None:
        if not self.utm_crs:
            object.__setattr__(self, "utm_crs", utm_crs_for_latlon(self.center_lat, self.center_lon))

    @property
    def raw_dir(self) -> Path:
        return DATA_RAW_DIR / self.slug

    @property
    def grid_width(self) -> int:
        return int(round(self.width_m / self.resolution_m))

    @property
    def grid_height(self) -> int:
        return int(round(self.height_m / self.resolution_m))

    def utm_bounds(self) -> tuple[float, float, float, float]:
        """Return (minx, miny, maxx, maxy) in target UTM CRS."""
        to_utm = Transformer.from_crs("EPSG:4326", self.utm_crs, always_xy=True)
        cx, cy = to_utm.transform(self.center_lon, self.center_lat)
        cx, cy = round(cx), round(cy)
        half_w = self.width_m / 2.0
        half_h = self.height_m / 2.0
        return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)

    def wgs84_bounds(self, pad_m: float = 0.0) -> tuple[float, float, float, float]:
        """Return (west, south, east, north) in EPSG:4326, optionally padded in meters."""
        minx, miny, maxx, maxy = self.utm_bounds()
        to_wgs = Transformer.from_crs(self.utm_crs, "EPSG:4326", always_xy=True)
        west, south = to_wgs.transform(minx - pad_m, miny - pad_m)
        east, north = to_wgs.transform(maxx + pad_m, maxy + pad_m)
        return (west, south, east, north)


# Land-cover class IDs used across Stage 2 (processing) and Stage 3 (Minecraft generation)
CLASS_WATER = 0
CLASS_GRASS = 1
CLASS_TREES = 2
CLASS_ROAD = 3
CLASS_WALKWAY = 4
CLASS_BARE = 5
CLASS_BUILDING = 6
CLASS_SPORTS_FIELD = 7

CLASS_NAMES = {
    CLASS_WATER: "Water",
    CLASS_GRASS: "Grass / Lawn",
    CLASS_TREES: "Tree Canopy",
    CLASS_ROAD: "Road / Asphalt",
    CLASS_WALKWAY: "Campus Walkway",
    CLASS_BARE: "Plaza / Bare Ground",
    CLASS_BUILDING: "Building",
    CLASS_SPORTS_FIELD: "Sports Field",
}

CLASS_COLORS_HEX = {
    CLASS_WATER: "#3B82C4",
    CLASS_GRASS: "#6BBF59",
    CLASS_TREES: "#2D6A4F",
    CLASS_ROAD: "#4A4E54",
    CLASS_WALKWAY: "#C2B8A3",
    CLASS_BARE: "#D4C5A9",
    CLASS_BUILDING: "#B59E7D",
    CLASS_SPORTS_FIELD: "#4EA832",
}

DEFAULT_CONFIG = RegionConfig()
