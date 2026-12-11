"""EarthCraft CLI: Translating Real-World Geospatial Data into Minecraft.

Usage:
    python main.py                  # Run all 3 stages for Queen's University campus
    python main.py --stage 1        # Fetch raw geospatial data only
    python main.py --stage 2        # Process rasters, classify land cover & render dashboard
    python main.py --stage 3        # Export Minecraft Java world + .mcfunction datapack
    python main.py --force-fetch    # Re-download raw data even if cached
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly without pip install -e .
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from earthcraft.config import DEFAULT_CONFIG, RegionConfig
from earthcraft.stage1_fetch import run_stage1
from earthcraft.stage2_process import run_stage2
from earthcraft.stage3_minecraft import run_stage3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EarthCraft: Translate real-world geospatial data (Queen's University) into Minecraft."
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Run a single pipeline stage (1=fetch, 2=process, 3=minecraft). Omit to run all.",
    )
    parser.add_argument(
        "--force-fetch",
        action="store_true",
        help="Re-download raw datasets even if cached in data/raw/.",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=DEFAULT_CONFIG.resolution_m,
        help="Meters per Minecraft block (default: 1.0).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_CONFIG.width_m,
        help="Square footprint size in meters (default: 512).",
    )
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=DEFAULT_CONFIG.vertical_exaggeration,
        help="Vertical terrain exaggeration multiplier (default: 1.0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RegionConfig(
        width_m=args.size,
        height_m=args.size,
        resolution_m=args.resolution,
        vertical_exaggeration=args.exaggeration,
    )

    if args.stage in (None, 1):
        run_stage1(cfg, force=args.force_fetch)
    if args.stage in (None, 2):
        run_stage2(cfg)
    if args.stage in (None, 3):
        run_stage3(cfg)

    print("\nEarthCraft pipeline finished successfully!")


if __name__ == "__main__":
    main()
