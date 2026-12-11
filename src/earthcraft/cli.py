"""Command-line interface for the EarthCraft geospatial-to-Minecraft pipeline."""

from __future__ import annotations

import argparse

from .config import DEFAULT_CONFIG, RegionConfig, slugify


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="earthcraft",
        description=(
            "EarthCraft: Translate real-world elevation, satellite imagery, and OpenStreetMap data "
            "into a playable Minecraft Java Edition world and .mcfunction datapack."
        ),
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Run a single pipeline stage (1=fetch, 2=process, 3=minecraft). Omit to run all.",
    )
    parser.add_argument(
        "--lat",
        type=float,
        default=None,
        help="Center latitude in decimal degrees (default: Queen's University 44.2252).",
    )
    parser.add_argument(
        "--lon",
        type=float,
        default=None,
        help="Center longitude in decimal degrees (default: Queen's University -76.4955).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Display name for a custom region (e.g. 'University of Toronto').",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_CONFIG.width_m,
        help="Square footprint size in meters (default: 512).",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=DEFAULT_CONFIG.resolution_m,
        help="Meters per Minecraft block (default: 1.0).",
    )
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=DEFAULT_CONFIG.vertical_exaggeration,
        help="Vertical terrain exaggeration multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--force-fetch",
        action="store_true",
        help="Re-download raw geospatial datasets even if cached in data/raw/.",
    )
    parser.add_argument(
        "--install-mc",
        action="store_true",
        help="Auto-detect your Minecraft Java saves/ folder and install the generated world directly.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> RegionConfig:
    if (args.lat is None) != (args.lon is None):
        raise SystemExit("Error: please specify both --lat and --lon together.")

    if args.lat is not None and args.lon is not None:
        name = args.name or f"Custom Region ({args.lat:.4f}, {args.lon:.4f})"
        slug = slugify(args.name) if args.name else slugify(f"region_{args.lat:.4f}_{args.lon:.4f}")
        return RegionConfig(
            name=name,
            slug=slug,
            center_lat=args.lat,
            center_lon=args.lon,
            width_m=args.size,
            height_m=args.size,
            resolution_m=args.resolution,
            vertical_exaggeration=args.exaggeration,
        )

    name = args.name or DEFAULT_CONFIG.name
    slug = slugify(args.name) if args.name else DEFAULT_CONFIG.slug
    return RegionConfig(
        name=name,
        slug=slug,
        width_m=args.size,
        height_m=args.size,
        resolution_m=args.resolution,
        vertical_exaggeration=args.exaggeration,
    )


def main() -> None:
    args = parse_args()
    cfg = build_config(args)

    if args.stage in (None, 1):
        from .stage1_fetch import run_stage1

        run_stage1(cfg, force=args.force_fetch)
    if args.stage in (None, 2):
        from .stage2_process import run_stage2

        run_stage2(cfg)
    if args.stage in (None, 3):
        from .stage3_minecraft import run_stage3

        result = run_stage3(cfg, install_mc=args.install_mc)
        if result.get("installed_dir"):
            print(
                f"\nReady to play! Open Minecraft Java Edition -> Singleplayer -> "
                f"'EarthCraft - {cfg.name}'"
            )

    print("\nEarthCraft pipeline finished successfully!")
