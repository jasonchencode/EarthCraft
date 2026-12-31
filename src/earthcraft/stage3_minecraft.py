"""Stage 3: Translate aligned Queen's University geospatial grids into Minecraft Java Edition.

Generates BOTH output formats in outputs/minecraft/:
  1. Native Minecraft Java Edition 1.20.4+ Anvil World Save (outputs/minecraft/EarthCraft_Queens/)
     - Drop directly into .minecraft/saves/ and open in Minecraft Java!
  2. Minecraft Java Datapack with .mcfunction scripts (outputs/minecraft/earthcraft_datapack/)
     - Includes run-length-compressed /fill commands split into slices + a fast 128x128 Grant Hall preview.
"""

from __future__ import annotations

import io
import json
import math
import os
import platform
import shutil
import struct
import time
import uuid
import zlib
from pathlib import Path
from typing import Any

import nbtlib
from nbtlib.tag import Byte, Compound, Double, Float, Int, IntArray, List, Long, LongArray, String
import numpy as np

from .config import (
    CLASS_BARE,
    CLASS_BUILDING,
    CLASS_GRASS,
    CLASS_ROAD,
    CLASS_SPORTS_FIELD,
    CLASS_TREES,
    CLASS_WALKWAY,
    CLASS_WATER,
    DATA_PROCESSED_DIR,
    DEFAULT_CONFIG,
    MINECRAFT_OUT_DIR,
    RegionConfig,
)

# Minecraft Java 1.20.4 (DataVersion 3700) — loads directly in 1.20.4 and upgrades cleanly in 1.21+
MC_DATA_VERSION = 3700
MC_VERSION_NAME = "1.20.4"
MC_PACK_FORMAT = 26  # 1.20.3 - 1.20.4 datapack format

# Compact integer block IDs used during fast NumPy 3D voxel construction
BLOCK_TABLE: list[tuple[str, dict[str, str] | None]] = [
    ("minecraft:air", None),                                # 0
    ("minecraft:bedrock", None),                            # 1
    ("minecraft:stone", None),                              # 2
    ("minecraft:dirt", None),                               # 3
    ("minecraft:grass_block", None),                        # 4
    ("minecraft:water", {"level": "0"}),                    # 5
    ("minecraft:sand", None),                               # 6
    ("minecraft:gray_concrete", None),                      # 7  (roads)
    ("minecraft:stone_bricks", None),                       # 8  (walkways / trim)
    ("minecraft:smooth_stone", None),                       # 9  (plazas)
    ("minecraft:lime_concrete", None),                      # 10 (sports field stripe A)
    ("minecraft:green_concrete", None),                     # 11 (sports field stripe B)
    ("minecraft:smooth_sandstone", None),                   # 12 (Queen's limestone wall)
    ("minecraft:bricks", None),                             # 13 (historic brick wall)
    ("minecraft:light_gray_concrete", None),                # 14 (modern wall)
    ("minecraft:deepslate_tiles", None),                    # 15 (roof dark)
    ("minecraft:polished_andesite", None),                  # 16 (roof light/modern)
    ("minecraft:light_blue_stained_glass", None),           # 17 (limestone/modern windows)
    ("minecraft:glass", None),                              # 18 (brick building windows)
    ("minecraft:oak_log", {"axis": "y"}),                   # 19 (oak trunk)
    ("minecraft:birch_log", {"axis": "y"}),                 # 20 (birch trunk)
    ("minecraft:oak_leaves", {"persistent": "true"}),       # 21 (oak canopy, no decay)
    ("minecraft:birch_leaves", {"persistent": "true"}),     # 22 (birch canopy, no decay)
    # Sloped & sub-meter roof blocks (dark historic roof: deepslate tiles)
    ("minecraft:deepslate_tile_slab", {"type": "bottom", "waterlogged": "false"}),                              # 23
    ("minecraft:deepslate_tile_stairs", {"facing": "north", "half": "bottom", "waterlogged": "false"}),         # 24
    ("minecraft:deepslate_tile_stairs", {"facing": "south", "half": "bottom", "waterlogged": "false"}),         # 25
    ("minecraft:deepslate_tile_stairs", {"facing": "east", "half": "bottom", "waterlogged": "false"}),          # 26
    ("minecraft:deepslate_tile_stairs", {"facing": "west", "half": "bottom", "waterlogged": "false"}),          # 27
    # Sloped & sub-meter roof blocks (light modern roof: polished andesite)
    ("minecraft:polished_andesite_slab", {"type": "bottom", "waterlogged": "false"}),                           # 28
    ("minecraft:polished_andesite_stairs", {"facing": "north", "half": "bottom", "waterlogged": "false"}),      # 29
    ("minecraft:polished_andesite_stairs", {"facing": "south", "half": "bottom", "waterlogged": "false"}),      # 30
    ("minecraft:polished_andesite_stairs", {"facing": "east", "half": "bottom", "waterlogged": "false"}),       # 31
    ("minecraft:polished_andesite_stairs", {"facing": "west", "half": "bottom", "waterlogged": "false"}),       # 32
    # Street-level campus details: crosswalks, streetlights, and building entrances
    ("minecraft:white_concrete", None),                                                                         # 33 (crosswalk stripes)
    ("minecraft:ochre_froglight", {"axis": "y"}),                                                               # 34 (warm doorway transom)
    ("minecraft:stone_brick_wall", None),                                                                       # 35 (lamp post base)
    ("minecraft:iron_bars", None),                                                                              # 36 (lamp post pole)
    ("minecraft:lantern", {"hanging": "false", "waterlogged": "false"}),                                        # 37 (street lamp lantern)
    ("minecraft:dark_oak_door", {"facing": "north", "half": "lower", "hinge": "left", "open": "false", "powered": "false"}),  # 38
    ("minecraft:dark_oak_door", {"facing": "north", "half": "upper", "hinge": "left", "open": "false", "powered": "false"}),  # 39
    ("minecraft:dark_oak_door", {"facing": "south", "half": "lower", "hinge": "left", "open": "false", "powered": "false"}),  # 40
    ("minecraft:dark_oak_door", {"facing": "south", "half": "upper", "hinge": "left", "open": "false", "powered": "false"}),  # 41
    ("minecraft:dark_oak_door", {"facing": "east", "half": "lower", "hinge": "left", "open": "false", "powered": "false"}),   # 42
    ("minecraft:dark_oak_door", {"facing": "east", "half": "upper", "hinge": "left", "open": "false", "powered": "false"}),   # 43
    ("minecraft:dark_oak_door", {"facing": "west", "half": "lower", "hinge": "left", "open": "false", "powered": "false"}),   # 44
    ("minecraft:dark_oak_door", {"facing": "west", "half": "upper", "hinge": "left", "open": "false", "powered": "false"}),   # 45
    # Expanded architectural wall & roof palettes (Feature #2)
    ("minecraft:terracotta", None),                                                                             # 46 (warm brownstone wall)
    ("minecraft:brick_slab", {"type": "bottom", "waterlogged": "false"}),                                       # 47
    ("minecraft:brick_stairs", {"facing": "north", "half": "bottom", "waterlogged": "false"}),                  # 48
    ("minecraft:brick_stairs", {"facing": "south", "half": "bottom", "waterlogged": "false"}),                  # 49
    ("minecraft:brick_stairs", {"facing": "east", "half": "bottom", "waterlogged": "false"}),                   # 50
    ("minecraft:brick_stairs", {"facing": "west", "half": "bottom", "waterlogged": "false"}),                   # 51
    ("minecraft:oxidized_copper", None),                                                                        # 52 (heritage copper roof)
    ("minecraft:oxidized_cut_copper_slab", {"type": "bottom", "waterlogged": "false"}),                         # 53
    ("minecraft:oxidized_cut_copper_stairs", {"facing": "north", "half": "bottom", "waterlogged": "false"}),    # 54
    ("minecraft:oxidized_cut_copper_stairs", {"facing": "south", "half": "bottom", "waterlogged": "false"}),    # 55
    ("minecraft:oxidized_cut_copper_stairs", {"facing": "east", "half": "bottom", "waterlogged": "false"}),     # 56
    ("minecraft:oxidized_cut_copper_stairs", {"facing": "west", "half": "bottom", "waterlogged": "false"}),     # 57
]

B_AIR = 0
B_BEDROCK = 1
B_STONE = 2
B_DIRT = 3
B_GRASS = 4
B_WATER = 5
B_SAND = 6
B_ROAD = 7
B_WALKWAY = 8
B_PLAZA = 9
B_FIELD_A = 10
B_FIELD_B = 11
B_LIMESTONE = 12
B_BRICK = 13
B_MODERN = 14
B_ROOF_DARK = 15
B_ROOF_LIGHT = 16
B_WINDOW_BLUE = 17
B_WINDOW_CLEAR = 18
B_OAK_LOG = 19
B_BIRCH_LOG = 20
B_OAK_LEAVES = 21
B_BIRCH_LEAVES = 22
B_ROOF_DARK_SLAB = 23
B_ROOF_DARK_STAIR_N = 24
B_ROOF_DARK_STAIR_S = 25
B_ROOF_DARK_STAIR_E = 26
B_ROOF_DARK_STAIR_W = 27
B_ROOF_LIGHT_SLAB = 28
B_ROOF_LIGHT_STAIR_N = 29
B_ROOF_LIGHT_STAIR_S = 30
B_ROOF_LIGHT_STAIR_E = 31
B_ROOF_LIGHT_STAIR_W = 32
B_CROSSWALK = 33
B_TRANSOM_LIGHT = 34
B_LAMP_BASE = 35
B_LAMP_POLE = 36
B_LANTERN = 37
B_DOOR_N_LO = 38
B_DOOR_N_HI = 39
B_DOOR_S_LO = 40
B_DOOR_S_HI = 41
B_DOOR_E_LO = 42
B_DOOR_E_HI = 43
B_DOOR_W_LO = 44
B_DOOR_W_HI = 45
B_TERRACOTTA = 46
B_ROOF_RED_SLAB = 47
B_ROOF_RED_STAIR_N = 48
B_ROOF_RED_STAIR_S = 49
B_ROOF_RED_STAIR_E = 50
B_ROOF_RED_STAIR_W = 51
B_ROOF_COPPER = 52
B_ROOF_COPPER_SLAB = 53
B_ROOF_COPPER_STAIR_N = 54
B_ROOF_COPPER_STAIR_S = 55
B_ROOF_COPPER_STAIR_E = 56
B_ROOF_COPPER_STAIR_W = 57

# Lookup tables indexed by Stage 2 wall style (0..5) and roof style (0..3)
WALL_STYLE_LUT = np.array(
    [B_LIMESTONE, B_BRICK, B_MODERN, B_TERRACOTTA, B_WALKWAY, B_CROSSWALK], dtype=np.uint8
)
WIN_STYLE_LUT = np.array(
    [B_WINDOW_BLUE, B_WINDOW_CLEAR, B_WINDOW_BLUE, B_WINDOW_CLEAR, B_WINDOW_BLUE, B_WINDOW_BLUE], dtype=np.uint8
)
ROOF_FULL_LUT = np.array([B_ROOF_DARK, B_ROOF_LIGHT, B_BRICK, B_ROOF_COPPER], dtype=np.uint8)
ROOF_SLAB_LUT = np.array([B_ROOF_DARK_SLAB, B_ROOF_LIGHT_SLAB, B_ROOF_RED_SLAB, B_ROOF_COPPER_SLAB], dtype=np.uint8)
ROOF_STAIR_N_LUT = np.array(
    [B_ROOF_DARK_STAIR_N, B_ROOF_LIGHT_STAIR_N, B_ROOF_RED_STAIR_N, B_ROOF_COPPER_STAIR_N], dtype=np.uint8
)
ROOF_STAIR_S_LUT = np.array(
    [B_ROOF_DARK_STAIR_S, B_ROOF_LIGHT_STAIR_S, B_ROOF_RED_STAIR_S, B_ROOF_COPPER_STAIR_S], dtype=np.uint8
)
ROOF_STAIR_E_LUT = np.array(
    [B_ROOF_DARK_STAIR_E, B_ROOF_LIGHT_STAIR_E, B_ROOF_RED_STAIR_E, B_ROOF_COPPER_STAIR_E], dtype=np.uint8
)
ROOF_STAIR_W_LUT = np.array(
    [B_ROOF_DARK_STAIR_W, B_ROOF_LIGHT_STAIR_W, B_ROOF_RED_STAIR_W, B_ROOF_COPPER_STAIR_W], dtype=np.uint8
)


def _block_nbt(block_id: int) -> Compound:
    name, props = BLOCK_TABLE[block_id]
    if props:
        return Compound(
            {
                "Name": String(name),
                "Properties": Compound({k: String(v) for k, v in props.items()}),
            }
        )
    return Compound({"Name": String(name)})


def _block_cmd_str(block_id: int) -> str:
    name, props = BLOCK_TABLE[block_id]
    if props:
        prop_str = ",".join(f"{k}={v}" for k, v in props.items())
        return f"{name}[{prop_str}]"
    return name


def _masked_gradient_2d(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute discrete 2D spatial gradient (d/dz, d/dx) strictly using in-mask neighbors.

    Avoids artificial cliff gradients along building perimeters by using central
    differences inside roofs and one-sided differences at roof edges.
    """
    pv = np.pad(values.astype(np.float32), 1, mode="constant", constant_values=0.0)
    pm = np.pad(mask, 1, mode="constant", constant_values=False)

    h, w = values.shape
    c_v = pv[1 : h + 1, 1 : w + 1]
    l_v, r_v = pv[1 : h + 1, 0:w], pv[1 : h + 1, 2 : w + 2]
    l_m, r_m = pm[1 : h + 1, 0:w], pm[1 : h + 1, 2 : w + 2]
    u_v, d_v = pv[0:h, 1 : w + 1], pv[2 : h + 2, 1 : w + 1]
    u_m, d_m = pm[0:h, 1 : w + 1], pm[2 : h + 2, 1 : w + 1]

    # X gradient (+X = East, -X = West)
    grad_x = np.zeros((h, w), dtype=np.float32)
    both_x = mask & l_m & r_m
    only_r = mask & ~l_m & r_m
    only_l = mask & l_m & ~r_m
    grad_x[both_x] = 0.5 * (r_v[both_x] - l_v[both_x])
    grad_x[only_r] = r_v[only_r] - c_v[only_r]
    grad_x[only_l] = c_v[only_l] - l_v[only_l]

    # Z gradient (+Z = South, -Z = North)
    grad_z = np.zeros((h, w), dtype=np.float32)
    both_z = mask & u_m & d_m
    only_d = mask & ~u_m & d_m
    only_u = mask & u_m & ~d_m
    grad_z[both_z] = 0.5 * (d_v[both_z] - u_v[both_z])
    grad_z[only_d] = d_v[only_d] - c_v[only_d]
    grad_z[only_u] = c_v[only_u] - u_v[only_u]

    return grad_z, grad_x


def _dilate4(mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of pixels that have at least one 4-connected True neighbor."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def _place_building_entrances(
    voxels: np.ndarray,
    gy_idx: np.ndarray,
    b_mask: np.ndarray,
    b_top: np.ndarray,
    entrances: list[dict[str, Any]],
) -> int:
    """Carve real 2-block dark-oak doors + warm transom lights where walkways meet building walls."""
    if not entrances:
        return 0
    y_size, h, w = voxels.shape
    # Door `facing` points INWARD so the closed door leaf sits flush on the exterior facade
    facing_map = {
        "north": (B_DOOR_S_LO, B_DOOR_S_HI, 1, 0),   # walkway is North (-Z) -> step South (+Z) into building
        "south": (B_DOOR_N_LO, B_DOOR_N_HI, -1, 0),  # walkway is South (+Z) -> step North (-Z) into building
        "east": (B_DOOR_W_LO, B_DOOR_W_HI, 0, -1),   # walkway is East (+X)  -> step West (-X) into building
        "west": (B_DOOR_E_LO, B_DOOR_E_HI, 0, 1),    # walkway is West (-X)  -> step East (+X) into building
    }
    placed = 0
    for ent in entrances:
        x, z = int(ent["x"]), int(ent["z"])
        if not (0 <= z < h and 0 <= x < w) or not b_mask[z, x]:
            continue
        gy = int(gy_idx[z, x])
        top = int(b_top[z, x])
        if gy + 3 >= y_size or top < gy + 3:
            continue
        lo_id, hi_id, dz_in, dx_in = facing_map.get(ent.get("facing", "south"), facing_map["south"])

        # Place stone threshold, lower+upper door halves, and warm transom block above doorway
        voxels[gy, z, x] = B_WALKWAY
        voxels[gy + 1, z, x] = lo_id
        voxels[gy + 2, z, x] = hi_id
        if gy + 3 < top:
            voxels[gy + 3, z, x] = B_TRANSOM_LIGHT

        # Carve a 1-block interior doorway pocket so doors can actually be opened in-game
        iz, ix = z + dz_in, x + dx_in
        if 0 <= iz < h and 0 <= ix < w and b_mask[iz, ix] and int(b_top[iz, ix]) >= gy + 3:
            voxels[gy, iz, ix] = B_PLAZA
            voxels[gy + 1, iz, ix] = B_AIR
            voxels[gy + 2, iz, ix] = B_AIR
        placed += 1
    return placed


def _place_streetlights(
    voxels: np.ndarray,
    gy_idx: np.ndarray,
    surface_class: np.ndarray,
    road_spacing: float = 18.0,
    walkway_spacing: float = 24.0,
) -> int:
    """Place spaced stone/iron-bar lantern streetlights along road curbs and campus paths."""
    y_size, h, w = voxels.shape
    road_m = surface_class == CLASS_ROAD
    walk_m = surface_class == CLASS_WALKWAY
    blocked = (
        (surface_class == CLASS_BUILDING)
        | (surface_class == CLASS_SPORTS_FIELD)
        | (surface_class == CLASS_WATER)
    )
    # Keep lamp posts at least 2 blocks clear of buildings, fields, and water
    near_blocked = blocked | _dilate4(blocked) | _dilate4(_dilate4(blocked))
    adj_road = _dilate4(road_m)
    adj_walk = _dilate4(walk_m)

    verge_road = (
        ((surface_class == CLASS_GRASS) | (surface_class == CLASS_BARE) | walk_m)
        & adj_road
        & ~road_m
        & ~near_blocked
    )
    verge_walk = (
        ((surface_class == CLASS_GRASS) | (surface_class == CLASS_BARE))
        & adj_walk
        & ~adj_road
        & ~road_m
        & ~near_blocked
    )

    placed_coords: list[tuple[int, int]] = []

    def _try_place_group(candidate_mask: np.ndarray, min_dist: float) -> None:
        zs, xs = np.nonzero(candidate_mask)
        min_d2 = min_dist ** 2
        for z, x in zip(zs, xs):
            zi, xi = int(z), int(x)
            if zi < 2 or zi >= h - 2 or xi < 2 or xi >= w - 2:
                continue
            gy = int(gy_idx[zi, xi])
            if gy + 4 >= y_size:
                continue
            # Ensure vertical column above curb is completely clear (no tree branches or overhangs)
            if (voxels[gy + 1 : gy + 5, zi, xi] != B_AIR).any():
                continue
            if any((xi - px) ** 2 + (zi - pz) ** 2 < min_d2 for px, pz in placed_coords):
                continue
            voxels[gy + 1, zi, xi] = B_LAMP_BASE
            voxels[gy + 2, zi, xi] = B_LAMP_POLE
            voxels[gy + 3, zi, xi] = B_LAMP_POLE
            voxels[gy + 4, zi, xi] = B_LANTERN
            placed_coords.append((xi, zi))

    _try_place_group(verge_road, road_spacing)
    _try_place_group(verge_walk, walkway_spacing)
    return len(placed_coords)


def _build_voxel_volume(
    cfg: RegionConfig,
    ground_y: np.ndarray,
    surface_class: np.ndarray,
    structure_height: np.ndarray,
    tree_height: np.ndarray,
    building_style: np.ndarray,
    roof_top_y: np.ndarray | None = None,
    crosswalk_mask: np.ndarray | None = None,
    road_is_ns: np.ndarray | None = None,
    entrances: list[dict[str, Any]] | None = None,
    roof_style: np.ndarray | None = None,
    building_min_height: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Build a 3D uint8 voxel array indexed [y_idx, z, x] representing the campus diorama.

    Returns (voxels, y_origin) where world Y = y_origin + y_idx.
    """
    h, w = ground_y.shape
    y_origin = int(min(cfg.mc_sea_level - 12, int(ground_y.min()) - 6))
    # Snap y_origin down to a multiple of 16 for clean Minecraft section alignment
    y_origin = (y_origin // 16) * 16

    max_feature_top = int((ground_y + np.maximum(structure_height, tree_height)).max()) + 6
    y_max_world = min(cfg.max_world_y, ((max_feature_top // 16) + 1) * 16 - 1)
    y_size = y_max_world - y_origin + 1

    print(f"  [Voxels] Allocating {w}x{y_size}x{h} volume (Y={y_origin}..{y_max_world})...")
    voxels = np.zeros((y_size, h, w), dtype=np.uint8)

    # Local ground index inside the 3D array
    gy_idx = (ground_y - y_origin).astype(np.int32)
    sea_idx = cfg.mc_sea_level - y_origin
    y_coords = np.arange(y_size, dtype=np.int32)[:, None, None]

    # 1. Subsurface layers: bedrock at base, stone up to gy-3, dirt up to gy-1
    voxels[0, :, :] = B_BEDROCK
    stone_mask = (y_coords >= 1) & (y_coords < gy_idx[None, :, :] - 3)
    dirt_mask = (y_coords >= np.maximum(1, gy_idx[None, :, :] - 3)) & (y_coords < gy_idx[None, :, :])
    voxels[stone_mask] = B_STONE
    voxels[dirt_mask] = B_DIRT

    # 2. Surface layer per land-cover class
    zz, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    surf_block = np.full((h, w), B_PLAZA, dtype=np.uint8)
    surf_block[surface_class == CLASS_GRASS] = B_GRASS
    surf_block[surface_class == CLASS_TREES] = B_GRASS
    surf_block[surface_class == CLASS_ROAD] = B_ROAD
    surf_block[surface_class == CLASS_WALKWAY] = B_WALKWAY
    surf_block[surface_class == CLASS_BARE] = B_PLAZA
    surf_block[surface_class == CLASS_WATER] = B_SAND
    # Sports field mowed turf stripes (every 4 blocks)
    field_mask = surface_class == CLASS_SPORTS_FIELD
    surf_block[field_mask] = np.where(((xx // 4) % 2) == 0, B_FIELD_A, B_FIELD_B)[field_mask]
    # Building foundation
    surf_block[surface_class == CLASS_BUILDING] = B_WALKWAY
    # Zebra crosswalks where campus walkways cross roads (stripes aligned with traffic direction)
    if crosswalk_mask is not None and crosswalk_mask.any():
        cw_active = crosswalk_mask & (surface_class == CLASS_ROAD)
        ns = road_is_ns if road_is_ns is not None else np.ones((h, w), dtype=bool)
        stripe_bar = np.where(ns, (xx % 2) == 0, (zz % 2) == 0)
        white_stripes = cw_active & stripe_bar
        surf_block[white_stripes] = B_CROSSWALK
        print(f"  [Crosswalks] Painted {int(white_stripes.sum()):,} zebra stripe blocks across road/walkway intersections")

    voxels[gy_idx, zz, xx] = surf_block

    # 3. Fill Lake Ontario water up to sea level
    water_cols = surface_class == CLASS_WATER
    if water_cols.any():
        water_fill = water_cols[None, :, :] & (y_coords > gy_idx[None, :, :]) & (y_coords <= sea_idx)
        voxels[water_fill] = B_WATER

    # 4. Extrude buildings & multi-part skybridges/overhangs with color-matched palettes and sloped roofs
    min_h = (
        building_min_height.astype(np.int32)
        if building_min_height is not None
        else np.zeros((h, w), dtype=np.int32)
    )
    b_mask = (structure_height > 0) & ((surface_class == CLASS_BUILDING) | (min_h > 0))
    if b_mask.any():
        if roof_top_y is None:
            roof_f = (ground_y.astype(np.float32) + structure_height.astype(np.float32))
        else:
            roof_f = roof_top_y.astype(np.float32)

        # Base extrusion level: ground for normal buildings, gy + min_h for elevated skybridges/overhangs
        b_base = gy_idx + np.maximum(0, min_h)
        roof_base_world = np.floor(roof_f).astype(np.int32)
        roof_frac = roof_f - roof_base_world.astype(np.float32)
        b_top = np.clip(roof_base_world - y_origin, b_base + 2, y_size - 2)

        # Detect exterior facade pixels (4-neighbor is not a building)
        padded_b = np.pad(b_mask, 1, mode="constant", constant_values=False)
        is_exterior = b_mask & ~(
            padded_b[:-2, 1:-1] & padded_b[2:, 1:-1] & padded_b[1:-1, :-2] & padded_b[1:-1, 2:]
        )

        w_idx = np.clip(building_style, 0, len(WALL_STYLE_LUT) - 1)
        if roof_style is not None:
            r_idx = np.clip(roof_style, 0, len(ROOF_FULL_LUT) - 1)
        else:
            r_idx = np.where(building_style == 2, 1, 0)

        wall_block_map = WALL_STYLE_LUT[w_idx]
        win_block_map = WIN_STYLE_LUT[w_idx]
        roof_block_map = ROOF_FULL_LUT[r_idx]

        # Fill building walls, exterior window grids, and watertight roof deck at b_top
        min_by = int(b_base[b_mask].min()) + 1
        max_by = int(b_top[b_mask].max())
        horiz_win_pattern = ((xx + zz) % 2) == 0

        for yi in range(min_by, max_by + 1):
            active = b_mask & (yi > b_base) & (yi <= b_top)
            if not active.any():
                continue
            is_roof = active & (yi == b_top)
            is_wall = active & ~is_roof

            # Place windows on exterior walls above the base/underside and below the roof deck
            rel_h = yi - b_base
            is_window = (
                is_wall
                & is_exterior
                & (rel_h >= 2)
                & (yi <= b_top - 2)
                & ((rel_h % 4) == 2)
                & horiz_win_pattern
            )
            solid_wall = is_wall & ~is_window

            layer = voxels[yi]
            layer[solid_wall] = wall_block_map[solid_wall]
            layer[is_window] = win_block_map[is_window]
            layer[is_roof] = roof_block_map[is_roof]

        # Gradient-driven roof cap at b_top + 1: directional stairs on pitched slopes, half-slabs on gentle rises
        grad_z, grad_x = _masked_gradient_2d(roof_f, b_mask)
        abs_gx, abs_gz = np.abs(grad_x), np.abs(grad_z)
        slope_mag = np.maximum(abs_gx, abs_gz)

        pb_top = np.pad(b_top, 1, mode="constant", constant_values=-999)
        up_n = padded_b[:-2, 1:-1] & (pb_top[:-2, 1:-1] == b_top + 1)
        up_s = padded_b[2:, 1:-1] & (pb_top[2:, 1:-1] == b_top + 1)
        up_w = padded_b[1:-1, :-2] & (pb_top[1:-1, :-2] == b_top + 1)
        up_e = padded_b[1:-1, 2:] & (pb_top[1:-1, 2:] == b_top + 1)
        has_step_up = up_n | up_s | up_w | up_e

        x_dom = abs_gx >= abs_gz
        stair_e = b_mask & has_step_up & (slope_mag >= 0.38) & (slope_mag <= 2.2) & x_dom & (grad_x > 0) & up_e
        stair_w = b_mask & has_step_up & (slope_mag >= 0.38) & (slope_mag <= 2.2) & x_dom & (grad_x < 0) & up_w
        stair_s = b_mask & has_step_up & (slope_mag >= 0.38) & (slope_mag <= 2.2) & ~x_dom & (grad_z > 0) & up_s
        stair_n = b_mask & has_step_up & (slope_mag >= 0.38) & (slope_mag <= 2.2) & ~x_dom & (grad_z < 0) & up_n
        any_stair = stair_e | stair_w | stair_s | stair_n

        use_slab = b_mask & ~any_stair & (roof_frac >= 0.45)

        cap_block = np.zeros((h, w), dtype=np.uint8)
        cap_block[stair_n] = ROOF_STAIR_N_LUT[r_idx][stair_n]
        cap_block[stair_s] = ROOF_STAIR_S_LUT[r_idx][stair_s]
        cap_block[stair_e] = ROOF_STAIR_E_LUT[r_idx][stair_e]
        cap_block[stair_w] = ROOF_STAIR_W_LUT[r_idx][stair_w]
        cap_block[use_slab] = ROOF_SLAB_LUT[r_idx][use_slab]

        cap_mask = cap_block > 0
        if cap_mask.any():
            cap_y = np.minimum(b_top + 1, y_size - 1)
            voxels[cap_y[cap_mask], zz[cap_mask], xx[cap_mask]] = cap_block[cap_mask]
            print(
                f"  [Roofs] Placed {int(any_stair.sum()):,} sloped stair blocks and "
                f"{int(use_slab.sum()):,} sub-meter half-slabs"
            )

        # Carve real building entrances where campus footpaths meet grounded exterior walls
        if entrances:
            grounded_b = b_mask & (min_h == 0)
            n_doors = _place_building_entrances(voxels, gy_idx, grounded_b, b_top, entrances)
            print(f"  [Entrances] Carved {n_doors} dark-oak doorways with warm transom lights")

    # 5. Place procedural trees on CLASS_TREES using grid-spaced local height maxima
    t_mask = (surface_class == CLASS_TREES) & (tree_height >= 4)
    if t_mask.any():
        spacing = 5
        tree_count = 0
        for z0 in range(2, h - 2, spacing):
            for x0 in range(2, w - 2, spacing):
                patch_m = t_mask[z0 : z0 + spacing, x0 : x0 + spacing]
                if not patch_m.any():
                    continue
                patch_h = np.where(patch_m, tree_height[z0 : z0 + spacing, x0 : x0 + spacing], -1)
                local_idx = int(np.argmax(patch_h))
                dz, dx = divmod(local_idx, patch_h.shape[1])
                tz, tx = z0 + dz, x0 + dx
                th = int(tree_height[tz, tx])
                if th < 4:
                    continue

                base_y = int(gy_idx[tz, tx]) + 1
                trunk_h = max(2, min(th - 2, 10))
                top_y = min(base_y + trunk_h, y_size - 4)
                use_birch = ((tx * 31 + tz * 17) % 5) == 0
                log_id = B_BIRCH_LOG if use_birch else B_OAK_LOG
                leaf_id = B_BIRCH_LEAVES if use_birch else B_OAK_LEAVES

                # Trunk
                for yi in range(base_y, top_y + 1):
                    if voxels[yi, tz, tx] == B_AIR:
                        voxels[yi, tz, tx] = log_id

                # Rounded multi-layer leaf crown
                radius = 2 if th >= 7 else 1
                for dy in range(-1, 3):
                    cy = top_y + dy
                    if cy < 1 or cy >= y_size:
                        continue
                    r = radius if dy <= 0 else max(1, radius - 1) if dy == 1 else 0
                    for lz in range(max(0, tz - r), min(h, tz + r + 1)):
                        for lx in range(max(0, tx - r), min(w, tx + r + 1)):
                            if abs(lz - tz) == r and abs(lx - tx) == r and r >= 2 and dy != 0:
                                continue
                            if voxels[cy, lz, lx] == B_AIR:
                                voxels[cy, lz, lx] = leaf_id
                tree_count += 1
        print(f"  [Trees] Placed {tree_count} LiDAR-scaled campus trees")

    # 6. Place spaced stone/iron-bar lantern streetlights along road curbs & campus paths
    n_lamps = _place_streetlights(voxels, gy_idx, surface_class)
    if n_lamps:
        print(f"  [Streetlights] Placed {n_lamps} lantern lamp posts along roads & pathways")

    return voxels, y_origin


def _pack_section_block_states(section_yzx: np.ndarray) -> Compound:
    """Encode a 16x16x16 uint8 block array into Minecraft 1.16+ paletted block_states NBT."""
    flat = section_yzx.reshape(4096)
    unique_ids, inverse = np.unique(flat, return_inverse=True)
    palette = List[Compound]([_block_nbt(int(bid)) for bid in unique_ids])

    if len(unique_ids) == 1:
        return Compound({"palette": palette})

    bits = max(4, (len(unique_ids) - 1).bit_length())
    entries_per_long = 64 // bits
    num_longs = math.ceil(4096 / entries_per_long)

    # Pad flat indices to an exact multiple of entries_per_long for vectorized packing
    padded_len = num_longs * entries_per_long
    padded = np.zeros(padded_len, dtype=np.uint64)
    padded[:4096] = inverse.astype(np.uint64)
    grouped = padded.reshape(num_longs, entries_per_long)

    shifts = (np.arange(entries_per_long, dtype=np.uint64) * np.uint64(bits))[None, :]
    packed_u64 = np.bitwise_or.reduce(grouped << shifts, axis=1)
    packed_i64 = packed_u64.view(np.int64)

    return Compound({"palette": palette, "data": LongArray(packed_i64)})


def _build_chunk_nbt(
    cx: int,
    cz: int,
    voxels: np.ndarray,
    y_origin: int,
) -> bytes:
    """Serialize one 16x16 chunk into uncompressed NBT bytes for Minecraft Java 1.20.4+."""
    y_size, h, w = voxels.shape
    x0, z0 = cx * 16, cz * 16

    # Extract 16x16 columns (pad with air if chunk extends past grid edge)
    sub = voxels[:, z0 : min(z0 + 16, h), x0 : min(x0 + 16, w)]
    if sub.shape[1] != 16 or sub.shape[2] != 16:
        padded = np.zeros((y_size, 16, 16), dtype=np.uint8)
        padded[:, : sub.shape[1], : sub.shape[2]] = sub
        sub = padded

    # World sections run from Y=-4 (-64..-49) to Y=19 (304..319)
    min_sec = y_origin // 16
    max_sec = (y_origin + y_size - 1) // 16
    biomes_tag = Compound({"palette": List[String]([String("minecraft:plains")])})

    sections: list[Compound] = []
    for sec_y in range(-4, 20):
        if min_sec <= sec_y <= max_sec:
            ly0 = (sec_y - min_sec) * 16
            sec_slice = sub[ly0 : ly0 + 16, :, :]
            if sec_slice.shape[0] < 16:
                buf = np.zeros((16, 16, 16), dtype=np.uint8)
                buf[: sec_slice.shape[0], :, :] = sec_slice
                sec_slice = buf
            block_states = _pack_section_block_states(sec_slice)
        else:
            block_states = Compound({"palette": List[Compound]([_block_nbt(B_AIR)])})

        sections.append(
            Compound(
                {
                    "Y": Byte(sec_y),
                    "biomes": biomes_tag,
                    "block_states": block_states,
                }
            )
        )

    chunk_root = Compound(
        {
            "DataVersion": Int(MC_DATA_VERSION),
            "xPos": Int(cx),
            "yPos": Int(-4),
            "zPos": Int(cz),
            "Status": String("minecraft:full"),
            "LastUpdate": Long(0),
            "InhabitedTime": Long(0),
            "isLightOn": Byte(0),
            "sections": List[Compound](sections),
            "block_entities": List[Compound]([]),
            "block_ticks": List[Compound]([]),
            "fluid_ticks": List[Compound]([]),
        }
    )

    bio = io.BytesIO()
    nbtlib.File(chunk_root).write(bio)
    return bio.getvalue()


def _write_region_file(region_path: Path, chunk_payloads: dict[tuple[int, int], bytes]) -> None:
    """Write a standard Minecraft Anvil .mca region file from (local_x, local_z) -> raw NBT bytes."""
    locations = bytearray(4096)
    timestamps = bytearray(4096)
    body = bytearray()
    now = int(time.time())
    sector_cursor = 2  # Sectors 0 and 1 are the 8192-byte header

    for (lx, lz), raw_nbt in chunk_payloads.items():
        compressed = zlib.compress(raw_nbt, level=6)
        payload_len = len(compressed) + 1  # +1 for compression scheme byte
        chunk_record = struct.pack(">IB", payload_len, 2) + compressed
        sector_count = math.ceil(len(chunk_record) / 4096)
        padded_record = chunk_record + b"\x00" * (sector_count * 4096 - len(chunk_record))

        idx = (lx & 31) + (lz & 31) * 32
        loc_val = (sector_cursor << 8) | (sector_count & 0xFF)
        struct.pack_into(">I", locations, idx * 4, loc_val)
        struct.pack_into(">I", timestamps, idx * 4, now)

        body.extend(padded_record)
        sector_cursor += sector_count

    with open(region_path, "wb") as f:
        f.write(locations)
        f.write(timestamps)
        f.write(body)


def _write_level_dat(
    world_dir: Path,
    cfg: RegionConfig,
    spawn_xyz: tuple[int, int, int],
    yaw: float = 142.0,
    pitch: float = 20.0,
) -> None:
    """Write a standard vanilla Minecraft Java 1.20.4+ level.dat (no Experimental Settings warning).

    Includes all three standard vanilla dimensions (overworld flat, vanilla nether, vanilla end)
    and vanilla DataPacks so Minecraft classifies the world lifecycle as STABLE.
    """
    sx, sy, sz = spawn_xyz
    now_ms = int(time.time() * 1000)

    level_root = Compound(
        {
            "Data": Compound(
                {
                    "DataVersion": Int(MC_DATA_VERSION),
                    "version": Int(19133),
                    "Version": Compound(
                        {
                            "Id": Int(MC_DATA_VERSION),
                            "Name": String(MC_VERSION_NAME),
                            "Series": String("main"),
                            "Snapshot": Byte(0),
                        }
                    ),
                    "DataPacks": Compound(
                        {
                            "Enabled": List[String]([String("vanilla")]),
                            "Disabled": List[String]([]),
                        }
                    ),
                    "enabled_features": List[String]([String("minecraft:vanilla")]),
                    "LevelName": String(f"EarthCraft - {cfg.name}"),
                    "LastPlayed": Long(now_ms),
                    "Time": Long(2200),
                    "DayTime": Long(2200),  # Crisp morning sun with angled architectural shadows
                    "GameType": Int(1),  # Creative mode
                    "Difficulty": Byte(1),
                    "DifficultyLocked": Byte(0),
                    "allowCommands": Byte(1),
                    "initialized": Byte(1),
                    "hardcore": Byte(0),
                    "raining": Byte(0),
                    "rainTime": Int(100000),
                    "thundering": Byte(0),
                    "thunderTime": Int(100000),
                    "clearWeatherTime": Int(100000),
                    "SpawnX": Int(sx),
                    "SpawnY": Int(sy),
                    "SpawnZ": Int(sz),
                    "SpawnAngle": Float(yaw),
                    "GameRules": Compound(
                        {
                            "doDaylightCycle": String("false"),
                            "doWeatherCycle": String("false"),
                            "doMobSpawning": String("false"),
                            "doFireTick": String("false"),
                        }
                    ),
                    "Player": Compound(
                        {
                            "Pos": List[Double]([Double(sx + 0.5), Double(sy), Double(sz + 0.5)]),
                            "Rotation": List[Float]([Float(yaw), Float(pitch)]),
                            "Dimension": String("minecraft:overworld"),
                            "playerGameType": Int(1),
                            "abilities": Compound(
                                {
                                    "mayfly": Byte(1),
                                    "flying": Byte(1),
                                    "instabuild": Byte(1),
                                    "invulnerable": Byte(1),
                                    "mayBuild": Byte(1),
                                    "flySpeed": Float(0.08),
                                    "walkSpeed": Float(0.1),
                                }
                            ),
                        }
                    ),
                    "WorldGenSettings": Compound(
                        {
                            "bonus_chest": Byte(0),
                            "generate_features": Byte(0),
                            "seed": Long(1841),
                            "dimensions": Compound(
                                {
                                    "minecraft:overworld": Compound(
                                        {
                                            "type": String("minecraft:overworld"),
                                            "generator": Compound(
                                                {
                                                    "type": String("minecraft:flat"),
                                                    "settings": Compound(
                                                        {
                                                            "biome": String("minecraft:plains"),
                                                            "features": Byte(0),
                                                            "lakes": Byte(0),
                                                            "layers": List[Compound](
                                                                [
                                                                    Compound(
                                                                        {
                                                                            "block": String("minecraft:bedrock"),
                                                                            "height": Int(1),
                                                                        }
                                                                    )
                                                                ]
                                                            ),
                                                            "structure_overrides": List[String]([]),
                                                        }
                                                    ),
                                                }
                                            ),
                                        }
                                    ),
                                    "minecraft:the_nether": Compound(
                                        {
                                            "type": String("minecraft:the_nether"),
                                            "generator": Compound(
                                                {
                                                    "type": String("minecraft:noise"),
                                                    "settings": String("minecraft:nether"),
                                                    "biome_source": Compound(
                                                        {
                                                            "type": String("minecraft:multi_noise"),
                                                            "preset": String("minecraft:nether"),
                                                        }
                                                    ),
                                                }
                                            ),
                                        }
                                    ),
                                    "minecraft:the_end": Compound(
                                        {
                                            "type": String("minecraft:the_end"),
                                            "generator": Compound(
                                                {
                                                    "type": String("minecraft:noise"),
                                                    "settings": String("minecraft:end"),
                                                    "biome_source": Compound(
                                                        {
                                                            "type": String("minecraft:the_end"),
                                                        }
                                                    ),
                                                }
                                            ),
                                        }
                                    ),
                                }
                            ),
                        }
                    ),
                }
            )
        }
    )

    nbtlib.File(level_root, gzipped=True).save(world_dir / "level.dat")


def _build_text_display_nbt(landmark: dict[str, Any], slug: str, idx: int) -> Compound:
    """Create a Minecraft Java 1.20.4+ `minecraft:text_display` entity for a floating landmark label."""
    kind = landmark.get("kind", "building")
    color = {"building": "gold", "field": "green", "park": "aqua"}.get(kind, "white")
    text_json = json.dumps({"text": str(landmark["name"]), "color": color, "bold": True})
    u = uuid.uuid5(uuid.NAMESPACE_DNS, f"earthcraft.{slug}.landmark.{idx}")
    uuid_ints = list(struct.unpack(">4i", u.bytes))

    return Compound(
        {
            "id": String("minecraft:text_display"),
            "Pos": List[Double](
                [Double(float(landmark["x"])), Double(float(landmark["y"])), Double(float(landmark["z"]))]
            ),
            "Motion": List[Double]([Double(0.0), Double(0.0), Double(0.0)]),
            "Rotation": List[Float]([Float(0.0), Float(0.0)]),
            "UUID": IntArray(uuid_ints),
            "billboard": String("center"),
            "text": String(text_json),
            # 0xA0000000 as signed 32-bit int -> semi-transparent dark backdrop pill
            "background": Int(-1610612736),
            "shadow": Byte(1),
            "see_through": Byte(0),
            "alignment": String("center"),
            "line_width": Int(240),
            "view_range": Float(4.0),
            "transformation": Compound(
                {
                    "left_rotation": List[Float]([Float(0.0), Float(0.0), Float(0.0), Float(1.0)]),
                    "right_rotation": List[Float]([Float(0.0), Float(0.0), Float(0.0), Float(1.0)]),
                    "translation": List[Float]([Float(0.0), Float(0.0), Float(0.0)]),
                    "scale": List[Float]([Float(3.0), Float(3.0), Float(3.0)]),
                }
            ),
        }
    )


def _write_entity_regions(
    world_dir: Path,
    cfg: RegionConfig,
    landmarks: list[dict[str, Any]],
) -> int:
    """Write floating `text_display` entities into Minecraft's `entities/r.x.z.mca` region files."""
    if not landmarks:
        return 0

    entities_dir = world_dir / "entities"
    entities_dir.mkdir(parents=True, exist_ok=True)

    # Group entities by their containing 16x16 chunk (cx, cz)
    by_chunk: dict[tuple[int, int], list[Compound]] = {}
    for idx, lm in enumerate(landmarks):
        cx = int(math.floor(float(lm["x"]))) >> 4
        cz = int(math.floor(float(lm["z"]))) >> 4
        by_chunk.setdefault((cx, cz), []).append(_build_text_display_nbt(lm, cfg.slug, idx))

    # Serialize each entity chunk and group by 32x32 Anvil region (rx, rz)
    regions: dict[tuple[int, int], dict[tuple[int, int], bytes]] = {}
    for (cx, cz), ent_list in by_chunk.items():
        chunk_root = Compound(
            {
                "DataVersion": Int(MC_DATA_VERSION),
                "Position": IntArray([cx, cz]),
                "Entities": List[Compound](ent_list),
            }
        )
        bio = io.BytesIO()
        nbtlib.File(chunk_root).write(bio)
        rx, rz = cx >> 5, cz >> 5
        regions.setdefault((rx, rz), {})[(cx & 31, cz & 31)] = bio.getvalue()

    for (rx, rz), payloads in regions.items():
        _write_region_file(entities_dir / f"r.{rx}.{rz}.mca", payloads)

    print(f"  [Labels] Wrote {len(landmarks)} floating text_display labels into entities/ ({len(regions)} region file(s))")
    return len(landmarks)


def export_java_world(
    cfg: RegionConfig,
    voxels: np.ndarray,
    y_origin: int,
    ground_y: np.ndarray,
    structure_height: np.ndarray,
    landmarks: list[dict[str, Any]] | None = None,
) -> Path:
    """Export the 3D voxel campus as a ready-to-play Minecraft Java Edition world folder."""
    world_dir = MINECRAFT_OUT_DIR / f"EarthCraft_{cfg.slug}"
    if world_dir.exists():
        shutil.rmtree(world_dir)
    region_dir = world_dir / "region"
    region_dir.mkdir(parents=True, exist_ok=True)

    y_size, h, w = voxels.shape
    num_cx = math.ceil(w / 16)
    num_cz = math.ceil(h / 16)
    total_chunks = num_cx * num_cz
    print(f"  [Java World] Writing {total_chunks} chunks ({num_cx}x{num_cz}) to {world_dir.name}/...")

    regions: dict[tuple[int, int], dict[tuple[int, int], bytes]] = {}
    for cz in range(num_cz):
        for cx in range(num_cx):
            rx, rz = cx >> 5, cz >> 5
            raw_nbt = _build_chunk_nbt(cx, cz, voxels, y_origin)
            regions.setdefault((rx, rz), {})[(cx & 31, cz & 31)] = raw_nbt

    for (rx, rz), payloads in regions.items():
        rpath = region_dir / f"r.{rx}.{rz}.mca"
        _write_region_file(rpath, payloads)

    # Spawn hovering at a scenic SE vantage point looking NW across the heart of the diorama
    sx = int(round(w * 0.68))
    sz = int(round(h * 0.68))
    sx = max(0, min(w - 1, sx))
    sz = max(0, min(h - 1, sz))
    spawn_y = int(ground_y[sz, sx] + structure_height[sz, sx]) + 42
    _write_level_dat(world_dir, cfg, (sx, spawn_y, sz), yaw=142.0, pitch=20.0)

    # Copy custom 64x64 Singleplayer thumbnail icon if Stage 2 generated it
    icon_src = DATA_PROCESSED_DIR / f"{cfg.slug}_icon.png"
    if icon_src.exists():
        shutil.copy2(icon_src, world_dir / "icon.png")

    # Write floating OSM landmark text_display entities into entities/r.x.z.mca
    if landmarks:
        _write_entity_regions(world_dir, cfg, landmarks)

    print(f"  [Java World] Saved {len(regions)} region file(s) + level.dat + icon.png -> {world_dir}")
    return world_dir


def _emit_rle_fill_commands(
    voxels: np.ndarray,
    y_origin: int,
    x_start: int,
    x_end: int,
    z_start: int,
    z_end: int,
    x_offset: int = 0,
    z_offset: int = 0,
) -> list[str]:
    """Compress non-air blocks into X-axis /fill run-length commands for .mcfunction export."""
    cmds: list[str] = []
    y_size = voxels.shape[0]
    for yi in range(y_size):
        wy = y_origin + yi
        plane = voxels[yi, z_start:z_end, x_start:x_end]
        if not plane.any():
            continue
        for lz in range(plane.shape[0]):
            row = plane[lz]
            if not row.any():
                continue
            wz = (z_start + lz) - z_offset
            x = 0
            row_len = len(row)
            while x < row_len:
                bid = int(row[x])
                if bid == B_AIR:
                    x += 1
                    continue
                x2 = x + 1
                while x2 < row_len and int(row[x2]) == bid:
                    x2 += 1
                wx1 = (x_start + x) - x_offset
                wx2 = (x_start + x2 - 1) - x_offset
                bname = _block_cmd_str(bid)
                if wx1 == wx2:
                    cmds.append(f"setblock ~{wx1} {wy} ~{wz} {bname}")
                else:
                    cmds.append(f"fill ~{wx1} {wy} ~{wz} ~{wx2} {wy} ~{wz} {bname}")
                x = x2
    return cmds


def export_datapack(
    cfg: RegionConfig,
    voxels: np.ndarray,
    y_origin: int,
    landmarks: list[dict[str, Any]] | None = None,
) -> Path:
    """Export a loadable Minecraft Java datapack compatible with 1.20.4 through 1.21+ / 26.x."""
    dp_dir = MINECRAFT_OUT_DIR / f"earthcraft_{cfg.slug}_datapack"
    if dp_dir.exists():
        shutil.rmtree(dp_dir)
    # 1.21+ / 26.x uses singular `function/`; 1.20.4 uses plural `functions/`
    fn_dirs = [
        dp_dir / "data" / "earthcraft" / "function",
        dp_dir / "data" / "earthcraft" / "functions",
    ]
    for d in fn_dirs:
        d.mkdir(parents=True, exist_ok=True)

    pack_meta = {
        "pack": {
            "pack_format": 48,
            "supported_formats": {"min_inclusive": 26, "max_inclusive": 99},
            "description": f"EarthCraft: {cfg.name} geospatial terrain & campus builder",
        }
    }
    (dp_dir / "pack.mcmeta").write_text(json.dumps(pack_meta, indent=2))

    _, h, w = voxels.shape

    def _write_fn(filename: str, text: str) -> None:
        for d in fn_dirs:
            (d / filename).write_text(text)

    # 1. Fast 96x96 central campus preview — runs in a single /function call
    pw = min(96, w)
    ph = min(96, h)
    px0, pz0 = (w - pw) // 2, (h - ph) // 2
    preview_cmds = _emit_rle_fill_commands(
        voxels, y_origin, px0, px0 + pw, pz0, pz0 + ph, x_offset=px0, z_offset=pz0
    )
    _write_fn(
        "build_preview_96x96.mcfunction",
        f"# EarthCraft 96x96 Central Preview ({len(preview_cmds)} commands)\n"
        + "\n".join(preview_cmds)
        + "\n",
    )

    # 2. Full region broken into 64-block-wide Z-strips
    strip_size = 64
    slice_names: list[str] = []
    total_cmds = 0
    for idx, z0 in enumerate(range(0, h, strip_size)):
        z1 = min(h, z0 + strip_size)
        cmds = _emit_rle_fill_commands(voxels, y_origin, 0, w, z0, z1)
        sname = f"slice_{idx:02d}"
        slice_names.append(sname)
        total_cmds += len(cmds)
        _write_fn(
            f"{sname}.mcfunction",
            f"# EarthCraft strip Z={z0}..{z1 - 1} ({len(cmds)} commands)\n"
            + "\n".join(cmds)
            + "\n",
        )

    # 3. Landmark labels function via /summon minecraft:text_display
    if landmarks:
        label_cmds = [f"# EarthCraft floating landmark labels ({len(landmarks)} entities)"]
        for lm in landmarks:
            kind = lm.get("kind", "building")
            color = {"building": "gold", "field": "green", "park": "aqua"}.get(kind, "white")
            safe_name = str(lm["name"]).replace("\\", "\\\\").replace('"', '\\"').replace("'", "\\'")
            text_snbt = f'{{"text":"{safe_name}","color":"{color}","bold":true}}'
            label_cmds.append(
                f"summon minecraft:text_display ~{lm['x']} {lm['y']} ~{lm['z']} "
                f"{{billboard:\"center\",background:-1610612736,shadow:1b,view_range:4.0f,"
                f"transformation:{{left_rotation:[0f,0f,0f,1f],right_rotation:[0f,0f,0f,1f],"
                f"translation:[0f,0f,0f],scale:[3f,3f,3f]}},text:'{text_snbt}'}}"
            )
        _write_fn("spawn_labels.mcfunction", "\n".join(label_cmds) + "\n")

    master_lines = [
        f"# EarthCraft Full Builder ({w}x{h}, {total_cmds} RLE commands across {len(slice_names)} slices)",
        "# Tip: run `/gamerule maxCommandChainLength 2000000` first, or invoke individual slices:",
        *[f"function earthcraft:{sname}" for sname in slice_names],
        *(["function earthcraft:spawn_labels"] if landmarks else []),
    ]
    _write_fn("build_all.mcfunction", "\n".join(master_lines) + "\n")

    print(
        f"  [Datapack] Saved {len(slice_names)} full slices ({total_cmds:,} RLE commands) "
        f"+ 96x96 preview ({len(preview_cmds):,} commands) -> {dp_dir}"
    )
    return dp_dir


def detect_minecraft_saves_dir() -> Path | None:
    """Auto-detect the default Minecraft Java Edition saves/ directory on macOS, Windows, or Linux."""
    system = platform.system()
    candidates: list[Path] = []
    if system == "Darwin":
        candidates.append(Path.home() / "Library" / "Application Support" / "minecraft" / "saves")
    elif system == "Windows":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / ".minecraft" / "saves")
        candidates.append(Path.home() / "AppData" / "Roaming" / ".minecraft" / "saves")
    else:
        candidates.append(Path.home() / ".minecraft" / "saves")

    for path in candidates:
        if path.exists() and path.is_dir():
            return path
        if path.parent.exists() and path.parent.is_dir():
            path.mkdir(parents=True, exist_ok=True)
            return path
    return None


def install_world_to_minecraft(world_dir: Path, saves_dir: Path | None = None) -> Path:
    """Copy a generated EarthCraft world folder directly into Minecraft Java's saves/ directory."""
    target_saves = saves_dir or detect_minecraft_saves_dir()
    if target_saves is None:
        raise FileNotFoundError(
            "Could not auto-detect your Minecraft Java 'saves/' directory. "
            f"Please copy '{world_dir}' manually into your Minecraft saves/ folder."
        )
    dest = target_saves / world_dir.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(world_dir, dest)
    print(f"  [Install] Installed world into Minecraft saves -> {dest}")
    return dest


def run_stage3(
    cfg: RegionConfig = DEFAULT_CONFIG,
    install_mc: bool = False,
) -> dict[str, Any]:
    """Run Stage 3: load Stage 2 arrays and generate both Java Edition world & .mcfunction datapack."""
    print(f"=== Stage 3: Minecraft World Generation ({cfg.name}) ===")
    MINECRAFT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    grid_path = DATA_PROCESSED_DIR / f"{cfg.slug}_grid.npz"
    if not grid_path.exists():
        raise FileNotFoundError(f"Processed grid not found at {grid_path}. Run Stage 2 first.")

    data = np.load(grid_path)
    ground_y = data["ground_y"]
    surface_class = data["surface_class"]
    structure_height = data["structure_height"]
    roof_top_y = data["roof_top_y"] if "roof_top_y" in data else None
    building_min_height = data["building_min_height"] if "building_min_height" in data else None
    crosswalk_mask = data["crosswalk_mask"] if "crosswalk_mask" in data else None
    road_is_ns = data["road_is_ns"] if "road_is_ns" in data else None
    tree_height = data["tree_height"]
    building_style = data["building_style"]
    roof_style = data["roof_style"] if "roof_style" in data else None

    landmarks: list[dict[str, Any]] = []
    landmarks_path = DATA_PROCESSED_DIR / f"{cfg.slug}_landmarks.json"
    if landmarks_path.exists():
        landmarks = json.loads(landmarks_path.read_text())

    entrances: list[dict[str, Any]] = []
    entrances_path = DATA_PROCESSED_DIR / f"{cfg.slug}_entrances.json"
    if entrances_path.exists():
        entrances = json.loads(entrances_path.read_text())

    voxels, y_origin = _build_voxel_volume(
        cfg,
        ground_y,
        surface_class,
        structure_height,
        tree_height,
        building_style,
        roof_top_y=roof_top_y,
        crosswalk_mask=crosswalk_mask,
        road_is_ns=road_is_ns,
        entrances=entrances,
        roof_style=roof_style,
        building_min_height=building_min_height,
    )

    world_dir = export_java_world(cfg, voxels, y_origin, ground_y, structure_height, landmarks=landmarks)
    datapack_dir = export_datapack(cfg, voxels, y_origin, landmarks=landmarks)

    installed_dir: Path | None = None
    if install_mc:
        installed_dir = install_world_to_minecraft(world_dir)

    return {
        "world_dir": world_dir,
        "datapack_dir": datapack_dir,
        "installed_dir": installed_dir,
    }
