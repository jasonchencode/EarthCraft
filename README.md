# EarthCraft: Translating Real-World Geospatial Data into Minecraft

**EarthCraft** is a 3-stage Python geospatial pipeline that transforms real-world elevation, multispectral satellite imagery, and OpenStreetMap vector data into a playable **Minecraft Java Edition world** (plus a `.mcfunction` datapack) at `1m = 1 block` scale.

Defaults to **Queen's University campus (Kingston, Ontario)**, and works for **any coordinates on Earth** via `--lat` / `--lon` (using 1m NRCan LiDAR across Canada, with an automatic global Copernicus 30m DEM fallback worldwide).

![EarthCraft — Queen's University Campus in Minecraft Java Edition](outputs/figures/mc_campus_overview.png)

### From Real-World Geospatial Data to Playable 3D World

| Grant Hall & Nixon Field (1m LiDAR Roofs & Clock Tower) | Street-Level View Up University Avenue (`1m = 1 block`) |
| :---: | :---: |
| ![Grant Hall and Nixon Field](outputs/figures/mc_grant_hall_nixon.png) | ![University Avenue Street Level](outputs/figures/mc_university_ave.png) |

| Top-Down Minecraft World (North-Up) | Stage 2 Geospatial Analysis Dashboard (Sentinel-2 + 1m LiDAR + OSM) |
| :---: | :---: |
| ![Top-Down Minecraft Campus](outputs/figures/mc_topdown_map.png) | ![EarthCraft Stage 2 Geospatial Analysis Dashboard](outputs/figures/queens_campus_stage2_dashboard.png) |

---

## Try It in 60 Seconds

### 1. Clone & Install
```bash
git clone https://github.com/jasonchencode/EarthCraft.git
cd EarthCraft

python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

### 2. Generate & Auto-Install into Minecraft Java Edition
```bash
earthcraft --install-mc
```
*(You can also run `python main.py --install-mc` without `pip install -e .` if you installed `requirements.txt`.)*

That single command:
1. Streams real **1m LiDAR elevation**, **Sentinel-2 satellite imagery**, and **OpenStreetMap campus features** for Queen's University.
2. Aligns all layers onto a `512 × 512` UTM grid, classifies 8 land-cover types, and renders the 6-panel dashboard in `outputs/figures/`.
3. Builds a ready-to-play **Minecraft Java world** (complete with a custom map thumbnail, morning sunlight, Creative Mode flight, and zero Experimental Settings warnings) and copies it directly into your Minecraft `saves/` folder (`macOS`, `Windows`, or `Linux`).

Open **Minecraft Java Edition** → **Singleplayer** → **EarthCraft - Queen's University Campus, Kingston, ON**.

---

### Try Any Other Location on Earth
Generate your own campus, office, or neighborhood in one command:

```bash
# Another Canadian location (1m NRCan LiDAR DTM + DSM)
earthcraft --lat 43.6629 --lon -79.3957 --name "UofT Campus" --install-mc

# Anywhere worldwide (automatic Copernicus GLO-30 global DEM fallback)
earthcraft --lat 40.7484 --lon -73.9857 --name "Midtown Manhattan" --install-mc
```

Useful CLI flags:
- `--stage 1 | 2 | 3` — run a single pipeline stage (`1=fetch`, `2=process`, `3=minecraft`)
- `--size 512` — square footprint in meters (default `512`)
- `--resolution 1.0` — meters per Minecraft block (default `1.0`)
- `--exaggeration 1.0` — vertical elevation exaggeration multiplier (default `1.0`)
- `--force-fetch` — re-download cached raw datasets

---

## Architecture (3-Stage Pipeline)

| Stage | Module | What It Does | Core Tools |
| :--- | :--- | :--- | :--- |
| **Stage 1: Data Acquisition** | `src/earthcraft/stage1_fetch.py` | Streams clipped 1m NRCan LiDAR DTM & DSM COGs (or global Copernicus GLO-30 DEM), cloud-free Sentinel-2 L2A bands (Blue/Green/Red/NIR/SWIR1), and OpenStreetMap buildings, roads, walkways, and sports fields. | `rasterio` (COG/VRT), `requests`, `geopandas`, `shapely` |
| **Stage 2: Geospatial Processing** | `src/earthcraft/stage2_process.py` | Reprojects and aligns all rasters & vectors to an auto-selected metric UTM grid (`1px = 1 block`), computes `NDVI`, `NDWI`, `NDBI`, and `nDSM = DSM − DTM`, fuses them into 8 land-cover classes, generates a 64×64 world `icon.png`, and plots a 6-panel analysis dashboard. | `rasterio`, `numpy`, `geopandas`, `pyproj`, `matplotlib`, `pillow` |
| **Stage 3: Minecraft Generation** | `src/earthcraft/stage3_minecraft.py` | Extrudes terrain strata, real LiDAR building roofs/towers (with limestone/brick/modern facades & exterior windows), mowed-stripe sports fields, and LiDAR-scaled trees into native Anvil `.mca` chunks + `level.dat` and a cross-version `.mcfunction` datapack. | `numpy`, `nbtlib`, `zlib` |

### Engineering Highlights
- **Windowed Cloud-Optimized GeoTIFF (COG) Streaming**: Uses `rasterio.vrt.WarpedVRT` to fetch only the exact `512m × 512m` campus window over HTTPS instead of downloading gigabyte-sized provincial elevation tiles.
- **Multi-Sensor Data Fusion**: OpenStreetMap maps underground parking garages beneath Queen's Tindall Field and Nixon Field — fusing Sentinel-2 `NDVI` with OSM tags automatically detects the live green surface above them instead of paving over the sports fields.
- **Vectorized Native Anvil World Writing**: Packs 1,024 Minecraft chunks (`512 × 80 × 512` voxels) into 64-bit paletted `LongArray` NBT sections in seconds using NumPy, outputting a vanilla-stable `level.dat` (all three standard dimensions + vanilla datapacks) so Minecraft loads cleanly with no experimental-settings warning.

---

## Optional: Using the `.mcfunction` Datapack
If you prefer spawning the campus inside an existing world instead of opening the standalone save:
1. Copy `outputs/minecraft/earthcraft_queens_campus_datapack` into `<your_world>/datapacks/`.
2. In-game run `/reload`.
3. Run `/function earthcraft:build_preview_96x96` for an instant `96 × 96` central campus build, or run `/gamerule maxCommandChainLength 2000000` followed by `/function earthcraft:build_all` for the full `512 × 512` campus.

---

## Project Layout

```text
Earthcraft/
├── main.py                      # Direct CLI runner
├── pyproject.toml               # Package metadata & `earthcraft` CLI entry point
├── requirements.txt             # Python dependencies
├── src/earthcraft/
│   ├── cli.py                   # CLI argument parsing & multi-region config builder
│   ├── config.py                # Auto-UTM CRS, region config, classes & palettes
│   ├── stage1_fetch.py          # Stage 1: NRCan HRDEM / Copernicus DEM, Sentinel-2, OSM
│   ├── stage2_process.py        # Stage 2: Align, indices, fusion, icon & dashboard
│   └── stage3_minecraft.py      # Stage 3: Java Anvil world, datapack & --install-mc
├── data/
│   ├── raw/<region>/            # Cached GeoTIFFs & OSM GeoJSONs (gitignored)
│   └── processed/               # Aligned NumPy grids, icons & summaries (gitignored)
└── outputs/
    ├── figures/                 # 6-panel Matplotlib GIS dashboard
    └── minecraft/               # Generated Java world & datapack (gitignored)
```
