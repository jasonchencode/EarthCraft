# EarthCraft: Translating Real-World Geospatial Data into Minecraft

**EarthCraft** translates real-world elevation, satellite imagery, and vector map data for **Queen's University campus (Kingston, Ontario)** into both a playable **Minecraft Java Edition world** and a **`.mcfunction` datapack**.

![EarthCraft Stage 2 Geospatial Analysis Dashboard](outputs/figures/queens_campus_stage2_dashboard.png)

## Architecture (3-Stage Pipeline)

| Stage | Module | What It Does | Tools |
| :--- | :--- | :--- | :--- |
| **Stage 1: Data Acquisition** | `src/earthcraft/stage1_fetch.py` | Clips 1m NRCan LiDAR DTM & DSM (Geo.ca STAC), cloud-free Sentinel-2 L2A bands (Earth Search STAC), and campus buildings/roads/fields (OpenStreetMap). | `rasterio` (COG/VRT), `requests`, `geopandas`, `shapely` |
| **Stage 2: Geospatial Processing** | `src/earthcraft/stage2_process.py` | Reprojects & aligns all layers to a 1m UTM Zone 18N (`EPSG:32618`) master grid, computes NDVI/NDWI/NDBI + LiDAR `nDSM = DSM - DTM`, classifies 8 land-cover classes, normalizes terrain heights, and renders a 6-panel analysis dashboard. | `rasterio`, `numpy`, `geopandas`, `pyproj`, `matplotlib` |
| **Stage 3: Minecraft Generation** | `src/earthcraft/stage3_minecraft.py` | Extrudes terrain, real LiDAR building roofs/towers with architectural palettes & windows, striped sports fields, and LiDAR-scaled trees into a native Java Edition Anvil world (`.mca` + `level.dat`) and a run-length-compressed `.mcfunction` datapack. | `numpy`, `nbtlib`, `zlib` |

## Quickstart

```bash
source .venv/bin/activate

# Run all 3 stages end-to-end
python main.py

# Or run individual stages
python main.py --stage 1   # Fetch & cache raw data in data/raw/
python main.py --stage 2   # Process rasters & generate outputs/figures/queens_campus_stage2_dashboard.png
python main.py --stage 3   # Export Java world & datapack in outputs/minecraft/
```

Optional flags:
- `--size 512` — square footprint in meters (default `512`)
- `--resolution 1.0` — meters per Minecraft block (default `1.0`)
- `--exaggeration 1.0` — vertical terrain exaggeration multiplier (default `1.0`)
- `--force-fetch` — re-download raw geospatial datasets even if cached

## Opening in Minecraft Java Edition

### Option 1: Ready-to-Play World Save (Recommended)
1. Copy `outputs/minecraft/EarthCraft_queens_campus` into your Minecraft Java `saves/` folder:
   - **macOS**: `~/Library/Application Support/minecraft/saves/`
   - **Windows**: `%APPDATA%\.minecraft\saves\`
2. Launch **Minecraft Java Edition (1.20.4+)** → Singleplayer → open **EarthCraft - Queen's University Campus, Kingston, ON**.
3. You spawn in Creative Mode hovering over Queen's campus with daylight & weather locked clear.

### Option 2: `.mcfunction` Datapack
1. Copy `outputs/minecraft/earthcraft_queens_campus_datapack` into `<your_world>/datapacks/`.
2. In-game run `/reload`.
3. To spawn a quick 96×96 central campus preview at your position:
   ```text
   /function earthcraft:build_preview_96x96
   ```
   Or to build the full 512×512 campus in strips:
   ```text
   /gamerule maxCommandChainLength 2000000
   /function earthcraft:build_all
   ```

## Project Layout

```text
Earthcraft/
├── main.py                      # End-to-end CLI entrypoint
├── requirements.txt             # Dedicated project dependencies
├── src/earthcraft/
│   ├── config.py                # Queen's AOI, UTM CRS, classes & palettes
│   ├── stage1_fetch.py          # Stage 1: NRCan HRDEM, Sentinel-2, OSM
│   ├── stage2_process.py        # Stage 2: Align, indices, classify, visualize
│   └── stage3_minecraft.py      # Stage 3: Java Anvil world + datapack
├── data/
│   ├── raw/                     # Cached GeoTIFFs & OSM GeoJSONs
│   └── processed/               # Aligned NumPy grid & summary JSON
├── outputs/
│   ├── figures/                 # 6-panel Matplotlib GIS dashboard
│   └── minecraft/               # Generated Java world & datapack (gitignored)
```
