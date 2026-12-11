"""EarthCraft CLI entrypoint.

Usage:
    python main.py                       # Run all 3 stages for Queen's University campus
    python main.py --install-mc          # Build and auto-install directly into Minecraft Java saves/
    python main.py --lat 43.6629 --lon -79.3957 --name "UofT" --install-mc
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from earthcraft.cli import main

if __name__ == "__main__":
    main()
