"""Anime Aesthetic Judge standalone inference and review tools."""

from pathlib import Path

__version__ = "1.0.0"

_PACKAGE = Path(__file__).resolve().parent
ASSETS_DIR = _PACKAGE / "assets"
if not ASSETS_DIR.is_dir():
    ASSETS_DIR = _PACKAGE.parent / "assets"
