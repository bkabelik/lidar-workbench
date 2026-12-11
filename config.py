"""
LiDAR Workbench — Central Configuration Module.

Defines application-wide constants: ASPRS class colors, default tiling
parameters, project directory layout, and logging setup helpers.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Final, Tuple

# ── Application metadata ──────────────────────────────────────────────
APP_NAME: Final[str] = "LiDAR Workbench"
APP_VERSION: Final[str] = "1.0"
APP_ORG: Final[str] = "Kabelik GmbH"
APP_WEBSITE: Final[str] = "https://kabelik.at"
APP_DESCRIPTION: Final[str] = (
    "Interactive airborne LiDAR point cloud analysis and "
    "classification tool for bathymetric and topographic data."
)

if sys.platform == "win32":
    APP_DATA_DIR: Final[Path] = Path(os.environ.get("APPDATA", Path.home())) / "LiDAR_Workbench"
else:
    APP_DATA_DIR: Final[Path] = Path.home() / ".lidar_workbench"

APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
USER_SETTINGS_FILE: Final[Path] = APP_DATA_DIR / "settings.json"

def _resolve_bundled_path(rel_path: str) -> str:
    """Resolve a relative asset path in both development and frozen PyInstaller environments."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            p = Path(meipass) / rel_path
            if p.exists():
                return str(p.resolve())
        exe_dir = Path(sys.executable).parent
        p2 = exe_dir / rel_path
        if p2.exists():
            return str(p2.resolve())
    dev_path = Path(__file__).resolve().parent / rel_path
    if dev_path.exists():
        return str(dev_path.resolve())
    return str(Path(rel_path).resolve())

# ── Default paths ─────────────────────────────────────────────────────
# Pointcept is bundled inside the project (see Pointcept/prediction.py)
DEFAULT_POINTCEPT_PATH: Final[str] = _resolve_bundled_path("Pointcept")
DEFAULT_MODEL_PATH: Final[str] = _resolve_bundled_path("models/model_best.pth")
DEFAULT_CONFIG_PATH: Final[str] = _resolve_bundled_path("Pointcept/configs/dales/ptv3_als_7ch_7cls.py")

# ── Tiling defaults ───────────────────────────────────────────────────
DEFAULT_TILE_SIZE_M: Final[float] = 200.0       # meters
DEFAULT_TILE_OVERLAP_M: Final[float] = 10.0     # meters
TARGET_POINTS_PER_TILE: Final[int] = 1_500_000  # ~1.5 million
DEFAULT_MIN_POINTS_PER_TILE: Final[int] = 0   # skip tiles below this count
MAX_POINTS_PER_VIEW: Final[int] = 500_000     # software-renderer budget

# ── Preview defaults ──────────────────────────────────────────────────
PREVIEW_LOD_BBOX: Final[str] = "bbox"
PREVIEW_LOD_SUBSAMPLED_1M: Final[str] = "sub_1m"
PREVIEW_LOD_SUBSAMPLED_10M: Final[str] = "sub_10m"
PREVIEW_LOD_FULL: Final[str] = "full"
PREVIEW_LOD_OPTIONS: Final[tuple] = (
    (PREVIEW_LOD_BBOX, "Bounding Box Only"),
    (PREVIEW_LOD_SUBSAMPLED_1M, "Subsampled (~1M points)"),
    (PREVIEW_LOD_SUBSAMPLED_10M, "Subsampled (~10M points)"),
    (PREVIEW_LOD_FULL, "Full Resolution"),
)
PREVIEW_CHUNK_SIZE: Final[int] = 1_000_000        # points per read chunk
PREVIEW_FULL_WARN_THRESHOLD: Final[int] = 50_000_000  # warn above this

# ── Filter defaults ───────────────────────────────────────────────────
DEFAULT_SOR_NB_NEIGHBORS: Final[int] = 20
DEFAULT_SOR_STD_RATIO: Final[float] = 2.0
DEFAULT_ROR_RADIUS: Final[float] = 1.0
DEFAULT_ROR_MIN_POINTS: Final[int] = 5
DEFAULT_FILTER_WORKERS: Final[int] = 4     # parallel filter threads
DEFAULT_CLASSIFY_WORKERS: Final[int] = 1  # parallel classify processes (GPU-heavy)
DEFAULT_BATHY_WORKERS: Final[int] = 4     # parallel bathy tiles
DEFAULT_GROUND_WORKERS: Final[int] = 4    # parallel ground-classification tiles

# ── Advanced filter defaults ──────────────────────────────────────
DEFAULT_ISOLATED_SEARCH_RADIUS: Final[float] = 0.5
DEFAULT_ISOLATED_MIN_NEIGHBORS: Final[int] = 3
DEFAULT_LOW_POINTS_SEARCH_RADIUS: Final[float] = 2.0
DEFAULT_LOW_POINTS_BELOW: Final[float] = 1.0
DEFAULT_LOW_POINTS_ABOVE: Final[float] = 10.0
DEFAULT_SURFACE_NOISE_GRID: Final[float] = 0.5
DEFAULT_SURFACE_NOISE_TOLERANCE: Final[float] = 0.15

# ── Profile defaults ──────────────────────────────────────────────────
DEFAULT_PROFILE_WIDTH_M: Final[float] = 5.0     # meters
DEFAULT_BRUSH_RADIUS_M: Final[float] = 2.0      # meters
DEFAULT_RECT_WIDTH_M: Final[float] = 4.0        # meters (half-width for rect_brush)
DEFAULT_RECT_HEIGHT_M: Final[float] = 2.0       # meters (half-height for rect_brush)

# ── Pointcept defaults ────────────────────────────────────────────────
DEFAULT_BATCH_SIZE: Final[int] = 1
DEFAULT_CONFIDENCE_THRESHOLD: Final[float] = 0.5

# ── ASPRS class colours (RGB, 0-1 range for Open3D) ───────────────────
# Key: ASPRS classification code
# https://www.asprs.org/wp-content/uploads/2019/07/LAS_1_4_r15.pdf
ASPRS_CLASS_COLORS: Final[Dict[int, Tuple[float, float, float]]] = {
    0:  (0.5, 0.5, 0.5),      # Created, Never Classified  → grey
    1:  (0.8, 0.8, 0.8),      # Unclassified               → light grey
    2:  (0.55, 0.27, 0.07),   # Ground                      → brown
    3:  (0.0, 0.6, 0.0),      # Low Vegetation              → dark green
    4:  (0.0, 0.8, 0.0),      # Medium Vegetation           → green
    5:  (0.2, 1.0, 0.2),      # High Vegetation             → bright green
    6:  (0.8, 0.2, 0.2),      # Building                    → red
    7:  (0.3, 0.3, 0.3),      # Low Point (noise)           → dark grey
    8:  (0.9, 0.9, 0.0),      # Model Key/Reserved          → yellow
    9:  (0.0, 0.4, 0.8),      # Water                       → blue
    10: (0.6, 0.6, 0.6),      # Rail                        → mid grey
    11: (0.6, 0.6, 0.6),      # Road Surface                → mid grey
    12: (0.7, 0.3, 0.0),      # Overlap/Reserved            → orange
    13: (1.0, 1.0, 1.0),      # Wire – Guard (Shield)       → white
    14: (0.5, 0.5, 0.5),      # Wire – Conductor (Phase)    → grey
    15: (0.9, 0.5, 0.9),      # Transmission Tower          → pink
    16: (0.7, 0.7, 0.7),      # Wire-Structure Connector    → silver
    17: (0.3, 0.7, 0.7),      # Bridge Deck                 → teal
    18: (0.9, 0.1, 0.1),      # High Noise                  → strong red
}

# Default colour for unknown classes
FALLBACK_CLASS_COLOR: Final[Tuple[float, float, float]] = (0.0, 0.0, 0.0)

# ── ASPRS class labels ────────────────────────────────────────────────
ASPRS_CLASS_NAMES: Final[Dict[int, str]] = {
    0:  "Created, Never Classified",
    1:  "Unclassified",
    2:  "Ground",
    3:  "Low Vegetation",
    4:  "Medium Vegetation",
    5:  "High Vegetation",
    6:  "Building",
    7:  "Low Point (Noise)",
    8:  "Model Key/Reserved",
    9:  "Water",
    10: "Rail",
    11: "Road Surface",
    12: "Overlap/Reserved",
    13: "Wire – Guard (Shield)",
    14: "Wire – Conductor (Phase)",
    15: "Transmission Tower",
    16: "Wire-Structure Connector",
    17: "Bridge Deck",
    18: "High Noise",
}

# ── Tile status constants ─────────────────────────────────────────────
class TileStatus:
    """Enumeration of tile processing statuses."""
    IMPORTED: Final[str] = "IMPORTED"
    FILTERED: Final[str] = "FILTERED"
    CLASSIFIED: Final[str] = "CLASSIFIED"
    GROUND: Final[str] = "GROUND"
    BATHY: Final[str] = "BATHY"
    EDITED: Final[str] = "EDITED"
    NOISE: Final[str] = "NOISE"
    ERROR: Final[str] = "ERROR"

    ALL: Final[Tuple[str, ...]] = (IMPORTED, FILTERED, CLASSIFIED, GROUND, BATHY, EDITED, NOISE, ERROR)


class QCStatus:
    """Enumeration of manual QC review statuses."""
    QC_PASSED: Final[str] = "QC_PASSED"
    IN_REVIEW: Final[str] = "IN_REVIEW"
    NEEDS_REWORK: Final[str] = "NEEDS_REWORK"

    ALL: Final[Tuple[str, ...]] = (QC_PASSED, IN_REVIEW, NEEDS_REWORK)

    LABELS: Final[Dict[str, str]] = {
        QC_PASSED: "QC Passed",
        IN_REVIEW: "In Review",
        NEEDS_REWORK: "Needs Rework",
    }

# ── Project directory layout ──────────────────────────────────────────
PROJECT_SUBDIRS: Final[Tuple[str, ...]] = ("tiles", "dtm")
PROJECT_FILES: Final[Tuple[str, ...]] = ("project.json", "filter_settings.json", "tile_database.sqlite")


def setup_logging(log_path: str | Path | None = None, level: int = logging.DEBUG) -> logging.Logger:
    """
    Configure the root logger for LiDAR Workbench.

    Args:
        log_path: Optional file path for log output. If ``None``, logs
                  are written to stderr only.
        level:   Logging level (default: ``logging.DEBUG``).

    Returns:
        The configured root logger.
    """
    logger = logging.getLogger("lidar_workbench")
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)

    # File handler (optional)
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def get_class_color(classification: int) -> Tuple[float, float, float]:
    """
    Return the RGB colour for an ASPRS classification code.

    Args:
        classification: Integer classification code (0–18, 1-based per LAS spec).

    Returns:
        RGB tuple with values in [0.0, 1.0].
    """
    return ASPRS_CLASS_COLORS.get(classification, FALLBACK_CLASS_COLOR)


def get_class_name(classification: int) -> str:
    """
    Return the human-readable name for an ASPRS classification code.

    Args:
        classification: Integer classification code.

    Returns:
        Class name string, or ``"Unknown (<code>)"`` for unrecognised codes.
    """
    return ASPRS_CLASS_NAMES.get(classification, f"Unknown ({classification})")


# ── Persistent User Settings Helpers ──────────────────────────────────────────

_LEGACY_SETTINGS_FILE = Path(".settings.json")


def load_all_settings() -> Dict[str, Any]:
    """Load all settings from permanent user storage, falling back to legacy file."""
    target_file = USER_SETTINGS_FILE
    if not target_file.is_file() and _LEGACY_SETTINGS_FILE.is_file():
        try:
            with open(_LEGACY_SETTINGS_FILE, "r") as f:
                legacy = json.load(f)
                if isinstance(legacy, dict):
                    return legacy
        except Exception:
            pass

    if target_file.is_file():
        try:
            with open(target_file, "r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception as exc:
            logger.warning("Could not read user settings from %s: %s", target_file, exc)
    return {}


def save_all_settings(data: Dict[str, Any]) -> None:
    """Save all settings permanently to USER_SETTINGS_FILE."""
    try:
        USER_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(USER_SETTINGS_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as exc:
        logger.warning("Could not save settings to %s: %s", USER_SETTINGS_FILE, exc)


def load_general_settings() -> dict:
    """Load general application preferences, falling back to defaults."""
    all_settings = load_all_settings()
    defaults = {
        "filter_workers": DEFAULT_FILTER_WORKERS,
        "classify_workers": DEFAULT_CLASSIFY_WORKERS,
        "bathy_workers": DEFAULT_BATHY_WORKERS,
        "ground_workers": DEFAULT_GROUND_WORKERS,
        "brush_radius": DEFAULT_BRUSH_RADIUS_M,
        "rect_width": DEFAULT_RECT_WIDTH_M,
        "rect_height": DEFAULT_RECT_HEIGHT_M,
        "shared_storage_root": "",
        "temp_dir": "",
    }
    saved_gen = all_settings.get("general", {})
    if not saved_gen and any(k in all_settings for k in defaults):
        saved_gen = all_settings
    defaults.update({k: v for k, v in saved_gen.items() if k in defaults})
    return defaults


def get_temp_dir() -> Path:
    """Return the configured local temporary staging directory, falling back to system temp."""
    import tempfile
    custom = str(load_general_settings().get("temp_dir", "") or "").strip()
    if custom:
        try:
            p = Path(custom)
            p.mkdir(parents=True, exist_ok=True)
            if p.is_dir():
                return p
        except Exception as exc:
            logger.warning("Configured temp_dir '%s' is unavailable (%s); falling back to system temp", custom, exc)
    return Path(tempfile.gettempdir())


def save_general_settings(settings: dict) -> None:
    """Persist general settings section."""
    all_settings = load_all_settings()
    all_settings["general"] = settings
    save_all_settings(all_settings)


def load_pointcept_settings() -> dict:
    """Load AI / Pointcept model paths and inference defaults."""
    all_settings = load_all_settings()
    defaults = {
        "pointcept_path": DEFAULT_POINTCEPT_PATH,
        "model_path": DEFAULT_MODEL_PATH,
        "config_path": DEFAULT_CONFIG_PATH,
        "python_exe": sys.executable,
        "voxel_size": 0.15,
        "smoothing": True,
    }
    saved_pc = all_settings.get("pointcept", {})
    # Legacy fallback: .pointcept_settings.json in cwd
    if not saved_pc and Path(".pointcept_settings.json").is_file():
        try:
            with open(".pointcept_settings.json", "r") as f:
                saved_pc = json.load(f)
        except Exception:
            pass

    for k, v in saved_pc.items():
        if v:
            # If path does not exist on this machine, fall back to local auto-resolved default
            if k in ("pointcept_path", "model_path", "config_path", "python_exe"):
                if not Path(str(v)).exists():
                    continue
            defaults[k] = v

    # Auto-migrate legacy 4ch/8cls ptv3_dales.py saved config when using the bundled v3.0 7ch/7cls model
    if (
        Path(str(defaults["config_path"])).name == "ptv3_dales.py"
        and Path(str(defaults["model_path"])).name == "model_best.pth"
    ):
        defaults["config_path"] = DEFAULT_CONFIG_PATH
    return defaults


def save_pointcept_settings(settings: dict) -> None:
    """Persist AI / Pointcept model paths and inference defaults."""
    all_settings = load_all_settings()
    all_settings["pointcept"] = settings
    save_all_settings(all_settings)

