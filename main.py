#!/usr/bin/env python3
"""
LiDAR Workbench — Application Entry Point.

Usage::

    python -m lidar_workbench.main
    # or
    python lidar_workbench/main.py

If a project path is given as the first argument, it will be opened
automatically on startup.
"""

from __future__ import annotations

import argparse
import logging
import sys
import os
# Prevent Windows OpenBLAS/MKL threadpool 0xc0000005 access violations when NumPy/SciPy
# are called concurrently from ThreadPoolExecutor workers (we parallelize at the tile level).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
if "__EGL_VENDOR_LIBRARY_DIRS" not in os.environ and "EGL_VENDOR_LIBRARY_DIRS" not in os.environ:
    for _egl_dir in ("/usr/lib/x86_64-linux-gnu/GL/glvnd/egl_vendor.d", "/usr/share/glvnd/egl_vendor.d"):
        if os.path.isdir(_egl_dir):
            os.environ["__EGL_VENDOR_LIBRARY_DIRS"] = _egl_dir
            break

from PySide6.QtWidgets import QApplication

# Allow running directly (python main.py) as well as via -m, multiprocessing spawn, or frozen PyInstaller
if not __package__:
    import os as _os
    import types as _types

    _base = getattr(sys, "_MEIPASS", _os.path.dirname(_os.path.abspath(__file__)))
    _pkg_dir = _base
    if _base not in sys.path:
        sys.path.insert(0, _base)
    if "lidar_workbench" not in sys.modules:
        _mod = _types.ModuleType("lidar_workbench")
        _mod.__path__ = [_pkg_dir]
        _mod.__file__ = _os.path.join(_pkg_dir, "__init__.py")
        _mod.__package__ = "lidar_workbench"
        sys.modules["lidar_workbench"] = _mod
    __package__ = "lidar_workbench"

from .config import APP_NAME, APP_ORG, APP_VERSION, setup_logging, _resolve_bundled_path
from .database import Database
from .project_manager import ProjectManager
from .tile_manager import TileManager
from .gui.main_window import MainWindow


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{APP_NAME} — Interactive LiDAR Point Cloud Workbench"
    )
    parser.add_argument(
        "project",
        nargs="?",
        help="Path to an existing project directory to open on startup.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Write log output to this file (default: stderr only).",
    )
    return parser.parse_args(argv[1:])


def main() -> int:
    """
    Initialise the application, wire components, and start the event loop.

    Returns:
        Exit code (0 on success).
    """
    import multiprocessing
    multiprocessing.freeze_support()

    if len(sys.argv) > 1 and sys.argv[1] == "--exec":
        exec(sys.argv[2])
        return 0
    # Check if invoked for background Pointcept prediction (e.g. from frozen exe)
    if len(sys.argv) > 1 and ("prediction.py" in sys.argv[1] or sys.argv[1] == "--prediction"):
        pointcept_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Pointcept")
        if pointcept_dir not in sys.path:
            sys.path.insert(0, pointcept_dir)
        from Pointcept.prediction import main as pred_main
        sys.argv.pop(1)
        pred_main()
        return 0
    args = _parse_args(sys.argv)

    # Logging
    logger = setup_logging(args.log_file, level=logging.DEBUG)
    logger.info("LiDAR Workbench %s starting", APP_VERSION)

    # Qt application (high-DPI is automatic in Qt 6)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_ORG)
    try:
        from .gui.ui_state import install_global_ui_state_persistence
        install_global_ui_state_persistence(app)
    except Exception as exc:
        logger.debug("Could not install UI state persistence: %s", exc)
    icon_path = _resolve_bundled_path("gui/assets/app_icon.png")
    if os.path.isfile(icon_path):
        from PySide6.QtGui import QIcon
        app.setWindowIcon(QIcon(icon_path))

    # ── Initialize Open3D GUI (must happen once after QApplication exists) ──
    try:
        import open3d.visualization.gui as o3d_gui
        o3d_gui.Application.instance.initialize()
        logger.info("Open3D GUI initialised")
    except Exception as exc:
        logger.warning("Open3D GUI not available: %s", exc)

    # Core components (project manager and DB are created, but a project
    # may not be open yet).
    pm = ProjectManager()

    # Attempt to open project from command-line argument
    if args.project:
        try:
            pm.open(args.project)
            logger.info("Opened project from CLI: %s", args.project)
        except Exception as exc:
            logger.error("Failed to open project '%s': %s", args.project, exc)
            print(f"Error: Could not open project '{args.project}': {exc}", file=sys.stderr)
            # Continue without a project — user can create/open via GUI

    # Database and tile manager
    if pm.is_open and pm.db is not None:
        db = pm.db
    else:
        # Use an in-memory database when no project is open
        db = Database(":memory:")
        db.initialize()

    tm = TileManager(pm, db)

    # Main window
    window = MainWindow(pm, tm, db)
    window.show()

    # Run
    exit_code = app.exec()

    # ── Cleanup (order matters: Qt widgets & renderers before Open3D finalisation) ──
    try:
        window.close()
        if hasattr(window, "_multi_view") and window._multi_view is not None:
            window._multi_view.cleanup()
        del window
    except Exception:
        pass

    try:
        app.processEvents()
    except Exception:
        pass

    try:
        from .gui._renderer import cleanup_shared_renderer
        cleanup_shared_renderer()
    except Exception:
        pass

    try:
        import open3d.visualization.gui as o3d_gui
        o3d_gui.Application.instance.quit()
        logger.debug("Open3D Application quit")
    except Exception:
        pass

    # Project cleanup
    if pm.is_open:
        pm.close()
    logger.info("LiDAR Workbench shutting down (code %d)", exit_code)

    # Use os._exit to prevent C++ static destructor race conditions in shared libraries
    os._exit(exit_code)


if __name__ == "__main__":
    sys.exit(main())
