"""
LiDAR Workbench — Pointcept Integration Worker.

Runs Pointcept inference in a background QThread via subprocess,
communicating progress and results back to the GUI through Qt signals.

Calls the bundled ``Pointcept/prediction.py`` entry point which handles
LAS file loading, density normalisation, block-wise prediction, and
ASPRS class remapping.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QThread, Signal

from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONFIG_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_POINTCEPT_PATH,
    TileStatus,
)
from .database import Database
from .tile_manager import TileManager

logger = logging.getLogger("lidar_workbench.pointcept_worker")


class PointceptWorker(QThread):
    """
    Background worker that invokes Pointcept inference on selected tiles.

    The worker calls the bundled ``Pointcept/prediction.py`` script,
    which handles:

        - LAS loading & intensity normalisation
        - Density normalisation (voxel downsampling)
        - Block-wise model inference
        - ASPRS class remapping
        - Saving predictions to a ``predictions/`` subdirectory

    Intensity scale is computed as the 97th percentile of all
    intensities across the selected tiles for robust normalisation.

    Signals:
        progress(tile_id, step_msg, pct):
            Emitted during processing.
        tile_done(tile_id):
            Emitted when a single tile finishes successfully.
        tile_error(tile_id, error_msg):
            Emitted when a tile fails.
        all_done(tile_ids):
            Emitted when all tiles have been processed.
    """

    progress = Signal(str, str, float)
    tile_done = Signal(str)
    tile_error = Signal(str, str)
    all_done = Signal(list)

    def __init__(
        self,
        tile_manager: TileManager,
        database: Database,
        tile_ids: List[str],
        pointcept_path: str = DEFAULT_POINTCEPT_PATH,
        model_path: str = DEFAULT_MODEL_PATH,
        config_path: str = DEFAULT_CONFIG_PATH,
        python_exe: Optional[str] = None,
        voxel_size: float = 0.15,
        smoothing: str = "yes",
        min_confidence: float = 0.0,
        parent: Optional[QThread] = None,
    ) -> None:
        """
        Args:
            tile_manager:   :class:`TileManager` for accessing tile data.
            database:       :class:`Database` for status updates.
            tile_ids:       List of tile IDs to classify.
            pointcept_path: Path to the bundled Pointcept directory.
            model_path:     Path to the trained model checkpoint (.pth).
            config_path:    Path to the model config (.py).
            python_exe:     Python interpreter (default: ``sys.executable``).
            voxel_size:     Voxel size for density normalisation (meters).
            smoothing:      Enable k-NN smoothing (``"yes"`` / ``"no"``).
        """
        super().__init__(parent)
        self._tm = tile_manager
        self._db = database
        self._tile_ids = tile_ids
        self._pointcept_path = Path(pointcept_path).resolve()
        self._model_path = Path(model_path).resolve()
        self._config_path_rel = config_path  # relative to pointcept_path
        self._python_exe = python_exe or sys.executable
        self._voxel_size = voxel_size
        self._smoothing = smoothing
        self._min_confidence = max(0.0, min(0.99, float(min_confidence)))
        self._cancelled = False
        self._workers = 1  # set by caller via configure or direct set

    def cancel(self) -> None:
        """Request cancellation.  The worker stops after the current tile."""
        self._cancelled = True
        logger.info("Cancellation requested for PointceptWorker")

    # ── main loop ─────────────────────────────────────────────────

    def run(self) -> None:
        """Execute the classification pipeline (runs in the worker thread)."""
        import time as _time
        total = len(self._tile_ids)
        completed: List[str] = []
        completed_lock = None

        # Generate a batch ID for this processing run
        batch_id = f"pointcept_{_time.strftime('%Y%m%d_%H%M%S')}"

        # Validate prerequisites
        if not self._model_path.is_file():
            self.tile_error.emit("__all__", f"Model not found: {self._model_path}")
            self.all_done.emit([])
            return

        tiles_dir = self._tm._pm.tiles_dir  # type: ignore[attr-defined]
        if tiles_dir is None:
            self.tile_error.emit("__all__", "Project tiles directory not available")
            self.all_done.emit([])
            return

        # Compute 97th percentile intensity across all selected tiles
        intensity_scale = self._compute_intensity_scale(tiles_dir)

        from threading import Lock
        from queue import Queue, Empty
        import json as _json
        import time as _time2

        completed_lock = Lock()
        tile_queue: Queue = Queue()
        for tid in self._tile_ids:
            tile_queue.put(tid)

        # Resolve config path once
        config_p = Path(self._config_path_rel)
        if config_p.is_file():
            config_full = config_p.resolve()
        elif (self._pointcept_path / config_p).is_file():
            config_full = (self._pointcept_path / config_p).resolve()
        elif (self._pointcept_path / "configs" / config_p).is_file():
            config_full = (self._pointcept_path / "configs" / config_p).resolve()
        else:
            config_full = (self._pointcept_path / self._config_path_rel).resolve()
        if not config_full.is_file():
            raise FileNotFoundError(f"Config file not found: {config_full}")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(self._pointcept_path) + os.pathsep + env.get("PYTHONPATH", "")

        def worker_loop() -> None:
            """Keep ONE persistent prediction.py subprocess alive per worker (no per-tile model reload)."""
            cmd = [
                self._python_exe,
                "-u",
                str(self._pointcept_path / "prediction.py"),
                "--worker_stdin",
                "--model_path", str(self._model_path),
                "--config_file", str(config_full),
                "--noise_filter", "no",
                "--smoothing", self._smoothing,
                "--voxel_size", str(self._voxel_size),
                "--intensity_scale", str(intensity_scale),
                "--min_confidence", str(self._min_confidence),
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=str(self._pointcept_path),
                env=env,
            )
            try:
                # Wait for model load (__READY__)
                ready = False
                for line in proc.stdout:
                    if "__READY__" in line:
                        ready = True
                        break
                if not ready:
                    err_txt = proc.stderr.read()[-800:] if proc.stderr else "Worker failed to start"
                    raise RuntimeError(f"Pointcept persistent worker failed to start:\n{err_txt}")

                while not self._cancelled:
                    try:
                        tile_id = tile_queue.get_nowait()
                    except Empty:
                        break
                    t0 = _time2.perf_counter()
                    try:
                        tile_info = self._db.get_tile(tile_id)
                        if tile_info is None:
                            raise ValueError(f"Tile {tile_id} not found in database")
                        las_path = tiles_dir / tile_info["filename"]
                        if not las_path.is_file():
                            raise FileNotFoundError(f"LAS file not found: {las_path}")

                        job = {
                            "las_path": str(las_path.resolve()),
                            "out_path": str(las_path.resolve()),
                            "intensity_scale": intensity_scale,
                            "voxel_size": self._voxel_size,
                            "smoothing": self._smoothing,
                        }
                        proc.stdin.write(_json.dumps(job) + "\n")
                        proc.stdin.flush()

                        res_obj = None
                        for line in proc.stdout:
                            s = line.strip()
                            if s.startswith("__RESULT__:"):
                                res_obj = _json.loads(s[len("__RESULT__:"):])
                                break
                        if not res_obj or not res_obj.get("ok"):
                            err_msg = (res_obj or {}).get("error") or (proc.stderr.read()[-600:] if proc.stderr else "Unknown error")
                            raise RuntimeError(err_msg)

                        self._tm.clear_cache()
                        duration = _time2.perf_counter() - t0
                        with self._db.connect() as conn:
                            self._db.update_status(conn, tile_id, TileStatus.CLASSIFIED)
                            pt_count = tile_info.get("point_count")
                            self._db.record_processing_time(
                                conn, tile_id, "pointcept",
                                duration_seconds=duration,
                                point_count=pt_count,
                                params={
                                    "model": str(self._model_path),
                                    "voxel_size": self._voxel_size,
                                    "smoothing": self._smoothing,
                                    "intensity_scale": intensity_scale,
                                },
                                batch_id=batch_id,
                            )
                        self.tile_done.emit(tile_id)
                        with completed_lock:
                            completed.append(tile_id)
                            n_done = len(completed)
                        self.progress.emit(
                            tile_id,
                            f"Done: {tile_id} ({n_done}/{total})",
                            n_done / total * 100.0,
                        )
                    except Exception as exc:
                        logger.exception("Classification failed for %s", tile_id)
                        self.tile_error.emit(tile_id, str(exc))
                        with self._db.connect() as conn:
                            self._db.update_status(conn, tile_id, TileStatus.ERROR)
            finally:
                try:
                    if proc.stdin:
                        proc.stdin.write(_json.dumps({"cmd": "quit"}) + "\n")
                        proc.stdin.flush()
                        proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()

        from concurrent.futures import ThreadPoolExecutor, as_completed
        workers = min(self._workers, total)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(worker_loop) for _ in range(workers)]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as exc:
                    logger.exception("Pointcept persistent worker crashed: %s", exc)

        self.all_done.emit(completed)

    # ── intensity scale ────────────────────────────────────────────

    def _compute_intensity_scale(self, tiles_dir: Path) -> float:
        """
        Compute the exact 97th percentile intensity across all selected tiles using
        a streaming 65536-bin uint16 histogram (512 KB RAM instead of GBs).

        When a project mixes Topo (IR) and Bathy (green) flightlines, Bathy points
        are excluded from the intensity histogram so high-reflectance green-laser
        returns do not inflate the scale and squash Topo intensities.  Falls back
        to all points if no Topo points are present.
        """
        logger.info("Computing 97th-percentile intensity across %d tile(s)…",
                     len(self._tile_ids))
        hist_topo = np.zeros(65536, dtype=np.int64)
        total_topo = 0
        hist_all = np.zeros(65536, dtype=np.int64)
        total_all = 0
        n_tiles_ok = 0

        import json as _json
        import laspy
        for tile_id in self._tile_ids:
            tile_info = self._db.get_tile(tile_id)
            if tile_info is None:
                continue
            las_path = tiles_dir / tile_info["filename"]
            if not las_path.is_file():
                continue

            # Identify bathy flightline IDs for this tile from DB metadata
            bathy_sids = set()
            fl_raw = tile_info.get("flightline_sensor_types")
            if fl_raw:
                try:
                    fl_map = _json.loads(fl_raw) if isinstance(fl_raw, str) else fl_raw
                    if isinstance(fl_map, dict):
                        for k, v in fl_map.items():
                            if "bathy" in str(v).lower():
                                bathy_sids.add(int(k))
                except Exception:
                    pass
            tile_is_pure_bathy = (str(tile_info.get("sensor_type", "")).lower() == "bathy") and not fl_raw
            bathy_arr = np.array(sorted(bathy_sids), dtype=np.uint16) if bathy_sids else None

            try:
                with laspy.open(las_path) as reader:
                    for chunk in reader.chunk_iterator(1_000_000):
                        inten = np.asarray(chunk.intensity, dtype=np.uint16)
                        if not len(inten):
                            continue
                        hist_all += np.bincount(inten, minlength=65536)
                        total_all += len(inten)
                        if tile_is_pure_bathy:
                            continue
                        if bathy_arr is not None and hasattr(chunk, "point_source_id"):
                            ps = np.asarray(chunk.point_source_id, dtype=np.uint16)
                            topo_inten = inten[~np.isin(ps, bathy_arr)]
                            if len(topo_inten):
                                hist_topo += np.bincount(topo_inten, minlength=65536)
                                total_topo += len(topo_inten)
                        else:
                            hist_topo += np.bincount(inten, minlength=65536)
                            total_topo += len(inten)
                n_tiles_ok += 1
            except Exception as exc:
                logger.warning("Could not read intensities from %s: %s", las_path, exc)

        use_topo = total_topo > 0
        hist = hist_topo if use_topo else hist_all
        total_pts = total_topo if use_topo else total_all

        if total_pts == 0:
            logger.warning("No intensity data found — using default 65535.0")
            return 65535.0

        cdf = np.cumsum(hist)
        target = int(np.ceil(0.97 * total_pts))
        p97 = float(np.searchsorted(cdf, target))
        nz = np.flatnonzero(hist)
        logger.info(
            "Intensity scale (97th pctl, %s): %.1f  (min=%d, max=%d, n=%d tiles, %d pts)",
            "topo-only" if use_topo and total_topo < total_all else "all",
            p97, int(nz[0]), int(nz[-1]), n_tiles_ok, total_pts,
        )
        return max(p97, 1.0)  # never zero

    # ── single-tile classification ─────────────────────────────────

    def _classify_tile(
        self, tile_id: str, tiles_dir: Path, intensity_scale: float
    ) -> None:
        """
        Run Pointcept prediction on a single tile.

        Because ``prediction.py`` processes **all** LAS files in the
        given folder, we create a temporary directory containing just
        the target tile, run inference there, and copy the result back.

        Calls ``Pointcept/prediction.py`` with:

            --folder         → temporary directory (single tile)
            --model_path     → model checkpoint
            --config_file    → model config
            --noise_filter   → "no" (headless, no GUI pop-up)
            --intensity_scale→ 97th-percentile intensity
            --voxel_size     → voxel size for density normalisation
            --smoothing      → "yes" (k-NN smoothing)
        """
        import tempfile

        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            raise ValueError(f"Tile {tile_id} not found in database")

        las_path = tiles_dir / tile_info["filename"]
        if not las_path.is_file():
            raise FileNotFoundError(f"LAS file not found: {las_path}")

        # Resolve config path (may be absolute or relative to Pointcept root)
        config_p = Path(self._config_path_rel)
        if config_p.is_file():
            config_full = config_p.resolve()
        elif (self._pointcept_path / config_p).is_file():
            config_full = (self._pointcept_path / config_p).resolve()
        elif (self._pointcept_path / "configs" / config_p).is_file():
            config_full = (self._pointcept_path / "configs" / config_p).resolve()
        else:
            config_full = (self._pointcept_path / self._config_path_rel).resolve()
        if not config_full.is_file():
            raise FileNotFoundError(f"Config file not found: {config_full}")

        env = os.environ.copy()
        env["PYTHONPATH"] = (
            str(self._pointcept_path)
            + os.pathsep
            + env.get("PYTHONPATH", "")
        )

        # Create a temp directory with just this tile
        with tempfile.TemporaryDirectory(prefix="pointcept_work_") as work_dir:
            work_path = Path(work_dir)
            # Symlink the LAS file into the work dir
            dest = work_path / las_path.name
            try:
                dest.symlink_to(las_path.resolve())
            except OSError:
                try:
                    os.link(str(las_path.resolve()), str(dest))
                except OSError:
                    shutil.copyfile(str(las_path.resolve()), str(dest))

            cmd = [
                self._python_exe,
                str(self._pointcept_path / "prediction.py"),
                "--folder", str(work_path),
                "--model_path", str(self._model_path),
                "--config_file", str(config_full),
                "--noise_filter", "no",
                "--smoothing", self._smoothing,
                "--voxel_size", str(self._voxel_size),
                "--intensity_scale", str(intensity_scale),
                "--min_confidence", str(self._min_confidence),
            ]

            logger.debug("Pointcept command: %s", " ".join(str(x) for x in cmd))

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    cwd=str(work_path),
                    env=env,
                    timeout=7200,  # 2 hours max per tile
                )
            except subprocess.TimeoutExpired:
                raise RuntimeError(
                    f"Pointcept inference timed out for tile {tile_id} (>2 hours)"
                )

            if result.returncode != 0:
                stderr_tail = (
                    result.stderr[-600:]
                    if len(result.stderr) > 600
                    else result.stderr
                )
                raise RuntimeError(
                    f"Pointcept exited with code {result.returncode}:\n{stderr_tail}"
                )

            # Log stdout tail for debugging
            stdout_tail = (
                result.stdout[-400:]
                if len(result.stdout) > 400
                else result.stdout
            )
            logger.debug("Pointcept stdout (tail): %s", stdout_tail)

            # prediction.py writes output to <folder>/predictions/<filename>
            predicted_file = work_path / "predictions" / las_path.name
            if predicted_file.is_file():
                # Replace the original LAS with the classified version
                backup = las_path.with_suffix(las_path.suffix + ".bak")
                try:
                    shutil.move(str(las_path), str(backup))
                except OSError:
                    pass  # may already exist
                shutil.move(str(predicted_file), str(las_path))
                logger.debug("Replaced %s with classified version", las_path)

        # Refresh tile cache
        self._tm.clear_cache()
