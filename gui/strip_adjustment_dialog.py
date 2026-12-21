"""
LiDAR Strip Adjustment Dialog (StripAdj).

Provides a comprehensive GUI for flightline/strip alignment:
- Auto-detects strips (point_source_id) across project tiles.
- Trajectory matching (auto-matches OPALS / Riegl / ASCII trajectories by timestamp).
- 3-Step adjustment execution:
    * Step 1: Bulk XYZ translation.
    * Step 2: Boresight angles (Roll, Pitch, Yaw).
    * Step 3: Dynamic trajectory drift (smooth spline).
- Before/after RMSE diagnostics and application to project tiles.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..strip_adjustment import (
    StripAdjustmentSolver,
    StripCorrection,
    TieSurface,
    Trajectory,
    apply_strip_corrections,
    extract_tie_planes,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Background Worker Thread
# ═══════════════════════════════════════════════════════════════════════

class _StripAdjustmentWorker(QThread):
    """Worker thread for non-blocking overlap extraction across tiles and 3-step solving."""

    progress = Signal(str, float)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        strip_ids: Sequence[int],
        trajectories: Dict[int, Trajectory],
        step1_enabled: bool,
        step2_enabled: bool,
        step3_enabled: bool,
        step4_enabled: bool = False,
        ref_strip_id: Optional[int] = None,
        time_knot_interval: float = 10.0,
        spatial_smoothing: float = 2.0,
        tile_manager=None,
        tile_ids: Optional[Sequence[str]] = None,
        strip_data_map: Optional[Dict[int, dict]] = None,
        strip_meta: Optional[Dict[int, dict]] = None,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self.strip_ids = sorted(list(strip_ids))
        self.trajectories = trajectories
        self.step1_enabled = step1_enabled
        self.step2_enabled = step2_enabled
        self.step3_enabled = step3_enabled
        self.step4_enabled = step4_enabled
        self.ref_strip_id = ref_strip_id
        self.time_knot_interval = time_knot_interval
        self.spatial_smoothing = spatial_smoothing
        self.tile_manager = tile_manager
        self.tile_ids = list(tile_ids) if tile_ids else []
        self.strip_data_map = strip_data_map
        self.strip_meta = strip_meta or {}
        self._is_cancelled = False

    def request_cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            n_strips = len(self.strip_ids)
            if n_strips < 2:
                self.error.emit("At least two strips are required for strip adjustment.")
                return

            # Determine reference datum:
            # - If user picked a specific fixed reference strip, honor it.
            # - For multi-strip surveys (>=4 strips) with Auto datum, use Zero-Mean Network Datum (None)
            #   to eliminate corridor chain drift and keep unobserved strips aligned.
            if self.ref_strip_id is not None and self.ref_strip_id in self.strip_ids:
                ref_id = self.ref_strip_id
            elif n_strips >= 4:
                ref_id = None
            elif self.strip_meta:
                pts_counts = {sid: self.strip_meta.get(sid, {}).get("count", 0) for sid in self.strip_ids}
                ref_id = max(pts_counts, key=pts_counts.get)
            elif self.strip_data_map:
                pts_counts = {sid: len(self.strip_data_map[sid]["x"]) for sid in self.strip_ids}
                ref_id = max(pts_counts, key=pts_counts.get)
            else:
                ref_id = self.strip_ids[0]

            self.progress.emit("Extracting planar tie-surfaces across project tiles…", 5.0)

            all_tie_surfaces: List[TieSurface] = []

            # ── Mode A: Tile-native parallel extraction across disk tiles ──
            if self.tile_manager is not None and len(self.tile_ids) > 0:
                from concurrent.futures import ThreadPoolExecutor, as_completed
                import laspy

                # On very large projects (>160 tiles), stride evenly across the survey
                # (we cap total tie-surfaces at 8,000 anyway -> 160 * 50 = 8,000 full coverage)
                scan_tids = list(self.tile_ids)
                if len(scan_tids) > 160:
                    step_t = max(1, len(scan_tids) // 160)
                    scan_tids = scan_tids[::step_t][:160]
                n_tiles = len(scan_tids)
                strip_set = set(self.strip_ids)

                def _extract_tile_ties(tid: str) -> List[TieSurface]:
                    if self._is_cancelled:
                        return []
                    tile_path = self.tile_manager.tile_las_path(tid)
                    if not tile_path or not os.path.exists(tile_path):
                        return []
                    # If original .bak exists from a previous Apply, always calculate from .bak
                    # so Calculation and Apply use the exact same pre-adjustment coordinates!
                    bak_path = str(tile_path) + ".bak"
                    src_path = bak_path if os.path.isfile(bak_path) else str(tile_path)
                    try:
                        las = laspy.read(src_path)
                    except Exception:
                        return []
                    if len(las.x) == 0 or not hasattr(las, "point_source_id"):
                        return []
                    psids = np.asarray(las.point_source_id)
                    unique_in_tile = np.unique(psids)
                    present = [int(sid) for sid in unique_in_tile if int(sid) in strip_set]
                    if len(present) < 2:
                        return []
                    present.sort()

                    xs = np.asarray(las.x, dtype=np.float64)
                    ys = np.asarray(las.y, dtype=np.float64)
                    zs = np.asarray(las.z, dtype=np.float64)
                    ts = np.asarray(las.gps_time, dtype=np.float64) if hasattr(las, "gps_time") else np.zeros_like(zs)

                    # Hard-surface pre-filter for sub-cm tie-planes (beats rigid RIEGL calibration):
                    # 1. Exclude noise (7, 18), vegetation (3, 4, 5), and water/bathy (9, 40, 41, 42)
                    # 2. Prefer single-return points (number_of_returns == 1) to eliminate tree canopy
                    #    and water-column returns even on unclassified tiles.
                    hard_mask = np.ones(len(zs), dtype=bool)
                    if hasattr(las, "classification"):
                        cls = np.asarray(las.classification, dtype=np.uint8)
                        hard_mask &= ~np.isin(cls, [3, 4, 5, 7, 9, 18, 40, 41, 42])
                    if hasattr(las, "number_of_returns"):
                        num_ret = np.asarray(las.number_of_returns, dtype=np.uint8)
                        single_ret = (num_ret == 1)
                        # Only apply single-return gate when single returns exist (guards synthetic/stripped LAS)
                        if np.any(single_ret):
                            hard_mask &= single_ret

                    from scipy.spatial import cKDTree

                    tile_subsets = {}
                    tile_trees = {}
                    for sid in present:
                        mask = (psids == sid) & hard_mask
                        if int(np.count_nonzero(mask)) < 15:
                            continue
                        sx, sy, sz, st = xs[mask], ys[mask], zs[mask], ts[mask]
                        tile_subsets[sid] = {"x": sx, "y": sy, "z": sz, "gps_time": st}
                        tile_trees[sid] = cKDTree(np.column_stack((sx, sy)))

                    valid_sids = [sid for sid in present if sid in tile_subsets]
                    # Degree-balanced cyclic + half-ring pairing: guarantees EVERY strip in the tile
                    # (including high-numbered Bathy strips) gets balanced Topo & Bathy observations
                    # while keeping per-tile runtime fast.
                    n_v = len(valid_sids)
                    pairs_set = set()
                    if n_v <= 6:
                        for i in range(n_v):
                            for j in range(i + 1, n_v):
                                pairs_set.add((valid_sids[i], valid_sids[j]))
                    else:
                        for i in range(n_v):
                            for off in (1, max(1, n_v // 2)):
                                j = (i + off) % n_v
                                if i != j:
                                    a, b = (valid_sids[i], valid_sids[j]) if valid_sids[i] < valid_sids[j] else (valid_sids[j], valid_sids[i])
                                    pairs_set.add((a, b))
                    out_ties: List[TieSurface] = []
                    for s1, s2 in sorted(pairs_set):
                        ties = extract_tie_planes(
                            tile_subsets[s1], tile_subsets[s2], s1, s2,
                            patch_radius=1.2, min_patch_pts=12,
                            max_roughness=0.025, max_samples=10,
                            tree_a=tile_trees[s1], tree_b=tile_trees[s2],
                            min_normal_z=0.70, max_residual=0.12,
                        )
                        if ties:
                            out_ties.extend(ties[:6])
                    return out_ties

                n_workers = min(6, max(1, os.cpu_count() or 4), n_tiles)
                done_cnt = 0
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = {pool.submit(_extract_tile_ties, tid): tid for tid in scan_tids}
                    for fut in as_completed(futs):
                        if self._is_cancelled:
                            self.error.emit("Strip adjustment calculation cancelled by user.")
                            return
                        done_cnt += 1
                        pct = 5.0 + (done_cnt / max(1, n_tiles)) * 50.0
                        self.progress.emit(
                            f"Analyzing overlaps ({n_workers}× parallel): {done_cnt}/{n_tiles} tiles…", pct
                        )
                        try:
                            t_res = fut.result()
                            if t_res:
                                all_tie_surfaces.extend(t_res)
                        except Exception as exc:
                            logger.debug("Tile tie extraction failed: %s", exc)

            # Uniformly subsample across the whole dataset if total tie surfaces exceed 25,000
            # (Never use integer-division stride `len // 25000`, which equals 1 for 25k..49k and truncates the tail!)
            if len(all_tie_surfaces) > 25000:
                keep_idx = np.linspace(0, len(all_tie_surfaces) - 1, 25000, dtype=np.int64)
                all_tie_surfaces = [all_tie_surfaces[int(i)] for i in keep_idx]

            # ── Mode B: In-memory fallback (used in standalone unit tests) ─
            elif self.strip_data_map is not None:
                pairs = []
                for i in range(n_strips):
                    for j in range(i + 1, n_strips):
                        pairs.append((self.strip_ids[i], self.strip_ids[j]))

                total_pairs = len(pairs)
                for idx, (s1, s2) in enumerate(pairs):
                    if self._is_cancelled:
                        self.error.emit("Strip adjustment calculation cancelled by user.")
                        return

                    pct = 5.0 + (idx / max(1, total_pairs)) * 50.0
                    self.progress.emit(f"Checking overlap between Strip {s1} and Strip {s2}…", pct)

                    ties = extract_tie_planes(
                        self.strip_data_map[s1],
                        self.strip_data_map[s2],
                        s1, s2,
                        patch_radius=1.5,
                        min_patch_pts=15,
                        max_roughness=0.04,
                    )
                    if ties:
                        all_tie_surfaces.extend(ties)

            if not all_tie_surfaces:
                self.error.emit(
                    "No valid planar overlap patches found between the active flightline strips.\n\n"
                    "Ensure that the survey flightlines have spatial overlap and contain stable ground or roofs."
                )
                return

            init_residuals = [t.residual for t in all_tie_surfaces]
            initial_rmse = math.sqrt(float(np.mean(np.square(init_residuals))))
            initial_mean_dz = float(np.mean(init_residuals))

            # Setup Solver
            solver = StripAdjustmentSolver(
                strip_ids=self.strip_ids,
                trajectories=self.trajectories,
                ref_strip_id=ref_id,
            )

            shifts = {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}
            angles = {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}
            drift_nodes = {sid: [] for sid in self.strip_ids}

            # Step 1: Bulk XYZ Shift
            if self.step1_enabled:
                self.progress.emit("Solving Step 1: Global rigid XYZ translation…", 60.0)
                shifts = solver.solve_step1_xyz(all_tie_surfaces)

            # Step 2: Roll, Pitch, Yaw Boresight
            if self.step2_enabled:
                self.progress.emit("Solving Step 2: Boresight angles (Roll, Pitch, Yaw)…", 75.0)
                angles = solver.solve_step2_boresight(all_tie_surfaces, current_shifts=shifts)

            # Step 3: Dynamic 6-DOF Trajectory Drift Spline
            if self.step3_enabled:
                self.progress.emit("Solving Step 3: 6-DOF trajectory spline drift…", 84.0)
                drift_nodes = solver.solve_step3_drift(
                    all_tie_surfaces,
                    current_shifts=shifts,
                    current_boresight=angles,
                    time_knot_interval=self.time_knot_interval,
                )

            # Assemble Step 1-3 corrections
            corrections: Dict[int, StripCorrection] = {}
            for sid in self.strip_ids:
                dx, dy, dz = shifts.get(sid, (0.0, 0.0, 0.0))
                dr, dp, dyaw = angles.get(sid, (0.0, 0.0, 0.0))
                dnodes = drift_nodes.get(sid, [])
                corrections[sid] = StripCorrection(
                    strip_id=sid,
                    dx=dx, dy=dy, dz=dz,
                    droll=dr, dpitch=dp, dyaw=dyaw,
                    drift_nodes=dnodes,
                )

            # Step 4: Non-rigid spatial residual smoothing (TPS)
            if self.step4_enabled:
                self.progress.emit("Solving Step 4: Non-rigid spatial residual smoothing (TPS)…", 91.0)
                spatial_fields = solver.solve_step4_spatial_smoothing(
                    all_tie_surfaces,
                    corrections,
                    smoothing=self.spatial_smoothing,
                )
                for sid, sf in spatial_fields.items():
                    corrections[sid].spatial_field = sf

            self.progress.emit("Evaluating post-adjustment overlap residuals…", 95.0)

            final_residuals = []
            for ts in all_tie_surfaces:
                ca = corrections[ts.strip_a]
                cb = corrections[ts.strip_b]
                xa, ya, za = apply_strip_corrections(
                    np.array([ts.point_a[0]]), np.array([ts.point_a[1]]), np.array([ts.point_a[2]]),
                    np.array([ts.time_a]), ca, trajectory=self.trajectories.get(ts.strip_a),
                )
                xb, yb, zb = apply_strip_corrections(
                    np.array([ts.centroid_b[0]]), np.array([ts.centroid_b[1]]), np.array([ts.centroid_b[2]]),
                    np.array([ts.time_b]), cb, trajectory=self.trajectories.get(ts.strip_b),
                )
                pa_adj = np.array([xa[0], ya[0], za[0]])
                cb_adj = np.array([xb[0], yb[0], zb[0]])
                res_adj = float(np.dot(pa_adj - cb_adj, ts.normal_b))
                final_residuals.append(res_adj)

            final_rmse = math.sqrt(float(np.mean(np.square(final_residuals))))
            final_mean_dz = float(np.mean(final_residuals))

            # Compute strip origins (mean spatial position of tie surfaces for each strip)
            strip_origins: Dict[int, Tuple[float, float, float]] = {}
            for sid in self.strip_ids:
                pts_sid = []
                for ts in all_tie_surfaces:
                    if ts.strip_a == sid:
                        pts_sid.append(ts.point_a)
                    if ts.strip_b == sid:
                        pts_sid.append(ts.centroid_b)
                if pts_sid:
                    m = np.mean(pts_sid, axis=0)
                    strip_origins[sid] = (float(m[0]), float(m[1]), float(m[2]))

            self.progress.emit("Strip adjustment complete.", 100.0)

            results = {
                "strip_ids": self.strip_ids,
                "ref_strip_id": ref_id,
                "corrections": corrections,
                "strip_origins": strip_origins,
                "total_ties": len(all_tie_surfaces),
                "initial_rmse": initial_rmse,
                "initial_mean_dz": initial_mean_dz,
                "final_rmse": final_rmse,
                "final_mean_dz": final_mean_dz,
            }
            self.finished.emit(results)

        except Exception as exc:
            logger.exception("Error in strip adjustment worker")
            self.error.emit(str(exc))


class _ApplyAdjustmentWorker(QThread):
    """Worker thread for applying strip corrections to project tile LAS files in background."""

    progress = Signal(str, float)
    finished = Signal(int)
    error = Signal(str)

    def __init__(
        self,
        tile_manager,
        database,
        project_dir: str,
        target_tids: Sequence[str],
        corrections: Dict[int, StripCorrection],
        trajectories: Dict[int, Trajectory],
        strip_origins: Optional[Dict[int, Tuple[float, float, float]]] = None,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self.tile_manager = tile_manager
        self.database = database
        self.project_dir = project_dir
        self.target_tids = list(target_tids)
        self.corrections = corrections
        self.trajectories = trajectories
        self.strip_origins = strip_origins or {}
        self._is_cancelled = False

    def request_cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            import laspy
            from concurrent.futures import ThreadPoolExecutor, as_completed
            import tempfile
            from ..config import get_temp_dir

            n_tiles = len(self.target_tids)
            if n_tiles == 0:
                self.finished.emit(0)
                return

            tmp_root = Path(tempfile.mkdtemp(prefix="lw_stripadj_", dir=str(get_temp_dir())))
            _COPY_BUF = 8 * 1024 * 1024
            modified_count = 0
            db_updates = []

            def _apply_one_tile(tid: str):
                import time as _time
                _t0 = _time.perf_counter()
                if self._is_cancelled:
                    return None
                tile_path = self.tile_manager.tile_las_path(tid) if self.tile_manager else None
                if not tile_path or not os.path.exists(tile_path):
                    direct = Path(self.project_dir) / "tiles" / f"{tid}.las"
                    if direct.is_file():
                        tile_path = direct
                    else:
                        return None
                tile_path = Path(tile_path)
                bak_path = Path(str(tile_path) + ".bak")
                # If a .bak already exists (e.g. re-applying after an interrupted run),
                # always read from the original .bak so adjustments are NEVER double-applied.
                src_las_path = bak_path if bak_path.is_file() else tile_path

                try:
                    las = laspy.read(str(src_las_path))
                except Exception as exc:
                    logger.error("Failed to read tile %s: %s", tid, exc)
                    return None

                psids = np.asarray(las.point_source_id) if hasattr(las, "point_source_id") else None
                if psids is None or len(psids) == 0:
                    del las
                    return None

                xs = np.array(las.x, dtype=np.float64)
                ys = np.array(las.y, dtype=np.float64)
                zs = np.array(las.z, dtype=np.float64)
                ts = np.array(las.gps_time, dtype=np.float64) if hasattr(las, "gps_time") else np.zeros_like(zs)

                needs_update = False
                _APPLY_CHUNK = 2_000_000
                for sid, corr in self.corrections.items():
                    idx_sid = np.flatnonzero(psids == sid)
                    if len(idx_sid) == 0:
                        continue
                    strip_origin = self.strip_origins.get(sid)
                    traj_sid = self.trajectories.get(sid)
                    for c0 in range(0, len(idx_sid), _APPLY_CHUNK):
                        c_idx = idx_sid[c0 : c0 + _APPLY_CHUNK]
                        sub_x, sub_y, sub_z = apply_strip_corrections(
                            xs[c_idx], ys[c_idx], zs[c_idx], ts[c_idx],
                            corr, traj_sid,
                            strip_origin=strip_origin,
                        )
                        xs[c_idx] = sub_x
                        ys[c_idx] = sub_y
                        zs[c_idx] = sub_z
                    needs_update = True

                if not needs_update:
                    del las, xs, ys, zs, ts, psids
                    return None

                # Write adjusted LAS locally on SSD, preserve original as .bak, then atomic swap
                local_tmp = tmp_root / f"{tid}.las"
                las.x = xs
                las.y = ys
                las.z = zs
                las.write(str(local_tmp))

                bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
                n_pts_out = len(xs)
                del las, xs, ys, zs, ts, psids
                import gc
                gc.collect()

                if not bak_path.exists():
                    try:
                        os.replace(str(tile_path), str(bak_path))
                    except OSError:
                        shutil.copy2(str(tile_path), str(bak_path))

                same_drv = (
                    os.path.splitdrive(str(local_tmp.resolve()))[0].lower()
                    == os.path.splitdrive(str(tile_path.resolve()))[0].lower()
                )
                if same_drv:
                    os.replace(str(local_tmp), str(tile_path))
                else:
                    stage_path = Path(str(tile_path) + ".tmp")
                    with open(local_tmp, "rb", buffering=_COPY_BUF) as fsrc, \
                         open(stage_path, "wb", buffering=_COPY_BUF) as fdst:
                        shutil.copyfileobj(fsrc, fdst, length=_COPY_BUF)
                    os.replace(str(stage_path), str(tile_path))
                    try:
                        local_tmp.unlink()
                    except OSError:
                        pass

                return (tid, bbox, n_pts_out, round(_time.perf_counter() - _t0, 3))

            # 4x parallel Apply is now safe with OPENBLAS_NUM_THREADS=1 + 2M-point chunking
            n_workers = min(4, max(1, os.cpu_count() or 4), n_tiles)
            done_cnt = 0
            try:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = {pool.submit(_apply_one_tile, tid): tid for tid in self.target_tids}
                    for fut in as_completed(futs):
                        if self._is_cancelled:
                            self.error.emit(f"Adjustment cancelled by user after processing {modified_count} tiles.")
                            return
                        done_cnt += 1
                        pct = (done_cnt / max(1, n_tiles)) * 100.0
                        self.progress.emit(
                            f"Applying adjustment ({n_workers}× parallel): {done_cnt}/{n_tiles} tiles…", pct
                        )
                        res = fut.result()
                        if res is not None:
                            tid, bbox, n_pts, dur_s = res
                            modified_count += 1
                            if hasattr(self.tile_manager, "_point_cache"):
                                self.tile_manager._point_cache.pop(tid, None)
                            db_updates.append((tid, bbox, n_pts, dur_s))
            finally:
                shutil.rmtree(tmp_root, ignore_errors=True)

            # Batch update database bounding boxes & record per-tile StripAdj timing/history
            if self.database and db_updates:
                import datetime as _dt
                batch_id = f"stripadj_{_dt.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
                try:
                    with self.database.connect() as conn:
                        for tid, bbox, pt_cnt, dur_s in db_updates:
                            self.database.update_tile_bbox(conn, tid, bbox, point_count=pt_cnt)
                            try:
                                self.database.record_processing_time(
                                    conn, tid, "stripadj",
                                    duration_seconds=float(dur_s),
                                    point_count=pt_cnt,
                                    params={"steps": "Strip Adjustment"},
                                    batch_id=batch_id,
                                )
                            except Exception:
                                pass
                except Exception as exc:
                    logger.warning("Failed to batch update tile bboxes in DB: %s", exc)

            self.progress.emit(f"Successfully applied strip adjustment to {modified_count} tiles.", 100.0)
            self.finished.emit(modified_count)

        except Exception as exc:
            logger.exception("Error applying strip adjustments")
            self.error.emit(str(exc))


# ═══════════════════════════════════════════════════════════════════════
# Main Strip Adjustment Dialog
# ═══════════════════════════════════════════════════════════════════════

class StripAdjustmentDialog(QDialog):
    """Interactive dialog for Strip Adjustment across tiled point clouds."""

    adjustment_applied = Signal(dict)

    def __init__(
        self,
        tile_manager=None,
        database=None,
        project_dir: Optional[str] = None,
        tile_ids: Optional[Sequence[str]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("LiDAR Strip Adjustment (StripAdj)")
        self.resize(1060, 750)

        self._tm = tile_manager
        self._db = database
        self._project_dir = project_dir or "."
        self._selected_tile_ids: Optional[List[str]] = list(tile_ids) if tile_ids else None
        self._all_project_tile_ids: List[str] = []

        self._strip_meta: Dict[int, dict] = {}
        self._strip_data_map: Dict[int, dict] = {}
        self._trajectories: Dict[int, Trajectory] = {}
        self._worker: Optional[_StripAdjustmentWorker] = None
        self._apply_worker: Optional[_ApplyAdjustmentWorker] = None
        self._solved_results: Optional[dict] = None

        self._init_ui()
        self._load_project_strips()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(10)

        # ── Group 1: Strips & Trajectory Assignment ───────────────────
        strip_grp = QGroupBox("1. Detected Flightlines / Strips & Trajectory Assignment")
        strip_layout = QVBoxLayout(strip_grp)

        # Scope row (All tiles vs Selected tiles)
        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel("Tile Processing Scope:"))
        self._scope_combo = QComboBox()
        self._scope_combo.currentIndexChanged.connect(self._on_scope_changed)
        scope_row.addWidget(self._scope_combo)
        scope_row.addStretch()
        strip_layout.addLayout(scope_row)

        self._strip_table = QTableWidget()
        self._strip_table.setColumnCount(8)
        self._strip_table.setHorizontalHeaderLabels([
            "Use", "Strip ID", "Sensor", "Points (approx)", "GPS Time Range", "Spanning Tiles", "Trajectory File", "Trajectory Pts"
        ])
        self._strip_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self._strip_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._strip_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._strip_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self._strip_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self._strip_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self._strip_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self._strip_table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeToContents)
        self._strip_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        strip_layout.addWidget(self._strip_table)

        btn_row = QHBoxLayout()
        self._auto_match_btn = QPushButton("Auto-Match Trajectories in Project")
        self._auto_match_btn.setToolTip("Search project folder for trajectory files (.txt, .csv) covering strip GPS times")
        self._auto_match_btn.clicked.connect(self._on_auto_match_trajectories)
        btn_row.addWidget(self._auto_match_btn)

        self._browse_traj_btn = QPushButton("Browse Trajectory for Selected Strip…")
        self._browse_traj_btn.clicked.connect(self._on_browse_trajectory)
        btn_row.addWidget(self._browse_traj_btn)

        self._clear_traj_btn = QPushButton("Clear Trajectory")
        self._clear_traj_btn.clicked.connect(self._on_clear_trajectory)
        btn_row.addWidget(self._clear_traj_btn)

        btn_row.addStretch()
        strip_layout.addLayout(btn_row)
        main_layout.addWidget(strip_grp)

        # ── Group 2: Correction Steps & Parameters ────────────────────
        steps_grp = QGroupBox("2. Adjustment Steps & Datum Constraints")
        steps_layout = QHBoxLayout(steps_grp)

        v_steps = QVBoxLayout()
        self._step1_chk = QCheckBox("Step 1: Bulk XYZ Translation (lever-arm / datum offset)")
        self._step1_chk.setChecked(True)
        v_steps.addWidget(self._step1_chk)

        self._step2_chk = QCheckBox("Step 2: Roll, Pitch, Yaw Boresight (mounting angles around scanner center)")
        self._step2_chk.setChecked(True)
        v_steps.addWidget(self._step2_chk)

        self._step3_chk = QCheckBox("Step 3: Dynamic 6-DOF Trajectory Drift (regularized spline + Huber IRLS)")
        self._step3_chk.setChecked(False)
        v_steps.addWidget(self._step3_chk)

        self._step4_chk = QCheckBox("Step 4: Non-Rigid Spatial Smoothing (TPS residual field — turbulence / no-traj)")
        self._step4_chk.setChecked(False)
        v_steps.addWidget(self._step4_chk)

        steps_hint = QLabel(
            "<span style='color: #555; font-size: 11px;'>"
            "<b>Pipeline Tip:</b> Steps 1, 2, and 3 work cumulatively. "
            "When enabling Step 3 (Drift), keep Step 1 and Step 2 checked so XYZ lever-arm shifts and boresight angles are solved alongside trajectory drift."
            "</span>"
        )
        steps_hint.setWordWrap(True)
        v_steps.addWidget(steps_hint)
        steps_layout.addLayout(v_steps, 2)

        v_params = QVBoxLayout()
        ref_row = QHBoxLayout()
        ref_row.addWidget(QLabel("Reference Strip (Fixed):"))
        self._ref_strip_combo = QComboBox()
        ref_row.addWidget(self._ref_strip_combo)
        v_params.addLayout(ref_row)

        knot_row = QHBoxLayout()
        knot_row.addWidget(QLabel("Step 3 Drift Knot Interval:"))
        self._knot_spin = QDoubleSpinBox()
        self._knot_spin.setRange(2.0, 120.0)
        self._knot_spin.setValue(10.0)
        self._knot_spin.setSuffix(" s")
        knot_row.addWidget(self._knot_spin)
        v_params.addLayout(knot_row)

        smooth_row = QHBoxLayout()
        smooth_row.addWidget(QLabel("Step 4 Spatial Smoothing:"))
        self._spatial_smooth_spin = QDoubleSpinBox()
        self._spatial_smooth_spin.setRange(0.1, 50.0)
        self._spatial_smooth_spin.setValue(2.0)
        self._spatial_smooth_spin.setSingleStep(0.5)
        self._spatial_smooth_spin.setToolTip("Higher = smoother TPS surface; lower = tighter local fit.")
        smooth_row.addWidget(self._spatial_smooth_spin)
        v_params.addLayout(smooth_row)
        steps_layout.addLayout(v_params, 1)

        main_layout.addWidget(steps_grp)

        # ── Group 3: Overlap Diagnostics & Execution ──────────────────
        diag_grp = QGroupBox("3. Overlap Analysis & Execution")
        diag_layout = QVBoxLayout(diag_grp)

        self._diag_label = QLabel("No adjustment calculated yet. Click 'Calculate Strip Adjustment' to analyze overlaps.")
        self._diag_label.setWordWrap(True)
        diag_layout.addWidget(self._diag_label)

        self._results_table = QTableWidget()
        self._results_table.setColumnCount(8)
        self._results_table.setHorizontalHeaderLabels([
            "Strip ID", "ΔX (m) [Step 1]", "ΔY (m) [Step 1]", "ΔZ (m) [Step 1]",
            "ΔRoll (°) [Step 2]", "ΔPitch (°) [Step 2]", "ΔYaw (°) [Step 2]", "Trajectory Drift [Step 3]"
        ])
        self._results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        diag_layout.addWidget(self._results_table)

        run_row = QHBoxLayout()
        self._calc_btn = QPushButton("▶ Calculate Strip Adjustment")
        self._calc_btn.setStyleSheet("font-weight: bold; padding: 6px 14px;")
        self._calc_btn.clicked.connect(self._on_calculate)
        run_row.addWidget(self._calc_btn)

        self._apply_btn = QPushButton("✔ Apply Adjustment to Project Tiles")
        self._apply_btn.setEnabled(False)
        self._apply_btn.setStyleSheet("font-weight: bold; padding: 6px 14px; background-color: #2e7d32; color: white;")
        self._apply_btn.clicked.connect(self._on_apply_adjustment)
        run_row.addWidget(self._apply_btn)

        self._cancel_btn = QPushButton("⏹ Cancel")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.setStyleSheet("font-weight: bold; padding: 6px 14px; background-color: #c62828; color: white;")
        self._cancel_btn.clicked.connect(self._on_cancel_worker)
        run_row.addWidget(self._cancel_btn)

        self._revert_btn = QPushButton("↺ Revert Tiles from Backup (.bak)")
        self._revert_btn.setEnabled(False)
        self._revert_btn.setToolTip("Restore all tiles to their original pre-adjustment coordinates from backup (.bak) files")
        self._revert_btn.clicked.connect(self._on_revert_backups)
        run_row.addWidget(self._revert_btn)

        run_row.addStretch()
        diag_layout.addLayout(run_row)
        main_layout.addWidget(diag_grp)

        # Progress bar & status
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        main_layout.addWidget(self._progress)

        self._status_label = QLabel("Ready")
        main_layout.addWidget(self._status_label)

        # Bottom buttons
        bottom_row = QHBoxLayout()
        bottom_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        bottom_row.addWidget(close_btn)
        main_layout.addLayout(bottom_row)

    # ── Load project data ─────────────────────────────────────────────

    def _get_active_tile_ids(self) -> List[str]:
        """Return tile IDs corresponding to the current scope combo selection."""
        idx = self._scope_combo.currentIndex()
        if idx == 1 and self._selected_tile_ids:
            return [tid for tid in self._selected_tile_ids if not tid.endswith("_noise")]
        return self._all_project_tile_ids

    def _on_scope_changed(self):
        self._scan_tiles_for_strips()
        self._populate_strip_table()
        self._on_auto_match_trajectories(silent=True)

    def _load_project_strips(self):
        """Discover all project tiles and populate the scope selector."""
        # 1. Discover all tile IDs
        if self._tm:
            all_tids = self._tm.tile_ids()
        elif self._db:
            all_tids = [t["id"] for t in self._db.get_all_tiles()]
        else:
            all_tids = []
            if self._project_dir:
                tdir = Path(self._project_dir) / "tiles"
                if tdir.is_dir():
                    all_tids = [p.stem for p in sorted(tdir.glob("*.las")) if not p.name.endswith(".bak")]

        # Exclude noise tiles and backup artifacts from flightline strip adjustment
        all_tids = [
            tid for tid in all_tids
            if not tid.endswith("_noise") and not tid.endswith(".bak")
        ]

        self._all_project_tile_ids = all_tids

        # 2. Setup scope combo (default to All Project Tiles so adjustment runs globally)
        self._scope_combo.blockSignals(True)
        self._scope_combo.clear()
        self._scope_combo.addItem(f"All Project Tiles ({len(all_tids)} tiles)", "all")
        if self._selected_tile_ids and len(self._selected_tile_ids) < len(all_tids):
            self._scope_combo.addItem(f"Selected Tiles ({len(self._selected_tile_ids)} tiles)", "selected")
        self._scope_combo.setCurrentIndex(0)
        self._scope_combo.blockSignals(False)

        self._scan_tiles_for_strips()
        self._populate_strip_table()
        self._on_auto_match_trajectories(silent=True)
        self._check_backup_status()

    def _scan_tiles_for_strips(self):
        """Discover flightlines, sensor types, and spanning tiles directly from database, sampling GPS bounds."""
        target_tids = self._get_active_tile_ids()
        self._strip_meta.clear()

        if not target_tids:
            return

        target_set = set(target_tids)
        import json
        import laspy

        # 1. Primary path: query SQLite database for accurate flightline metadata & spanning tiles
        if self._db:
            try:
                with self._db.connect() as conn:
                    rows = conn.execute("SELECT id, point_count, flightline_sensor_types FROM tiles").fetchall()
                    for tid, pt_cnt, fl_json in rows:
                        if tid not in target_set or not fl_json:
                            continue
                        mapping = json.loads(fl_json) if isinstance(fl_json, str) else fl_json
                        k = max(1, len(mapping))
                        for sid_str, stype in mapping.items():
                            sid_int = int(sid_str)
                            if sid_int not in self._strip_meta:
                                sensor = stype if stype else ("bathy" if sid_int >= 7 else "topo")
                                self._strip_meta[sid_int] = {
                                    "count": 0,
                                    "sensor": sensor,
                                    "t_min": float("inf"),
                                    "t_max": float("-inf"),
                                    "tiles": set(),
                                }
                            self._strip_meta[sid_int]["tiles"].add(tid)
                            self._strip_meta[sid_int]["count"] += int((pt_cnt or 0) / k)
            except Exception as exc:
                logger.warning("Could not query strip info from database: %s", exc)

        # 2. GPS bounds discovery: fast parallel start/end sampling on up to 24 representative tiles
        from concurrent.futures import ThreadPoolExecutor
        import laspy

        sample_tids = target_tids
        if len(sample_tids) > 24:
            step_s = max(1, len(sample_tids) // 24)
            sample_tids = sample_tids[::step_s][:24]

        def _sample_tile_gps(tid):
            tile_path = self._tm.tile_las_path(tid) if self._tm else None
            if not tile_path or not os.path.exists(tile_path):
                direct = Path(self._project_dir) / "tiles" / f"{tid}.las"
                if direct.is_file():
                    tile_path = direct
                else:
                    return []
            out_bounds = []
            try:
                with laspy.open(tile_path) as r:
                    n = r.header.point_count
                    if n == 0:
                        return []
                    k = min(5000, n)
                    pts_1 = r.read_points(k)
                    pts_list = [pts_1]
                    if n > k:
                        r.seek(n - k)
                        pts_list.append(r.read_points(k))
                    for pts in pts_list:
                        sids = np.asarray(pts.point_source_id)
                        gt = np.asarray(pts.gps_time)
                        for sid in np.unique(sids):
                            sub_gt = gt[sids == sid]
                            valid = sub_gt[sub_gt > 0]
                            if len(valid):
                                out_bounds.append((int(sid), float(valid.min()), float(valid.max())))
            except Exception:
                pass
            return out_bounds

        if self._strip_meta and sample_tids:
            with ThreadPoolExecutor(max_workers=min(6, len(sample_tids))) as pool:
                for bounds_list in pool.map(_sample_tile_gps, sample_tids):
                    for sid_int, t_lo, t_hi in bounds_list:
                        if sid_int in self._strip_meta:
                            self._strip_meta[sid_int]["t_min"] = min(self._strip_meta[sid_int]["t_min"], t_lo)
                            self._strip_meta[sid_int]["t_max"] = max(self._strip_meta[sid_int]["t_max"], t_hi)

        # 3. Fallback path (e.g. if DB is empty or missing flightline metadata)
        if not self._strip_meta:
            for tid in target_tids:
                tile_path = self._tm.tile_las_path(tid) if self._tm else None
                if not tile_path or not os.path.exists(tile_path):
                    direct = Path(self._project_dir) / "tiles" / f"{tid}.las"
                    if direct.is_file():
                        tile_path = direct
                    else:
                        continue

                try:
                    with laspy.open(tile_path) as r:
                        n_pts = r.header.point_count
                        if n_pts == 0:
                            continue

                        for chunk in r.chunk_iterator(500000):
                            sids = np.unique(chunk.point_source_id)
                            gt = chunk.gps_time if hasattr(chunk, "gps_time") else np.zeros(len(chunk))
                            for sid in sids:
                                sid_int = int(sid)
                                if sid_int not in self._strip_meta:
                                    stype = "bathy" if sid_int >= 7 else "topo"
                                    self._strip_meta[sid_int] = {
                                        "count": 0,
                                        "sensor": stype,
                                        "t_min": float("inf"),
                                        "t_max": float("-inf"),
                                        "tiles": set(),
                                    }
                                mask = chunk.point_source_id == sid
                                self._strip_meta[sid_int]["count"] += int(mask.sum())
                                self._strip_meta[sid_int]["tiles"].add(tid)
                                t_sub = gt[mask]
                                if len(t_sub) > 0 and t_sub.max() > 0:
                                    self._strip_meta[sid_int]["t_min"] = min(
                                        self._strip_meta[sid_int]["t_min"], float(t_sub.min())
                                    )
                                    self._strip_meta[sid_int]["t_max"] = max(
                                        self._strip_meta[sid_int]["t_max"], float(t_sub.max())
                                    )
                except Exception:
                    continue

    def _populate_strip_table(self):
        self._strip_table.setRowCount(0)
        self._ref_strip_combo.clear()

        # If in-memory strip_data_map is present (e.g. unit tests)
        if not self._strip_meta and self._strip_data_map:
            for sid, data in self._strip_data_map.items():
                ts = data.get("gps_time", np.zeros(len(data["x"])))
                self._strip_meta[sid] = {
                    "count": len(data["x"]),
                    "sensor": "topo" if sid <= 6 else "bathy",
                    "t_min": float(ts.min()) if len(ts) and ts.max() > 0 else 0.0,
                    "t_max": float(ts.max()) if len(ts) and ts.max() > 0 else 0.0,
                    "tiles": {"memory"},
                }

        sorted_sids = sorted(self._strip_meta.keys())
        self._strip_table.setRowCount(len(sorted_sids))
        if len(sorted_sids) >= 4:
            self._ref_strip_combo.addItem("Auto (Zero-Mean Network Datum — Recommended)", None)

        for row, sid in enumerate(sorted_sids):
            meta = self._strip_meta[sid]
            n_pts = meta["count"]
            t_min = meta["t_min"]
            t_max = meta["t_max"]
            traj = self._trajectories.get(sid)

            if t_max > 0 and t_min != float("inf"):
                dur = t_max - t_min
                t_span_str = f"{t_min:.1f} – {t_max:.1f} ({dur:.1f}s)"
            elif traj is not None:
                dur = traj.t_max - traj.t_min
                t_span_str = f"{traj.t_min:.1f} – {traj.t_max:.1f} ({dur:.1f}s traj)"
            else:
                t_span_str = "N/A"

            n_tiles_str = f"{len(meta['tiles']):,} tiles"

            stype = meta.get("sensor", "").lower()
            if "bathy" in stype:
                sensor_label = "Bathy (VQ-860-G)"
            elif "topo" in stype:
                sensor_label = "Topo (VUX-160)"
            else:
                sensor_label = meta.get("sensor", "Unknown")

            # Checkbox
            chk_item = QTableWidgetItem()
            chk_item.setCheckState(Qt.Checked)
            self._strip_table.setItem(row, 0, chk_item)

            # Strip ID
            self._strip_table.setItem(row, 1, QTableWidgetItem(str(sid)))
            # Sensor
            self._strip_table.setItem(row, 2, QTableWidgetItem(sensor_label))
            # Points
            self._strip_table.setItem(row, 3, QTableWidgetItem(f"{n_pts:,}"))
            # GPS Time Range
            self._strip_table.setItem(row, 4, QTableWidgetItem(t_span_str))
            # Spanning tiles
            self._strip_table.setItem(row, 5, QTableWidgetItem(n_tiles_str))

            # Trajectory status
            if traj is not None:
                filename = os.path.basename(traj.filepath) if traj.filepath else "Custom"
                n_rec = f"{len(traj.times):,}"
            else:
                filename = "None (nadir estimated)"
                n_rec = "-"

            self._strip_table.setItem(row, 6, QTableWidgetItem(filename))
            self._strip_table.setItem(row, 7, QTableWidgetItem(n_rec))

            self._ref_strip_combo.addItem(f"Strip {sid} [{sensor_label}] ({n_pts:,} pts)", sid)

    # ── Trajectory matching ───────────────────────────────────────────

    def _on_auto_match_trajectories(self, silent: bool = False):
        """Scan project folder for candidate trajectory files and match per-sensor."""
        candidate_files = []
        search_dirs = [self._project_dir, os.path.join(self._project_dir, "traj_wsm")]
        parent_dir = os.path.dirname(os.path.abspath(self._project_dir))
        search_dirs.extend([
            os.path.join(parent_dir, "00_zederhausbach_demo_snapshot", "traj_wsm"),
            os.path.join(parent_dir, "traj_wsm"),
        ])

        for sdir in search_dirs:
            if not os.path.isdir(sdir):
                continue
            for ext in ("*.txt", "*.csv", "*.pos"):
                candidate_files.extend(glob.glob(os.path.join(sdir, ext)))

        matched_count = 0
        for fpath in candidate_files:
            fname = os.path.basename(fpath).lower()
            is_bathy_traj = any(k in fname for k in ("vq860", "vq-860", "860", "bathy", "hydro", "green"))
            is_topo_traj = any(k in fname for k in ("vux160", "vux-160", "vux", "160", "topo", "nir"))

            try:
                traj = Trajectory.from_file(fpath)
                for sid, meta in self._strip_meta.items():
                    if sid in self._trajectories:
                        continue
                    sensor = str(meta.get("sensor", "")).lower()

                    # Strictly prevent bathy trajectory from being applied to topo scanner (and vice versa)
                    if is_bathy_traj and "bathy" not in sensor and "860" not in sensor and sensor:
                        continue
                    if is_topo_traj and "topo" not in sensor and "vux" not in sensor and sensor:
                        continue

                    t_min = meta["t_min"]
                    t_max = meta["t_max"]
                    # Check timestamp overlap if available, else match per sensor
                    if t_max > 0 and t_min != float("inf"):
                        if not (t_max < traj.t_min or t_min > traj.t_max):
                            self._trajectories[sid] = traj
                            matched_count += 1
                    else:
                        self._trajectories[sid] = traj
                        matched_count += 1
            except Exception:
                continue

        self._populate_strip_table()
        if not silent:
            if matched_count > 0:
                QMessageBox.information(
                    self, "Trajectory Auto-Match",
                    f"Successfully matched {matched_count} flightline strip(s) to sensor trajectory files.",
                )
            else:
                QMessageBox.information(
                    self, "Trajectory Auto-Match",
                    "No matching trajectory files found covering the strip GPS times.\n"
                    "You can manually select a trajectory using 'Browse Trajectory for Selected Strip…'.",
                )

    def _on_browse_trajectory(self):
        row = self._strip_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Select Strip", "Please select a strip row in the table first.")
            return

        sid = int(self._strip_table.item(row, 1).text())
        fpath, _ = QFileDialog.getOpenFileName(
            self, f"Select Trajectory File for Strip {sid}",
            self._project_dir, "Trajectory Files (*.txt *.csv *.pos);;All Files (*)",
        )
        if not fpath:
            return

        try:
            traj = Trajectory.from_file(fpath)
            self._trajectories[sid] = traj
            self._populate_strip_table()
            self._strip_table.selectRow(row)
            self._status_label.setText(f"Loaded trajectory with {len(traj.times):,} records for Strip {sid}.")
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Trajectory", f"Could not parse trajectory file:\n{exc}")

    def _on_clear_trajectory(self):
        row = self._strip_table.currentRow()
        if row < 0:
            return
        sid = int(self._strip_table.item(row, 1).text())
        if sid in self._trajectories:
            del self._trajectories[sid]
            self._populate_strip_table()

    def _check_backup_status(self):
        """Check if any backup (.bak) tile files exist in the project and update the Revert button."""
        bak_count = 0
        if self._project_dir:
            tdir = Path(self._project_dir) / "tiles"
            if tdir.is_dir():
                bak_count = len(list(tdir.glob("*.las.bak")))

        if bak_count > 0:
            self._revert_btn.setEnabled(True)
            self._revert_btn.setText(f"↺ Revert {bak_count} Tiles from Backup (.bak)")
        else:
            self._revert_btn.setEnabled(False)
            self._revert_btn.setText("↺ Revert Tiles from Backup (.bak)")

    def _on_cancel_worker(self):
        """Cancel running calculation or application worker."""
        if self._worker and self._worker.isRunning():
            self._worker.request_cancel()
            self._status_label.setText("Cancelling strip adjustment calculation…")
            self._cancel_btn.setEnabled(False)
        if self._apply_worker and self._apply_worker.isRunning():
            self._apply_worker.request_cancel()
            self._status_label.setText("Cancelling adjustment application…")
            self._cancel_btn.setEnabled(False)

    # ── Calculation ───────────────────────────────────────────────────

    def _on_calculate(self):
        active_sids = []
        for row in range(self._strip_table.rowCount()):
            if self._strip_table.item(row, 0).checkState() == Qt.Checked:
                active_sids.append(int(self._strip_table.item(row, 1).text()))

        if len(active_sids) < 2:
            QMessageBox.warning(self, "Insufficient Strips", "Please check at least two active strips for adjustment.")
            return

        # If user checked Step 3 (Drift) but unchecked Step 1 & Step 2
        if self._step3_chk.isChecked() and not self._step1_chk.isChecked() and not self._step2_chk.isChecked():
            res = QMessageBox.question(
                self,
                "Enable Step 1 & Step 2?",
                "Step 3 (Dynamic Trajectory Drift) solves a time-varying vertical spline (dZ) to absorb IMU drift.\n\n"
                "Because Step 1 (XYZ translation) and Step 2 (RPY boresight) are currently unchecked, "
                "horizontal lever-arm shifts and angular mounting offsets will NOT be adjusted, leading to a higher residual RMSE.\n\n"
                "Would you like to enable Step 1 and Step 2 as well for full 3D alignment?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if res == QMessageBox.Yes:
                self._step1_chk.setChecked(True)
                self._step2_chk.setChecked(True)

        ref_id = self._ref_strip_combo.currentData()
        target_tids = self._get_active_tile_ids()

        self._calc_btn.setEnabled(False)
        self._apply_btn.setEnabled(False)
        self._revert_btn.setEnabled(False)
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)
        self._progress.setVisible(True)
        self._progress.setValue(0)
        self._status_label.setText("Starting strip adjustment calculation across tiles…")

        self._worker = _StripAdjustmentWorker(
            strip_ids=active_sids,
            trajectories=self._trajectories,
            step1_enabled=self._step1_chk.isChecked(),
            step2_enabled=self._step2_chk.isChecked(),
            step3_enabled=self._step3_chk.isChecked(),
            step4_enabled=self._step4_chk.isChecked(),
            ref_strip_id=ref_id,
            time_knot_interval=self._knot_spin.value(),
            spatial_smoothing=self._spatial_smooth_spin.value(),
            tile_manager=self._tm,
            tile_ids=target_tids,
            strip_data_map=self._strip_data_map if self._strip_data_map else None,
            strip_meta=self._strip_meta,
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_calculation_finished)
        self._worker.error.connect(self._on_calculation_error)
        self._worker.start()

    def _on_progress(self, msg: str, pct: float):
        self._status_label.setText(msg)
        self._progress.setValue(int(pct))

    def _on_calculation_error(self, err: str):
        self._calc_btn.setEnabled(True)
        self._cancel_btn.setVisible(False)
        self._progress.setVisible(False)
        self._check_backup_status()
        self._status_label.setText(f"Calculation failed or cancelled: {err}")
        QMessageBox.critical(self, "Strip Adjustment Failed", err)

    def _on_calculation_finished(self, results: dict):
        self._solved_results = results
        self._calc_btn.setEnabled(True)
        self._apply_btn.setEnabled(True)
        self._cancel_btn.setVisible(False)
        self._progress.setVisible(False)
        self._check_backup_status()
        self._status_label.setText("Calculation complete. Review results below before applying.")

        corrections: Dict[int, StripCorrection] = results["corrections"]
        init_rmse = results["initial_rmse"]
        final_rmse = results["final_rmse"]
        total_ties = results["total_ties"]
        ref_id = results["ref_strip_id"]

        pct_improve = ((init_rmse - final_rmse) / init_rmse) * 100.0 if init_rmse > 1e-6 else 0.0

        active_steps = []
        if self._step1_chk.isChecked():
            active_steps.append("Step 1 (XYZ)")
        if self._step2_chk.isChecked():
            active_steps.append("Step 2 (RPY)")
        if self._step3_chk.isChecked():
            active_steps.append("Step 3 (6-DOF Spline)")
        if self._step4_chk.isChecked():
            active_steps.append("Step 4 (TPS Smoothing)")
        steps_str = " + ".join(active_steps) if active_steps else "None"

        note = ""
        if self._step3_chk.isChecked() and not self._step1_chk.isChecked() and not self._step2_chk.isChecked():
            note = (
                "<br><span style='color: #d32f2f; font-weight: bold;'>"
                "⚠️ Note: Step 1 and Step 2 were disabled. Only 1D vertical drift was adjusted; "
                "horizontal lever-arm offsets and boresight angles remain uncorrected."
                "</span>"
            )

        datum_str = f"Strip {ref_id}" if ref_id is not None else "Auto (Zero-Mean Network Datum)"
        diag_text = (
            f"<b>Analysis Summary:</b> Extracted <b>{total_ties:,}</b> planar tie-surfaces across strip overlaps.<br>"
            f"Active Steps: <b>{steps_str}</b><br>"
            f"Initial Overlap RMSE: <b>{init_rmse:.3f} m</b> ({init_rmse*100:.1f} cm)  ➜  "
            f"Adjusted Overlap RMSE: <b>{final_rmse:.3f} m</b> ({final_rmse*100:.1f} cm) "
            f"<span style='color: {'#2e7d32' if pct_improve >= 0 else '#d32f2f'}; font-weight: bold;'>"
            f"({pct_improve:+.1f}% {'improvement' if pct_improve >= 0 else 'worse'})</span><br>"
            f"Reference Datum: <b>{datum_str}</b>"
            f"{note}"
        )
        self._diag_label.setText(diag_text)

        # Populate results table
        sorted_sids = sorted(corrections.keys())
        self._results_table.setRowCount(len(sorted_sids))

        for row, sid in enumerate(sorted_sids):
            c = corrections[sid]
            is_ref = (ref_id is not None and sid == ref_id)
            self._results_table.setItem(row, 0, QTableWidgetItem(f"Strip {sid}" + (" (Ref)" if is_ref else "")))
            self._results_table.setItem(row, 1, QTableWidgetItem(f"{c.dx:+.3f}"))
            self._results_table.setItem(row, 2, QTableWidgetItem(f"{c.dy:+.3f}"))
            self._results_table.setItem(row, 3, QTableWidgetItem(f"{c.dz:+.3f}"))
            self._results_table.setItem(row, 4, QTableWidgetItem(f"{c.droll:+.4f}"))
            self._results_table.setItem(row, 5, QTableWidgetItem(f"{c.dpitch:+.4f}"))
            self._results_table.setItem(row, 6, QTableWidgetItem(f"{c.dyaw:+.4f}"))

            if is_ref:
                drift_str = "0.0 mm (Fixed Datum)"
            elif c.drift_nodes and len(c.drift_nodes) > 0:
                dzs = [n[3] * 1000.0 for n in c.drift_nodes]
                drift_str = f"{len(c.drift_nodes)} knots [{min(dzs):+.1f}, {max(dzs):+.1f}] mm"
            elif self._step3_chk.isChecked():
                drift_str = "0.0 mm (No drift detected)"
            else:
                drift_str = "Disabled"
            self._results_table.setItem(row, 7, QTableWidgetItem(drift_str))

    # ── Apply to Project Tiles ────────────────────────────────────────

    def _on_apply_adjustment(self):
        if not self._solved_results:
            return

        corrections: Dict[int, StripCorrection] = self._solved_results["corrections"]
        strip_origins = self._solved_results.get("strip_origins", {})
        target_tids = self._get_active_tile_ids()

        reply = QMessageBox.question(
            self, "Apply Strip Adjustment",
            f"This will adjust coordinates for points in {len(target_tids)} project tiles based on the solved parameters.\n\n"
            f"Original tile files will be backed up (.bak).\n\n"
            f"Do you wish to proceed?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return

        self._apply_btn.setEnabled(False)
        self._calc_btn.setEnabled(False)
        self._revert_btn.setEnabled(False)
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)
        self._progress.setVisible(True)
        self._progress.setValue(0)
        self._status_label.setText(f"Starting adjustment on {len(target_tids)} tiles in background…")

        self._apply_worker = _ApplyAdjustmentWorker(
            tile_manager=self._tm,
            database=self._db,
            project_dir=self._project_dir,
            target_tids=target_tids,
            corrections=corrections,
            trajectories=self._trajectories,
            strip_origins=strip_origins,
            parent=self,
        )
        self._apply_worker.progress.connect(self._on_progress)
        self._apply_worker.finished.connect(self._on_apply_finished)
        self._apply_worker.error.connect(self._on_apply_error)
        self._apply_worker.start()

    def _on_apply_finished(self, modified_count: int):
        self._progress.setVisible(False)
        self._calc_btn.setEnabled(True)
        self._cancel_btn.setVisible(False)
        self._cancel_btn.setEnabled(True)
        self._check_backup_status()

        self._status_label.setText(f"Successfully applied strip adjustment to {modified_count} tiles.")
        self.adjustment_applied.emit(self._solved_results)

        # Clear point caches in tile manager so subsequent calculations read the newly written files
        if self._tm and hasattr(self._tm, "_point_cache"):
            self._tm._point_cache.clear()

        # Update diagnostic label to show applied status
        init_rmse = self._solved_results.get("initial_rmse", 0.0) if self._solved_results else 0.0
        final_rmse = self._solved_results.get("final_rmse", 0.0) if self._solved_results else 0.0
        pct_improve = ((init_rmse - final_rmse) / init_rmse) * 100.0 if init_rmse > 1e-6 else 0.0

        applied_banner = (
            f"<div style='background-color: #e8f5e9; border: 1px solid #4caf50; border-radius: 4px; padding: 8px;'>"
            f"<b style='color: #2e7d32;'>✔ Strip Adjustment Applied to {modified_count} Tiles!</b><br>"
            f"Initial Overlap RMSE: <b>{init_rmse*100:.1f} cm</b>  ➜  "
            f"Adjusted Overlap RMSE: <b>{final_rmse*100:.1f} cm</b> "
            f"<span style='color: {'#2e7d32' if pct_improve >= 0 else '#d32f2f'}; font-weight: bold;'>"
            f"({pct_improve:+.1f}% {'improvement' if pct_improve >= 0 else 'worse'})</span><br>"
            f"<i>Tile coordinates have been updated on disk with .bak backups.<br>"
            f"You can now run another pass (e.g. Step 3 Drift) to adjust from the new baseline, or close this dialog.</i>"
            f"</div>"
        )
        self._diag_label.setText(applied_banner)

        QMessageBox.information(
            self, "Strip Adjustment Applied",
            f"Successfully applied strip adjustment to {modified_count} tiles!\n\n"
            f"Tile coordinates on disk have been updated.\n"
            f"You can now re-run calculation to verify the new baseline or close the dialog.",
        )

    def _on_apply_error(self, err: str):
        self._calc_btn.setEnabled(True)
        self._apply_btn.setEnabled(True)
        self._cancel_btn.setVisible(False)
        self._progress.setVisible(False)
        self._check_backup_status()
        self._status_label.setText(f"Adjustment interrupted: {err}")
        QMessageBox.warning(self, "Strip Adjustment Interrupted", f"Adjustment could not be fully applied:\n{err}")

    def _on_revert_backups(self):
        """Restore all modified tiles from their original .las.bak backups."""
        if not self._project_dir:
            return

        tdir = Path(self._project_dir) / "tiles"
        if not tdir.is_dir():
            return

        bak_files = list(tdir.glob("*.las.bak"))
        if not bak_files:
            QMessageBox.information(self, "No Backups Found", "No tile backup (.bak) files were found to revert.")
            return

        reply = QMessageBox.question(
            self,
            "Revert Tiles to Backup",
            f"Are you sure you want to revert {len(bak_files)} tiles to their original pre-adjustment coordinates?\n\n"
            f"All strip adjustment changes made to these tiles will be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self._calc_btn.setEnabled(False)
        self._apply_btn.setEnabled(False)
        self._revert_btn.setEnabled(False)
        self._progress.setVisible(True)
        self._progress.setValue(0)

        import laspy
        reverted_count = 0
        db_updates = []
        n_total = len(bak_files)

        for i, bak_path in enumerate(bak_files):
            pct = ((i + 1) / max(1, n_total)) * 100.0
            self._progress.setValue(int(pct))
            tid = bak_path.name[:-8]  # strip ".las.bak"
            self._status_label.setText(f"Reverting {tid} from backup…")

            orig_path = bak_path.with_name(f"{tid}.las")
            try:
                shutil.copy2(bak_path, orig_path)
                os.remove(bak_path)
                reverted_count += 1

                if self._tm and hasattr(self._tm, "_point_cache"):
                    self._tm._point_cache.pop(tid, None)

                if self._db:
                    try:
                        las = laspy.read(orig_path)
                        bbox = (float(las.x.min()), float(las.y.min()), float(las.x.max()), float(las.y.max()))
                        db_updates.append((tid, bbox, len(las.x)))
                    except Exception:
                        pass
            except Exception as exc:
                logger.error("Failed to restore backup %s: %s", bak_path, exc)

        if self._db and db_updates:
            try:
                with self._db.connect() as conn:
                    for tid, bbox, pt_cnt in db_updates:
                        self._db.update_tile_bbox(conn, tid, bbox, point_count=pt_cnt)
            except Exception as exc:
                logger.warning("Failed to batch update bboxes on revert: %s", exc)

        if self._tm and hasattr(self._tm, "_point_cache"):
            self._tm._point_cache.clear()

        self._progress.setVisible(False)
        self._calc_btn.setEnabled(True)
        self._check_backup_status()
        self._solved_results = None
        self._diag_label.setText("Tiles reverted to pre-adjustment state. Re-run calculation if needed.")
        self._status_label.setText(f"Successfully reverted {reverted_count} tiles from backup.")

        QMessageBox.information(
            self,
            "Revert Complete",
            f"Successfully reverted {reverted_count} tiles from their .bak backups to original state.",
        )

    def reject(self):
        """Cancel background threads cleanly if dialog is closed."""
        if self._worker and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(1000)
        if self._apply_worker and self._apply_worker.isRunning():
            self._apply_worker.request_cancel()
            self._apply_worker.wait(1000)
        super().reject()

