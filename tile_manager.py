"""
LiDAR Workbench — Tile Manager.

Handles LAS/LAZ file import, spatial tiling, metadata tracking,
and lazy data loading for the view system.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np

try:
    import laspy
    HAS_LASPY = True
except ImportError:
    HAS_LASPY = False
    laspy = None  # type: ignore[assignment]

try:
    from scipy.spatial import KDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from .config import (
    DEFAULT_MIN_POINTS_PER_TILE,
    DEFAULT_TILE_OVERLAP_M,
    DEFAULT_TILE_SIZE_M,
    TARGET_POINTS_PER_TILE,
    TileStatus,
)
from .database import Database
from .project_manager import ProjectManager

logger = logging.getLogger("lidar_workbench.tile_manager")


def subset_point_data(
    data: Dict[str, Any], indices: np.ndarray
) -> Dict[str, Any]:
    """Return a per-point dict subset by ``indices``.

    ``load_tile_points_full`` stores extra dimensions under the nested
    ``"extra_dims"`` key (a ``name → array`` dict).  A naive
    ``{k: v[indices] for k, v in data.items()}`` fails on that nested dict,
    so this helper sub-samples every per-point array, including nested
    extra dimensions.
    """
    subset: Dict[str, Any] = {}
    for key, value in data.items():
        if key == "extra_dims":
            if isinstance(value, dict):
                subset[key] = {
                    name: arr[indices]
                    for name, arr in value.items()
                    if isinstance(arr, np.ndarray)
                }
            continue
        if isinstance(value, np.ndarray):
            subset[key] = value[indices]
    return subset

# Type aliases
PointCloud = Tuple[np.ndarray, np.ndarray, np.ndarray]  # (x, y, z)

# ── Structured dtype for per-file tile chunk flushing ──────────────
# All 21 point attributes in a single numpy structured array so we can
# raw-binary append to disk without per-attribute file explosion.
_TILE_CHUNK_DTYPE = np.dtype([
    ("x", "f8"), ("y", "f8"), ("z", "f8"),
    ("classification", "u1"), ("intensity", "u2"),
    ("return_number", "u1"), ("number_of_returns", "u1"),
    ("point_source_id", "u2"), ("gps_time", "f8"),
    ("scan_angle_rank", "i1"), ("scan_angle", "f8"),
    ("scan_direction_flag", "u1"), ("edge_of_flight_line", "u1"),
    ("user_data", "u1"),
    ("red", "u2"), ("green", "u2"), ("blue", "u2"),
    ("key_point", "u1"), ("synthetic", "u1"),
    ("withheld", "u1"), ("overlap", "u1"),
])

# Mapping from buffer keys to structured-array field names
_TILE_BUF_TO_CHUNK: Dict[str, str] = {
    "x": "x", "y": "y", "z": "z",
    "cl": "classification", "in": "intensity",
    "rn": "return_number", "nr": "number_of_returns",
    "src": "point_source_id", "gt": "gps_time",
    "sar": "scan_angle_rank", "sa": "scan_angle",
    "sdf": "scan_direction_flag", "efl": "edge_of_flight_line",
    "ud": "user_data",
    "red": "red", "grn": "green", "blu": "blue",
    "kp": "key_point", "syn": "synthetic",
    "wh": "withheld", "ov": "overlap",
}
BBox = Tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y)


def _make_chunk_dtype(extra_dims: Dict[str, Any]) -> np.dtype:
    """Build the tile chunk structured dtype: base fields + extra dims."""
    fields = [(name, _TILE_CHUNK_DTYPE.fields[name][0])
              for name in _TILE_CHUNK_DTYPE.names]
    for name in sorted(extra_dims):
        fields.append((name, np.dtype(extra_dims[name])))
    return np.dtype(fields)


class TileManager:
    """
    Manages tile import, creation, and data access.

    Coordinates between the project manager (directory layout) and the
    database (metadata).  Performs spatial tiling of flight strips into
    regularly-sized tiles.

    Usage::

        tm = TileManager(project_manager, database)
        tile_ids = tm.import_las_directory("/data/flight_strips/")
        points = tm.load_tile_points("tile_001")
    """

    def __init__(self, project_manager: ProjectManager, database: Database) -> None:
        """
        Args:
            project_manager: Initialised :class:`ProjectManager`.
            database:        Initialised :class:`Database`.
        """
        if not HAS_LASPY:
            logger.warning(
                "laspy is not installed. LAS/LAZ import will raise RuntimeError. "
                "Install with: pip install laspy"
            )
        self._pm = project_manager
        self._db = database
        self._point_cache: Dict[str, PointCloud] = {}  # simple in-memory cache

    # ── import ─────────────────────────────────────────────────────

    def import_las_directory(
        self,
        directory: str | Path,
        tile_size_m: Optional[float] = None,
        overlap_m: Optional[float] = None,
        target_points_per_tile: Optional[int] = None,
        min_points_per_tile: Optional[int] = None,
        sensor_type: str = '',
        scanner_override: str = '',
        crs_epsg: Optional[int] = None,
        crs_wkt: Optional[str] = None,
        vertical_crs_epsg: Optional[int] = None,
        progress_callback: Optional[callable] = None,
    ) -> List[str]:
        """
        Import all LAS/LAZ files from a directory into the project.

        Streams each file once in chunks, bins points into the tile grid
        using vectorised numpy, and writes tiles incrementally.  Each
        input file is assigned a sequential flight-line number stored in
        ``point_source_id``.

        Args:
            directory:              Path to a directory containing ``.las`` / ``.laz`` files.
            tile_size_m:            Tile edge length in meters.  When ``None``, computed
                                    automatically from point density to hit the target
                                    points per tile.
            overlap_m:              Overlap between adjacent tiles in meters.
            target_points_per_tile: Target point count for auto-detect tile sizing
                                    (default ``TARGET_POINTS_PER_TILE``, ~1.5 M).
            min_points_per_tile:    Skip tiles with fewer than this many points
                                    (default ``DEFAULT_MIN_POINTS_PER_TILE``, 0).
            sensor_type:            ``'topo'`` for topography, ``'bathy'`` for bathymetry,
                                    or ``''`` to leave unset.
            scanner_override:       Manual scanner name override (ignores filename detection
                                    and LAS header).  Use when filenames don't encode the sensor.
            crs_epsg:               EPSG code for the CRS. Overrides auto-detection when set.
            crs_wkt:                OGC WKT string for the CRS. Used when *crs_epsg* is not set.
            progress_callback:      Optional ``callable(step: str, pct: float)`` for progress
                                    reporting.

        Returns:
            List of tile IDs that were imported.

        Raises:
            RuntimeError: If ``laspy`` is not installed.
            FileNotFoundError: If the directory does not exist.
        """
        if not HAS_LASPY:
            raise RuntimeError("laspy is required for LAS/LAZ import")

        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory}")

        las_files = sorted(
            list(directory.glob("*.las")) + list(directory.glob("*.laz"))
        )
        if not las_files:
            logger.warning("No .las/.laz files found in %s", directory)
            return []

        logger.info("Found %d LAS/LAZ file(s) in %s", len(las_files), directory)

        # ── Phase 1: read headers ──────────────────────────────────
        if progress_callback:
            progress_callback("Reading LAS headers…", 0.0)

        all_bboxes: List[BBox] = []
        total_points = 0
        header_infos: List[Dict[str, Any]] = []
        flight_line_counter = 0  # auto-increment when file has no flight line
        header_template: Optional[dict] = None  # captured from first file
        # Union extra dimensions across all files (different scanners may differ)
        _union_extra_dims: Dict[str, Any] = {}  # name → dtype
        _template_format_id: Optional[int] = None

        for i, las_path in enumerate(las_files):
            try:
                # Snapshot header template from the first readable file,
                # then union extra dimensions from every file.
                try:
                    file_tmpl = _read_las_header_template(las_path)
                    fmt_id = file_tmpl["point_format_id"]
                    # Warn if point formats differ across files
                    if _template_format_id is not None and fmt_id != _template_format_id:
                        logger.warning(
                            "Point format mismatch: %s is format %d, previous files were format %d. "
                            "Output will use format %d, some attributes may be missing.",
                            las_path.name, fmt_id, _template_format_id, _template_format_id,
                        )
                    # Capture first file's template as base
                    if header_template is None:
                        header_template = file_tmpl
                        _template_format_id = fmt_id
                        logger.info(
                            "Header template from %s: format %d, %d VLR(s), %d extra dim(s)",
                            las_path.name, fmt_id,
                            len(header_template["vlrs"]),
                            len(header_template["extra_dimensions"]),
                        )
                    # Union extra dimensions from all files
                    for dim_name, dim_dtype in file_tmpl["extra_dimensions"]:
                        if dim_name in _union_extra_dims:
                            if _union_extra_dims[dim_name] != dim_dtype:
                                logger.warning(
                                    "Extra dim %r dtype conflict (%s vs %s) — keeping %s",
                                    dim_name, _union_extra_dims[dim_name],
                                    dim_dtype, _union_extra_dims[dim_name],
                                )
                        else:
                            _union_extra_dims[dim_name] = dim_dtype
                except Exception as exc:
                    if header_template is None:
                        logger.warning("Could not read header template from %s: %s", las_path, exc)

                with laspy.open(las_path) as reader:
                    hdr = reader.header
                    bbox: BBox = (hdr.x_min, hdr.y_min, hdr.x_max, hdr.y_max)
                    n_pts = hdr.point_count
                    all_bboxes.append(bbox)
                    total_points += n_pts

                # Extended metadata
                meta = _read_las_header_meta(las_path)

                # Flight-line number: use file_source_id if available, else auto-increment
                file_fl = meta["file_source_id"]
                if file_fl and file_fl > 0:
                    flight_line = int(file_fl)
                else:
                    flight_line_counter += 1
                    flight_line = flight_line_counter

                # Scanner detection: explicit override > filename > header system_id
                scanner = scanner_override.strip().lower() if scanner_override else ''
                if not scanner:
                    scanner = _detect_scanner_from_filename(las_path)
                if not scanner:
                    sid = meta["system_id"].strip()
                    if sid and sid.lower() not in ('', 'default', 'none'):
                        scanner = sid.lower()

                # Sensor type: explicit > auto-detect from scanner > ''
                file_sensor_type = sensor_type
                if not file_sensor_type and scanner:
                    file_sensor_type = _detect_sensor_type(scanner, las_path)

                header_infos.append({
                    "path": las_path,
                    "bbox": bbox,
                    "point_count": n_pts,
                    "version": meta["version"],
                    "flight_line": flight_line,
                    "scanner": scanner,
                    "sensor_type": file_sensor_type,
                })
            except Exception as exc:
                logger.error("Failed to read header of %s: %s", las_path, exc)
                continue
            if progress_callback:
                progress_callback("Reading headers…", (i + 1) / len(las_files) * 5.0)

        if not header_infos:
            logger.warning("No readable LAS/LAZ files found")
            return []

        # Fallback template if we couldn't read any header
        if header_template is None:
            header_template = {
                "version": "1.4",
                "point_format_id": 6,
                "extra_dimensions": [],
                "vlrs": [],
                "x_scale": 0.001,
                "y_scale": 0.001,
                "z_scale": 0.001,
            }
        else:
            # Replace file-specific list with the union across all files
            header_template["extra_dimensions"] = list(_union_extra_dims.items())  # [(name, dtype), ...]

        # Extra dims carried through the streaming chunk pipeline
        extra_dim_names: List[str] = sorted(_union_extra_dims.keys())
        chunk_dtype = _make_chunk_dtype(_union_extra_dims) if _union_extra_dims else _TILE_CHUNK_DTYPE

        # ── Phase 2: compute grid ───────────────────────────────────
        global_bbox: BBox = (
            min(b[0] for b in all_bboxes),
            min(b[1] for b in all_bboxes),
            max(b[2] for b in all_bboxes),
            max(b[3] for b in all_bboxes),
        )
        area_m2 = (global_bbox[2] - global_bbox[0]) * (global_bbox[3] - global_bbox[1])
        point_density = total_points / area_m2 if area_m2 > 0 else 0.0

        # Apply defaults for new optional params
        if target_points_per_tile is None:
            target_points_per_tile = TARGET_POINTS_PER_TILE
        if min_points_per_tile is None:
            min_points_per_tile = DEFAULT_MIN_POINTS_PER_TILE

        if tile_size_m is None:
            if point_density > 0:
                tile_area = target_points_per_tile / point_density
                tile_size_m = np.sqrt(tile_area)
                tile_size_m = max(50.0, round(tile_size_m / 50.0) * 50.0)
            else:
                tile_size_m = DEFAULT_TILE_SIZE_M
        overlap_m = overlap_m if overlap_m is not None else DEFAULT_TILE_OVERLAP_M

        # Persist the actual tiling parameters so later exports (e.g. LAS
        # cut-to-core export) know the real overlap.
        if self._pm.is_open:
            self._pm.metadata["tile_size_m"] = float(tile_size_m)
            self._pm.metadata["tile_overlap_m"] = float(overlap_m)
            if crs_epsg is not None:
                self._pm.metadata["crs_epsg"] = int(crs_epsg)
            if vertical_crs_epsg is not None:
                self._pm.metadata["vertical_crs_epsg"] = int(vertical_crs_epsg)
            if crs_wkt:
                self._pm.metadata["crs_wkt"] = str(crs_wkt)
            try:
                self._pm.save()
            except Exception:
                logger.warning("Could not persist tiling parameters to project.json")

        tile_bboxes = _compute_tile_grid(global_bbox, tile_size_m, overlap_m)
        # Grid origin for tile-index math
        grid_x0, grid_y0 = global_bbox[0], global_bbox[1]
        stride = tile_size_m - overlap_m
        if stride <= 0:
            stride = tile_size_m
        grid_cols = int(np.ceil((global_bbox[2] - grid_x0) / stride))

        logger.info(
            "Global bbox: (%.2f, %.2f) – (%.2f, %.2f), %d pts, density %.2f pts/m², "
            "%d tile(s) @ %.0f m",
            *global_bbox, total_points, point_density, len(tile_bboxes), tile_size_m,
        )

        if progress_callback:
            progress_callback(f"Importing {len(las_files)} file(s) → {len(tile_bboxes)} tile(s)…", 5.0)

        # ── Phase 3: stream files, append directly to per-tile local SSD bin ──
        tiles_dir = self._pm.tiles_dir
        assert tiles_dir is not None

        # Prefer configured local SSD temp dir for intermediate bins so network/NAS projects
        # avoid 5x read/write SMB churn (only 1 sequential .las write hits the NAS).
        import tempfile as _tempfile
        from .config import get_temp_dir as _get_temp_dir
        base_tmp_dir = _get_temp_dir()
        est_bin_bytes = int(total_points * chunk_dtype.itemsize * 1.25) + (1024 ** 3)
        use_local_tmp = False
        try:
            tmp_free = shutil.disk_usage(str(base_tmp_dir)).free
            use_local_tmp = tmp_free >= est_bin_bytes
        except Exception:
            use_local_tmp = False

        if use_local_tmp:
            chunk_dir = Path(_tempfile.mkdtemp(prefix="lw_import_", dir=str(base_tmp_dir)))
            logger.info("Using local SSD temp staging dir: %s", chunk_dir)
        else:
            chunk_dir = tiles_dir / ".tmp_import"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            for stale in chunk_dir.glob("*.bin"):
                stale.unlink()

        # Cumulative metadata trackers (tiny — just counter dicts)
        tile_scanner_map: Dict[int, Dict[str, int]] = {}
        tile_sensor_type_map: Dict[int, Dict[str, int]] = {}
        tile_fl_sensor_types: Dict[int, Dict[int, str]] = {}
        tile_total_points: Dict[int, int] = {}  # running total across flushed chunks

        imported_ids: List[str] = []
        total_processed = 0

        from concurrent.futures import ThreadPoolExecutor, as_completed
        from threading import Lock

        meta_lock = Lock()
        tile_locks: Dict[int, Lock] = {}
        tile_locks_guard = Lock()
        max_rows = int(np.ceil((global_bbox[3] - grid_y0) / stride))

        # Auto-tune parallel flightline readers:
        # - Up to 4 workers for .laz (CPU-bound decompression) or local SSD files
        # - 2 workers for uncompressed .las on UNC network shares to avoid NAS seek thrashing
        has_laz = any(info["path"].suffix.lower() == ".laz" for info in header_infos)
        is_unc_src = str(directory).startswith("\\\\")
        cpu_cap = max(1, min(4, (os.cpu_count() or 2)))
        n_read_workers = min(len(header_infos), cpu_cap if (has_laz or not is_unc_src) else 2)

        def _process_input_file(file_idx: int, info: dict) -> None:
            nonlocal total_processed
            flight_line = info["flight_line"]
            las_path = info["path"]
            sc_name = info.get("scanner", '')
            st = info.get("sensor_type", '')

            local_buffers: Dict[int, Dict[str, list]] = {}
            local_sc: Dict[int, int] = {}
            local_st: Dict[int, int] = {}
            local_fl_tiles: set[int] = set()
            buffered_pts = 0
            FLUSH_THRESHOLD = 4_000_000  # Keep per-worker RAM bounded when running 4 workers

            def _do_flush():
                nonlocal buffered_pts
                if not local_buffers:
                    return
                flushed = _flush_tile_buffers(
                    local_buffers, chunk_dir, file_idx,
                    chunk_dtype=chunk_dtype, extra_dim_names=extra_dim_names,
                    tile_locks=tile_locks, tile_locks_guard=tile_locks_guard,
                )
                with meta_lock:
                    for tidx_f, n_f in flushed.items():
                        tile_total_points[tidx_f] = tile_total_points.get(tidx_f, 0) + n_f
                local_buffers.clear()
                buffered_pts = 0

            try:
                with laspy.open(las_path) as reader:
                    for chunk in reader.chunk_iterator(1_000_000):
                        n = len(chunk)
                        x = np.array(chunk.x, dtype=np.float64)
                        y = np.array(chunk.y, dtype=np.float64)

                        col = ((x - grid_x0) / stride).astype(np.int64)
                        row = ((y - grid_y0) / stride).astype(np.int64)
                        col = np.clip(col, 0, grid_cols - 1)
                        row = np.clip(row, 0, max_rows - 1)
                        tile_idx_arr = row * grid_cols + col

                        z = np.array(chunk.z, dtype=np.float64)
                        cl = _safe_attr(chunk, "classification", np.uint8, 0)
                        intens = _safe_attr(chunk, "intensity", np.uint16, 0)
                        rn = _safe_attr(chunk, "return_number", np.uint8, 1)
                        nr = _safe_attr(chunk, "number_of_returns", np.uint8, 1)
                        src = np.full(n, flight_line, dtype=np.uint16)
                        gt  = _safe_attr(chunk, "gps_time", np.float64, 0.0)
                        sar = _safe_attr(chunk, "scan_angle_rank", np.int8, 0)
                        sa_deg = _safe_attr(chunk, "scan_angle", np.float64, 0.0)
                        sdf = _safe_attr(chunk, "scan_direction_flag", np.uint8, 0)
                        efl = _safe_attr(chunk, "edge_of_flight_line", np.uint8, 0)
                        ud  = _safe_attr(chunk, "user_data", np.uint8, 0)
                        red = _safe_attr(chunk, "red", np.uint16, 0)
                        grn = _safe_attr(chunk, "green", np.uint16, 0)
                        blu = _safe_attr(chunk, "blue", np.uint16, 0)
                        kp  = _safe_attr(chunk, "key_point", np.uint8, 0)
                        syn = _safe_attr(chunk, "synthetic", np.uint8, 0)
                        wh  = _safe_attr(chunk, "withheld", np.uint8, 0)
                        ov  = _safe_attr(chunk, "overlap", np.uint8, 0)

                        extra_arrs = {
                            name: _safe_attr(chunk, name, _union_extra_dims[name], 0)
                            for name in extra_dim_names
                        }

                        order = np.argsort(tile_idx_arr, kind="mergesort")
                        sorted_tidx = tile_idx_arr[order]
                        uniq_tidx, starts = np.unique(sorted_tidx, return_index=True)
                        ends = np.append(starts[1:], len(order))

                        x_s, y_s, z_s = x[order], y[order], z[order]
                        cl_s, in_s = cl[order], intens[order]
                        rn_s, nr_s, src_s = rn[order], nr[order], src[order]
                        gt_s, sar_s, sa_s = gt[order], sar[order], sa_deg[order]
                        sdf_s, efl_s, ud_s = sdf[order], efl[order], ud[order]
                        red_s, grn_s, blu_s = red[order], grn[order], blu[order]
                        kp_s, syn_s, wh_s, ov_s = kp[order], syn[order], wh[order], ov[order]
                        extra_sorted = {name: extra_arrs[name][order] for name in extra_dim_names}

                        for tidx_val, s_i, e_i in zip(uniq_tidx, starts, ends):
                            tidx = int(tidx_val)
                            cnt = int(e_i - s_i)
                            if tidx not in local_buffers:
                                local_buffers[tidx] = {
                                    "x": [], "y": [], "z": [],
                                    "cl": [], "in": [], "rn": [], "nr": [], "src": [],
                                    "gt": [], "sar": [], "sa": [], "sdf": [], "efl": [], "ud": [],
                                    "red": [], "grn": [], "blu": [],
                                    "kp": [], "syn": [], "wh": [], "ov": [],
                                    **{name: [] for name in extra_dim_names},
                                }
                            buf = local_buffers[tidx]
                            buf["x"].append(x_s[s_i:e_i])
                            buf["y"].append(y_s[s_i:e_i])
                            buf["z"].append(z_s[s_i:e_i])
                            buf["cl"].append(cl_s[s_i:e_i])
                            buf["in"].append(in_s[s_i:e_i])
                            buf["rn"].append(rn_s[s_i:e_i])
                            buf["nr"].append(nr_s[s_i:e_i])
                            buf["src"].append(src_s[s_i:e_i])
                            buf["gt"].append(gt_s[s_i:e_i])
                            buf["sar"].append(sar_s[s_i:e_i])
                            buf["sa"].append(sa_s[s_i:e_i])
                            buf["sdf"].append(sdf_s[s_i:e_i])
                            buf["efl"].append(efl_s[s_i:e_i])
                            buf["ud"].append(ud_s[s_i:e_i])
                            buf["red"].append(red_s[s_i:e_i])
                            buf["grn"].append(grn_s[s_i:e_i])
                            buf["blu"].append(blu_s[s_i:e_i])
                            buf["kp"].append(kp_s[s_i:e_i])
                            buf["syn"].append(syn_s[s_i:e_i])
                            buf["wh"].append(wh_s[s_i:e_i])
                            buf["ov"].append(ov_s[s_i:e_i])
                            for name in extra_dim_names:
                                buf[name].append(extra_sorted[name][s_i:e_i])
                            local_sc[tidx] = local_sc.get(tidx, 0) + cnt
                            local_st[tidx] = local_st.get(tidx, 0) + cnt
                            local_fl_tiles.add(tidx)

                        buffered_pts += n
                        if buffered_pts >= FLUSH_THRESHOLD:
                            _do_flush()

                        with meta_lock:
                            total_processed += n
                            tp_snap = total_processed
                        if progress_callback:
                            pct = 5.0 + (tp_snap / max(1, total_points)) * 85.0
                            progress_callback(
                                f"Importing ({n_read_workers}× parallel) — {tp_snap / max(1, total_points) * 100:.0f}%",
                                pct,
                            )

                _do_flush()
                with meta_lock:
                    for tidx_m, cnt_m in local_sc.items():
                        d_sc = tile_scanner_map.setdefault(tidx_m, {})
                        d_sc[sc_name] = d_sc.get(sc_name, 0) + cnt_m
                    for tidx_m, cnt_m in local_st.items():
                        d_st = tile_sensor_type_map.setdefault(tidx_m, {})
                        d_st[st] = d_st.get(st, 0) + cnt_m
                    for tidx_m in local_fl_tiles:
                        d_fl = tile_fl_sensor_types.setdefault(tidx_m, {})
                        d_fl[flight_line] = st if st else ''
            except Exception as exc:
                logger.error("Error reading %s: %s", las_path, exc)
                local_buffers.clear()

        if n_read_workers > 1:
            logger.info("Phase 3: reading %d input file(s) with %d parallel workers", len(header_infos), n_read_workers)
            with ThreadPoolExecutor(max_workers=n_read_workers) as read_pool:
                futs = [read_pool.submit(_process_input_file, idx, inf) for idx, inf in enumerate(header_infos)]
                for fut in as_completed(futs):
                    fut.result()
        else:
            for idx, inf in enumerate(header_infos):
                _process_input_file(idx, inf)

        # ── Phase 4: build LAS tiles in parallel on local SSD, then pipeline-copy to tiles_dir ──
        # Building LAS locally avoids slow SMB random seeks/header rewrites on NAS shares;
        # when chunk_dir and tiles_dir are on the same drive, os.replace() is an instant O(1) move.
        if progress_callback:
            progress_callback("Building & transferring final LAS tiles…", 90.0)

        from concurrent.futures import ThreadPoolExecutor, as_completed

        tile_idxs = sorted(tile_total_points.keys())
        same_drive = (
            os.path.splitdrive(str(chunk_dir.resolve()))[0].lower()
            == os.path.splitdrive(str(tiles_dir.resolve()))[0].lower()
        )
        _COPY_BUF = 8 * 1024 * 1024  # 8 MB sequential buffer for max SMB/NAS throughput

        def _build_and_transfer_tile(tidx: int):
            bin_path = chunk_dir / f"tile_{tidx:04d}.bin"
            if not bin_path.is_file():
                return None

            data = np.fromfile(str(bin_path), dtype=chunk_dtype)
            try:
                bin_path.unlink()
            except OSError:
                pass

            n_pts = len(data)
            if n_pts < min_points_per_tile:
                return None

            xs = data["x"]; ys = data["y"]; zs = data["z"]
            cls = data["classification"]; intens = data["intensity"]
            rns = data["return_number"]; nrs = data["number_of_returns"]
            srcs = data["point_source_id"]; gts = data["gps_time"]
            sars = data["scan_angle_rank"]; sa_degs = data["scan_angle"]
            sdfs = data["scan_direction_flag"]; efls = data["edge_of_flight_line"]
            uds = data["user_data"]
            reds = data["red"]; grns = data["green"]; blus = data["blue"]
            kps = data["key_point"]; syns = data["synthetic"]
            whs = data["withheld"]; ovs = data["overlap"]
            extra_vals = {name: data[name] for name in extra_dim_names}
            del data  # free structured array immediately

            tile_id = f"tile_{tidx:04d}"
            local_las = chunk_dir / f"{tile_id}.las"
            final_las = tiles_dir / f"{tile_id}.las"

            # 1. Pack & write LAS on fast local SSD (zero SMB seeks)
            _write_las_file(
                local_las, xs, ys, zs,
                classes=cls, intensities=intens,
                return_numbers=rns, num_returns=nrs,
                point_source_ids=srcs,
                gps_times=gts, scan_angle_ranks=sars,
                scan_angles=sa_degs,
                scan_direction_flags=sdfs, edge_of_flight_lines=efls,
                user_data_array=uds,
                reds=reds, greens=grns, blues=blus,
                key_points=kps, synthetics=syns,
                withhelds=whs, overlaps=ovs,
                extra_dims=extra_vals,
                header_template=header_template,
            )

            # 2. Move (instant if same drive) or 8 MB sequential stream copy to NAS
            if same_drive:
                os.replace(str(local_las), str(final_las))
            else:
                with open(local_las, "rb", buffering=_COPY_BUF) as fsrc, \
                     open(final_las, "wb", buffering=_COPY_BUF) as fdst:
                    shutil.copyfileobj(fsrc, fdst, length=_COPY_BUF)
                try:
                    local_las.unlink()
                except OSError:
                    pass

            # Dominant scanner & flight line
            sc_map = tile_scanner_map.get(tidx, {})
            dominant_scanner = ''
            all_scanner_names: List[str] = []
            if sc_map:
                sorted_scanners = sorted(sc_map.items(), key=lambda kv: kv[1], reverse=True)
                dominant_scanner = sorted_scanners[0][0] if sorted_scanners[0][0] else ''
                all_scanner_names = [s for s, _ in sorted_scanners if s]

            if len(srcs) > 0:
                flight_line_val = int(np.bincount(srcs.astype(np.int64)).argmax())
            else:
                flight_line_val = 0

            st_map = tile_sensor_type_map.get(tidx, {})
            dominant_sensor_type = sensor_type
            if not dominant_sensor_type and st_map:
                best_st = max(st_map.items(), key=lambda kv: kv[1])
                dominant_sensor_type = best_st[0] if best_st[0] else ''

            return (
                tidx, tile_id, n_pts, flight_line_val,
                dominant_scanner, all_scanner_names, dominant_sensor_type,
            )

        n_workers = min(4, max(1, (os.cpu_count() or 2)))
        done_tiles = 0
        with self._db.connect() as conn:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_build_and_transfer_tile, tidx) for tidx in tile_idxs]
                for fut in as_completed(futures):
                    res = fut.result()
                    done_tiles += 1
                    if res is not None:
                        (
                            tidx, tile_id, n_pts, flight_line_val,
                            dominant_scanner, all_scanner_names, dominant_sensor_type,
                        ) = res
                        self._db.insert_tile(
                            conn, tile_id=tile_id, filename=f"{tile_id}.las",
                            bbox=tile_bboxes[tidx], point_count=n_pts,
                            flight_line=flight_line_val,
                            scanner=dominant_scanner,
                            all_scanners=all_scanner_names,
                            sensor_type=dominant_sensor_type,
                            flightline_sensor_types=tile_fl_sensor_types.get(tidx),
                            crs_epsg=crs_epsg,
                            crs_wkt=crs_wkt,
                            status=TileStatus.IMPORTED,
                        )
                        imported_ids.append(tile_id)
                    if progress_callback:
                        pct = 90.0 + (done_tiles / max(1, len(tile_idxs))) * 10.0
                        progress_callback(f"Tile {done_tiles}/{len(tile_idxs)}…", pct)

        imported_ids.sort()
        # Clean up staging directory
        shutil.rmtree(chunk_dir, ignore_errors=True)

        if progress_callback:
            progress_callback("Import complete", 100.0)

        logger.info("Imported %d tile(s) from %d file(s)", len(imported_ids), len(las_files))
        return imported_ids

    def import_existing_tiles(
        self,
        directory: str | Path,
        overlap_m: float = 0.0,
        min_points_per_tile: Optional[int] = None,
        sensor_type: str = '',
        scanner_override: str = '',
        crs_epsg: Optional[int] = None,
        crs_wkt: Optional[str] = None,
        vertical_crs_epsg: Optional[int] = None,
        progress_callback: Optional[callable] = None,
    ) -> List[str]:
        """
        Import already-tiled LAS/LAZ files directly as project tiles without retiling.

        When ``overlap_m > 0``, border points within ``overlap_m`` meters from
        spatially adjacent neighbor tiles are automatically appended to each tile
        so downstream algorithms (Ground, AutoFilter, Pointcept, Contours) have
        seamless overlap across tile edges.
        """
        if not HAS_LASPY:
            raise RuntimeError("laspy is required for importing LAS/LAZ files")
        if not self._pm.is_open:
            raise RuntimeError("No project is currently open")

        src_dir = Path(directory)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Directory not found: {src_dir}")

        las_files = sorted(
            p for p in src_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".las", ".laz")
        )
        if not las_files:
            raise FileNotFoundError(f"No .las or .laz files found in {src_dir}")

        if min_points_per_tile is None:
            min_points_per_tile = DEFAULT_MIN_POINTS_PER_TILE
        overlap_m = max(0.0, float(overlap_m or 0.0))

        tiles_dir = self._pm.tiles_dir
        assert tiles_dir is not None

        if progress_callback:
            progress_callback(f"Scanning {len(las_files)} existing tile header(s)…", 2.0)

        # Phase 1: scan all tile headers (fast, zero point reading)
        tile_entries: List[dict] = []
        used_ids: set[str] = set()
        for lf in las_files:
            try:
                with laspy.open(lf) as reader:
                    hdr = reader.header
                    n_pts = int(hdr.point_count)
                    bbox: BBox = (
                        float(hdr.mins[0]), float(hdr.mins[1]),
                        float(hdr.maxs[0]), float(hdr.maxs[1]),
                    )
                    sc_name = scanner_override or _detect_scanner_from_filename(lf)
            except Exception as exc:
                logger.warning("Skipping unreadable tile %s: %s", lf.name, exc)
                continue

            if n_pts < min_points_per_tile or n_pts == 0:
                continue

            base_id = lf.stem
            tid = base_id
            suffix = 1
            while tid in used_ids:
                tid = f"{base_id}_{suffix}"
                suffix += 1
            used_ids.add(tid)

            tile_entries.append({
                "path": lf,
                "tile_id": tid,
                "bbox": bbox,
                "point_count": n_pts,
                "scanner": sc_name,
            })

        if not tile_entries:
            raise ValueError("No valid tiles found meeting minimum point count.")

        # Estimate nominal tile size from median width/height
        widths = [max(e["bbox"][2] - e["bbox"][0], e["bbox"][3] - e["bbox"][1]) for e in tile_entries]
        nominal_size = float(np.median(widths)) if widths else DEFAULT_TILE_SIZE_M

        if self._pm.is_open:
            self._pm.metadata["tile_size_m"] = nominal_size
            self._pm.metadata["tile_overlap_m"] = float(overlap_m)
            if crs_epsg is not None:
                self._pm.metadata["crs_epsg"] = int(crs_epsg)
            if vertical_crs_epsg is not None:
                self._pm.metadata["vertical_crs_epsg"] = int(vertical_crs_epsg)
            if crs_wkt:
                self._pm.metadata["crs_wkt"] = str(crs_wkt)
            try:
                self._pm.save()
            except Exception:
                logger.warning("Could not persist tile import metadata to project.json")

        def _set_crs_vlr(hdr, wkt_str: Optional[str]) -> None:
            if not wkt_str:
                return
            try:
                hdr.vlrs = [v for v in hdr.vlrs if getattr(v, "record_id", None) != 2112]
                vlr = laspy.VLR(
                    user_id="LASF_Projection",
                    record_id=2112,
                    description="OGC WKT Coordinate System",
                    record_data=wkt_str.encode("utf-8") + b"\x00",
                )
                hdr.vlrs.append(vlr)
            except Exception:
                logger.debug("Could not write CRS VLR 2112", exc_info=True)

        imported_ids: List[str] = []
        n_tiles = len(tile_entries)

        with self._db.connect() as conn:
            for i, entry in enumerate(tile_entries):
                src_path: Path = entry["path"]
                tid: str = entry["tile_id"]
                x0, y0, x1, y1 = entry["bbox"]
                dest_path = tiles_dir / f"{tid}.las"

                if progress_callback:
                    pct = 5.0 + (i / max(n_tiles, 1)) * 90.0
                    progress_callback(f"Importing tile {i + 1}/{n_tiles}: {tid}…", pct)

                # Find overlapping neighbors if overlap_m > 0
                neighbors: List[dict] = []
                exp_bbox: BBox = (x0 - overlap_m, y0 - overlap_m, x1 + overlap_m, y1 + overlap_m)
                if overlap_m > 0.0:
                    for j, other in enumerate(tile_entries):
                        if j == i:
                            continue
                        ox0, oy0, ox1, oy1 = other["bbox"]
                        if ox1 >= exp_bbox[0] and ox0 <= exp_bbox[2] and oy1 >= exp_bbox[1] and oy0 <= exp_bbox[3]:
                            neighbors.append(other)

                if overlap_m <= 0.0 and src_path.suffix.lower() == ".las" and not crs_wkt:
                    shutil.copy2(src_path, dest_path)
                    final_n = entry["point_count"]
                    final_bbox = entry["bbox"]
                    flight_line_val = 0
                    try:
                        with laspy.open(dest_path) as r:
                            chunk = next(r.chunk_iterator(50_000), None)
                            if chunk is not None and hasattr(chunk, "point_source_id") and len(chunk) > 0:
                                flight_line_val = int(np.bincount(np.asarray(chunk.point_source_id, dtype=np.int64)).argmax())
                    except Exception:
                        pass
                else:
                    las = laspy.read(str(src_path))
                    if neighbors:
                        extra_x, extra_y, extra_z = [], [], []
                        extra_cls, extra_int, extra_rn, extra_nr, extra_src = [], [], [], [], []
                        extra_gt, extra_sar = [], []
                        for nb in neighbors:
                            try:
                                with laspy.open(str(nb["path"])) as nb_r:
                                    for ch in nb_r.chunk_iterator(500_000):
                                        cx = np.asarray(ch.x, dtype=np.float64)
                                        cy = np.asarray(ch.y, dtype=np.float64)
                                        in_exp = (
                                            (cx >= exp_bbox[0]) & (cx <= exp_bbox[2])
                                            & (cy >= exp_bbox[1]) & (cy <= exp_bbox[3])
                                        )
                                        if not np.any(in_exp):
                                            continue
                                        cnt = int(in_exp.sum())
                                        extra_x.append(cx[in_exp])
                                        extra_y.append(cy[in_exp])
                                        extra_z.append(np.asarray(ch.z, dtype=np.float64)[in_exp])
                                        extra_cls.append(np.asarray(ch.classification, dtype=np.uint8)[in_exp] if hasattr(ch, "classification") else np.zeros(cnt, dtype=np.uint8))
                                        extra_int.append(np.asarray(ch.intensity, dtype=np.uint16)[in_exp] if hasattr(ch, "intensity") else np.zeros(cnt, dtype=np.uint16))
                                        extra_rn.append(np.asarray(ch.return_number, dtype=np.uint8)[in_exp] if hasattr(ch, "return_number") else np.ones(cnt, dtype=np.uint8))
                                        extra_nr.append(np.asarray(ch.number_of_returns, dtype=np.uint8)[in_exp] if hasattr(ch, "number_of_returns") else np.ones(cnt, dtype=np.uint8))
                                        extra_src.append(np.asarray(ch.point_source_id, dtype=np.uint16)[in_exp] if hasattr(ch, "point_source_id") else np.zeros(cnt, dtype=np.uint16))
                                        extra_gt.append(np.asarray(ch.gps_time, dtype=np.float64)[in_exp] if hasattr(ch, "gps_time") else np.zeros(cnt, dtype=np.float64))
                                        extra_sar.append(np.asarray(ch.scan_angle_rank, dtype=np.int8)[in_exp] if hasattr(ch, "scan_angle_rank") else np.zeros(cnt, dtype=np.int8))
                            except Exception as exc:
                                logger.warning("Could not read neighbor %s for overlap: %s", nb["path"].name, exc)

                        if extra_x:
                            all_x = np.concatenate([np.asarray(las.x, dtype=np.float64)] + extra_x)
                            all_y = np.concatenate([np.asarray(las.y, dtype=np.float64)] + extra_y)
                            all_z = np.concatenate([np.asarray(las.z, dtype=np.float64)] + extra_z)
                            all_cls = np.concatenate([np.asarray(las.classification, dtype=np.uint8)] + extra_cls)
                            all_int = np.concatenate([np.asarray(las.intensity, dtype=np.uint16)] + extra_int)
                            all_rn = np.concatenate([np.asarray(las.return_number, dtype=np.uint8)] + extra_rn)
                            all_nr = np.concatenate([np.asarray(las.number_of_returns, dtype=np.uint8)] + extra_nr)
                            all_src = np.concatenate([np.asarray(las.point_source_id, dtype=np.uint16)] + extra_src)
                            all_gt = np.concatenate([np.asarray(las.gps_time, dtype=np.float64) if hasattr(las, "gps_time") else np.zeros(len(las.x), dtype=np.float64)] + extra_gt)
                            all_sar = np.concatenate([np.asarray(las.scan_angle_rank, dtype=np.int8) if hasattr(las, "scan_angle_rank") else np.zeros(len(las.x), dtype=np.int8)] + extra_sar)
                            _write_las_file(
                                dest_path, all_x, all_y, all_z,
                                classes=all_cls, intensities=all_int,
                                return_numbers=all_rn, num_returns=all_nr,
                                point_source_ids=all_src, gps_times=all_gt,
                                scan_angle_ranks=all_sar,
                                header_template=_read_las_header_template(src_path),
                            )
                            if crs_wkt:
                                out_las = laspy.read(str(dest_path))
                                _set_crs_vlr(out_las.header, crs_wkt)
                                out_las.write(str(dest_path))
                            final_n = len(all_x)
                            final_bbox = (float(all_x.min()), float(all_y.min()), float(all_x.max()), float(all_y.max()))
                            flight_line_val = int(np.bincount(all_src.astype(np.int64)).argmax()) if len(all_src) else 0
                        else:
                            _set_crs_vlr(las.header, crs_wkt)
                            las.write(str(dest_path))
                            final_n = len(las.x)
                            final_bbox = entry["bbox"]
                            srcs = np.asarray(las.point_source_id, dtype=np.int64) if hasattr(las, "point_source_id") else np.array([], dtype=np.int64)
                            flight_line_val = int(np.bincount(srcs).argmax()) if len(srcs) else 0
                    else:
                        _set_crs_vlr(las.header, crs_wkt)
                        las.write(str(dest_path))
                        final_n = len(las.x)
                        final_bbox = entry["bbox"]
                        srcs = np.asarray(las.point_source_id, dtype=np.int64) if hasattr(las, "point_source_id") else np.array([], dtype=np.int64)
                        flight_line_val = int(np.bincount(srcs).argmax()) if len(srcs) else 0

                sc = entry["scanner"]
                self._db.insert_tile(
                    conn,
                    tile_id=tid,
                    filename=f"{tid}.las",
                    bbox=final_bbox,
                    point_count=final_n,
                    flight_line=flight_line_val,
                    scanner=sc,
                    all_scanners=[sc] if sc else [],
                    sensor_type=sensor_type,
                    crs_epsg=crs_epsg,
                    crs_wkt=crs_wkt,
                    status=TileStatus.IMPORTED,
                )
                imported_ids.append(tid)

        if progress_callback:
            progress_callback("Import complete", 100.0)

        logger.info("Imported %d existing tile(s) (overlap=%.1fm)", len(imported_ids), overlap_m)
        return imported_ids

    # ── tile data access ───────────────────────────────────────────

    def load_tile_points(self, tile_id: str) -> Optional[PointCloud]:
        """
        Load all points for a tile as ``(x, y, z)`` numpy arrays.

        Uses a simple in-memory cache; for large projects the caller
        should manage cache eviction.

        Args:
            tile_id: Tile identifier.

        Returns:
            Tuple of ``(x, y, z)`` arrays or ``None`` if the tile is not found.
        """
        if tile_id in self._point_cache:
            return self._point_cache[tile_id]

        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            logger.warning("Tile %s not found in database", tile_id)
            return None

        tiles_dir = self._pm.tiles_dir
        assert tiles_dir is not None
        las_path = tiles_dir / tile_info["filename"]
        if not las_path.is_file():
            logger.warning("Tile file missing: %s", las_path)
            return None

        try:
            with laspy.open(las_path) as reader:
                las_data = reader.read()
                xs = np.array(las_data.x, dtype=np.float64)
                ys = np.array(las_data.y, dtype=np.float64)
                zs = np.array(las_data.z, dtype=np.float64)
        except Exception as exc:
            logger.error("Failed to load tile %s: %s", tile_id, exc)
            return None

        self._point_cache[tile_id] = (xs, ys, zs)
        # Bound cache to 8 most recent tiles to prevent unbounded RAM growth
        if len(self._point_cache) > 8:
            oldest_key = next(iter(self._point_cache))
            if oldest_key != tile_id:
                self._point_cache.pop(oldest_key, None)
        return (xs, ys, zs)

    def load_tile_points_full(self, tile_id: str) -> Optional[Dict[str, np.ndarray]]:
        """
        Load all point attributes for a tile.

        Returns a dict with keys ``x, y, z, classification, intensity,
        return_number, point_source_id, sensor_type`` (and optional LAS fields).
        ``sensor_type`` is encoded as 0=unknown, 1=topo, 2=bathy.  Each value is a 1-D numpy array.
        """
        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            return None

        tiles_dir = self._pm.tiles_dir
        assert tiles_dir is not None
        las_path = tiles_dir / tile_info["filename"]
        if not las_path.is_file():
            return None

        try:
            with laspy.open(las_path) as reader:
                las_data = reader.read()
                result = {
                    "x": np.array(las_data.x, dtype=np.float64),
                    "y": np.array(las_data.y, dtype=np.float64),
                    "z": np.array(las_data.z, dtype=np.float64),
                }
                # Optional fields
                _safe = lambda attr, dtype, default: (
                    np.array(getattr(las_data, attr), dtype=dtype)
                    if hasattr(las_data, attr) else
                    np.full(len(result["x"]), default, dtype=dtype)
                )
                result["classification"] = _safe("classification", np.uint8, 0)
                result["intensity"] = _safe("intensity", np.uint16, 0)
                result["return_number"] = _safe("return_number", np.uint8, 1)
                result["num_returns"] = _safe("num_returns", np.uint8, 1)
                result["point_source_id"] = _safe("point_source_id", np.uint16, 0)
                result["scan_direction_flag"] = _safe("scan_direction_flag", np.uint8, 0)
                result["edge_of_flight_line"] = _safe("edge_of_flight_line", np.uint8, 0)
                result["scan_angle_rank"] = _safe("scan_angle_rank", np.int8, 0)
                if hasattr(las_data, "scan_angle"):
                    result["scan_angle"] = np.array(las_data.scan_angle, dtype=np.float64)
                else:
                    result["scan_angle"] = result["scan_angle_rank"].astype(np.float64)
                result["user_data"] = _safe("user_data", np.uint8, 0)
                result["gps_time"] = _safe("gps_time", np.float64, 0.0)
                result["red"] = _safe("red", np.uint16, 0)
                result["green"] = _safe("green", np.uint16, 0)
                result["blue"] = _safe("blue", np.uint16, 0)
                result["key_point"] = _safe("key_point", np.uint8, 0)
                result["synthetic"] = _safe("synthetic", np.uint8, 0)
                result["withheld"] = _safe("withheld", np.uint8, 0)
                result["overlap"] = _safe("overlap", np.uint8, 0)

                # Extra dimensions (name → per-point values) — preserved so
                # downstream steps can carry them through rewrites.
                extra_dims: Dict[str, np.ndarray] = {}
                for ed in las_data.point_format.extra_dimensions:
                    name = ed.name
                    if hasattr(las_data, name):
                        extra_dims[name] = np.array(getattr(las_data, name))
                if extra_dims:
                    result["extra_dims"] = extra_dims

                # Build per-point sensor_type from flightline→sensor_type mapping
                fl_st_raw = tile_info.get("flightline_sensor_types", "{}")
                try:
                    fl_st_json: dict = json.loads(fl_st_raw) if isinstance(fl_st_raw, str) else fl_st_raw
                    # JSON keys are strings; convert to int
                    fl_to_st: Dict[int, int] = {}
                    for k, v in fl_st_json.items():
                        if v == "topo":
                            fl_to_st[int(k)] = 1
                        elif v == "bathy":
                            fl_to_st[int(k)] = 2
                    if fl_to_st:
                        src_ids = result["point_source_id"]
                        st_arr = np.zeros(len(result["x"]), dtype=np.uint8)
                        for fl, st_code in fl_to_st.items():
                            st_arr[src_ids == fl] = st_code
                        result["sensor_type"] = st_arr
                except Exception:
                    logger.debug("Could not parse flightline_sensor_types for %s", tile_id)

                return result
        except Exception as exc:
            logger.error("Failed to load tile %s: %s", tile_id, exc)
            return None

    def update_tile_classifications(
        self, tile_id: str, indices: np.ndarray, new_class: int
    ) -> bool:
        """
        Update the classification field for a subset of points in a tile.

        Args:
            tile_id:   Tile identifier.
            indices:   0-based indices of points to reclassify.
            new_class: New ASPRS classification code.

        Returns:
            ``True`` on success.
        """
        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            return False

        tiles_dir = self._pm.tiles_dir
        assert tiles_dir is not None
        las_path = tiles_dir / tile_info["filename"]
        if not las_path.is_file():
            return False

        # Backup before modifying
        backup_path = las_path.with_suffix(las_path.suffix + ".bak")
        if not backup_path.exists():
            import shutil
            shutil.copy2(las_path, backup_path)
            logger.debug("Backup created: %s", backup_path)

        try:
            las_data = laspy.read(las_path)
            old_classes = las_data.classification[indices].copy()
            las_data.classification[indices] = new_class
            las_data.write(str(las_path))
        except Exception as exc:
            logger.error("Failed to update classifications for %s: %s", tile_id, exc)
            return False

        # Invalidate cache
        self._point_cache.pop(tile_id, None)

        # Record edit
        with self._db.connect() as conn:
            self._db.add_edit_command(
                conn,
                tile_id,
                {
                    "type": "classify",
                    "point_indices": indices.tolist(),
                    "old_class": old_classes.tolist() if len(old_classes) > 0 else [],
                    "new_class": new_class,
                },
            )
            self._db.update_status(conn, tile_id, TileStatus.EDITED)

        logger.info("Updated %d point(s) in %s to class %d", len(indices), tile_id, new_class)
        return True

    def save_tile_classifications_full(
        self, tile_id: str, classifications: np.ndarray
    ) -> bool:
        """
        Commit in-memory classifications for an entire tile to disk in one shot.
        Creates a backup (.bak) once before first modification, writes the LAS file,
        syncs in-memory point cache, and marks the tile as EDITED in database.
        """
        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            return False

        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            return False
        las_path = tiles_dir / tile_info["filename"]
        if not las_path.is_file():
            return False

        # Backup before modifying (once per tile)
        backup_path = las_path.with_suffix(las_path.suffix + ".bak")
        if not backup_path.exists():
            import shutil
            try:
                shutil.copy2(las_path, backup_path)
                logger.debug("Backup created: %s", backup_path)
            except Exception as exc:
                logger.warning("Could not create backup for %s: %s", las_path, exc)

        try:
            las_data = laspy.read(las_path)
            n_pts = min(len(las_data.classification), len(classifications))
            las_data.classification[:n_pts] = classifications[:n_pts]
            las_data.write(str(las_path))
        except Exception as exc:
            logger.error("Failed to write tile classifications for %s: %s", tile_id, exc)
            return False

        # Keep point cache in sync rather than dropping it
        if tile_id in self._point_cache:
            self._point_cache[tile_id]["classification"] = classifications.copy()

        with self._db.connect() as conn:
            self._db.update_status(conn, tile_id, TileStatus.EDITED)

        logger.info("Saved in-memory tile edits to disk for %s (%d points)", tile_id, n_pts)
        return True

    def update_tile_status(self, tile_id: str, status: str) -> None:
        """Update a tile's processing status in the database."""
        with self._db.connect() as conn:
            self._db.update_status(conn, tile_id, status)

    def get_tile_bbox(self, tile_id: str) -> Optional[BBox]:
        """Return the bounding box of a tile."""
        info = self._db.get_tile(tile_id)
        if info is None:
            return None
        return (
            info["bbox_min_x"], info["bbox_min_y"],
            info["bbox_max_x"], info["bbox_max_y"],
        )

    def get_tile_bbox_from_las(self, tile_id: str) -> Optional[BBox]:
        """Return the bounding box stored in the tile's LAS header.

        This is the authoritative bbox after coordinate transforms or any
        external LAS replacement; the DB bbox can become stale."""
        tile_info = self._db.get_tile(tile_id)
        if tile_info is None:
            return None
        tiles_dir = self._pm.tiles_dir
        if tiles_dir is None:
            return None
        las_path = tiles_dir / tile_info["filename"]
        if not las_path.is_file():
            return None
        try:
            with laspy.open(las_path) as reader:
                hdr = reader.header
            return (hdr.x_min, hdr.y_min, hdr.x_max, hdr.y_max)
        except Exception as exc:
            logger.warning("Failed to read LAS bbox for %s: %s", tile_id, exc)
            return None

    def sync_tile_bbox_from_las(self, tile_id: str) -> Optional[BBox]:
        """Return the LAS-header bbox and persist it to the database."""
        actual = self.get_tile_bbox_from_las(tile_id)
        if actual is None:
            return None
        try:
            with self._db.connect() as conn:
                self._db.update_tile_bbox(conn, tile_id, actual)
        except Exception:
            logger.warning("Failed to sync tile bbox for %s", tile_id)
        return actual

    def sync_all_tile_bboxes_from_las(self) -> int:
        """Sync all tile bounding boxes in the database with their LAS files on disk.

        Derives each tile's nominal square survey grid bounding box from its actual
        LAS points, fixing any transposition or stale bounding boxes.
        Returns the number of updated tiles.
        """
        tiles = self._db.get_all_tiles()
        if not tiles:
            return 0

        tile_size_m = float(self._pm.metadata.get("tile_size_m", 200.0) or 200.0)
        _raw_ov = self._pm.metadata.get("tile_overlap_m")
        overlap_m = float(_raw_ov) if _raw_ov is not None else 0.0
        stride = tile_size_m - overlap_m if tile_size_m > overlap_m else tile_size_m

        survey_tiles = [
            t for t in tiles
            if str(t.get("status", "")).upper() != "NOISE" and "_noise" not in str(t.get("id", "")).lower()
        ]
        if not survey_tiles:
            return 0

        las_headers: Dict[str, BBox] = {}
        for t in survey_tiles:
            tid = str(t.get("id"))
            box = self.get_tile_bbox_from_las(tid)
            if box is not None:
                las_headers[tid] = box

        if not las_headers:
            return 0

        # Determine grid alignment phase (modulo stride) from LAS coordinates
        sample_b = next(iter(las_headers.values()))
        x_mod = sample_b[0] % stride
        y_mod = sample_b[1] % stride
        half_ov = overlap_m / 2.0

        updated = 0
        with self._db.connect() as conn:
            for tid, (lx0, ly0, lx1, ly1) in las_headers.items():
                mid_x = 0.5 * (lx0 + lx1)
                mid_y = 0.5 * (ly0 + ly1)
                core_x0 = np.floor((mid_x - x_mod) / stride) * stride + x_mod
                core_y0 = np.floor((mid_y - y_mod) / stride) * stride + y_mod
                x0 = core_x0 - half_ov
                y0 = core_y0 - half_ov
                x1 = x0 + tile_size_m
                y1 = y0 + tile_size_m
                self._db.update_tile_bbox(conn, tid, (float(x0), float(y0), float(x1), float(y1)))
                updated += 1

        logger.info("Synced %d tile bounding boxes from LAS files.", updated)
        return updated

    def get_tiles_in_viewport(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
    ) -> List[str]:
        """Return tile IDs whose bbox intersects the given viewport."""
        tiles = self._db.get_tiles_in_bbox(min_x, min_y, max_x, max_y)
        return [t["id"] for t in tiles]

    def clear_cache(self) -> None:
        """Clear the in-memory point cache."""
        self._point_cache.clear()
        logger.debug("Point cache cleared")

    def tile_ids(self) -> List[str]:
        """Return all tile IDs registered in the project database."""
        if self._db is None:
            return []
        tiles = self._db.get_all_tiles()
        return [t["id"] for t in tiles]

    def tile_las_path(self, tile_id: str) -> Optional[Path]:
        """Return the absolute path to a tile's LAS file on disk, or None."""
        if self._pm.tiles_dir is None:
            return None
        tile_info = self._db.get_tile(tile_id) if self._db else None
        if tile_info is not None:
            las_path = self._pm.tiles_dir / tile_info["filename"]
            if las_path.is_file():
                return las_path
        # Fallback to direct {tile_id}.las
        direct = self._pm.tiles_dir / f"{tile_id}.las"
        return direct if direct.is_file() else None


# ── Internal helpers ──────────────────────────────────────────────────


def _detect_sensor_type_from_las(las_path: os.PathLike) -> str:
    """
    Inspect LAS file content for bathymetric indicators.

    Checks VLR descriptions and extra dimension names for keywords
    that suggest a green-laser bathymetric sensor:

    - VLR descriptions containing: green, bathy, hydro, water, 532, cwlaser
    - Extra dimension names: amplitude, reflectance, deviation, water_depth,
      water_surface, bottom_return
    - RIEGL VLRs with model name ending in -G / g

    Returns ``'bathy'``, ``'topo'``, or ``''`` when no indicators found.
    """
    import laspy as _laspy
    try:
        with _laspy.open(las_path) as reader:
            hdr = reader.header
            pf = hdr.point_format

            # ── Check VLR descriptions for bathy keywords ──────────
            if hasattr(hdr, 'vlrs'):
                for vlr in hdr.vlrs:
                    desc = (getattr(vlr, 'description', '') or '').lower()
                    if not desc:
                        continue
                    # RIEGL VLRs encode full model name: "RIEGL VQ-880-G Extra Bytes"
                    if re.search(r'vq\d{3,4}-?g\b', desc):
                        return 'bathy'
                    # Generic bathy keywords in VLRs
                    for kw in ('green laser', 'bathy', 'hydrographic',
                               '532 nm', '532nm', 'water surface',
                               'cwlaser'):
                        if kw in desc:
                            return 'bathy'

            # ── Check extra dimension names ────────────────────────
            extra_names = set()
            for ed in pf.extra_dimensions:
                extra_names.add((ed.name or '').lower())

            _BATHY_DIMS = {
                'water_depth', 'water surface', 'bottom_return',
                'bathy_depth', 'sea_floor',
                'subsea_depth', 'subsea_surface',
            }
            if extra_names & _BATHY_DIMS:
                return 'bathy'

            # ── No bathy indicators ────────────────────────────────
            return ''
    except Exception:
        return ''


# Known scanner/sensor name patterns (Riegl, Leica, Optech, etc.)
_SCANNER_PATTERN = re.compile(
    r'(?:^|[^a-zA-Z0-9])('
    r'vq\d{3,4}(?:-[a-z])?[a-z]?'   # Riegl VQ series: vq820g, vq580, vq1560i
    r'|vux-\d+(?:-[a-z])?[a-z]?'    # Riegl VUX series: vux-1, vux-240
    r'|vq-\d+(?:-[a-z])?[a-z]?'     # Riegl VQ hyphenated: vq-860, vq-880-g
    r'|minivux-\d+(?:-[a-z])?[a-z]?' # Riegl miniVUX
    r'|als\d+'                  # Leica ALS series: als50, als70, als80
    r'|pegasus.*?\d+'           # Leica Pegasus
    r'|orion.*?\w\d+'           # Optech Orion
    r'|gemini.*?\w\d+'          # Optech Gemini
    r'|alta\s*x\d+'             # Teledyne Optech ALTA
    r'|galaxy.*?\w\d+'          # Teledyne Optech Galaxy
    r'|ri.*?copl\d+'            # RIEGL RiCOPTER
    r')(?:[^a-zA-Z0-9]|$)',
    re.IGNORECASE,
)


def _detect_sensor_type(scanner_name: str, las_path: Optional[os.PathLike] = None) -> str:
    """
    Determine sensor type from scanner name and (optionally) LAS file content.

    RIEGL convention: models ending in ``-G`` or ``g`` are green-laser
    bathymetric scanners (e.g. VQ-820-G, VQ-880-G, VQ-840-G).
    Also recognizes other known bathymetric systems (Chiroptera, Hawkeye,
    CZMIL, SHOALS, LADS, EAARL).

    When *las_path* is provided and the scanner name alone is ambiguous
    (matches ``_SCANNER_PATTERN`` but no bathy pattern), inspects VLR
    descriptions and extra dimension names for bathymetric indicators.

    Returns ``'bathy'``, ``'topo'``, or ``''`` when unknown.
    """
    if not scanner_name:
        # Try LAS content inspection as last resort
        if las_path is not None:
            return _detect_sensor_type_from_las(las_path)
        return ''
    name = scanner_name.strip().lower()

    # ── Known bathymetric scanners ────────────────────────────────
    # RIEGL -G suffix = bathymetric green laser (e.g. vq820g, vq-880-g)
    if re.search(r'vq-?\d{3,4}-?g\b', name):
        return 'bathy'

    # Hardcoded bathymetric system names
    _BATHY_NAMES = (
        'chiroptera', 'hawkeye', 'dragoneye',   # Leica / Teledyne
        'czmil', 'shoals', 'lads', 'eaarl',     # USACE / Optech / NASA
        'coastal', 'aquarius',                   # Teledyne Optech Aquarius
    )
    for bn in _BATHY_NAMES:
        if bn in name:
            return 'bathy'

    # RIEGL model with 'g' appended directly: vq820g, vq880g
    if re.search(r'vq-?\d{3,4}g\b', name):
        return 'bathy'

    # Any other recognised scanner → topo
    if _SCANNER_PATTERN.search(name):
        return 'topo'
    return ''


def _detect_scanner_from_filename(filepath: os.PathLike) -> str:
    """Extract scanner/sensor name from a LAS filename.

    Scans the filename (stem + parent dir) for known LiDAR sensor patterns.
    Returns the lowercased match or ``''`` if nothing is recognised.

    Examples:
        ``1 - vq820g - 210430_105206_vq820g - originalpoints.las`` → ``'vq820g'``
        ``vq580_flight03.las`` → ``'vq580'``
        ``als70_hd_strip_01.laz`` → ``'als70'``
    """
    fname = str(Path(filepath).stem)
    m = _SCANNER_PATTERN.search(fname)
    if m:
        return m.group(1).lower()
    # Also try the parent directory name
    parent = str(Path(filepath).parent.name)
    m = _SCANNER_PATTERN.search(parent)
    if m:
        return m.group(1).lower()
    return ''


def _read_las_header_meta(las_path: os.PathLike) -> dict:
    """Read extended metadata from a LAS header.

    Returns a dict with keys:
        ``system_id``, ``software``, ``file_source_id``, ``version``.
    """
    import laspy as _laspy
    meta = {"system_id": "", "software": "", "file_source_id": 0, "version": ""}
    try:
        with _laspy.open(las_path) as reader:
            hdr = reader.header
            meta["system_id"] = getattr(hdr, 'system_identifier', '') or ''
            meta["software"] = getattr(hdr, 'generating_software', '') or ''
            meta["file_source_id"] = int(getattr(hdr, 'file_source_id', 0) or 0)
            meta["version"] = f"{hdr.version.major}.{hdr.version.minor}"
    except Exception:
        pass
    return meta


def _read_las_header_template(las_path: Path) -> dict:
    """Snapshot the header of the first input LAS file as a template for output tiles.

    Returns a dict with keys:
        ``version``, ``point_format_id``, ``extra_dimensions``,
        ``vlrs``, ``x_scale``, ``y_scale``, ``z_scale``.
    """
    import laspy as _laspy
    with _laspy.open(las_path) as reader:
        hdr = reader.header
        pf = hdr.point_format
        template = {
            "version": f"{hdr.version.major}.{hdr.version.minor}",
            "point_format_id": pf.id,
            # Normalise to (name, dtype) pairs — pf.extra_dimensions yields
            # DimensionInfo objects (namedtuples) which break tuple-unpacking
            # downstream.
            "extra_dimensions": [(e.name, e.dtype) for e in pf.extra_dimensions],
            "vlrs": list(hdr.vlrs) if hasattr(hdr, 'vlrs') else [],
            "x_scale": float(hdr.x_scale),
            "y_scale": float(hdr.y_scale),
            "z_scale": float(hdr.z_scale),
        }
    return template


def _safe_attr(las_chunk, attr: str, dtype, default):
    """Return ``las_chunk.<attr>`` as a numpy array, or *default* if missing."""
    if hasattr(las_chunk, attr):
        return np.array(getattr(las_chunk, attr), dtype=dtype)
    return np.full(len(las_chunk), default, dtype=dtype)


def _flush_tile_buffers(
    tile_buffers: Dict[int, Dict[str, list]],
    chunk_dir: Path,
    file_idx: int,
    chunk_dtype: Optional[np.dtype] = None,
    extra_dim_names: Optional[List[str]] = None,
    tile_locks: Optional[Dict[int, Any]] = None,
    tile_locks_guard: Optional[Any] = None,
) -> Dict[int, int]:
    """Serialize accumulated in-memory tile buffers to raw binary chunks on disk.

    Returns a dict mapping ``tile_idx → point_count`` for the flushed chunk.
    """
    dtype = chunk_dtype if chunk_dtype is not None else _TILE_CHUNK_DTYPE
    extra_names = extra_dim_names or []
    tile_pts: Dict[int, int] = {}
    for tidx, buf in tile_buffers.items():
        # Concatenate all per-attribute lists into flat arrays
        arrays: Dict[str, np.ndarray] = {}
        n_pts = 0
        for buf_key, field_name in _TILE_BUF_TO_CHUNK.items():
            arr = np.concatenate(buf[buf_key])
            arrays[field_name] = arr
            if n_pts == 0:
                n_pts = len(arr)
        for name in extra_names:
            arrays[name] = np.concatenate(buf[name])
        if n_pts == 0:
            continue

        # Build structured array and append directly to this tile's single staging .bin
        data = np.empty(n_pts, dtype=dtype)
        for field_name, arr in arrays.items():
            data[field_name] = arr

        chunk_path = chunk_dir / f"tile_{tidx:04d}.bin"
        if tile_locks is not None and tile_locks_guard is not None:
            from threading import Lock as _Lock
            with tile_locks_guard:
                tlock = tile_locks.setdefault(tidx, _Lock())
            with tlock:
                with open(chunk_path, "ab") as fh:
                    data.tofile(fh)
        else:
            with open(chunk_path, "ab") as fh:
                data.tofile(fh)
        tile_pts[tidx] = n_pts

    return tile_pts


def _compute_tile_grid(
    global_bbox: BBox,
    tile_size: float,
    overlap: float,
) -> List[BBox]:
    """
    Generate a regular grid of tile bounding boxes covering *global_bbox*.

    Ordered row-major (y outer, x inner) to match point indexing:
    ``tile_idx = row * grid_cols + col``.

    Args:
        global_bbox: ``(min_x, min_y, max_x, max_y)``.
        tile_size:   Tile edge length in CRS units.
        overlap:     Overlap between adjacent tiles.

    Returns:
        List of tile ``(min_x, min_y, max_x, max_y)`` tuples.
    """
    min_x, min_y, max_x, max_y = global_bbox
    stride = tile_size - overlap
    if stride <= 0:
        stride = tile_size

    tiles: List[BBox] = []
    y0 = min_y
    while y0 < max_y:
        x0 = min_x
        while x0 < max_x:
            tiles.append((x0, y0, x0 + tile_size, y0 + tile_size))
            x0 += stride
        y0 += stride

    return tiles


def _write_las_file(
    path: Path,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    classes: Optional[np.ndarray] = None,
    intensities: Optional[np.ndarray] = None,
    return_numbers: Optional[np.ndarray] = None,
    num_returns: Optional[np.ndarray] = None,
    point_source_ids: Optional[np.ndarray] = None,
    gps_times: Optional[np.ndarray] = None,
    scan_angle_ranks: Optional[np.ndarray] = None,
    scan_angles: Optional[np.ndarray] = None,
    scan_direction_flags: Optional[np.ndarray] = None,
    edge_of_flight_lines: Optional[np.ndarray] = None,
    user_data_array: Optional[np.ndarray] = None,
    reds: Optional[np.ndarray] = None,
    greens: Optional[np.ndarray] = None,
    blues: Optional[np.ndarray] = None,
    key_points: Optional[np.ndarray] = None,
    synthetics: Optional[np.ndarray] = None,
    withhelds: Optional[np.ndarray] = None,
    overlaps: Optional[np.ndarray] = None,
    header_template: Optional[dict] = None,
    extra_dims: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    """
    Write a set of points to a LAS file via laspy.

    Creates a LAS header matching *header_template* (point format, version,
    VLRs, extra dimensions, scales) when provided; falls back to LAS 1.4
    point format 6 otherwise.  Only writes attributes that the chosen point
    format actually supports.

    *extra_dims* maps extra-dimension name → per-point values (same length as
    ``xs``) and preserves them across processing steps.
    """
    if not HAS_LASPY:
        raise RuntimeError("laspy required")

    n = len(xs)

    # ── Build header from template (or fallback) ──────────────────
    if header_template is not None:
        header = laspy.LasHeader(
            version=header_template["version"],
            point_format=header_template["point_format_id"],
        )
        # Copy VLRs (carries CRS, etc.)
        for vlr in header_template["vlrs"]:
            header.vlrs.append(vlr)
        # Copy extra-dimension definitions (union across all input files).
        # Normalised to (name, dtype) pairs by _read_las_header_template.
        for ed in header_template["extra_dimensions"]:
            if hasattr(ed, "name") and hasattr(ed, "dtype"):
                dim_name, dim_type = ed.name, ed.dtype
            elif isinstance(ed, tuple) and len(ed) == 2:
                dim_name, dim_type = ed
            else:
                continue
            try:
                header.add_extra_dim(laspy.ExtraBytesParams(name=dim_name, type=dim_type))
            except Exception:
                logger.debug("Skipping extra dim %s (may already exist)", dim_name)
        # Copy scales from source
        header.x_scale = header_template["x_scale"]
        header.y_scale = header_template["y_scale"]
        header.z_scale = header_template["z_scale"]
    else:
        header = laspy.LasHeader(version="1.4", point_format=6)
        header.x_scale = 0.001
        header.y_scale = 0.001
        header.z_scale = 0.001

    # Declare any extra dims supplied as values (authoritative for the data
    # being written), in case the header template didn't carry them.
    if extra_dims:
        existing = {e.name for e in header.point_format.extra_dimensions}
        for name, values in extra_dims.items():
            if values is None or len(values) != n or name in existing:
                continue
            try:
                header.add_extra_dim(
                    laspy.ExtraBytesParams(name=name, type=np.dtype(values.dtype))
                )
                existing.add(name)
            except Exception:
                logger.debug("Skipping extra dim %s (may already exist)", name)

    # Per-tile offsets
    header.x_offset = xs.min() if n > 0 else 0.0
    header.y_offset = ys.min() if n > 0 else 0.0
    header.z_offset = zs.min() if n > 0 else 0.0

    las_data = laspy.LasData(header)
    las_data.x = xs
    las_data.y = ys
    las_data.z = zs

    def _set(attr_name: str, arr: Optional[np.ndarray], default_dtype, default_val) -> None:
        """Set *attr_name* on *las_data* if the point format supports it."""
        if not hasattr(las_data, attr_name):
            return
        if arr is not None and len(arr) == n:
            setattr(las_data, attr_name, arr)
        else:
            setattr(las_data, attr_name, np.full(n, default_val, dtype=default_dtype))

    _set("classification", classes, np.uint8, 0)
    _set("intensity", intensities, np.uint16, 0)
    _set("return_number", return_numbers, np.uint8, 1)
    _set("number_of_returns", num_returns, np.uint8, 1)
    _set("point_source_id", point_source_ids, np.uint16, 0)
    _set("gps_time", gps_times, np.float64, 0.0)

    # scan_angle vs scan_angle_rank: format 0-5 uses scan_angle_rank (int8),
    # format 6-10 uses scan_angle (int16, stored as scaled integer in file).
    if hasattr(las_data, "scan_angle_rank"):
        _set("scan_angle_rank", scan_angle_ranks, np.int8, 0)
    if hasattr(las_data, "scan_angle"):
        if scan_angles is not None and len(scan_angles) == n:
            las_data.scan_angle = scan_angles
        elif scan_angle_ranks is not None and len(scan_angle_ranks) == n:
            # Convert int8 rank → float degrees (LAS 1.4 spec: rank * 0.006)
            las_data.scan_angle = scan_angle_ranks.astype(np.float64) * 0.006
        else:
            las_data.scan_angle = np.full(n, 0.0, dtype=np.float64)

    _set("scan_direction_flag", scan_direction_flags, np.uint8, 0)
    _set("edge_of_flight_line", edge_of_flight_lines, np.uint8, 0)
    _set("user_data", user_data_array, np.uint8, 0)

    # RGB — only point formats 2, 3, 5, 7, 8, 10
    if hasattr(las_data, "red"):
        _set("red", reds, np.uint16, 0)
    if hasattr(las_data, "green"):
        _set("green", greens, np.uint16, 0)
    if hasattr(las_data, "blue"):
        _set("blue", blues, np.uint16, 0)

    # Classification flags (LAS 1.4 only)
    for attr_name, arr in [
        ("key_point", key_points),
        ("synthetic", synthetics),
        ("withheld", withhelds),
        ("overlap", overlaps),
    ]:
        if arr is not None and len(arr) == n and hasattr(las_data, attr_name):
            try:
                setattr(las_data, attr_name, arr.astype(np.uint8))
            except Exception:
                pass

    # Extra dimensions (e.g. Amplitude / Reflectance / Deviation)
    if extra_dims:
        for name, values in extra_dims.items():
            if values is None or len(values) != n or not hasattr(las_data, name):
                continue
            try:
                setattr(las_data, name, np.asarray(values).astype(np.dtype(values.dtype)))
            except Exception:
                logger.debug("Failed to write extra dim %s", name)

    path.parent.mkdir(parents=True, exist_ok=True)
    las_data.write(str(path))
    logger.debug("Wrote %d points to %s", n, path)
