"""
LiDAR Workbench — Export Manager.

Produces DTM and DSM rasters as ESRI ASCII Grid (.asc) from classified
LiDAR tiles, plus derived hillshade rasters.  Designed for seamless
multi-tile output: all tiles share a single master-grid origin so
adjacent .asc files align perfectly with no gaps or visible seams.

DTM: Triangulated-Irregular-Network (Delaunay) interpolation of ground
     points (ASPRS class 2 only), rasterised at user resolution.
     Empty cells (outside the convex hull) are filled via IDW fallback
     then nearest-neighbour as a last resort.

DSM: Highest-point-per-cell (max-Z) from a user-selected set of ASPRS
     classes (grid binning mode: max elevation).

Hillshade: Standard illumination model (azimuth 315°, altitude 45°)
     computed from the DTM or DSM raster, written as GeoTIFF (.tif).
"""
from __future__ import annotations

import copy
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("lidar_workbench.export_manager")

#: Signature of a per-tile loader: returns full point data for a tile or None.
TileLoader = Callable[[str], Optional[Dict[str, np.ndarray]]]

# ── constants ───────────────────────────────────────────────────────────
NODATA_VALUE: float = -9999.0
DEFAULT_HILLSHADE_AZIMUTH: float = 315.0   # degrees (NW light)
DEFAULT_HILLSHADE_ALTITUDE: float = 45.0   # degrees above horizon


# ── data structures ─────────────────────────────────────────────────────

@dataclass
class ExportConfig:
    """Parameters for a DTM or DSM export run."""

    # What to export
    mode: str = "dtm"               # "dtm" | "dsm"
    resolution: float = 1.0         # cell size in CRS units (metres)

    # For DTM
    ground_class: int = 2

    # For DSM — which ASPRS classes to include (empty = all)
    dsm_classes: Set[int] = field(
        default_factory=lambda: {2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}
    )
    fill_dsm_voids: bool = True

    # Tiling
    tile_ids: List[str] = field(default_factory=list)

    # Output
    output_dir: str = ""
    compute_hillshade: bool = True

    # Hillshade parameters
    hillshade_azimuth: float = DEFAULT_HILLSHADE_AZIMUTH
    hillshade_altitude: float = DEFAULT_HILLSHADE_ALTITUDE

    # Coordinate Reference System metadata
    crs_epsg: Optional[int] = None
    crs_wkt: Optional[str] = None

    # Overlap handling (so adjacent exported tiles fit together with no overlap)
    clip_overlap: bool = True
    overlap_m: float = 0.0
    tile_size_m: Optional[float] = None

    # Vector footprint layer (tile index for ESRI ArcGIS and QGIS)
    export_footprints: bool = True
    footprint_format: str = "both"  # "both" | "shp" | "gpkg" | "geojson"


@dataclass
class RasterGrid:
    """A regular raster grid ready for writing."""

    data: np.ndarray          # 2-D (rows, cols) — row 0 = northernmost
    xllcorner: float          # lower-left X of lower-left cell
    yllcorner: float          # lower-left Y of lower-left cell
    cellsize: float           # cell edge length
    nodata: float = NODATA_VALUE

    @property
    def nrows(self) -> int:
        return self.data.shape[0]

    @property
    def ncols(self) -> int:
        return self.data.shape[1]


# ── public API ──────────────────────────────────────────────────────────

def export_dtm(
    tile_points: Dict[str, Dict[str, np.ndarray]],
    tile_bboxes: Dict[str, Tuple[float, float, float, float]],
    config: ExportConfig,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """
    Export a DTM as one ESRI ASCII Grid per tile (+ optional hillshade).

    Uses Delaunay triangulation (TIN) of ground points with IDW fallback
    for cells outside the convex hull.

    Args:
        tile_points: ``{tile_id: {"x":..., "y":..., "z":..., "classification":...}}``.
        tile_bboxes: ``{tile_id: (min_x, min_y, max_x, max_y)}``.
        config:       :class:`ExportConfig` with resolution, output_dir, etc.
        progress_callback: Optional ``callable(pct: float, msg: str)``.

    Returns:
        List of written file paths.
    """
    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── 1. compute master grid (seamless tiling) ──────────────────────
    global_bbox = _global_bbox(tile_bboxes)
    master = _master_grid(global_bbox, config.resolution)
    acc = np.full(master.data.shape, np.inf, dtype=np.float64) if config.compute_hillshade else None
    tile_subs: Dict[str, Tuple[Tuple[float, float, float, float], RasterGrid]] = {}

    written: List[Path] = []
    tile_footprint_records: List[Dict] = []
    total = len(config.tile_ids)

    for idx, tile_id in enumerate(config.tile_ids):
        pts = tile_points.get(tile_id)
        bbox = tile_bboxes.get(tile_id)
        if pts is None or bbox is None:
            logger.warning("Skipping tile %s — no data loaded", tile_id)
            continue

        if progress_callback:
            progress_callback((idx / total) * (85.0 if config.compute_hillshade else 90.0), f"DTM tile {tile_id}…")

        # ── 2. filter ground points ──────────────────────────────────
        cls = pts["classification"]
        ground_mask = cls == config.ground_class
        if not ground_mask.any():
            logger.warning("Tile %s: no ground points — skipping DTM", tile_id)
            continue

        gx = pts["x"][ground_mask]
        gy = pts["y"][ground_mask]
        gz = pts["z"][ground_mask]

        # Include neighbor ground points within buffer_m for seamless boundaries
        buffer_m = max(15.0, config.resolution * 10)
        buf_minx, buf_miny = bbox[0] - buffer_m, bbox[1] - buffer_m
        buf_maxx, buf_maxy = bbox[2] + buffer_m, bbox[3] + buffer_m
        nb_gxs, nb_gys, nb_gzs = [gx], [gy], [gz]
        for nb_id, nb_bbox in tile_bboxes.items():
            if nb_id == tile_id:
                continue
            if (nb_bbox[0] <= buf_maxx and nb_bbox[2] >= buf_minx and
                nb_bbox[1] <= buf_maxy and nb_bbox[3] >= buf_miny):
                nb_pts = tile_points.get(nb_id)
                if nb_pts is not None:
                    nb_cls = nb_pts["classification"]
                    nb_ground = nb_cls == config.ground_class
                    if nb_ground.any():
                        nx = nb_pts["x"][nb_ground]
                        ny = nb_pts["y"][nb_ground]
                        in_buf = (nx >= buf_minx) & (nx <= buf_maxx) & (ny >= buf_miny) & (ny <= buf_maxy)
                        if in_buf.any():
                            nb_gxs.append(nx[in_buf])
                            nb_gys.append(ny[in_buf])
                            nb_gzs.append(nb_pts["z"][nb_ground][in_buf])
        all_gx = np.concatenate(nb_gxs)
        all_gy = np.concatenate(nb_gys)
        all_gz = np.concatenate(nb_gzs)

        # ── 3. slice master grid to tile extent ──────────────────────
        if config.clip_overlap and config.overlap_m > 0:
            core_bbox = compute_core_bbox(bbox, (global_bbox[0], global_bbox[2], global_bbox[1], global_bbox[3]), config.overlap_m, tile_size_m=config.tile_size_m)
        else:
            core_bbox = bbox
        sub = _slice_grid(master, core_bbox)

        # ── 4. TIN interpolation ─────────────────────────────────────
        sub.data = _tin_interpolate(all_gx, all_gy, all_gz, sub)

        # ── 5. write ─────────────────────────────────────────────────
        stem = tile_id if tile_id.startswith("tile_") else f"tile_{tile_id}"
        asc_path = out / f"{stem}_dtm.asc"
        _write_ascii_grid(sub, asc_path, crs_wkt=config.crs_wkt)
        written.append(asc_path)

        tile_footprint_records.append({
            "tile_id": tile_id,
            "bbox": (sub.xllcorner, sub.yllcorner, sub.xllcorner + sub.ncols * sub.cellsize, sub.yllcorner + sub.nrows * sub.cellsize),
            "dtm_file": asc_path.name,
            "dsm_file": "",
            "hs_file": f"{stem}_dtm_hillshade.tif" if config.compute_hillshade else "",
            "las_file": "",
            "cellsize": config.resolution,
            "epsg": config.crs_epsg,
        })

        if config.compute_hillshade and acc is not None:
            tile_subs[tile_id] = (core_bbox, sub)
            col_start = int(round((sub.xllcorner - master.xllcorner) / master.cellsize))
            row_start = int(round((sub.yllcorner - master.yllcorner) / master.cellsize))
            acc_slice = acc[row_start:row_start + sub.nrows, col_start:col_start + sub.ncols]
            valid = sub.data != sub.nodata
            np.fmin(acc_slice, np.where(valid, sub.data, np.inf), out=acc_slice)

    # Seamless cross-tile hillshade
    if config.compute_hillshade and acc is not None and tile_subs:
        if progress_callback:
            progress_callback(90.0, "Computing seamless hillshade across tiles…")
        unvisited = np.isinf(acc)
        acc[unvisited] = master.nodata
        master.data = acc
        master_hs = compute_hillshade(master, azimuth=config.hillshade_azimuth, altitude=config.hillshade_altitude)
        del acc

        for tile_id, (bbox, sub) in tile_subs.items():
            col_start = int(round((sub.xllcorner - master.xllcorner) / master.cellsize))
            row_start = int(round((sub.yllcorner - master.yllcorner) / master.cellsize))
            tile_hs_data = master_hs.data[row_start:row_start + sub.nrows, col_start:col_start + sub.ncols].copy()
            tile_hs_data[sub.data == sub.nodata] = master_hs.nodata
            tile_hs = RasterGrid(
                data=tile_hs_data,
                xllcorner=sub.xllcorner,
                yllcorner=sub.yllcorner,
                cellsize=sub.cellsize,
                nodata=master_hs.nodata,
            )
            stem = tile_id if tile_id.startswith("tile_") else f"tile_{tile_id}"
            hs_path = out / f"{stem}_dtm_hillshade.tif"
            _write_geotiff(tile_hs, hs_path, crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt)
            written.append(hs_path)

    # Vector footprint layer (Shapefile & GeoPackage)
    if config.export_footprints and tile_footprint_records:
        fp_files = export_tile_footprints(
            tile_footprint_records,
            output_dir=out,
            stem="tile_footprints_dtm",
            formats=config.footprint_format,
            crs_epsg=config.crs_epsg,
            crs_wkt=config.crs_wkt,
        )
        written.extend(fp_files)

    if progress_callback:
        progress_callback(100.0, f"DTM export complete — {len(written)} file(s)")

    return written


def export_dsm(
    tile_points: Dict[str, Dict[str, np.ndarray]],
    tile_bboxes: Dict[str, Tuple[float, float, float, float]],
    config: ExportConfig,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """
    Export a DSM as one ESRI ASCII Grid per tile (+ optional hillshade).

    Each cell gets the *maximum* Z of all points from the selected
    classes that fall inside it (max-elevation grid binning).

    Args:
        tile_points: ``{tile_id: {"x":..., "y":..., "z":..., "classification":...}}``.
        tile_bboxes: ``{tile_id: (min_x, min_y, max_x, max_y)}``.
        config:       :class:`ExportConfig` with resolution, class set, etc.
        progress_callback: Optional ``callable(pct: float, msg: str)``.

    Returns:
        List of written file paths.
    """
    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    global_bbox = _global_bbox(tile_bboxes)
    master = _master_grid(global_bbox, config.resolution)
    acc = np.full(master.data.shape, -np.inf, dtype=np.float64) if config.compute_hillshade else None
    tile_subs: Dict[str, Tuple[Tuple[float, float, float, float], RasterGrid]] = {}

    written: List[Path] = []
    total = len(config.tile_ids)

    for idx, tile_id in enumerate(config.tile_ids):
        pts = tile_points.get(tile_id)
        bbox = tile_bboxes.get(tile_id)
        if pts is None or bbox is None:
            continue

        if progress_callback:
            progress_callback((idx / total) * (85.0 if config.compute_hillshade else 90.0), f"DSM tile {tile_id}…")

        # ── filter to selected classes ───────────────────────────────
        cls = pts["classification"]
        keep = np.isin(cls, list(config.dsm_classes))
        if not keep.any():
            logger.warning("Tile %s: no points in selected classes — skipping DSM", tile_id)
            continue

        px = pts["x"][keep]
        py = pts["y"][keep]
        pz = pts["z"][keep]

        # ── slice master grid ────────────────────────────────────────
        sub = _slice_grid(master, bbox)

        # ── bin max-Z ────────────────────────────────────────────────
        sub.data = _bin_max(px, py, pz, sub, fill_voids=config.fill_dsm_voids)

        # ── write ────────────────────────────────────────────────────
        stem = tile_id if tile_id.startswith("tile_") else f"tile_{tile_id}"
        asc_path = out / f"{stem}_dsm.asc"
        _write_ascii_grid(sub, asc_path, crs_wkt=config.crs_wkt)
        written.append(asc_path)

        if config.compute_hillshade and acc is not None:
            tile_subs[tile_id] = (bbox, sub)
            col_start = int(round((sub.xllcorner - master.xllcorner) / master.cellsize))
            row_start = int(round((sub.yllcorner - master.yllcorner) / master.cellsize))
            acc_slice = acc[row_start:row_start + sub.nrows, col_start:col_start + sub.ncols]
            valid = sub.data != sub.nodata
            np.maximum(acc_slice, np.where(valid, sub.data, -np.inf), out=acc_slice)

    # Seamless cross-tile hillshade
    if config.compute_hillshade and acc is not None and tile_subs:
        if progress_callback:
            progress_callback(90.0, "Computing seamless hillshade across tiles…")
        unvisited = np.isneginf(acc)
        acc[unvisited] = master.nodata
        master.data = acc
        master_hs = compute_hillshade(master, azimuth=config.hillshade_azimuth, altitude=config.hillshade_altitude)
        del acc

        for tile_id, (bbox, sub) in tile_subs.items():
            col_start = int(round((sub.xllcorner - master.xllcorner) / master.cellsize))
            row_start = int(round((sub.yllcorner - master.yllcorner) / master.cellsize))
            tile_hs_data = master_hs.data[row_start:row_start + sub.nrows, col_start:col_start + sub.ncols].copy()
            tile_hs_data[sub.data == sub.nodata] = master_hs.nodata
            tile_hs = RasterGrid(
                data=tile_hs_data,
                xllcorner=sub.xllcorner,
                yllcorner=sub.yllcorner,
                cellsize=sub.cellsize,
                nodata=master_hs.nodata,
            )
            stem = tile_id if tile_id.startswith("tile_") else f"tile_{tile_id}"
            hs_path = out / f"{stem}_dsm_hillshade.tif"
            _write_geotiff(tile_hs, hs_path, crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt)
            written.append(hs_path)

    if progress_callback:
        progress_callback(100.0, f"DSM export complete — {len(written)} file(s)")

    return written


def export_merged_raster(
    tile_points: Dict[str, Dict[str, np.ndarray]],
    tile_bboxes: Dict[str, Tuple[float, float, float, float]],
    config: ExportConfig,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """
    Export a single merged raster (not per-tile) covering all tiles.

    Useful when the user wants one continuous .asc for the entire project.
    Otherwise identical to the per-tile exports.
    """
    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    global_bbox = _global_bbox(tile_bboxes)
    master = _master_grid(global_bbox, config.resolution)

    # Collect all points from all tiles
    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_z: List[np.ndarray] = []
    all_cls: List[np.ndarray] = []

    for tile_id in config.tile_ids:
        pts = tile_points.get(tile_id)
        if pts is None:
            continue
        all_x.append(pts["x"])
        all_y.append(pts["y"])
        all_z.append(pts["z"])
        all_cls.append(pts["classification"])

    if not all_x:
        logger.warning("No point data to export")
        return []

    xs = np.concatenate(all_x)
    ys = np.concatenate(all_y)
    zs = np.concatenate(all_z)
    cls = np.concatenate(all_cls)

    if progress_callback:
        progress_callback(10.0, f"Loaded {len(xs):,} points for merged {config.mode}…")

    written: List[Path] = []

    if config.mode == "dtm":
        ground_mask = cls == config.ground_class
        if not ground_mask.any():
            logger.warning("No ground points for merged DTM")
            return []
        master.data = _tin_interpolate(xs[ground_mask], ys[ground_mask], zs[ground_mask], master)
        asc_path = out / "merged_dtm.asc"
        _write_ascii_grid(master, asc_path, crs_wkt=config.crs_wkt)
        written.append(asc_path)

        if config.compute_hillshade:
            hs_path = out / "merged_dtm_hillshade.tif"
            _write_hillshade(
                master, hs_path, config.hillshade_azimuth, config.hillshade_altitude,
                crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt,
            )
            written.append(hs_path)

    elif config.mode == "dsm":
        keep = np.isin(cls, list(config.dsm_classes))
        if not keep.any():
            logger.warning("No points in selected classes for merged DSM")
            return []
        master.data = _bin_max(xs[keep], ys[keep], zs[keep], master, fill_voids=config.fill_dsm_voids)
        asc_path = out / "merged_dsm.asc"
        _write_ascii_grid(master, asc_path, crs_wkt=config.crs_wkt)
        written.append(asc_path)

        if config.compute_hillshade:
            hs_path = out / "merged_dsm_hillshade.tif"
            _write_hillshade(
                master, hs_path, config.hillshade_azimuth, config.hillshade_altitude,
                crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt,
            )
            written.append(hs_path)

    if progress_callback:
        progress_callback(100.0, f"Merged {config.mode.upper()} export complete")

    return written


# ── streaming API (one tile in memory at a time) ────────────────────────

def export_dtm_streaming(
    tile_loader: TileLoader,
    tile_bboxes: Dict[str, Tuple[float, float, float, float]],
    config: ExportConfig,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """Memory-safe :func:`export_dtm` — loads and releases one tile at a time."""
    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    global_bbox = _global_bbox(tile_bboxes)
    master = _master_grid(global_bbox, config.resolution)

    written: List[Path] = []
    total = len(config.tile_ids)

    for idx, tile_id in enumerate(config.tile_ids):
        bbox = tile_bboxes.get(tile_id)
        if bbox is None:
            logger.warning("Skipping tile %s — no bbox", tile_id)
            continue

        if progress_callback:
            progress_callback((idx / total) * 90.0, f"DTM tile {tile_id}…")

        pts = tile_loader(tile_id)
        if pts is None:
            logger.warning("Skipping tile %s — could not load", tile_id)
            continue

        cls = pts["classification"]
        ground_mask = cls == config.ground_class
        if not ground_mask.any():
            logger.warning("Tile %s: no ground points — skipping DTM", tile_id)
            del pts
            continue

        sub = _slice_grid(master, bbox)
        sub.data = _tin_interpolate(
            pts["x"][ground_mask], pts["y"][ground_mask], pts["z"][ground_mask], sub
        )
        del pts

        stem = tile_id if tile_id.startswith("tile_") else f"tile_{tile_id}"
        asc_path = out / f"{stem}_dtm.asc"
        _write_ascii_grid(sub, asc_path, crs_wkt=config.crs_wkt)
        written.append(asc_path)

        if config.compute_hillshade:
            hs_path = out / f"{stem}_dtm_hillshade.tif"
            _write_hillshade(
                sub, hs_path, config.hillshade_azimuth, config.hillshade_altitude,
                crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt,
            )
            written.append(hs_path)

    if progress_callback:
        progress_callback(100.0, f"DTM export complete — {len(written)} file(s)")

    return written


def export_dsm_streaming(
    tile_loader: TileLoader,
    tile_bboxes: Dict[str, Tuple[float, float, float, float]],
    config: ExportConfig,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """Memory-safe :func:`export_dsm` — loads and releases one tile at a time."""
    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    global_bbox = _global_bbox(tile_bboxes)
    master = _master_grid(global_bbox, config.resolution)

    written: List[Path] = []
    tile_footprint_records: List[Dict] = []
    total = len(config.tile_ids)

    for idx, tile_id in enumerate(config.tile_ids):
        bbox = tile_bboxes.get(tile_id)
        if bbox is None:
            continue

        if progress_callback:
            progress_callback((idx / total) * 90.0, f"DSM tile {tile_id}…")

        pts = tile_loader(tile_id)
        if pts is None:
            continue

        cls = pts["classification"]
        keep = np.isin(cls, list(config.dsm_classes))
        if not keep.any():
            logger.warning("Tile %s: no points in selected classes — skipping DSM", tile_id)
            del pts
            continue

        if config.clip_overlap and config.overlap_m > 0:
            core_bbox = compute_core_bbox(bbox, (global_bbox[0], global_bbox[2], global_bbox[1], global_bbox[3]), config.overlap_m, tile_size_m=config.tile_size_m)
        else:
            core_bbox = bbox
        sub = _slice_grid(master, core_bbox)
        sub.data = _bin_max(pts["x"][keep], pts["y"][keep], pts["z"][keep], sub, fill_voids=config.fill_dsm_voids)
        del pts

        stem = tile_id if tile_id.startswith("tile_") else f"tile_{tile_id}"
        asc_path = out / f"{stem}_dsm.asc"
        _write_ascii_grid(sub, asc_path, crs_wkt=config.crs_wkt)
        written.append(asc_path)

        tile_footprint_records.append({
            "tile_id": tile_id,
            "bbox": (sub.xllcorner, sub.yllcorner, sub.xllcorner + sub.ncols * sub.cellsize, sub.yllcorner + sub.nrows * sub.cellsize),
            "dtm_file": "",
            "dsm_file": asc_path.name,
            "hs_file": f"{stem}_dsm_hillshade.tif" if config.compute_hillshade else "",
            "las_file": "",
            "cellsize": config.resolution,
            "epsg": config.crs_epsg,
        })

        if config.compute_hillshade:
            hs_path = out / f"{stem}_dsm_hillshade.tif"
            _write_hillshade(
                sub, hs_path, config.hillshade_azimuth, config.hillshade_altitude,
                crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt,
            )
            written.append(hs_path)

    # Vector footprint layer (Shapefile & GeoPackage)
    if config.export_footprints and tile_footprint_records:
        fp_files = export_tile_footprints(
            tile_footprint_records,
            output_dir=out,
            stem="tile_footprints_dsm",
            formats=config.footprint_format,
            crs_epsg=config.crs_epsg,
            crs_wkt=config.crs_wkt,
        )
        written.extend(fp_files)

    if progress_callback:
        progress_callback(100.0, f"DSM export complete — {len(written)} file(s)")

    return written


def export_merged_raster_streaming(
    tile_loader: TileLoader,
    tile_bboxes: Dict[str, Tuple[float, float, float, float]],
    config: ExportConfig,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """
    Memory-safe merged raster export.

    Processes one tile at a time and composites each tile's raster into a
    single master grid.  For DTM this composites per-tile TIN rasters
    (taking the minimum in overlap cells) instead of building one global
    Delaunay triangulation over all points — the latter does not scale to
    large projects because it requires every ground point in memory at once.
    """
    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    global_bbox = _global_bbox(tile_bboxes)
    master = _master_grid(global_bbox, config.resolution)

    # Accumulator: empty cells are +inf (DTM) or -inf (DSM) so tiles can be
    # composited with fmin / maximum.  nodata is only materialised at the end.
    acc = np.full(master.data.shape, np.inf if config.mode == "dtm" else -np.inf, dtype=np.float64)

    total = len(config.tile_ids)
    processed = 0

    for idx, tile_id in enumerate(config.tile_ids):
        bbox = tile_bboxes.get(tile_id)
        if bbox is None:
            continue

        if progress_callback:
            progress_callback((idx / total) * 90.0, f"Merged {config.mode.upper()} — {tile_id}…")

        pts = tile_loader(tile_id)
        if pts is None:
            continue

        if config.mode == "dtm":
            ground_mask = pts["classification"] == config.ground_class
            if not ground_mask.any():
                del pts
                continue
            sub = _slice_grid(master, bbox)
            sub.data = _tin_interpolate(
                pts["x"][ground_mask], pts["y"][ground_mask], pts["z"][ground_mask], sub
            )
        else:
            keep = np.isin(pts["classification"], list(config.dsm_classes))
            if not keep.any():
                del pts
                continue
            sub = _slice_grid(master, bbox)
            sub.data = _bin_max(pts["x"][keep], pts["y"][keep], pts["z"][keep], sub, fill_voids=config.fill_dsm_voids)

        del pts

        # Composite sub-grid into the global accumulator.
        col_start = int(round((sub.xllcorner - master.xllcorner) / master.cellsize))
        row_start = int(round((sub.yllcorner - master.yllcorner) / master.cellsize))
        acc_slice = acc[row_start:row_start + sub.nrows, col_start:col_start + sub.ncols]
        valid = sub.data != master.nodata
        if config.mode == "dtm":
            np.fmin(acc_slice, np.where(valid, sub.data, np.inf), out=acc_slice)
        else:
            np.maximum(acc_slice, np.where(valid, sub.data, -np.inf), out=acc_slice)
        processed += 1

    if processed == 0:
        logger.warning("No tile data to export")
        return []

    acc[~np.isfinite(acc)] = master.nodata
    master.data = acc

    written: List[Path] = []
    name = "merged_dtm" if config.mode == "dtm" else "merged_dsm"
    asc_path = out / f"{name}.asc"
    _write_ascii_grid(master, asc_path, crs_wkt=config.crs_wkt)
    written.append(asc_path)

    if config.compute_hillshade:
        hs_path = out / f"{name}_hillshade.tif"
        _write_hillshade(
            master, hs_path, config.hillshade_azimuth, config.hillshade_altitude,
            crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt,
        )
        written.append(hs_path)

    if progress_callback:
        progress_callback(100.0, f"Merged {config.mode.upper()} export complete")

    return written


# ── parallel tile rasterisation (ProcessPoolExecutor) ───────────────────

def _load_las_xyz_cls(las_path: str):
    """Load XYZ + classification arrays from a LAS file (worker process)."""
    import laspy

    with laspy.open(las_path) as reader:
        las_data = reader.read()
        return (
            np.array(las_data.x, dtype=np.float64),
            np.array(las_data.y, dtype=np.float64),
            np.array(las_data.z, dtype=np.float64),
            np.array(las_data.classification, dtype=np.uint8),
        )


def _attach_neighbor_paths(jobs: List[Dict], buffer_m: float = 15.0) -> List[Dict]:
    """
    Find adjacent neighbor tiles for each job within *buffer_m* so that
    interpolation across tile boundaries uses points from both tiles seamlessly.
    """
    enriched_jobs = []
    tile_list = [(tuple(j["bbox"]), j["las_path"], j["tile_id"]) for j in jobs]
    for j in jobs:
        b = j["bbox"]
        minx, miny = b[0] - buffer_m, b[1] - buffer_m
        maxx, maxy = b[2] + buffer_m, b[3] + buffer_m
        neighbors = []
        for nb_bbox, nb_path, nb_id in tile_list:
            if nb_id == j["tile_id"]:
                continue
            if (nb_bbox[0] <= maxx and nb_bbox[2] >= minx and
                nb_bbox[1] <= maxy and nb_bbox[3] >= miny):
                neighbors.append(nb_path)
        j_copy = dict(j)
        j_copy["neighbor_las_paths"] = neighbors
        j_copy["buffer_m"] = buffer_m
        enriched_jobs.append(j_copy)
    return enriched_jobs


def _rasterize_tile_job(job: Dict, global_bbox: tuple, config: ExportConfig) -> Optional[dict]:
    """
    Rasterise one tile in a worker process.

    Returns a picklable dict with the tile raster plus its georeferencing,
    or ``None`` when the tile has no points for the requested export.
    """
    import laspy

    xs, ys, zs, cls = _load_las_xyz_cls(job["las_path"])
    raw_bbox = tuple(job["bbox"])
    overlap_m = float(job.get("overlap_m", getattr(config, "overlap_m", 0.0) or 0.0))
    tile_size_m = job.get("tile_size_m", getattr(config, "tile_size_m", None))
    clip_overlap = job.get("clip_overlap", getattr(config, "clip_overlap", True))

    if clip_overlap and overlap_m > 0:
        core_global = (global_bbox[0], global_bbox[2], global_bbox[1], global_bbox[3])
        bbox = compute_core_bbox(raw_bbox, core_global, overlap_m, tile_size_m=tile_size_m)
    else:
        bbox = raw_bbox

    buffer_m = float(job.get("buffer_m", max(15.0, config.resolution * 10)))

    master = _master_grid(global_bbox, config.resolution, allocate=False)
    sub = _slice_grid(master, bbox)

    nb_paths = job.get("neighbor_las_paths", [])

    if config.mode == "dtm":
        ground_mask = cls == config.ground_class
        if not ground_mask.any():
            return None
        gx = xs[ground_mask]
        gy = ys[ground_mask]
        gz = zs[ground_mask]

        if nb_paths:
            buf_minx = raw_bbox[0] - buffer_m
            buf_miny = raw_bbox[1] - buffer_m
            buf_maxx = raw_bbox[2] + buffer_m
            buf_maxy = raw_bbox[3] + buffer_m
            nb_xs, nb_ys, nb_zs = [], [], []
            for nb_path in nb_paths:
                try:
                    with laspy.open(nb_path) as reader:
                        h = reader.header
                        if (h.x_max < buf_minx or h.x_min > buf_maxx or
                            h.y_max < buf_miny or h.y_min > buf_maxy):
                            continue
                        las = reader.read()
                        if hasattr(las, "classification"):
                            nb_cls = np.array(las.classification)
                            m = (nb_cls == config.ground_class)
                        else:
                            m = np.ones(len(las.x), dtype=bool)
                        nx = np.array(las.x)
                        ny = np.array(las.y)
                        in_buf = m & (nx >= buf_minx) & (nx <= buf_maxx) & (ny >= buf_miny) & (ny <= buf_maxy)
                        if in_buf.any():
                            nb_xs.append(nx[in_buf])
                            nb_ys.append(ny[in_buf])
                            nb_zs.append(np.array(las.z)[in_buf])
                except Exception:
                    continue
            if nb_xs:
                gx = np.concatenate([gx] + nb_xs)
                gy = np.concatenate([gy] + nb_ys)
                gz = np.concatenate([gz] + nb_zs)

        sub.data = _tin_interpolate(gx, gy, gz, sub)
    else:
        keep = np.isin(cls, list(config.dsm_classes))
        if not keep.any():
            return None
        px = xs[keep]
        py = ys[keep]
        pz = zs[keep]

        if nb_paths and config.fill_dsm_voids:
            buf_minx = raw_bbox[0] - buffer_m
            buf_miny = raw_bbox[1] - buffer_m
            buf_maxx = raw_bbox[2] + buffer_m
            buf_maxy = raw_bbox[3] + buffer_m
            nb_px, nb_py, nb_pz = [], [], []
            for nb_path in nb_paths:
                try:
                    with laspy.open(nb_path) as reader:
                        h = reader.header
                        if (h.x_max < buf_minx or h.x_min > buf_maxx or
                            h.y_max < buf_miny or h.y_min > buf_maxy):
                            continue
                        las = reader.read()
                        if hasattr(las, "classification"):
                            nb_cls = np.array(las.classification)
                            m = np.isin(nb_cls, list(config.dsm_classes))
                        else:
                            m = np.ones(len(las.x), dtype=bool)
                        nx = np.array(las.x)
                        ny = np.array(las.y)
                        in_buf = m & (nx >= buf_minx) & (nx <= buf_maxx) & (ny >= buf_miny) & (ny <= buf_maxy)
                        if in_buf.any():
                            nb_px.append(nx[in_buf])
                            nb_py.append(ny[in_buf])
                            nb_pz.append(np.array(las.z)[in_buf])
                except Exception:
                    continue
            if nb_px:
                px = np.concatenate([px] + nb_px)
                py = np.concatenate([py] + nb_py)
                pz = np.concatenate([pz] + nb_pz)

        sub.data = _bin_max(px, py, pz, sub, fill_voids=config.fill_dsm_voids)

    return {
        "tile_id": job["tile_id"],
        "xllcorner": sub.xllcorner,
        "yllcorner": sub.yllcorner,
        "cellsize": sub.cellsize,
        "nodata": sub.nodata,
        "data": sub.data,
        "bbox": (sub.xllcorner, sub.yllcorner, sub.xllcorner + sub.ncols * sub.cellsize, sub.yllcorner + sub.nrows * sub.cellsize),
        "las_path": job.get("las_path", ""),
    }


def _write_tile_raster_files(result: dict, config: ExportConfig, out: Path, suffix: str) -> List[Path]:
    """Write a per-tile raster dict returned by :func:`_rasterize_tile_job`."""
    grid = RasterGrid(
        data=result["data"],
        xllcorner=result["xllcorner"],
        yllcorner=result["yllcorner"],
        cellsize=result["cellsize"],
        nodata=result["nodata"],
    )
    stem = result["tile_id"] if result["tile_id"].startswith("tile_") else f"tile_{result['tile_id']}"
    asc_path = out / f"{stem}_{suffix}.asc"
    _write_ascii_grid(grid, asc_path, crs_wkt=config.crs_wkt)
    written = [asc_path]

    if config.compute_hillshade:
        hs_path = out / f"{stem}_{suffix}_hillshade.tif"
        _write_hillshade(
            grid, hs_path, config.hillshade_azimuth, config.hillshade_altitude,
            crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt,
        )
        written.append(hs_path)

    return written


def export_dtm_parallel(
    jobs: List[Dict],
    global_bbox: Tuple[float, float, float, float],
    config: ExportConfig,
    workers: int = 4,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """Parallel, memory-safe per-tile DTM export."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if not config.tile_ids and jobs:
        config.tile_ids = [j["tile_id"] for j in jobs if "tile_id" in j]

    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    total = len(jobs)
    if total == 0:
        return written

    enriched = []
    for j in jobs:
        jc = dict(j)
        jc.setdefault("overlap_m", config.overlap_m)
        jc.setdefault("tile_size_m", config.tile_size_m)
        jc.setdefault("clip_overlap", config.clip_overlap)
        enriched.append(jc)
    jobs = _attach_neighbor_paths(enriched, buffer_m=max(15.0, config.resolution * 10))

    master = _master_grid(global_bbox, config.resolution)
    acc = np.full(master.data.shape, np.inf, dtype=np.float64) if config.compute_hillshade else None
    tile_jobs: Dict[str, Tuple[Dict, Dict]] = {}
    tile_footprint_records: List[Dict] = []

    done = 0
    with ProcessPoolExecutor(max_workers=max(1, min(int(workers), total))) as pool:
        futures = {
            pool.submit(_rasterize_tile_job, job, global_bbox, config): job
            for job in jobs
        }
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                result = fut.result()
                if result is not None:
                    grid = RasterGrid(
                        data=result["data"],
                        xllcorner=result["xllcorner"],
                        yllcorner=result["yllcorner"],
                        cellsize=result["cellsize"],
                        nodata=result["nodata"],
                    )
                    stem = result["tile_id"] if result["tile_id"].startswith("tile_") else f"tile_{result['tile_id']}"
                    asc_path = out / f"{stem}_dtm.asc"
                    _write_ascii_grid(grid, asc_path, crs_wkt=config.crs_wkt)
                    written.append(asc_path)

                    tile_footprint_records.append({
                        "tile_id": result["tile_id"],
                        "bbox": result.get("bbox", (grid.xllcorner, grid.yllcorner, grid.xllcorner + grid.ncols * grid.cellsize, grid.yllcorner + grid.nrows * grid.cellsize)),
                        "dtm_file": asc_path.name,
                        "dsm_file": "",
                        "hs_file": f"{stem}_dtm_hillshade.tif" if config.compute_hillshade else "",
                        "las_file": Path(result.get("las_path", job.get("las_path", ""))).name,
                        "cellsize": config.resolution,
                        "epsg": config.crs_epsg,
                    })

                    if config.compute_hillshade and acc is not None:
                        tile_jobs[job["tile_id"]] = (job, result)
                        data = result["data"]
                        col_start = int(round((result["xllcorner"] - master.xllcorner) / master.cellsize))
                        row_start = int(round((result["yllcorner"] - master.yllcorner) / master.cellsize))
                        acc_slice = acc[row_start:row_start + data.shape[0],
                                        col_start:col_start + data.shape[1]]
                        valid = data != result["nodata"]
                        np.fmin(acc_slice, np.where(valid, data, np.inf), out=acc_slice)
            except Exception as exc:
                logger.exception("DTM rasterisation failed for %s", job.get("tile_id"))
            done += 1
            if progress_callback:
                progress_callback(done / total * (85.0 if config.compute_hillshade else 95.0), f"DTM {done}/{total} tiles")

    # Seamless cross-tile hillshade: computed across joint terrain so neighbor boundaries match
    if config.compute_hillshade and acc is not None and tile_jobs:
        if progress_callback:
            progress_callback(90.0, "Computing seamless hillshade across tiles…")
        unvisited = np.isinf(acc)
        acc[unvisited] = master.nodata
        master.data = acc
        master_hs = compute_hillshade(
            master,
            azimuth=config.hillshade_azimuth,
            altitude=config.hillshade_altitude,
        )
        del acc

        for tid, (job, result) in tile_jobs.items():
            data = result["data"]
            col_start = int(round((result["xllcorner"] - master.xllcorner) / master.cellsize))
            row_start = int(round((result["yllcorner"] - master.yllcorner) / master.cellsize))
            tile_hs_data = master_hs.data[row_start:row_start + data.shape[0],
                                          col_start:col_start + data.shape[1]].copy()
            tile_hs_data[data == result["nodata"]] = master_hs.nodata
            tile_hs = RasterGrid(
                data=tile_hs_data,
                xllcorner=result["xllcorner"],
                yllcorner=result["yllcorner"],
                cellsize=result["cellsize"],
                nodata=master_hs.nodata,
            )
            stem = tid if tid.startswith("tile_") else f"tile_{tid}"
            hs_path = out / f"{stem}_dtm_hillshade.tif"
            _write_geotiff(tile_hs, hs_path, crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt)
            written.append(hs_path)

    # Vector footprint layer (Shapefile & GeoPackage)
    if config.export_footprints and tile_footprint_records:
        if progress_callback:
            progress_callback(98.0, "Exporting tile footprint layer (Shapefile & GeoPackage)…")
        fp_files = export_tile_footprints(
            tile_footprint_records,
            output_dir=out,
            stem="tile_footprints_dtm",
            formats=config.footprint_format,
            crs_epsg=config.crs_epsg,
            crs_wkt=config.crs_wkt,
        )
        written.extend(fp_files)

    if progress_callback:
        progress_callback(100.0, f"DTM export complete — {len(written)} file(s)")
    return written


def export_dsm_parallel(
    jobs: List[Dict],
    global_bbox: Tuple[float, float, float, float],
    config: ExportConfig,
    workers: int = 4,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """Parallel, memory-safe per-tile DSM export."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if not config.tile_ids and jobs:
        config.tile_ids = [j["tile_id"] for j in jobs if "tile_id" in j]

    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    total = len(jobs)
    if total == 0:
        return written

    enriched = []
    for j in jobs:
        jc = dict(j)
        jc.setdefault("overlap_m", config.overlap_m)
        jc.setdefault("tile_size_m", config.tile_size_m)
        jc.setdefault("clip_overlap", config.clip_overlap)
        enriched.append(jc)
    jobs = _attach_neighbor_paths(enriched, buffer_m=max(15.0, config.resolution * 10))

    master = _master_grid(global_bbox, config.resolution)
    acc = np.full(master.data.shape, -np.inf, dtype=np.float64) if config.compute_hillshade else None
    tile_jobs: Dict[str, Tuple[Dict, Dict]] = {}
    tile_footprint_records: List[Dict] = []

    done = 0
    with ProcessPoolExecutor(max_workers=max(1, min(int(workers), total))) as pool:
        futures = {
            pool.submit(_rasterize_tile_job, job, global_bbox, config): job
            for job in jobs
        }
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                result = fut.result()
                if result is not None:
                    grid = RasterGrid(
                        data=result["data"],
                        xllcorner=result["xllcorner"],
                        yllcorner=result["yllcorner"],
                        cellsize=result["cellsize"],
                        nodata=result["nodata"],
                    )
                    stem = result["tile_id"] if result["tile_id"].startswith("tile_") else f"tile_{result['tile_id']}"
                    asc_path = out / f"{stem}_dsm.asc"
                    _write_ascii_grid(grid, asc_path, crs_wkt=config.crs_wkt)
                    written.append(asc_path)

                    tile_footprint_records.append({
                        "tile_id": result["tile_id"],
                        "bbox": result.get("bbox", (grid.xllcorner, grid.yllcorner, grid.xllcorner + grid.ncols * grid.cellsize, grid.yllcorner + grid.nrows * grid.cellsize)),
                        "dtm_file": "",
                        "dsm_file": asc_path.name,
                        "hs_file": f"{stem}_dsm_hillshade.tif" if config.compute_hillshade else "",
                        "las_file": Path(result.get("las_path", job.get("las_path", ""))).name,
                        "cellsize": config.resolution,
                        "epsg": config.crs_epsg,
                    })

                    if config.compute_hillshade and acc is not None:
                        tile_jobs[job["tile_id"]] = (job, result)
                        data = result["data"]
                        col_start = int(round((result["xllcorner"] - master.xllcorner) / master.cellsize))
                        row_start = int(round((result["yllcorner"] - master.yllcorner) / master.cellsize))
                        acc_slice = acc[row_start:row_start + data.shape[0],
                                        col_start:col_start + data.shape[1]]
                        valid = data != result["nodata"]
                        np.maximum(acc_slice, np.where(valid, data, -np.inf), out=acc_slice)
            except Exception as exc:
                logger.exception("DSM rasterisation failed for %s", job.get("tile_id"))
            done += 1
            if progress_callback:
                progress_callback(done / total * (85.0 if config.compute_hillshade else 95.0), f"DSM {done}/{total} tiles")

    # Seamless cross-tile hillshade: computed across joint terrain so neighbor boundaries match
    if config.compute_hillshade and acc is not None and tile_jobs:
        if progress_callback:
            progress_callback(90.0, "Computing seamless hillshade across tiles…")
        unvisited = np.isneginf(acc)
        acc[unvisited] = master.nodata
        master.data = acc
        master_hs = compute_hillshade(
            master,
            azimuth=config.hillshade_azimuth,
            altitude=config.hillshade_altitude,
        )
        del acc

        for tid, (job, result) in tile_jobs.items():
            data = result["data"]
            col_start = int(round((result["xllcorner"] - master.xllcorner) / master.cellsize))
            row_start = int(round((result["yllcorner"] - master.yllcorner) / master.cellsize))
            tile_hs_data = master_hs.data[row_start:row_start + data.shape[0],
                                          col_start:col_start + data.shape[1]].copy()
            tile_hs_data[data == result["nodata"]] = master_hs.nodata
            tile_hs = RasterGrid(
                data=tile_hs_data,
                xllcorner=result["xllcorner"],
                yllcorner=result["yllcorner"],
                cellsize=result["cellsize"],
                nodata=master_hs.nodata,
            )
            stem = tid if tid.startswith("tile_") else f"tile_{tid}"
            hs_path = out / f"{stem}_dsm_hillshade.tif"
            _write_geotiff(tile_hs, hs_path, crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt)
            written.append(hs_path)

    # Vector footprint layer (Shapefile & GeoPackage)
    if config.export_footprints and tile_footprint_records:
        if progress_callback:
            progress_callback(98.0, "Exporting tile footprint layer (Shapefile & GeoPackage)…")
        fp_files = export_tile_footprints(
            tile_footprint_records,
            output_dir=out,
            stem="tile_footprints_dsm",
            formats=config.footprint_format,
            crs_epsg=config.crs_epsg,
            crs_wkt=config.crs_wkt,
        )
        written.extend(fp_files)

    if progress_callback:
        progress_callback(100.0, f"DSM export complete — {len(written)} file(s)")
    return written


def export_merged_raster_parallel(
    jobs: List[Dict],
    global_bbox: Tuple[float, float, float, float],
    config: ExportConfig,
    workers: int = 4,
    progress_callback: Optional[callable] = None,
) -> List[Path]:
    """
    Parallel merged DTM/DSM export.

    Each tile is rasterised in a worker process; the parent composites the
    returned tile rasters into one master grid as they complete, so memory
    stays bounded to the master grid plus one tile raster at a time.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _validate_config(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    master = _master_grid(global_bbox, config.resolution)
    acc = np.full(master.data.shape, np.inf if config.mode == "dtm" else -np.inf, dtype=np.float64)

    total = len(jobs)
    done = 0
    processed = 0
    if total == 0:
        return []

    jobs = _attach_neighbor_paths(jobs, buffer_m=max(15.0, config.resolution * 10))

    with ProcessPoolExecutor(max_workers=max(1, min(int(workers), total))) as pool:
        futures = {
            pool.submit(_rasterize_tile_job, job, global_bbox, config): job
            for job in jobs
        }
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                result = fut.result()
                if result is not None:
                    data = result["data"]
                    col_start = int(round((result["xllcorner"] - master.xllcorner) / master.cellsize))
                    row_start = int(round((result["yllcorner"] - master.yllcorner) / master.cellsize))
                    acc_slice = acc[row_start:row_start + data.shape[0],
                                    col_start:col_start + data.shape[1]]
                    valid = data != result["nodata"]
                    if config.mode == "dtm":
                        np.fmin(acc_slice, np.where(valid, data, np.inf), out=acc_slice)
                    else:
                        np.maximum(acc_slice, np.where(valid, data, -np.inf), out=acc_slice)
                    processed += 1
            except Exception as exc:
                logger.exception("Merged rasterisation failed for %s", job.get("tile_id"))
            done += 1
            if progress_callback:
                progress_callback(done / total * 90.0, f"Merged {config.mode.upper()} {done}/{total} tiles")

    if processed == 0:
        logger.warning("No tile data to export")
        return []

    acc[~np.isfinite(acc)] = master.nodata
    master.data = acc

    written: List[Path] = []
    name = "merged_dtm" if config.mode == "dtm" else "merged_dsm"
    asc_path = out / f"{name}.asc"
    _write_ascii_grid(master, asc_path, crs_wkt=config.crs_wkt)
    written.append(asc_path)

    if config.compute_hillshade:
        hs_path = out / f"{name}_hillshade.tif"
        _write_hillshade(
            master, hs_path, config.hillshade_azimuth, config.hillshade_altitude,
            crs_epsg=config.crs_epsg, crs_wkt=config.crs_wkt,
        )
        written.append(hs_path)

    if progress_callback:
        progress_callback(100.0, f"Merged {config.mode.upper()} export complete")
    return written


def compute_core_bbox(
    bbox: Tuple[float, float, float, float],
    global_bbox: Tuple[float, float, float, float],
    overlap_m: float,
    tile_size_m: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """
    Shrink *bbox* to its non-overlapping core.

    Interior edges are moved inward by ``overlap_m / 2`` ONLY IF the tile
    bounding box represents an overlapping tile (i.e. width > stride).
    If the bounding box is already a disjoint partition (width <= stride),
    it is returned as-is to avoid creating artificial data gaps between tiles.
    """
    minx, miny, maxx, maxy = bbox
    if overlap_m <= 0:
        return bbox

    w = maxx - minx
    h = maxy - miny
    if tile_size_m is not None and tile_size_m > overlap_m:
        stride = tile_size_m - overlap_m
        threshold = stride + overlap_m * 0.5
        if w < threshold and h < threshold:
            return bbox
    elif overlap_m > 0 and w < (200.0 - overlap_m * 0.5) and h < (200.0 - overlap_m * 0.5):
        return bbox

    gminx, gminy, gmaxx, gmaxy = global_bbox
    half = overlap_m / 2.0
    eps = 1e-9

    core_minx = minx + half if minx > gminx + eps else minx
    core_maxx = maxx - half if maxx < gmaxx - eps else maxx
    core_miny = miny + half if miny > gminy + eps else miny
    core_maxy = maxy - half if maxy < gmaxy - eps else maxy

    # Guard against pathological overlaps.
    if core_maxx <= core_minx:
        core_minx = core_maxx = (minx + maxx) / 2.0
    if core_maxy <= core_miny:
        core_miny = core_maxy = (miny + maxy) / 2.0

    return (core_minx, core_miny, core_maxx, core_maxy)


def _int_bounds_for_range(
    lo: float, hi: float, offset: float, scale: float
) -> Tuple[int, int]:
    """Compute exact int32 [i_lo, i_hi) bounds matching (i*scale + offset >= lo) & (< hi)."""
    i_lo = int(math.ceil((lo - offset) / scale))
    while (i_lo - 1) * scale + offset >= lo:
        i_lo -= 1
    while i_lo * scale + offset < lo:
        i_lo += 1

    i_hi = int(math.ceil((hi - offset) / scale))
    while (i_hi - 1) * scale + offset >= hi:
        i_hi -= 1
    while i_hi * scale + offset < hi:
        i_hi += 1
    return i_lo, i_hi


def export_las_tile(
    job: Dict,
    output_dir: str,
    global_bbox: Tuple[float, float, float, float],
    overlap_m: float,
    tile_size_m: Optional[float] = None,
    classes: Optional[Set[int]] = None,
    clip_overlap: bool = True,
) -> Optional[str]:
    """
    Export one LAS tile clipped to its non-overlapping core.

    Uses 8 MB buffered I/O (critical for NAS/SMB throughput), raw int32
    coordinate bounds masking (zero float64 allocation), and a direct
    file-copy fast path when no points need to be dropped.
    """
    import shutil
    import laspy

    _IO_BUF = 8 * 1024 * 1024  # 8 MB sequential buffer for NAS/SSD throughput

    las_path = Path(job["las_path"])
    bbox = tuple(job["bbox"])
    need_clip = bool(clip_overlap and overlap_m > 0.0)
    if need_clip:
        core = compute_core_bbox(bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
    else:
        core = bbox

    tid = job.get("tile_id", las_path.stem)
    stem = tid if str(tid).startswith("tile_") else f"tile_{tid}"
    if stem.endswith("_ground"):
        stem = stem[:-7]
    filename = f"{stem}_ground.las" if (classes is not None and set(classes) == {2}) else f"{stem}.las"

    out_dir = Path(output_dir)
    out_path = out_dir / filename
    if os.path.normcase(str(out_path)) == os.path.normcase(str(las_path)):
        out_path = out_dir / f"{stem}_core.las"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_class_filter = classes is not None and len(classes) > 0

    # Fast path: no overlap clipping and no class filter -> pure 8 MB buffered copy
    if not need_clip and not has_class_filter and las_path.suffix.lower() == ".las":
        with open(las_path, "rb", buffering=_IO_BUF) as fin, open(out_path, "wb", buffering=_IO_BUF) as fout:
            shutil.copyfileobj(fin, fout, length=_IO_BUF)
        logger.info("Copied %s directly to %s (no clipping/filtering needed)", las_path.name, out_path)
        return str(out_path)

    with open(las_path, "rb", buffering=_IO_BUF) as fin:
        with laspy.open(fin) as reader:
            las_data = reader.read()

    n_total = len(las_data.points)
    if n_total == 0:
        logger.warning("Tile %s is empty — skipping LAS export", las_path.name)
        return None

    # Raw int32 coordinate masking (exact match to float64, avoids 2x float64 array allocation)
    if need_clip:
        x_scale, y_scale = float(las_data.header.scales[0]), float(las_data.header.scales[1])
        x_off, y_off = float(las_data.header.offsets[0]), float(las_data.header.offsets[1])
        ix_lo, ix_hi = _int_bounds_for_range(core[0], core[2], x_off, x_scale)
        iy_lo, iy_hi = _int_bounds_for_range(core[1], core[3], y_off, y_scale)
        raw_x = las_data.X
        raw_y = las_data.Y
        mask = (raw_x >= ix_lo) & (raw_x < ix_hi) & (raw_y >= iy_lo) & (raw_y < iy_hi)
    else:
        mask = np.ones(n_total, dtype=bool)

    if has_class_filter and hasattr(las_data, "classification"):
        cls_arr = np.asarray(las_data.classification, dtype=np.uint8)
        if len(classes) == 1:
            mask &= (cls_arr == next(iter(classes)))
        else:
            mask &= np.isin(cls_arr, list(classes))

    n_exported = int(np.count_nonzero(mask))
    if n_exported == 0:
        logger.warning("Core of %s is empty — skipping LAS export", las_path.name)
        return None

    # Fast path: every point survived -> copy file directly without re-encoding
    if n_exported == n_total and las_path.suffix.lower() == ".las":
        with open(las_path, "rb", buffering=_IO_BUF) as fin, open(out_path, "wb", buffering=_IO_BUF) as fout:
            shutil.copyfileobj(fin, fout, length=_IO_BUF)
        logger.info("Exported %d points (100%% kept, fast copy) to %s", n_exported, out_path)
        return str(out_path)

    # Slice packed laspy point records directly (preserves all formats, VLRs, extra dims)
    out_header = copy.deepcopy(las_data.header)
    out_las = laspy.LasData(out_header)
    out_las.points = las_data.points[mask]
    out_las.update_header()
    with open(out_path, "wb", buffering=_IO_BUF) as fout:
        out_las.write(fout)

    logger.info("Exported %d/%d points to %s", n_exported, n_total, out_path)
    return str(out_path)


# ── interpolation methods ───────────────────────────────────────────────

def _tin_interpolate(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    grid: RasterGrid,
) -> np.ndarray:
    """
    Delaunay-triangulation (TIN) interpolation of scattered ground points
    onto *grid*.  Cells outside the convex hull are filled with IDW,
    then nearest-neighbour as a last resort.

    Returns a 2-D (rows, cols) array matching *grid* dimensions.
    """
    from scipy.spatial import Delaunay

    nrows, ncols = grid.nrows, grid.ncols
    result = np.full((nrows, ncols), grid.nodata, dtype=np.float64)

    # Cell-centre coordinates
    cx = grid.xllcorner + (np.arange(ncols) + 0.5) * grid.cellsize
    cy = grid.yllcorner + (np.arange(nrows) + 0.5) * grid.cellsize
    ccx, ccy = np.meshgrid(cx, cy)   # (rows, cols)

    # Delaunay triangulation of ground points
    tri = Delaunay(np.column_stack([gx, gy]))

    # Find which triangle each cell centre falls in
    simplex = tri.find_simplex(np.column_stack([ccx.ravel(), ccy.ravel()]))
    simplex = simplex.reshape(nrows, ncols)

    inside = simplex >= 0
    if inside.any():
        # Barycentric interpolation
        # For each cell inside the convex hull, compute barycentric coords
        flat_idx = np.flatnonzero(inside.ravel())
        s = simplex.ravel()[flat_idx]
        # Barycentric coords: [b1, b2] = T @ (x - o)
        pts_2d = np.column_stack([ccx.ravel()[flat_idx], ccy.ravel()[flat_idx]])
        origins = tri.transform[s, 2]
        b = np.einsum("nij,nj->ni", tri.transform[s, :2, :2], pts_2d - origins)
        b1, b2 = b[:, 0], b[:, 1]
        b3 = 1.0 - b1 - b2

        # Vertex indices for each simplex
        verts = tri.simplices[s]  # (n_pts, 3)
        z_verts = gz[verts]       # (n_pts, 3)

        interp_z = b1 * z_verts[:, 0] + b2 * z_verts[:, 1] + b3 * z_verts[:, 2]
        result.ravel()[flat_idx] = interp_z

    # ── IDW fallback for cells outside convex hull ─────────────────
    outside = result == grid.nodata
    if outside.any() and len(gx) > 0:
        result = _idw_fill(result, outside, gx, gy, gz, grid, power=2.0, max_dist=max(50.0, grid.cellsize * 50))

    # ── nearest-neighbour fallback ──────────────────────────────────
    still_nodata = result == grid.nodata
    if still_nodata.any() and len(gx) > 0:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([gx, gy]))
        ox, oy = np.where(still_nodata)
        query_x = grid.xllcorner + (oy + 0.5) * grid.cellsize
        query_y = grid.yllcorner + (ox + 0.5) * grid.cellsize
        _, nn = tree.query(np.column_stack([query_x, query_y]), workers=-1)
        result[still_nodata] = gz[nn]
        logger.debug("Filled %d cells with nearest-neighbour fallback", len(nn))

    return result


def _idw_fill(
    raster: np.ndarray,
    mask: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    grid: RasterGrid,
    power: float = 2.0,
    max_dist: float = 5.0,
) -> np.ndarray:
    """
    Inverse-distance-weighted fill for cells in *mask* using nearby
    ground points within *max_dist*.
    """
    from scipy.spatial import KDTree

    tree = KDTree(np.column_stack([gx, gy]))
    ox, oy = np.where(mask)
    qx = grid.xllcorner + (oy + 0.5) * grid.cellsize
    qy = grid.yllcorner + (ox + 0.5) * grid.cellsize

    # Query up to 12 neighbours
    distances, indices = tree.query(np.column_stack([qx, qy]), k=min(12, len(gx)))
    if distances.ndim == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    # Mask far neighbours
    w = np.where(distances < max_dist, 1.0 / (distances ** power + 1e-12), 0.0)
    denom = w.sum(axis=1)
    valid = denom > 0
    num = (w * gz[indices]).sum(axis=1)
    raster[ox[valid], oy[valid]] = num[valid] / denom[valid]

    return raster


def _tin_fill_voids(
    raster: np.ndarray,
    empty: np.ndarray,
    grid: RasterGrid,
) -> np.ndarray:
    """
    Fill void/hole cells in *raster* (where *empty* is True) using boundary-guided
    Delaunay triangulation from the populated areas (e.g. water shorelines, bridge
    edges, forest edges), with nearest-neighbour fallback outside the convex hull.
    Populated cells are strictly preserved.
    """
    from scipy.ndimage import binary_dilation
    from scipy.spatial import Delaunay, KDTree

    nrows, ncols = raster.shape
    filled = ~empty
    if not filled.any():
        return raster

    # 1. Boundary of voids (e.g. shorelines of lakes, edges of missing bridge decks)
    dilated = binary_dilation(empty, iterations=2)
    boundary_filled = dilated & filled

    # 2. Subsample of interior filled cells to guide global terrain trends
    step = max(5, int(min(nrows, ncols) / 50))
    grid_sample = np.zeros((nrows, ncols), dtype=bool)
    grid_sample[::step, ::step] = True
    pts_mask = boundary_filled | (grid_sample & filled)

    row_idx, col_idx = np.where(pts_mask)
    if len(row_idx) < 3:
        raster[empty] = float(np.mean(raster[row_idx, col_idx]))
        return raster

    px = grid.xllcorner + (col_idx + 0.5) * grid.cellsize
    py = grid.yllcorner + (row_idx + 0.5) * grid.cellsize
    pz = raster[row_idx, col_idx]

    erow, ecol = np.where(empty)
    qx = grid.xllcorner + (ecol + 0.5) * grid.cellsize
    qy = grid.yllcorner + (erow + 0.5) * grid.cellsize
    query_pts = np.column_stack([qx, qy])

    tri = Delaunay(np.column_stack([px, py]))
    simplex = tri.find_simplex(query_pts)
    inside = simplex >= 0

    if inside.any():
        inside_idx = np.flatnonzero(inside)
        s = simplex[inside_idx]
        pts_2d = query_pts[inside_idx]
        origins = tri.transform[s, 2]
        b = np.einsum("nij,nj->ni", tri.transform[s, :2, :2], pts_2d - origins)
        b1, b2 = b[:, 0], b[:, 1]
        b3 = 1.0 - b1 - b2

        verts = tri.simplices[s]
        z_verts = pz[verts]
        interp_z = b1 * z_verts[:, 0] + b2 * z_verts[:, 1] + b3 * z_verts[:, 2]
        raster[erow[inside_idx], ecol[inside_idx]] = interp_z

    still_empty = raster == grid.nodata
    if still_empty.any():
        tree = KDTree(np.column_stack([px, py]))
        still_row, still_col = np.where(still_empty)
        sqx = grid.xllcorner + (still_col + 0.5) * grid.cellsize
        sqy = grid.yllcorner + (still_row + 0.5) * grid.cellsize
        _, nn = tree.query(np.column_stack([sqx, sqy]))
        raster[still_row, still_col] = pz[nn]

    return raster


def _bin_max(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    grid: RasterGrid,
    fill_voids: bool = True,
) -> np.ndarray:
    """
    Bin points into *grid*, assigning each cell the maximum Z of points
    that fall inside it (highest-hit DSM for forest canopy, buildings, ground, etc.).

    When *fill_voids* is True, data gaps, unreflected water surfaces (lakes, rivers),
    and missing bridge segments are smoothly interpolated via boundary-guided
    Delaunay triangulation, ensuring continuous elevation at the water surface level
    or surrounding terrain.
    """
    nrows, ncols = grid.nrows, grid.ncols
    result = np.full((nrows, ncols), -np.inf, dtype=np.float64)

    # Pixel indices for each point
    col = np.floor((px - grid.xllcorner) / grid.cellsize).astype(np.int32)
    row = np.floor((py - grid.yllcorner) / grid.cellsize).astype(np.int32)

    valid = (col >= 0) & (col < ncols) & (row >= 0) & (row < nrows)
    col = col[valid]
    row = row[valid]
    z = pz[valid]

    if len(z) > 0:
        flat = row * ncols + col
        # np.maximum.at guarantees highest point in each pixel
        np.maximum.at(result.ravel(), flat, z)

    empty = ~np.isfinite(result)
    result[empty] = grid.nodata

    if empty.any() and (~empty).any():
        if fill_voids:
            result = _tin_fill_voids(result, empty, grid)
        else:
            # When void filling is disabled, only fill immediate local gaps (<= 3 cells)
            flat = row * ncols + col
            unique_flat, unique_idx = np.unique(flat, return_index=True)
            rep_x = px[valid][unique_idx]
            rep_y = py[valid][unique_idx]
            rep_z = result.ravel()[unique_flat]
            result = _idw_fill(result, empty, rep_x, rep_y, rep_z, grid,
                               power=2.0, max_dist=grid.cellsize * 3)

    return result


# ── hillshade ────────────────────────────────────────────────────────────

def compute_hillshade(
    grid: RasterGrid,
    azimuth: float = DEFAULT_HILLSHADE_AZIMUTH,
    altitude: float = DEFAULT_HILLSHADE_ALTITUDE,
) -> RasterGrid:
    """
    Compute a hillshade raster from *grid* using the standard
    illumination model (Horn, 1981).

    Args:
        grid:      Input elevation raster.
        azimuth:   Light azimuth in degrees (0 = north, clockwise).
        altitude:  Light altitude above horizon in degrees.

    Returns:
        A new :class:`RasterGrid` with hillshade values (0–255).
    """
    az_rad = math.radians(360.0 - azimuth + 90.0)   # convert to math convention
    zenith_rad = math.radians(90.0 - altitude)

    data = grid.data.astype(np.float64)
    nodata_mask = (data == grid.nodata) | np.isnan(data) | np.isinf(data)
    if nodata_mask.any():
        if (~nodata_mask).any():
            from scipy.ndimage import distance_transform_edt
            _, (idx_r, idx_c) = distance_transform_edt(nodata_mask, return_indices=True)
            data_filled = data[idx_r, idx_c]
        else:
            data_filled = np.zeros_like(data)
    else:
        data_filled = data

    # Pad by 1 pixel on all edges with edge replication so that the 3×3 window
    # covers all boundary pixels naturally without leaving uncalculated 0-gradient borders
    pad_data = np.pad(data_filled, 1, mode="edge")

    # Horn (1981) central-difference slope estimator
    # 3×3 window in South-up grid:
    #              g h i    (row i+1: North)
    #              d e f    (row i: Center)
    #              a b c    (row i-1: South)
    # dz/dx = ((c + 2f + i) - (a + 2d + g)) / (8*cellsize)
    # dz/dy = ((g + 2h + i) - (a + 2b + c)) / (8*cellsize)
    a = pad_data[:-2, :-2]
    b = pad_data[:-2, 1:-1]
    c = pad_data[:-2, 2:]
    d = pad_data[1:-1, :-2]
    f = pad_data[1:-1, 2:]
    g = pad_data[2:, :-2]
    h = pad_data[2:, 1:-1]
    i = pad_data[2:, 2:]

    dzdx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * grid.cellsize)
    dzdy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / (8.0 * grid.cellsize)

    slope = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))
    # In cartographic and Horn (1981) illumination models, the downhill aspect
    # direction vector is (-dzdx, -dzdy). Because RasterGrid row indices increase
    # from South to North (+y), the downhill component in y is -dzdy.
    # Passing -dzdy and -dzdx into arctan2 ensures North-facing and South-facing
    # slopes receive correct directional illumination matching standard GIS (GDAL/ESRI),
    # preventing relief inversion where riverbeds and valleys look like ridges.
    aspect = np.arctan2(-dzdy, -dzdx)
    aspect = np.where(aspect < 0.0, aspect + 2.0 * np.pi, aspect)
    # aspect = 0 where slope is 0 (flat)
    aspect = np.where(slope > 0, aspect, 0.0)

    hs = (np.cos(zenith_rad) * np.cos(slope)
          + np.sin(zenith_rad) * np.sin(slope) * np.cos(az_rad - aspect))

    # Clamp and scale to 0-255
    hs = np.clip(hs, 0.0, 1.0) * 254.0 + 1.0
    hs[nodata_mask] = grid.nodata

    return RasterGrid(
        data=hs,
        xllcorner=grid.xllcorner,
        yllcorner=grid.yllcorner,
        cellsize=grid.cellsize,
        nodata=grid.nodata,
    )


# ── grid helpers ────────────────────────────────────────────────────────

def _master_grid(
    bbox: Tuple[float, float, float, float],
    resolution: float,
    allocate: bool = True,
) -> RasterGrid:
    """
    Create the master grid for seamless tiling.

    Pass ``allocate=False`` inside tile workers to avoid allocating a full-project
    float64 array when only a single tile slice is needed.
    """
    xmin, xmax, ymin, ymax = bbox

    # Snap origin to resolution
    xll = math.floor(xmin / resolution) * resolution
    yll = math.floor(ymin / resolution) * resolution

    ncols = max(1, int(math.ceil((xmax - xll) / resolution)))
    nrows = max(1, int(math.ceil((ymax - yll) / resolution)))

    grid = RasterGrid(
        data=np.empty((nrows, ncols), dtype=np.float64) if allocate else np.empty((0, 0), dtype=np.float64),
        xllcorner=xll,
        yllcorner=yll,
        cellsize=resolution,
        nodata=NODATA_VALUE,
    )
    grid._meta_nrows = nrows
    grid._meta_ncols = ncols
    return grid


def _slice_grid(
    master: RasterGrid,
    bbox: Tuple[float, float, float, float],
) -> RasterGrid:
    """
    Return the subset of *master* that covers *bbox*.

    Works seamlessly with both allocated and metadata-only (allocate=False) master grids.
    """
    master_nrows = getattr(master, "_meta_nrows", master.nrows)
    master_ncols = getattr(master, "_meta_ncols", master.ncols)

    col_start = int(round((bbox[0] - master.xllcorner) / master.cellsize))
    col_end = int(round((bbox[2] - master.xllcorner) / master.cellsize))
    row_start = int(round((bbox[1] - master.yllcorner) / master.cellsize))
    row_end = int(round((bbox[3] - master.yllcorner) / master.cellsize))

    col_start = max(0, col_start)
    col_end = min(master_ncols, max(col_start + 1, col_end))
    row_start = max(0, row_start)
    row_end = min(master_nrows, max(row_start + 1, row_end))

    if master.data.size > 0:
        sub_data = master.data[row_start:row_end, col_start:col_end].copy()
    else:
        sub_data = np.empty((row_end - row_start, col_end - col_start), dtype=np.float64)

    sub_xll = master.xllcorner + col_start * master.cellsize
    sub_yll = master.yllcorner + row_start * master.cellsize

    return RasterGrid(
        data=sub_data,
        xllcorner=sub_xll,
        yllcorner=sub_yll,
        cellsize=master.cellsize,
        nodata=master.nodata,
    )


def _global_bbox(
    tile_bboxes: Dict[str, Tuple[float, float, float, float]],
) -> Tuple[float, float, float, float]:
    """Compute the overall bounding box of all tiles."""
    xs_min, ys_min, xs_max, ys_max = [], [], [], []
    for b in tile_bboxes.values():
        xs_min.append(b[0])
        ys_min.append(b[1])
        xs_max.append(b[2])
        ys_max.append(b[3])
    return (min(xs_min), max(xs_max), min(ys_min), max(ys_max))


# ── ASCII Grid I/O ──────────────────────────────────────────────────────

def _write_ascii_grid(grid: RasterGrid, path: Path, crs_wkt: Optional[str] = None) -> None:
    """
    Write *grid* as an ESRI ASCII Grid file.

    Format example::

        ncols         480
        nrows         450
        xllcorner     378923.0
        yllcorner     4072345.0
        cellsize      0.5
        NODATA_value  -9999.0
        326.5 327.0 327.5 ...
    """
    header = (
        f"ncols         {grid.ncols}\n"
        f"nrows         {grid.nrows}\n"
        f"xllcorner     {grid.xllcorner:.6f}\n"
        f"yllcorner     {grid.yllcorner:.6f}\n"
        f"cellsize      {grid.cellsize:.6f}\n"
        f"NODATA_value  {grid.nodata:.1f}\n"
    )

    # ESRI ASCII Grid convention: Row 0 in the file is the NORTHERNMOST row.
    # Stream directly with np.savetxt instead of pure-Python per-cell formatting (5-10x faster, ~5x less RAM).
    with open(path, "w", encoding="utf-8", buffering=1024 * 1024) as fh:
        fh.write(header)
        np.savetxt(fh, grid.data[::-1, :], fmt="%.3f", delimiter=" ")

    if crs_wkt:
        try:
            path.with_suffix(".prj").write_text(crs_wkt, encoding="utf-8")
        except Exception:
            pass
    logger.info("Wrote %s (%d × %d)", path, grid.ncols, grid.nrows)


def _write_hillshade(
    grid: RasterGrid,
    path: Path,
    azimuth: float,
    altitude: float,
    crs_epsg: Optional[int] = None,
    crs_wkt: Optional[str] = None,
) -> None:
    """Compute hillshade and write as GeoTIFF (.tif)."""
    hs = compute_hillshade(grid, azimuth, altitude)
    _write_geotiff(hs, path, crs_epsg=crs_epsg, crs_wkt=crs_wkt)
    logger.info("Wrote hillshade %s", path)


def _write_aux_pam_stats(path: Path, min_val: str = "0", max_val: str = "255") -> None:
    """Write companion .aux.xml file with explicit band statistics.

    This ensures GIS viewers (QGIS, ArcGIS, etc.) display all tiles on the exact
    same 0–255 scale rather than computing dynamic per-tile min/max contrast stretches.
    """
    try:
        aux_path = Path(str(path) + ".aux.xml")
        content = (
            '<PAMDataset>\n'
            '  <PAMRasterBand band="1">\n'
            '    <Metadata>\n'
            f'      <MDI key="STATISTICS_MINIMUM">{min_val}</MDI>\n'
            f'      <MDI key="STATISTICS_MAXIMUM">{max_val}</MDI>\n'
            '    </Metadata>\n'
            '  </PAMRasterBand>\n'
            '</PAMDataset>\n'
        )
        aux_path.write_text(content, encoding="utf-8")
    except Exception:
        pass


def _write_qml_style(path: Path) -> None:
    """Write a companion QGIS layer style file (.qml) locking 0–255 min/max.

    When QGIS opens a raster that has a same-named .qml in the same directory,
    it automatically applies this style. Setting limits=None with min=0, max=255
    and StretchToMinimumMaximum ensures QGIS renders every tile on the exact
    same fixed 0–255 scale without dynamic per-tile percentile contrast cuts.
    """
    try:
        qml_path = path.with_suffix(".qml")
        content = (
            '<!DOCTYPE qgis PUBLIC \'http://mrcc.com/qgis.dtd\' \'SYSTEM\'>\n'
            '<qgis version="3.0.0" styleCategories="AllStyleCategories">\n'
            '  <pipe>\n'
            '    <rasterrenderer type="singlebandgray" opacity="1" alphaBand="-1" grayBand="1" gradient="BlackToWhite">\n'
            '      <rasterTransparency>\n'
            '        <singleValuePixelList>\n'
            '          <pixelListEntry min="0" max="0" percentTransparent="100"/>\n'
            '        </singleValuePixelList>\n'
            '      </rasterTransparency>\n'
            '      <minMaxOrigin>\n'
            '        <limits>None</limits>\n'
            '        <extent>WholeRaster</extent>\n'
            '        <statAccuracy>Exact</statAccuracy>\n'
            '        <cumulativeCutLower>0</cumulativeCutLower>\n'
            '        <cumulativeCutUpper>1</cumulativeCutUpper>\n'
            '        <stdDevFactor>2</stdDevFactor>\n'
            '      </minMaxOrigin>\n'
            '      <contrastEnhancement>\n'
            '        <minValue>0</minValue>\n'
            '        <maxValue>255</maxValue>\n'
            '        <algorithm>StretchToMinimumMaximum</algorithm>\n'
            '      </contrastEnhancement>\n'
            '    </rasterrenderer>\n'
            '    <brightnesscontrast brightness="0" contrast="0"/>\n'
            '    <huesaturation colorizeGreen="128" colorizeOn="0" colorizeRed="255" colorizeBlue="128" grayscaleMode="0" saturation="0" colorizeStrength="100"/>\n'
            '    <rasterresampler maxOversampling="2"/>\n'
            '  </pipe>\n'
            '  <blendMode>0</blendMode>\n'
            '</qgis>\n'
        )
        qml_path.write_text(content, encoding="utf-8")
    except Exception:
        pass


def _write_geotiff(
    grid: RasterGrid,
    path: Path,
    crs_epsg: Optional[int] = None,
    crs_wkt: Optional[str] = None,
) -> None:
    """
    Write *grid* as a georeferenced GeoTIFF (.tif).

    Produces a valid GeoTIFF with ModelTiepointTag, ModelPixelScaleTag,
    and CRS metadata so that QGIS, ArcGIS, GDAL, and Global Mapper can place
    the raster correctly with coordinate reference system.
    """
    # 1. Primary: Use rasterio when available for full CRS and deflate compression
    try:
        import rasterio
        from rasterio.transform import from_origin

        # Note: image row 0 must be North (flip vertical from South-up internal grid)
        data = np.flipud(grid.data).copy()
        nodata_mask = data == grid.nodata
        valid_mask = ~nodata_mask
        data[valid_mask] = np.clip(np.round(data[valid_mask]), 0, 255)
        data[nodata_mask] = 0
        img = data.astype(np.uint8)

        crs = None
        if crs_epsg:
            crs = f"EPSG:{crs_epsg}"
        elif crs_wkt:
            crs = crs_wkt

        transform = from_origin(
            west=grid.xllcorner,
            north=grid.yllcorner + grid.nrows * grid.cellsize,
            xsize=grid.cellsize,
            ysize=grid.cellsize,
        )

        with rasterio.open(
            str(path),
            "w",
            driver="GTiff",
            height=grid.nrows,
            width=grid.ncols,
            count=1,
            dtype=rasterio.uint8,
            crs=crs,
            transform=transform,
            nodata=0,
            compress="deflate",
        ) as dst:
            dst.write(img, 1)
            try:
                dst.update_tags(1, STATISTICS_MINIMUM="0", STATISTICS_MAXIMUM="255")
            except Exception:
                pass

        if crs_wkt:
            try:
                path.with_suffix(".prj").write_text(crs_wkt, encoding="utf-8")
            except Exception:
                pass

        _write_aux_pam_stats(path, "0", "255")
        _write_qml_style(path)

        logger.info("Wrote GeoTIFF %s (%d × %d, crs=%s)", path, grid.ncols, grid.nrows, crs)
        return
    except Exception as exc:
        logger.debug("rasterio write unavailable or failed (%s), using pure Python GeoTIFF", exc)

    import struct

    # Fallback: pure Python GeoTIFF
    # Note: image row 0 must be North (flip vertical from South-up internal grid)
    data = np.flipud(grid.data).copy()
    nodata_mask = data == grid.nodata
    valid_mask = ~nodata_mask
    data[valid_mask] = np.clip(np.round(data[valid_mask]), 0, 255)
    data[nodata_mask] = 0
    img = data.astype(np.uint8)
    nrows, ncols = img.shape
    img_bytes = img.tobytes()

    # ── Build IFD entry descriptors ─────────────────────────────────
    entries = [
        (256,  3, 1, ncols),                                        # ImageWidth
        (257,  3, 1, nrows),                                        # ImageLength
        (258,  3, 1, 8),                                            # BitsPerSample
        (259,  3, 1, 1),                                            # Compression (none)
        (262,  3, 1, 1),                                            # PhotometricInterpretation (BlackIsZero)
        (273,  4, 1, 0),                                            # StripOffsets (patched later)
        (277,  3, 1, 1),                                            # SamplesPerPixel
        (278,  4, 1, nrows),                                        # RowsPerStrip
        (279,  4, 1, len(img_bytes)),                               # StripByteCounts
        (282,  5, 1, [(1, 1)]),                                     # XResolution
        (283,  5, 1, [(1, 1)]),                                     # YResolution
        (296,  3, 1, 1),                                            # ResolutionUnit (none)
        (339,  3, 1, 1),                                            # SampleFormat (uint)
        (33550, 12, 3, [grid.cellsize, grid.cellsize, 0.0]),        # ModelPixelScaleTag
        (33922, 12, 6, [0.0, 0.0, 0.0,
                         grid.xllcorner,
                         grid.yllcorner + grid.nrows * grid.cellsize,
                         0.0]),  # ModelTiepointTag (I,J,K → X,Y,Z): pixel (0,0) = top-left corner
        (42113, 2, 2, "0"),                                         # GDAL_NODATA
    ]

    if crs_epsg:
        geokeys = [
            1, 1, 0, 3,
            1024, 0, 1, 1,
            1025, 0, 1, 1,
            3072, 0, 1, int(crs_epsg),
        ]
        entries.append((34735, 3, len(geokeys), geokeys))

    # Sort entries by tag number (TIFF standard requires ascending tag order)
    entries.sort(key=lambda e: e[0])

    # ── Encode entries → raw bytes + overflow ──────────────────────
    ifd_entries_raw = bytearray()
    overflow = bytearray()      # values > 4 bytes stored here
    over_pos = 0                # current offset within overflow area

    ifd_start = 8
    num_entries = len(entries)
    ifd_body_size = 2 + num_entries * 12 + 4
    overflow_start = ifd_start + ifd_body_size

    for tag, typ, count, value in entries:
        if typ == 3:  # SHORT
            if count == 1:
                slot = struct.pack("<HH", value, 0)
            elif count == 2:
                slot = struct.pack("<HH", value[0], value[1])
            else:
                slot = struct.pack("<I", overflow_start + over_pos)
                overflow.extend(struct.pack(f"<{count}H", *value))
                over_pos += count * 2
        elif typ == 4:  # LONG
            if count == 1:
                slot = struct.pack("<I", value)
            else:
                slot = struct.pack("<I", overflow_start + over_pos)
                overflow.extend(struct.pack(f"<{count}I", *value))
                over_pos += count * 4
        elif typ == 5:  # RATIONAL (pairs of LONG)
            slot = struct.pack("<I", overflow_start + over_pos)
            for n, d in value:
                overflow.extend(struct.pack("<II", n, d))
                over_pos += 8
        elif typ == 12:  # DOUBLE
            slot = struct.pack("<I", overflow_start + over_pos)
            for v in value:
                overflow.extend(struct.pack("<d", v))
                over_pos += 8
        elif typ == 2:  # ASCII
            s = value.encode("ascii") + b"\x00"
            if len(s) <= 4:
                slot = s.ljust(4, b"\x00")
            else:
                slot = struct.pack("<I", overflow_start + over_pos)
                overflow.extend(s)
                over_pos += len(s)
        else:
            slot = b"\x00\x00\x00\x00"

        ifd_entries_raw.extend(struct.pack("<HHI", tag, typ, count) + slot)

    # ── Compute image offset (word-aligned) ────────────────────────
    img_offset = overflow_start + len(overflow)
    if img_offset % 2 != 0:
        img_offset += 1

    # ── Patch StripOffsets (tag 273) ───────────────────────────────
    for i in range(num_entries):
        e_off = i * 12
        raw_tag = struct.unpack_from("<H", ifd_entries_raw, e_off)[0]
        if raw_tag == 273:
            struct.pack_into("<I", ifd_entries_raw, e_off + 8, img_offset)
            break

    # ── Assemble and write ─────────────────────────────────────────
    header = struct.pack("<HHI", 0x4949, 42, ifd_start)
    ifd = struct.pack("<H", num_entries) + bytes(ifd_entries_raw) + struct.pack("<I", 0)
    pad_len = img_offset - (overflow_start + len(overflow))
    pad = b"\x00" * pad_len

    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(ifd)
        fh.write(bytes(overflow))
        fh.write(pad)
        fh.write(img_bytes)

    if crs_wkt:
        try:
            path.with_suffix(".prj").write_text(crs_wkt, encoding="utf-8")
        except Exception:
            pass

    _write_aux_pam_stats(path, "0", "255")
    _write_qml_style(path)

    logger.info("Wrote %s (%d × %d, %.1f KB)", path, ncols, nrows,
                os.path.getsize(path) / 1024)


def _validate_config(config: ExportConfig) -> None:
    """Raise ``ValueError`` if *config* is unusable."""
    if config.resolution <= 0:
        raise ValueError("resolution must be > 0")
    if not config.output_dir:
        raise ValueError("output_dir is required")
    if not config.tile_ids:
        raise ValueError("at least one tile_id is required")
    if config.mode not in ("dtm", "dsm"):
        raise ValueError(f"Unknown export mode: {config.mode}")


# ── Vector Tile Footprints Export (Shapefile, GeoPackage, GeoJSON) ───────

def _write_footprints_qml_style(path: Path) -> None:
    """Write companion QGIS layer style file (.qml) for vector tile footprints."""
    try:
        qml_path = path.with_suffix(".qml")
        content = (
            '<!DOCTYPE qgis PUBLIC \'http://mrcc.com/qgis.dtd\' \'SYSTEM\'>\n'
            '<qgis version="3.0.0" styleCategories="AllStyleCategories">\n'
            '  <renderer-v2 type="singleSymbol" enableorderby="0" symbollevels="0">\n'
            '    <symbols>\n'
            '      <symbol type="fill" name="0" clip_to_extent="1" alpha="1" force_rhr="0">\n'
            '        <layer class="SimpleFill" locked="0" enabled="1" pass="0">\n'
            '          <prop k="border_width_map_unit_scale" v="3x:0,0,0,0,0,0"/>\n'
            '          <prop k="color" v="0,0,0,0"/>\n'
            '          <prop k="outline_color" v="0,102,204,255"/>\n'
            '          <prop k="outline_style" v="solid"/>\n'
            '          <prop k="outline_width" v="0.6"/>\n'
            '          <prop k="outline_width_unit" v="MM"/>\n'
            '          <prop k="style" v="no"/>\n'
            '        </layer>\n'
            '      </symbol>\n'
            '    </symbols>\n'
            '  </renderer-v2>\n'
            '  <labeling type="simple">\n'
            '    <settings calloutType="simple">\n'
            '      <text-style fontWordSpacing="0" fieldName="tile_id" fontSize="9" textColor="0,102,204,255" fontLetterSpacing="0" isExpression="0">\n'
            '        <buffer bufferSize="1" bufferDraw="1" bufferColor="255,255,255,255"/>\n'
            '      </text-style>\n'
            '    </settings>\n'
            '  </labeling>\n'
            '</qgis>\n'
        )
        qml_path.write_text(content, encoding="utf-8")
    except Exception:
        pass


def _write_shapefile_footprints(
    tile_records: List[Dict],
    shp_path: Path,
    crs_wkt: Optional[str] = None,
) -> List[Path]:
    """Write tile footprint polygons to an ESRI Shapefile (.shp)."""
    import shapefile

    written: List[Path] = []
    shp_str = str(shp_path)
    with shapefile.Writer(shp_str, shapeType=shapefile.POLYGON) as w:
        w.field("tile_id", "C", size=50)
        w.field("dtm_file", "C", size=80)
        w.field("dsm_file", "C", size=80)
        w.field("hs_file", "C", size=80)
        w.field("las_file", "C", size=80)
        w.field("min_x", "F", decimal=3)
        w.field("min_y", "F", decimal=3)
        w.field("max_x", "F", decimal=3)
        w.field("max_y", "F", decimal=3)
        w.field("width_m", "F", decimal=2)
        w.field("height_m", "F", decimal=2)
        w.field("cellsize", "F", decimal=2)
        w.field("epsg", "N", decimal=0)

        for t in tile_records:
            b = t["bbox"]
            minx, miny, maxx, maxy = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            ring = [[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy], [minx, miny]]
            w.poly([ring])
            w.record(
                str(t.get("tile_id", "")),
                str(t.get("dtm_file", "")),
                str(t.get("dsm_file", "")),
                str(t.get("hs_file", "")),
                str(t.get("las_file", "")),
                minx, miny, maxx, maxy,
                maxx - minx, maxy - miny,
                float(t.get("cellsize", 0.0) or 0.0),
                int(t.get("epsg", 0) or 0),
            )

    written.append(shp_path)
    for ext in (".shx", ".dbf"):
        p = shp_path.with_suffix(ext)
        if p.is_file():
            written.append(p)

    if crs_wkt:
        prj_path = shp_path.with_suffix(".prj")
        try:
            prj_path.write_text(crs_wkt, encoding="utf-8")
            written.append(prj_path)
        except Exception:
            pass

    cpg_path = shp_path.with_suffix(".cpg")
    try:
        cpg_path.write_text("UTF-8", encoding="utf-8")
        written.append(cpg_path)
    except Exception:
        pass

    _write_footprints_qml_style(shp_path)
    qml_path = shp_path.with_suffix(".qml")
    if qml_path.is_file():
        written.append(qml_path)

    logger.info("Wrote tile footprint Shapefile: %s (%d tiles)", shp_path, len(tile_records))
    return written


def _write_geopackage_footprints(
    tile_records: List[Dict],
    gpkg_path: Path,
    crs_epsg: Optional[int] = None,
    crs_wkt: Optional[str] = None,
) -> List[Path]:
    """Write tile footprint polygons to an OGC GeoPackage (.gpkg)."""
    import sqlite3
    import struct

    if gpkg_path.is_file():
        gpkg_path.unlink()

    conn = sqlite3.connect(str(gpkg_path))
    cur = conn.cursor()
    cur.execute("PRAGMA application_id = 0x47504b47;")
    cur.execute("PRAGMA user_version = 10300;")

    cur.execute("""CREATE TABLE gpkg_spatial_ref_sys (
        srs_name TEXT NOT NULL,
        srs_id INTEGER NOT NULL PRIMARY KEY,
        organization TEXT NOT NULL,
        organization_coordsys_id INTEGER NOT NULL,
        definition TEXT NOT NULL,
        description TEXT
    );""")

    srs_id = int(crs_epsg) if crs_epsg else 0
    srs_name = f"EPSG:{srs_id}" if srs_id > 0 else "Undefined"
    srs_def = crs_wkt if crs_wkt else "undefined"

    cur.execute("INSERT INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)",
                (srs_name, srs_id, "EPSG" if srs_id > 0 else "NONE", srs_id, srs_def, ""))
    if srs_id != 0:
        cur.execute("INSERT OR IGNORE INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)",
                    ("Undefined Cartesian", 0, "NONE", 0, "undefined", ""))
    if srs_id != -1:
        cur.execute("INSERT OR IGNORE INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)",
                    ("Undefined Geographic", -1, "NONE", -1, "undefined", ""))

    cur.execute("""CREATE TABLE gpkg_contents (
        table_name TEXT NOT NULL PRIMARY KEY,
        data_type TEXT NOT NULL,
        identifier TEXT UNIQUE,
        description TEXT DEFAULT '',
        last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
        min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE,
        srs_id INTEGER,
        CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
    );""")

    cur.execute("""CREATE TABLE gpkg_geometry_columns (
        table_name TEXT NOT NULL,
        column_name TEXT NOT NULL,
        geometry_type_name TEXT NOT NULL,
        srs_id INTEGER NOT NULL,
        z TINYINT NOT NULL,
        m TINYINT NOT NULL,
        CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
        CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
    );""")

    cur.execute("""CREATE TABLE tile_footprints (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        geom BLOB,
        tile_id TEXT,
        dtm_file TEXT,
        dsm_file TEXT,
        hs_file TEXT,
        las_file TEXT,
        min_x REAL,
        min_y REAL,
        max_x REAL,
        max_y REAL,
        width_m REAL,
        height_m REAL,
        cellsize REAL,
        epsg INTEGER
    );""")

    cur.execute("INSERT INTO gpkg_geometry_columns VALUES (?, ?, ?, ?, ?, ?)",
                ("tile_footprints", "geom", "POLYGON", srs_id, 0, 0))

    all_minx, all_miny, all_maxx, all_maxy = [], [], [], []
    for t in tile_records:
        b = t["bbox"]
        minx, miny, maxx, maxy = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        all_minx.append(minx)
        all_miny.append(miny)
        all_maxx.append(maxx)
        all_maxy.append(maxy)

        # Build GPB geometry blob: header (flags: little-endian, 2D envelope) + WKB Polygon
        flags = 0x01 | (1 << 1)
        header = b"GP\x00" + struct.pack("<Bi", flags, srs_id) + struct.pack("<dddd", minx, maxx, miny, maxy)
        wkb = struct.pack("<BII", 1, 3, 1) + struct.pack("<I", 5)
        for px, py in [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy), (minx, miny)]:
            wkb += struct.pack("<dd", px, py)
        blob = header + wkb

        cur.execute("""INSERT INTO tile_footprints 
            (geom, tile_id, dtm_file, dsm_file, hs_file, las_file, min_x, min_y, max_x, max_y, width_m, height_m, cellsize, epsg)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (blob, str(t.get("tile_id", "")), str(t.get("dtm_file", "")), str(t.get("dsm_file", "")),
             str(t.get("hs_file", "")), str(t.get("las_file", "")), minx, miny, maxx, maxy,
             maxx - minx, maxy - miny, float(t.get("cellsize", 0.0) or 0.0), int(t.get("epsg", 0) or 0)))

    g_minx = min(all_minx) if all_minx else 0.0
    g_miny = min(all_miny) if all_miny else 0.0
    g_maxx = max(all_maxx) if all_maxx else 0.0
    g_maxy = max(all_maxy) if all_maxy else 0.0

    cur.execute("""INSERT INTO gpkg_contents 
        (table_name, data_type, identifier, description, last_change, min_x, min_y, max_x, max_y, srs_id)
        VALUES (?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ','now'), ?, ?, ?, ?, ?)""",
        ("tile_footprints", "features", "tile_footprints", "Exported non-overlapping tile footprints",
         g_minx, g_miny, g_maxx, g_maxy, srs_id))

    conn.commit()
    conn.close()

    _write_footprints_qml_style(gpkg_path)
    written = [gpkg_path]
    qml_path = gpkg_path.with_suffix(".qml")
    if qml_path.is_file():
        written.append(qml_path)

    logger.info("Wrote tile footprint GeoPackage: %s (%d tiles)", gpkg_path, len(tile_records))
    return written


def _write_geojson_footprints(
    tile_records: List[Dict],
    geojson_path: Path,
    crs_epsg: Optional[int] = None,
) -> List[Path]:
    """Write tile footprint polygons to GeoJSON (.geojson)."""
    import json

    features = []
    for t in tile_records:
        b = t["bbox"]
        minx, miny, maxx, maxy = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        ring = [[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy], [minx, miny]]
        props = {
            "tile_id": str(t.get("tile_id", "")),
            "dtm_file": str(t.get("dtm_file", "")),
            "dsm_file": str(t.get("dsm_file", "")),
            "hs_file": str(t.get("hs_file", "")),
            "las_file": str(t.get("las_file", "")),
            "min_x": minx,
            "min_y": miny,
            "max_x": maxx,
            "max_y": maxy,
            "width_m": maxx - minx,
            "height_m": maxy - miny,
            "cellsize": float(t.get("cellsize", 0.0) or 0.0),
            "epsg": int(t.get("epsg", 0) or 0),
        }
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [ring],
            },
            "properties": props,
        })

    collection = {
        "type": "FeatureCollection",
        "name": geojson_path.stem,
        "features": features,
    }
    if crs_epsg:
        collection["crs"] = {
            "type": "name",
            "properties": {"name": f"urn:ogc:def:crs:EPSG::{crs_epsg}"},
        }

    geojson_path.write_text(json.dumps(collection, indent=2), encoding="utf-8")
    logger.info("Wrote tile footprint GeoJSON: %s (%d tiles)", geojson_path, len(tile_records))
    return [geojson_path]


def export_tile_footprints(
    tile_records: List[Dict],
    output_dir: Path | str,
    stem: str = "tile_footprints",
    formats: str = "both",
    crs_epsg: Optional[int] = None,
    crs_wkt: Optional[str] = None,
) -> List[Path]:
    """
    Export non-overlapping tile footprint polygons as ESRI Shapefile (.shp)
    and/or OGC GeoPackage (.gpkg) / GeoJSON (.geojson) for QGIS and ESRI ArcGIS.

    Args:
        tile_records: List of dicts with ``tile_id``, ``bbox`` (minx, miny, maxx, maxy),
                      and optional filenames/metadata.
        output_dir: Directory where vector files will be created.
        stem: File name stem without extension (e.g. 'tile_footprints_dtm').
        formats: 'shp', 'gpkg', 'both', or 'geojson'.
        crs_epsg: EPSG code (e.g. 25833).
        crs_wkt: WKT string of the CRS for .prj file.

    Returns:
        List of generated file paths.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fmt_lower = formats.lower().strip()

    written: List[Path] = []

    # ESRI Shapefile
    if fmt_lower in ("shp", "shapefile", "both", "all"):
        try:
            shp_path = out / f"{stem}.shp"
            written.extend(_write_shapefile_footprints(tile_records, shp_path, crs_wkt=crs_wkt))
        except Exception as exc:
            logger.exception("Failed to write Shapefile footprints: %s", exc)

    # OGC GeoPackage
    if fmt_lower in ("gpkg", "geopackage", "both", "all"):
        try:
            gpkg_path = out / f"{stem}.gpkg"
            written.extend(_write_geopackage_footprints(tile_records, gpkg_path, crs_epsg=crs_epsg, crs_wkt=crs_wkt))
        except Exception as exc:
            logger.exception("Failed to write GeoPackage footprints: %s", exc)

    # GeoJSON
    if fmt_lower in ("geojson", "json", "all"):
        try:
            json_path = out / f"{stem}.geojson"
            written.extend(_write_geojson_footprints(tile_records, json_path, crs_epsg=crs_epsg))
        except Exception as exc:
            logger.exception("Failed to write GeoJSON footprints: %s", exc)

    return written


# ═══════════════════════════════════════════════════════════════════════
# Adaptive Sparse Ground Export (Terrain-Aware Thinning for Photogrammetry / SfM)
# ═══════════════════════════════════════════════════════════════════════

def _compute_tile_terrain_weights(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    grid_res: float = 1.0,
    terrain_emphasis: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Bin ground points onto a fast `grid_res` (1.0 m) grid and compute per-cell
    terrain complexity weights (slope + curvature/Laplacian).

    Flat terrain gets weight ~1.0 (sparse points); steep hills, riverbanks, and
    breaklines get up to 25x higher weight (dense points).

    Returns:
        (flat_cell_idx_per_point, cell_weights_1d, total_weight)
    """
    x0 = float(xs.min())
    y0 = float(ys.min())
    gx = np.floor((xs - x0) / grid_res).astype(np.int32)
    gy = np.floor((ys - y0) / grid_res).astype(np.int32)
    nx = int(gx.max()) + 1
    ny = int(gy.max()) + 1
    n_cells = nx * ny
    flat_idx = gy * nx + gx

    counts = np.bincount(flat_idx, minlength=n_cells)
    z_sum = np.bincount(flat_idx, weights=zs, minlength=n_cells)
    valid = counts > 0
    z_grid = np.full(n_cells, np.nan, dtype=np.float64)
    z_grid[valid] = z_sum[valid] / counts[valid]
    z2d = z_grid.reshape((ny, nx))

    if terrain_emphasis <= 0.0 or ny < 3 or nx < 3:
        w_cells = np.where(valid, 1.0, 0.0)
        return flat_idx, w_cells, float(w_cells.sum())

    # Fill isolated NaN cells with neighbor mean (1 pass) for clean finite differences
    z_pad = np.pad(z2d, 1, mode="edge")
    # Central differences for slope (m/m) and discrete Laplacian for curvature (m)
    dz_dx = (z_pad[1:-1, 2:] - z_pad[1:-1, :-2]) / (2.0 * grid_res)
    dz_dy = (z_pad[2:, 1:-1] - z_pad[:-2, 1:-1]) / (2.0 * grid_res)
    slope = np.hypot(np.nan_to_num(dz_dx, nan=0.0), np.nan_to_num(dz_dy, nan=0.0))

    nbr_avg = 0.25 * (z_pad[:-2, 1:-1] + z_pad[2:, 1:-1] + z_pad[1:-1, :-2] + z_pad[1:-1, 2:])
    curv = np.abs(np.nan_to_num(z2d - nbr_avg, nan=0.0))

    w2d = 1.0 + float(terrain_emphasis) * (3.0 * slope + 8.0 * curv)
    w2d = np.clip(w2d, 1.0, 25.0)
    w_cells = np.where(valid, w2d.ravel(), 0.0)
    return flat_idx, w_cells, float(w_cells.sum())


def export_sparse_ground(
    tile_jobs: List[Dict],
    output_path: Path | str,
    target_points: int = 2_000_000,
    classes: Tuple[int, ...] = (2, 9),
    terrain_emphasis: float = 1.5,
    grid_res: float = 1.0,
    crs_epsg: Optional[int] = None,
    crs_wkt: Optional[str] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict:
    """
    Export a terrain-adaptive sparse ground point cloud to a single LAS/LAZ file
    (ideal as a photogrammetry / SfM backup surface for water and low-texture areas).

    Flat areas receive fewer points; hilly/mountainous/bank areas receive denser
    points, while hitting the exact requested ``target_points`` count across the
    entire project.

    Args:
        tile_jobs:        List of dicts with ``tile_id``, ``las_path``, and optional ``core_bbox``.
        output_path:      Destination ``.las`` or ``.laz`` path.
        target_points:    Desired total point count in the output file.
        classes:          ASPRS class codes to include (default ``(2, 9)`` = Ground + Water).
        terrain_emphasis: 0.0 = uniform spatial density; 1.5 = balanced adaptive; 3.0 = strong relief.
        grid_res:         Grid cell size (m) used for slope/curvature scoring (default 1.0 m).
        crs_epsg:         Optional EPSG code to embed in the output LAS header.
        crs_wkt:          Optional CRS WKT string.
        progress_callback: Optional ``(message, pct_0_100)`` callback.
        cancel_check:     Optional callable returning True if cancelled.

    Returns:
        Summary dict with ``output_path``, ``point_count``, ``tiles_used``, ``classes``.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import laspy

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_pts = max(100, int(target_points))
    cls_arr = np.array(sorted(set(int(c) for c in classes)), dtype=np.uint8)
    n_tiles = len(tile_jobs)
    if n_tiles == 0:
        raise ValueError("No tiles provided for sparse ground export.")

    def _prog(msg: str, pct: float) -> None:
        if progress_callback:
            progress_callback(msg, pct)

    def _read_filtered_tile(job: Dict):
        las = laspy.read(str(job["las_path"]))
        if len(las.x) == 0:
            return None
        cls = np.asarray(las.classification, dtype=np.uint8) if hasattr(las, "classification") else np.zeros(len(las.x), dtype=np.uint8)
        mask = np.isin(cls, cls_arr)
        if not np.any(mask):
            return None
        xs = np.asarray(las.x, dtype=np.float64)[mask]
        ys = np.asarray(las.y, dtype=np.float64)[mask]
        zs = np.asarray(las.z, dtype=np.float64)[mask]
        cls_f = cls[mask]
        intens = np.asarray(las.intensity, dtype=np.uint16)[mask] if hasattr(las, "intensity") else np.zeros(len(xs), dtype=np.uint16)

        cb = job.get("core_bbox")
        if cb is not None:
            cm = (xs >= cb[0]) & (xs <= cb[2]) & (ys >= cb[1]) & (ys <= cb[3])
            if not np.any(cm):
                return None
            xs, ys, zs, cls_f, intens = xs[cm], ys[cm], zs[cm], cls_f[cm], intens[cm]
        return xs, ys, zs, cls_f, intens

    # ── Pass 1: Parallel terrain complexity scoring per tile ───────────
    _prog(f"Pass 1/2: Analyzing terrain complexity across {n_tiles} tiles…", 2.0)
    n_workers = min(6, max(1, os.cpu_count() or 4), n_tiles)

    def _score_job(idx_job):
        idx, job = idx_job
        if cancel_check and cancel_check():
            return idx, 0, 0.0
        try:
            res = _read_filtered_tile(job)
            if res is None:
                return idx, 0, 0.0
            xs, ys, zs, _, _ = res
            _, _, total_w = _compute_tile_terrain_weights(xs, ys, zs, grid_res=grid_res, terrain_emphasis=terrain_emphasis)
            return idx, len(xs), total_w
        except Exception as exc:
            logger.warning("Sparse ground Pass 1 failed on %s: %s", job.get("tile_id"), exc)
            return idx, 0, 0.0

    avail_counts = np.zeros(n_tiles, dtype=np.int64)
    tile_weights = np.zeros(n_tiles, dtype=np.float64)
    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_score_job, (i, j)) for i, j in enumerate(tile_jobs)]
        for fut in as_completed(futs):
            if cancel_check and cancel_check():
                raise RuntimeError("Sparse ground export cancelled.")
            idx, n_av, tw = fut.result()
            avail_counts[idx] = n_av
            tile_weights[idx] = tw
            done += 1
            _prog(f"Pass 1/2: Scored terrain {done}/{n_tiles} tiles…", 2.0 + (done / n_tiles) * 38.0)

    total_avail = int(avail_counts.sum())
    if total_avail == 0:
        raise ValueError(f"No points found matching selected classes {tuple(int(c) for c in cls_arr)}.")

    # ── Global exact point budget allocation across tiles ──────────────
    effective_target = min(target_pts, total_avail)
    quotas = np.zeros(n_tiles, dtype=np.int64)
    remaining = effective_target
    active = (avail_counts > 0) & (tile_weights > 0)
    for _ in range(8):
        if remaining <= 0 or not np.any(active):
            break
        w_sum = float(tile_weights[active].sum())
        if w_sum <= 0:
            break
        alloc = np.floor(remaining * (tile_weights[active] / w_sum)).astype(np.int64)
        cap = avail_counts[active] - quotas[active]
        give = np.minimum(alloc, cap)
        quotas[active] += give
        remaining -= int(give.sum())
        if int(give.sum()) == 0:
            # Distribute leftover 1-by-1 to highest-weight tiles with remaining capacity
            cand = np.flatnonzero(active & (quotas < avail_counts))
            if len(cand) == 0:
                break
            order = cand[np.argsort(-tile_weights[cand])]
            n_give = min(remaining, len(order))
            quotas[order[:n_give]] += 1
            remaining -= n_give
            break
        active = active & (quotas < avail_counts)

    # ── Pass 2: Parallel terrain-weighted sampling per tile ────────────
    _prog(f"Pass 2/2: Sampling {int(quotas.sum()):,} adaptive ground points…", 42.0)

    def _sample_job(idx_job):
        idx, job = idx_job
        k = int(quotas[idx])
        if k <= 0 or (cancel_check and cancel_check()):
            return idx, None
        res = _read_filtered_tile(job)
        if res is None:
            return idx, None
        xs, ys, zs, cls_f, intens = res
        n = len(xs)
        if k >= n:
            return idx, (xs, ys, zs, cls_f, intens)

        flat_idx, w_cells, _ = _compute_tile_terrain_weights(xs, ys, zs, grid_res=grid_res, terrain_emphasis=terrain_emphasis)
        counts = np.bincount(flat_idx, minlength=len(w_cells))
        # Per-point probability = cell_terrain_weight / points_in_cell
        # (normalizes strip-overlap density so flat areas are uniformly sparse and hills are dense!)
        p_raw = w_cells[flat_idx] / np.maximum(counts[flat_idx], 1)
        p_sum = float(p_raw.sum())
        if p_sum <= 0 or not np.isfinite(p_sum):
            rng = np.random.default_rng(42 + idx)
            sel = rng.choice(n, size=k, replace=False)
        else:
            probs = p_raw / p_sum
            rng = np.random.default_rng(42 + idx)
            sel = rng.choice(n, size=k, replace=False, p=probs)
        sel.sort()
        return idx, (xs[sel], ys[sel], zs[sel], cls_f[sel], intens[sel])

    out_x, out_y, out_z, out_c, out_i = [], [], [], [], []
    tiles_used = 0
    done = 0
    active_jobs = [(i, j) for i, j in enumerate(tile_jobs) if quotas[i] > 0]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_sample_job, ij) for ij in active_jobs]
        for fut in as_completed(futs):
            if cancel_check and cancel_check():
                raise RuntimeError("Sparse ground export cancelled.")
            _, res = fut.result()
            if res is not None:
                sx, sy, sz, sc, si = res
                out_x.append(sx)
                out_y.append(sy)
                out_z.append(sz)
                out_c.append(sc)
                out_i.append(si)
                tiles_used += 1
            done += 1
            _prog(
                f"Pass 2/2: Sampled {done}/{len(active_jobs)} tiles…",
                42.0 + (done / max(1, len(active_jobs))) * 48.0,
            )

    if not out_x:
        raise RuntimeError("No points were sampled for sparse ground export.")

    _prog(f"Writing {out_path.name}…", 92.0)
    all_x = np.concatenate(out_x)
    all_y = np.concatenate(out_y)
    all_z = np.concatenate(out_z)
    all_c = np.concatenate(out_c)
    all_i = np.concatenate(out_i)

    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)
    hdr.offsets = np.array([float(all_x.min()), float(all_y.min()), float(all_z.min())], dtype=np.float64)
    if crs_epsg or crs_wkt:
        try:
            from pyproj import CRS
            crs_obj = CRS.from_epsg(int(crs_epsg)) if crs_epsg else CRS.from_wkt(crs_wkt)
            hdr.add_crs(crs_obj)
        except Exception as exc:
            logger.debug("Could not embed CRS in sparse ground LAS: %s", exc)

    las_out = laspy.LasData(hdr)
    las_out.x = all_x
    las_out.y = all_y
    las_out.z = all_z
    las_out.classification = all_c
    las_out.intensity = all_i
    las_out.write(str(out_path))

    _prog(f"Exported {len(all_x):,} sparse ground points to {out_path.name}.", 100.0)
    return {
        "output_path": str(out_path),
        "point_count": int(len(all_x)),
        "total_available": total_avail,
        "tiles_used": tiles_used,
        "classes": [int(c) for c in cls_arr],
    }


