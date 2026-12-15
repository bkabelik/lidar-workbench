"""
LiDAR Workbench — Scalable Cloud-Ready Export Generators for lidar.kabelik.at.

Generates lightweight, standards-compliant web-streaming representations alongside
full engineering deliverables (.las/.laz, .tif, .dxf, .city.json, .obj, .csv, .qml):

1. Full-Resolution OGC 3D Tiles 1.0 (3dtiles_pointcloud/tileset.json + r.pnts + t{i}_r*.pnts):
   - Per-tile additive ("refine": "ADD") octree subtrees in ECEF (EPSG:4978) with RTC_CENTER
     float32 positions and exact ASPRS RGB classification colors.
   - ~250k-point coarse root overview (r.pnts) spanning the entire survey.
   - Constant low memory footprint: processes one LAS/LAZ tile at a time.

2. Cloud-Optimized GeoTIFFs (COG):
   - Internal 512x512 tiling + overview pyramids + embedded EPSG CRS via GDAL native COG driver.

3. Vector PMTiles v3 (MVT 2.1 Protobuf):
   - Pure-Python zero-dependency PMTiles v3 + Mapbox Vector Tile encoder with zoom-level
     simplification so huge contours, breaklines, road markings, hydrology, and powerline layers
     stream at 60 FPS over HTTP Range requests.

4. Normalized WGS84 3D Product GeoJSONs:
   - trees.geojson (Point features: feature_type="tree_crown", height_m, crown_diameter_m, ground_z)
   - buildings.geojson (2D footprint Polygons: height_m, ground_z, roof_z, roof_type)
   - powerlines.geojson (LineString wires + Point poles: height_m, ground_z, z_base, z_top)
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("lidar_workbench.cloud_export")

# ── Exact ASPRS Classification RGB Palette ───────────────────────────────────
ASPRS_RGB = np.full((256, 3), [185, 185, 185], dtype=np.uint8)
ASPRS_RGB[0] = [185, 185, 185]   # Never classified
ASPRS_RGB[1] = [185, 185, 185]   # Unclassified
ASPRS_RGB[2] = [165, 113, 62]    # Ground
ASPRS_RGB[3] = [116, 196, 118]   # Low Vegetation
ASPRS_RGB[4] = [49, 163, 84]     # Medium Vegetation
ASPRS_RGB[5] = [22, 128, 56]     # High Vegetation
ASPRS_RGB[6] = [220, 72, 62]     # Building
ASPRS_RGB[7] = [120, 120, 120]   # Low Point (noise)
ASPRS_RGB[9] = [45, 130, 225]    # Water
ASPRS_RGB[11] = [95, 95, 105]    # Road Surface
ASPRS_RGB[13] = [250, 204, 21]   # Wire - Guard
ASPRS_RGB[14] = [245, 158, 11]   # Wire - Conductor
ASPRS_RGB[15] = [234, 88, 12]    # Transmission Tower / Pole
ASPRS_RGB[17] = [168, 85, 247]   # Bridge Deck


# =============================================================================
# 1. FULL-RESOLUTION PER-TILE OGC 3D TILES 1.0 (.pnts ADDITIVE OCTREE)
# =============================================================================

def _write_pnts_file(path: Path, xyz_ecef: np.ndarray, rgb: np.ndarray) -> int:
    """Write a standards-compliant OGC 3D Tiles 1.0 .pnts binary with RTC_CENTER."""
    n = int(len(xyz_ecef))
    if n == 0:
        return 0

    rtc = np.mean(xyz_ecef, axis=0, dtype=np.float64)
    rel_pos = np.ascontiguousarray((xyz_ecef - rtc).astype(np.float32))
    rgb_u8 = np.ascontiguousarray(rgb.astype(np.uint8))

    pos_bytes = rel_pos.tobytes()
    rgb_bytes = rgb_u8.tobytes()

    ft_json_obj = {
        "POINTS_LENGTH": n,
        "RTC_CENTER": [float(rtc[0]), float(rtc[1]), float(rtc[2])],
        "POSITION": {"byteOffset": 0},
        "RGB": {"byteOffset": len(pos_bytes)},
    }
    ft_json_bytes = json.dumps(ft_json_obj, separators=(",", ":")).encode("utf-8")
    # 28-byte header + ft_json must be 8-byte aligned (pad with spaces 0x20)
    ft_json_pad = (8 - ((28 + len(ft_json_bytes)) % 8)) % 8
    ft_json_bytes += b" " * ft_json_pad

    ft_bin = pos_bytes + rgb_bytes
    ft_bin_pad = (8 - (len(ft_bin) % 8)) % 8
    if ft_bin_pad:
        ft_bin += b"\x00" * ft_bin_pad

    total_len = 28 + len(ft_json_bytes) + len(ft_bin)
    header = struct.pack(
        "<4sIIIIII",
        b"pnts",
        1,
        total_len,
        len(ft_json_bytes),
        len(ft_bin),
        0,
        0,
    )
    path.write_bytes(header + ft_json_bytes + ft_bin)
    return total_len


def _bbox_to_3dtiles_box(bmin: np.ndarray, bmax: np.ndarray) -> List[float]:
    cx, cy, cz = ((bmin + bmax) * 0.5).tolist()
    hx, hy, hz = (np.maximum((bmax - bmin) * 0.5, 0.25)).tolist()
    return [
        round(cx, 3), round(cy, 3), round(cz, 3),
        round(hx, 3), 0.0, 0.0,
        0.0, round(hy, 3), 0.0,
        0.0, 0.0, round(hz, 3),
    ]


def _build_octree_subtree(
    node_name: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
    out_dir: Path,
    bmin: np.ndarray,
    bmax: np.ndarray,
    depth: int,
    max_depth: int,
    max_pts_per_node: int,
    stats: dict,
) -> Optional[dict]:
    """Recursively build an additive ('refine': 'ADD') octree subtree for one tile."""
    n = len(xyz)
    if n == 0:
        return None

    actual_min = xyz.min(axis=0)
    actual_max = xyz.max(axis=0)
    span = float(np.linalg.norm(actual_max - actual_min))

    if n <= max_pts_per_node or depth >= max_depth or span < 1.0:
        uri = f"{node_name}.pnts"
        _write_pnts_file(out_dir / uri, xyz, rgb)
        stats["nodes"] += 1
        stats["points"] += n
        return {
            "boundingVolume": {"box": _bbox_to_3dtiles_box(actual_min, actual_max)},
            "geometricError": 0.0,
            "refine": "ADD",
            "content": {"uri": uri},
        }

    # Stride-sample representative LOD points for this node; push remainder to 8 octants
    step = max(2, n // max_pts_per_node)
    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[::step] = True
    if keep_mask.sum() > max_pts_per_node:
        idx = np.flatnonzero(keep_mask)
        keep_mask[:] = False
        keep_mask[idx[:max_pts_per_node]] = True

    node_xyz = xyz[keep_mask]
    node_rgb = rgb[keep_mask]
    rem_xyz = xyz[~keep_mask]
    rem_rgb = rgb[~keep_mask]

    uri = f"{node_name}.pnts"
    _write_pnts_file(out_dir / uri, node_xyz, node_rgb)
    stats["nodes"] += 1
    stats["points"] += len(node_xyz)

    mid = (bmin + bmax) * 0.5
    oct_idx = (
        (rem_xyz[:, 0] >= mid[0]).astype(np.int32)
        | ((rem_xyz[:, 1] >= mid[1]).astype(np.int32) << 1)
        | ((rem_xyz[:, 2] >= mid[2]).astype(np.int32) << 2)
    )

    children = []
    for o in range(8):
        cmask = oct_idx == o
        if not np.any(cmask):
            continue
        c_min = np.array([
            mid[0] if (o & 1) else bmin[0],
            mid[1] if (o & 2) else bmin[1],
            mid[2] if (o & 4) else bmin[2],
        ], dtype=np.float64)
        c_max = np.array([
            bmax[0] if (o & 1) else mid[0],
            bmax[1] if (o & 2) else mid[1],
            bmax[2] if (o & 4) else mid[2],
        ], dtype=np.float64)
        child = _build_octree_subtree(
            f"{node_name}_{o}",
            rem_xyz[cmask],
            rem_rgb[cmask],
            out_dir,
            c_min,
            c_max,
            depth + 1,
            max_depth,
            max_pts_per_node,
            stats,
        )
        if child is not None:
            children.append(child)

    geom_err = max(0.05, span / (18.0 * (1.25 ** depth)))
    node_obj: dict = {
        "boundingVolume": {"box": _bbox_to_3dtiles_box(actual_min, actual_max)},
        "geometricError": round(geom_err, 3),
        "refine": "ADD",
        "content": {"uri": uri},
    }
    if children:
        node_obj["children"] = children
    return node_obj


def build_3dtiles_per_tile(
    tile_specs: Sequence[Tuple[str, Path, Optional[Tuple[float, float, float, float]]]],
    out_dir: Path,
    crs_str: str = "EPSG:32633",
    max_pts_per_node: int = 45_000,
    max_depth: int = 8,
    root_overview_points: int = 250_000,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """
    Scalably build OGC 3D Tiles 1.0 (tileset.json + r.pnts + t{i}_r*.pnts)
    by processing ONE LAS/LAZ tile at a time (constant low RAM even for 100M+ points).

    Args:
        tile_specs: list of (tile_id, las_path, optional_core_bbox_(minx,miny,maxx,maxy))
        out_dir: destination directory (e.g. exports/cloud_web/3dtiles_pointcloud)
        crs_str: project EPSG string (fallback if LAS header lacks CRS)
    """
    import laspy
    import pyproj

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale .pnts from previous runs
    for old in out_dir.glob("*.pnts"):
        try:
            old.unlink()
        except Exception:
            pass

    n_tiles = len(tile_specs)
    if n_tiles == 0:
        return {"success": False, "error": "No LAS/LAZ tiles provided"}

    # Pre-create fallback transformer to ECEF (EPSG:4978)
    fallback_ecef = pyproj.Transformer.from_crs(crs_str, "EPSG:4978", always_xy=True)
    root_per_tile = max(500, root_overview_points // max(1, n_tiles))

    tile_children: List[dict] = []
    root_xyz_chunks: List[np.ndarray] = []
    root_rgb_chunks: List[np.ndarray] = []
    global_min: Optional[np.ndarray] = None
    global_max: Optional[np.ndarray] = None
    stats = {"nodes": 0, "points": 0}

    for idx, (tid, las_path, core_bbox) in enumerate(tile_specs):
        if progress_cb:
            progress_cb(idx, n_tiles, f"3D Tiles octree {idx + 1}/{n_tiles}: {las_path.name}")
        if not las_path.is_file():
            continue
        try:
            with open(las_path, "rb", buffering=8 * 1024 * 1024) as fin:
                with laspy.open(fin) as reader:
                    las = reader.read()
            n = len(las.x)
            if n == 0:
                continue

            xs = np.asarray(las.x, dtype=np.float64)
            ys = np.asarray(las.y, dtype=np.float64)
            zs = np.asarray(las.z, dtype=np.float64)
            cls = np.asarray(las.classification, dtype=np.uint8) if hasattr(las, "classification") else None

            if core_bbox is not None:
                m = (
                    (xs >= core_bbox[0]) & (xs <= core_bbox[2])
                    & (ys >= core_bbox[1]) & (ys <= core_bbox[3])
                )
                if not np.any(m):
                    continue
                xs, ys, zs = xs[m], ys[m], zs[m]
                if cls is not None:
                    cls = cls[m]
            else:
                m = None

            # ASPRS classification RGB colors (prefer ASPRS when classified, else LAS RGB)
            rgb = None
            has_meaningful_cls = cls is not None and len(np.unique(cls[:min(len(cls), 8000)])) > 2
            if not has_meaningful_cls and hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
                r_raw = np.asarray(las.red) if m is None else np.asarray(las.red)[m]
                g_raw = np.asarray(las.green) if m is None else np.asarray(las.green)[m]
                b_raw = np.asarray(las.blue) if m is None else np.asarray(las.blue)[m]
                if r_raw.max() > 0 or g_raw.max() > 0 or b_raw.max() > 0:
                    shift = 8 if max(int(r_raw.max()), int(g_raw.max()), int(b_raw.max())) > 255 else 0
                    rgb = np.column_stack((
                        (r_raw >> shift).astype(np.uint8),
                        (g_raw >> shift).astype(np.uint8),
                        (b_raw >> shift).astype(np.uint8),
                    ))
            if rgb is None:
                rgb = ASPRS_RGB[cls] if cls is not None else np.full((len(xs), 3), [185, 185, 185], dtype=np.uint8)

            # Transform to ECEF EPSG:4978
            tr = fallback_ecef
            try:
                src_crs = las.header.parse_crs()
                if src_crs is not None:
                    tr = pyproj.Transformer.from_crs(src_crs, "EPSG:4978", always_xy=True)
            except Exception:
                pass

            ex, ey, ez = tr.transform(xs, ys, zs)
            xyz_ecef = np.column_stack((ex, ey, ez))
            finite = np.isfinite(xyz_ecef).all(axis=1)
            if not np.all(finite):
                xyz_ecef = xyz_ecef[finite]
                rgb = rgb[finite]
            if len(xyz_ecef) == 0:
                continue

            tmin = xyz_ecef.min(axis=0)
            tmax = xyz_ecef.max(axis=0)
            global_min = tmin if global_min is None else np.minimum(global_min, tmin)
            global_max = tmax if global_max is None else np.maximum(global_max, tmax)

            # Collect coarse root overview points from this tile
            r_step = max(1, len(xyz_ecef) // root_per_tile)
            root_xyz_chunks.append(xyz_ecef[::r_step].copy())
            root_rgb_chunks.append(rgb[::r_step].copy())

            # Build per-tile octree subtree (t{idx}_r*.pnts)
            subtree = _build_octree_subtree(
                node_name=f"t{idx}_r",
                xyz=xyz_ecef,
                rgb=rgb,
                out_dir=out_dir,
                bmin=tmin,
                bmax=tmax,
                depth=0,
                max_depth=max_depth,
                max_pts_per_node=max_pts_per_node,
                stats=stats,
            )
            if subtree is not None:
                tile_children.append(subtree)
        except Exception as exc:
            logger.warning("3D Tiles skipped tile %s: %s", las_path.name, exc)

    if not tile_children or global_min is None or global_max is None:
        return {"success": False, "error": "No valid points found in tiles"}

    # Write coarse root overview r.pnts (~250k pts)
    root_xyz = np.vstack(root_xyz_chunks)
    root_rgb = np.vstack(root_rgb_chunks)
    if len(root_xyz) > root_overview_points:
        step = max(1, len(root_xyz) // root_overview_points)
        root_xyz = root_xyz[::step][:root_overview_points]
        root_rgb = root_rgb[::step][:root_overview_points]

    _write_pnts_file(out_dir / "r.pnts", root_xyz, root_rgb)
    stats["nodes"] += 1
    stats["points"] += len(root_xyz)

    global_span = float(np.linalg.norm(global_max - global_min))
    root_err = max(25.0, global_span * 0.25)
    tileset = {
        "asset": {"version": "1.0", "generator": "LiDAR-Workbench-3DTiles"},
        "geometricError": round(root_err * 1.5, 2),
        "root": {
            "boundingVolume": {"box": _bbox_to_3dtiles_box(global_min, global_max)},
            "geometricError": round(root_err, 2),
            "refine": "ADD",
            "content": {"uri": "r.pnts"},
            "children": tile_children,
        },
    }
    ts_path = out_dir / "tileset.json"
    ts_path.write_text(json.dumps(tileset, separators=(",", ":")), encoding="utf-8")

    files = [ts_path] + sorted(out_dir.glob("*.pnts"))
    return {
        "success": True,
        "tileset_path": ts_path,
        "files": files,
        "nodes": stats["nodes"],
        "points": stats["points"],
    }


# =============================================================================
# 2. CLOUD-OPTIMIZED GEOTIFF (COG) EXPORTER (512x512 TILING + OVERVIEWS)
# =============================================================================

def export_cog_raster(
    src_path: Path,
    dst_path: Path,
    fallback_crs: Optional[str] = None,
) -> Optional[Path]:
    """
    Convert a GeoTIFF to a strict Cloud-Optimized GeoTIFF (COG) with internal
    512x512 tiling, overview pyramids, DEFLATE compression, and embedded EPSG CRS.
    """
    import rasterio
    from rasterio.shutil import copy as rio_copy
    from rasterio.vrt import WarpedVRT

    src_path = Path(src_path)
    dst_path = Path(dst_path)
    if not src_path.is_file():
        return None
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with rasterio.open(src_path) as src:
            use_crs = src.crs or (rasterio.crs.CRS.from_string(fallback_crs) if fallback_crs else None)
            cog_opts = {
                "driver": "COG",
                "BLOCKSIZE": 512,
                "COMPRESS": "DEFLATE",
                "OVERVIEWS": "IGNORE_EXISTING",
                "OVERVIEW_RESAMPLING": "AVERAGE",
                "BIGTIFF": "IF_SAFER",
            }
            if src.crs is None and use_crs is not None:
                with WarpedVRT(src, crs=use_crs, src_crs=use_crs) as vrt:
                    rio_copy(vrt, str(dst_path), **cog_opts)
            else:
                rio_copy(src, str(dst_path), **cog_opts)
        return dst_path if dst_path.is_file() else None
    except Exception as exc:
        logger.warning("COG export failed for %s (%s); falling back to tiled GeoTIFF", src_path.name, exc)
        try:
            with rasterio.open(src_path) as src:
                profile = src.profile.copy()
                profile.update(
                    driver="GTiff",
                    tiled=True,
                    blockxsize=512,
                    blockysize=512,
                    compress="deflate",
                )
                if profile.get("crs") is None and fallback_crs:
                    profile["crs"] = fallback_crs
                with rasterio.open(dst_path, "w", **profile) as dst:
                    dst.write(src.read())
                    dst.build_overviews([2, 4, 8, 16], rasterio.enums.Resampling.average)
                    dst.update_tags(ns="rio_overview", resampling="average")
            return dst_path if dst_path.is_file() else None
        except Exception as exc2:
            logger.warning("Fallback tiled GeoTIFF failed for %s: %s", src_path.name, exc2)
            return None


def merge_and_export_cog(
    src_paths: Sequence[Path],
    dst_path: Path,
    fallback_crs: Optional[str] = None,
) -> Optional[Path]:
    """Merge multiple GeoTIFF tiles (if >1) and write a single Cloud-Optimized GeoTIFF."""
    valid = [Path(p) for p in src_paths if Path(p).is_file()]
    if not valid:
        return None
    if len(valid) == 1:
        return export_cog_raster(valid[0], dst_path, fallback_crs=fallback_crs)

    import rasterio
    from rasterio.merge import merge as rio_merge

    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    srcs = []
    tmp_merged = None
    try:
        srcs = [rasterio.open(p) for p in valid]
        mosaic, out_trans = rio_merge(srcs)
        meta = srcs[0].meta.copy()
        meta.update(
            driver="GTiff",
            height=mosaic.shape[1],
            width=mosaic.shape[2],
            transform=out_trans,
            compress="deflate",
            BIGTIFF="IF_SAFER",
        )
        if meta.get("crs") is None and fallback_crs:
            meta["crs"] = fallback_crs
        fd, tmp_name = tempfile.mkstemp(prefix="lw_cog_merge_", suffix=".tif")
        os.close(fd)
        tmp_merged = Path(tmp_name)
        with rasterio.open(tmp_merged, "w", **meta) as dst:
            dst.write(mosaic)
        return export_cog_raster(tmp_merged, dst_path, fallback_crs=fallback_crs)
    except Exception as exc:
        logger.warning("COG merge failed (%s); exporting first raster only", exc)
        return export_cog_raster(valid[0], dst_path, fallback_crs=fallback_crs)
    finally:
        for s in srcs:
            try:
                s.close()
            except Exception:
                pass
        if tmp_merged is not None:
            try:
                tmp_merged.unlink(missing_ok=True)
            except Exception:
                pass


# =============================================================================
# 2b. RASTER PMTILES v3 EXPORTER (256x256 WEBP PYRAMIDS FOR 60 FPS STREAMING)
# =============================================================================

_TERRAIN_STOPS = np.array([
    [0.00, 34, 120, 34],
    [0.22, 120, 185, 60],
    [0.48, 230, 215, 140],
    [0.70, 180, 110, 50],
    [0.86, 120, 70, 35],
    [0.95, 175, 180, 185],
    [1.00, 255, 255, 255],
], dtype=np.float32)


def _apply_terrain_ramp(arr: np.ndarray, vmin: float, vmax: float, valid: np.ndarray) -> np.ndarray:
    """Map single-band elevation array to 256x256x4 RGBA uint8 with hypsometric terrain ramp."""
    h, w = arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if not np.any(valid):
        return rgba
    span = max(1e-3, vmax - vmin)
    t = np.clip((arr[valid].astype(np.float32) - vmin) / span, 0.0, 1.0)
    r = np.interp(t, _TERRAIN_STOPS[:, 0], _TERRAIN_STOPS[:, 1]).astype(np.uint8)
    g = np.interp(t, _TERRAIN_STOPS[:, 0], _TERRAIN_STOPS[:, 2]).astype(np.uint8)
    b = np.interp(t, _TERRAIN_STOPS[:, 0], _TERRAIN_STOPS[:, 3]).astype(np.uint8)
    rgba[valid, 0] = r
    rgba[valid, 1] = g
    rgba[valid, 2] = b
    rgba[valid, 3] = 255
    return rgba


def export_raster_pmtiles(
    src_path: Path,
    dst_pmtiles: Path,
    fallback_crs: Optional[str] = None,
    mode: str = "auto",
    min_zoom: Optional[int] = None,
    max_zoom: Optional[int] = None,
    webp_quality: int = 85,
    max_tiles_total: int = 12_000,
) -> Optional[Path]:
    """
    Build a standards-compliant PMTiles v3 WebP raster pyramid archive (tile_type=4 WebP,
    tile_compression=1 NONE) from a GeoTIFF (Orthophoto, DTM, DSM, or Hillshade) so
    MapLibre & Cesium stream it directly from the storage node via HTTP Range requests.
    """
    import io
    import rasterio
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds as transform_from_bounds
    from rasterio.vrt import WarpedVRT

    src_path = Path(src_path)
    if not src_path.is_file():
        return None

    low_name = src_path.name.lower()
    if mode == "auto":
        if "hillshade" in low_name or "_shd" in low_name or "shaded" in low_name:
            mode = "hillshade"
        elif any(k in low_name for k in ("dtm", "dsm", "dem", "chm")):
            mode = "elevation"
        else:
            mode = "rgb"

    ORIGIN_SHIFT = 20037508.342789244

    def _merc_to_lonlat(mx: float, my: float) -> Tuple[float, float]:
        lon = (mx / ORIGIN_SHIFT) * 180.0
        lat = (180.0 / math.pi) * (2.0 * math.atan(math.exp((my / ORIGIN_SHIFT) * math.pi)) - math.pi / 2.0)
        return lon, lat

    try:
        with rasterio.open(src_path) as src:
            vrt_kwargs: dict = {"crs": "EPSG:3857", "resampling": Resampling.bilinear}
            if src.crs is None and fallback_crs:
                vrt_kwargs["src_crs"] = fallback_crs
            with WarpedVRT(src, **vrt_kwargs) as vrt:
                left, bottom, right, top = vrt.bounds
                if right <= left or top <= bottom:
                    return None
                lon_min, lat_min = _merc_to_lonlat(left, bottom)
                lon_max, lat_max = _merc_to_lonlat(right, top)

                # Estimate native Web Mercator zoom from pixel size
                gsd_m = max(0.02, min(abs(vrt.res[0]), abs(vrt.res[1])))
                nat_z = int(round(math.log2(156543.03392804097 / gsd_m)))
                z_max = max_zoom if max_zoom is not None else max(13, min(19, nat_z))
                z_min = min_zoom if min_zoom is not None else max(10, z_max - 5)

                # Precompute robust elevation stretch for single-band DTM/DSM
                vmin, vmax = 0.0, 255.0
                nodata = vrt.nodata
                is_rgb = (vrt.count >= 3 and mode == "rgb")
                if not is_rgb and mode == "elevation":
                    ov = vrt.read(1, out_shape=(min(512, vrt.height), min(512, vrt.width))).astype(np.float32)
                    m = np.isfinite(ov)
                    if nodata is not None:
                        m &= (ov != nodata)
                    m &= (ov > -5000.0) & (ov < 9000.0)
                    if np.any(m):
                        vmin = float(np.percentile(ov[m], 2.0))
                        vmax = float(np.percentile(ov[m], 98.0))
                        if vmax <= vmin:
                            vmax = vmin + 1.0

                tiles_dict: Dict[int, bytes] = {}
                for z in range(z_min, z_max + 1):
                    n_tiles = 1 << z
                    tile_span = (2.0 * ORIGIN_SHIFT) / n_tiles
                    tx0 = max(0, min(n_tiles - 1, int(math.floor((left + ORIGIN_SHIFT) / tile_span))))
                    tx1 = max(0, min(n_tiles - 1, int(math.floor((right + ORIGIN_SHIFT) / tile_span))))
                    ty0 = max(0, min(n_tiles - 1, int(math.floor((ORIGIN_SHIFT - top) / tile_span))))
                    ty1 = max(0, min(n_tiles - 1, int(math.floor((ORIGIN_SHIFT - bottom) / tile_span))))

                    # Prevent runaway tile explosion on huge multi-cm mosaics
                    if len(tiles_dict) + (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > max_tiles_total:
                        z_max = z - 1
                        break

                    for tx in range(tx0, tx1 + 1):
                        minx = -ORIGIN_SHIFT + tx * tile_span
                        maxx = minx + tile_span
                        for ty in range(ty0, ty1 + 1):
                            maxy = ORIGIN_SHIFT - ty * tile_span
                            miny = maxy - tile_span
                            tile_tf = transform_from_bounds(minx, miny, maxx, maxy, 256, 256)
                            tile_vrt_kw = {
                                "crs": "EPSG:3857",
                                "transform": tile_tf,
                                "width": 256,
                                "height": 256,
                                "resampling": Resampling.bilinear,
                            }
                            if src.crs is None and fallback_crs:
                                tile_vrt_kw["src_crs"] = fallback_crs
                            with WarpedVRT(src, **tile_vrt_kw) as tvrt:
                                if is_rgb:
                                    bands = tvrt.read([1, 2, 3] if tvrt.count == 3 else [1, 2, 3, 4])
                                    if bands.dtype != np.uint8:
                                        bands = np.clip(bands, 0, 255).astype(np.uint8)
                                    if bands.shape[0] == 4:
                                        rgba = np.transpose(bands, (1, 2, 0))
                                    else:
                                        alpha = np.where((bands[0] > 0) | (bands[1] > 0) | (bands[2] > 0), 255, 0).astype(np.uint8)
                                        rgba = np.dstack((bands[0], bands[1], bands[2], alpha))
                                else:
                                    b1 = tvrt.read(1)
                                    valid = np.isfinite(b1)
                                    if nodata is not None:
                                        valid &= (b1 != nodata)
                                    else:
                                        valid &= (b1 != 0)
                                    if mode == "hillshade" or b1.dtype == np.uint8:
                                        valid &= (b1 > 0)
                                        g8 = np.clip(b1, 0, 255).astype(np.uint8)
                                        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                                        rgba[valid, 0] = g8[valid]
                                        rgba[valid, 1] = g8[valid]
                                        rgba[valid, 2] = g8[valid]
                                        rgba[valid, 3] = 255
                                    else:
                                        valid &= (b1 > -5000.0) & (b1 < 9000.0)
                                        rgba = _apply_terrain_ramp(b1, vmin, vmax, valid)

                            if not np.any(rgba[..., 3] > 0):
                                continue

                            buf = io.BytesIO()
                            Image.fromarray(rgba, mode="RGBA").save(buf, format="WEBP", quality=webp_quality, method=4)
                            tid = _zxy_to_pmtiles_id(z, tx, ty)
                            tiles_dict[tid] = buf.getvalue()

        if not tiles_dict:
            return None

        sorted_tids = sorted(tiles_dict.keys())
        tile_data = bytearray()
        dir_entries: List[Tuple[int, int, int, int]] = []
        for tid in sorted_tids:
            blob = tiles_dict[tid]
            offset = len(tile_data)
            tile_data += blob
            dir_entries.append((tid, offset, len(blob), 1))

        root_dir_gz = gzip.compress(_encode_pmtiles_directory(dir_entries), compresslevel=6)
        meta_obj = {"name": dst_pmtiles.stem, "format": "webp", "type": "overlay"}
        meta_gz = gzip.compress(json.dumps(meta_obj, separators=(",", ":")).encode("utf-8"), compresslevel=6)

        root_dir_offset = 127
        root_dir_len = len(root_dir_gz)
        meta_offset = root_dir_offset + root_dir_len
        meta_len = len(meta_gz)
        leaf_offset = meta_offset + meta_len
        tile_data_offset = leaf_offset
        tile_data_len = len(tile_data)

        cx = (lon_min + lon_max) * 0.5
        cy = (lat_min + lat_max) * 0.5
        cz = min(z_max, max(z_min, (z_min + z_max) // 2))

        header = struct.pack(
            "<7sBQQQQQQQQQQQBBBBBBiiiiBii",
            b"PMTiles",
            3,
            root_dir_offset,
            root_dir_len,
            meta_offset,
            meta_len,
            leaf_offset,
            0,
            tile_data_offset,
            tile_data_len,
            len(sorted_tids),
            len(sorted_tids),
            len(sorted_tids),
            1,   # clustered
            2,   # internal_compression = gzip
            1,   # tile_compression = NONE (WebP already compressed)
            4,   # tile_type = WEBP
            z_min,
            max(z_min, z_max),
            int(round(lon_min * 1e7)),
            int(round(lat_min * 1e7)),
            int(round(lon_max * 1e7)),
            int(round(lat_max * 1e7)),
            cz,
            int(round(cx * 1e7)),
            int(round(cy * 1e7)),
        )
        dst_pmtiles = Path(dst_pmtiles)
        dst_pmtiles.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_pmtiles, "wb") as fout:
            fout.write(header)
            fout.write(root_dir_gz)
            fout.write(meta_gz)
            fout.write(tile_data)
        return dst_pmtiles
    except Exception as exc:
        logger.warning("Raster PMTiles export failed for %s: %s", src_path.name, exc)
        return None


# =============================================================================
# 3. PURE-PYTHON VECTOR PMTILES v3 + MVT 2.1 PROTOBUF ENCODER
# =============================================================================

def _varint(v: int) -> bytes:
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v & 0x7F)
    return bytes(out)


def _zigzag(n: int) -> int:
    return (n << 1) ^ (n >> 63)


def _pb_field_varint(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _pb_field_bytes(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _pb_field_double(field_num: int, val: float) -> bytes:
    return _varint((field_num << 3) | 1) + struct.pack("<d", float(val))


def _encode_mvt_value(val) -> bytes:
    if isinstance(val, bool):
        return _pb_field_varint(7, 1 if val else 0)
    if isinstance(val, int):
        return _pb_field_varint(4, val) if val >= 0 else _pb_field_varint(6, _zigzag(val))
    if isinstance(val, float):
        return _pb_field_double(3, val)
    return _pb_field_bytes(1, str(val).encode("utf-8", errors="ignore"))


def _lonlat_to_tile_px(lon: float, lat: float, z: int, tx: int, ty: int, extent: int = 4096) -> Tuple[int, int]:
    n = 1 << z
    lat_c = max(-85.05112878, min(85.05112878, lat))
    lat_r = math.radians(lat_c)
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) * 0.5 * n
    px = int(round((fx - tx) * extent))
    py = int(round((fy - ty) * extent))
    return px, py


def _lonlat_to_tile_xy(lon: float, lat: float, z: int) -> Tuple[int, int]:
    n = 1 << z
    lat_c = max(-85.05112878, min(85.05112878, lat))
    lat_r = math.radians(lat_c)
    tx = int(math.floor((lon + 180.0) / 360.0 * n))
    ty = int(math.floor((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) * 0.5 * n))
    return max(0, min(n - 1, tx)), max(0, min(n - 1, ty))


def _encode_mvt_commands(geom_type: int, rings_px: List[List[Tuple[int, int]]]) -> List[int]:
    """Encode MVT geometry commands (1=POINT, 2=LINESTRING, 3=POLYGON) with delta ZigZag."""
    cmds: List[int] = []
    cx, cy = 0, 0
    if geom_type == 1:  # POINT
        pts = [p for r in rings_px for p in r]
        if not pts:
            return []
        cmds.append((1 & 0x7) | (len(pts) << 3))
        for x, y in pts:
            cmds.append(_zigzag(x - cx))
            cmds.append(_zigzag(y - cy))
            cx, cy = x, y
        return cmds

    for ring in rings_px:
        # Deduplicate consecutive identical pixel coords (automatic zoom-level simplification!)
        simp: List[Tuple[int, int]] = []
        for pt in ring:
            if not simp or pt != simp[-1]:
                simp.append(pt)
        if geom_type == 2:  # LINESTRING
            if len(simp) < 2:
                continue
            x0, y0 = simp[0]
            cmds.append((1 & 0x7) | (1 << 3))  # MoveTo(1)
            cmds.append(_zigzag(x0 - cx))
            cmds.append(_zigzag(y0 - cy))
            cx, cy = x0, y0
            cmds.append((2 & 0x7) | ((len(simp) - 1) << 3))  # LineTo(n-1)
            for x, y in simp[1:]:
                cmds.append(_zigzag(x - cx))
                cmds.append(_zigzag(y - cy))
                cx, cy = x, y
        elif geom_type == 3:  # POLYGON
            if len(simp) >= 2 and simp[0] == simp[-1]:
                simp = simp[:-1]
            if len(simp) < 3:
                continue
            x0, y0 = simp[0]
            cmds.append((1 & 0x7) | (1 << 3))
            cmds.append(_zigzag(x0 - cx))
            cmds.append(_zigzag(y0 - cy))
            cx, cy = x0, y0
            cmds.append((2 & 0x7) | ((len(simp) - 1) << 3))
            for x, y in simp[1:]:
                cmds.append(_zigzag(x - cx))
                cmds.append(_zigzag(y - cy))
                cx, cy = x, y
            cmds.append((7 & 0x7) | (1 << 3))  # ClosePath(1)
    return cmds


def _encode_mvt_tile(layer_name: str, features: List[Tuple[int, List[List[Tuple[int, int]]], dict]], extent: int = 4096) -> bytes:
    """Encode a single MVT 2.1 Tile protobuf."""
    keys: List[str] = []
    key_idx: Dict[str, int] = {}
    vals: List[bytes] = []
    val_idx: Dict[bytes, int] = {}

    feat_msgs: List[bytes] = []
    for fid, (gtype, rings_px, props) in enumerate(features, start=1):
        cmds = _encode_mvt_commands(gtype, rings_px)
        if not cmds:
            continue
        tags: List[int] = []
        for k, v in props.items():
            if v is None or k.startswith("_"):
                continue
            if k not in key_idx:
                key_idx[k] = len(keys)
                keys.append(k)
            vb = _encode_mvt_value(v)
            if vb not in val_idx:
                val_idx[vb] = len(vals)
                vals.append(vb)
            tags.append(key_idx[k])
            tags.append(val_idx[vb])

        fbuf = bytearray()
        fbuf += _pb_field_varint(1, fid)
        if tags:
            tag_bytes = b"".join(_varint(t) for t in tags)
            fbuf += _pb_field_bytes(2, tag_bytes)
        fbuf += _pb_field_varint(3, gtype)
        geom_bytes = b"".join(_varint(c) for c in cmds)
        fbuf += _pb_field_bytes(4, geom_bytes)
        feat_msgs.append(bytes(fbuf))

    if not feat_msgs:
        return b""

    lbuf = bytearray()
    lbuf += _pb_field_varint(15, 2)  # version = 2
    lbuf += _pb_field_bytes(1, layer_name.encode("utf-8"))
    for fm in feat_msgs:
        lbuf += _pb_field_bytes(2, fm)
    for k in keys:
        lbuf += _pb_field_bytes(3, k.encode("utf-8"))
    for vb in vals:
        lbuf += _pb_field_bytes(4, vb)
    lbuf += _pb_field_varint(5, extent)

    return _pb_field_bytes(3, bytes(lbuf))


def _zxy_to_pmtiles_id(z: int, x: int, y: int) -> int:
    """PMTiles v3 Hilbert-curve tile ID."""
    acc = ((1 << (2 * z)) - 1) // 3
    n = 1 << z
    rx = ry = d = 0
    s = n >> 1
    tx, ty = x, y
    while s > 0:
        rx = 1 if (tx & s) > 0 else 0
        ry = 1 if (ty & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                tx = n - 1 - tx
                ty = n - 1 - ty
            tx, ty = ty, tx
        s >>= 1
    return acc + d


def _encode_pmtiles_directory(entries: List[Tuple[int, int, int, int]]) -> bytes:
    """Encode PMTiles v3 directory: list of (tile_id, offset, length, run_length)."""
    out = bytearray()
    out += _varint(len(entries))
    last_id = 0
    for tid, _, _, _ in entries:
        out += _varint(tid - last_id)
        last_id = tid
    for _, _, _, run_len in entries:
        out += _varint(run_len)
    for _, _, length, _ in entries:
        out += _varint(length)
    prev_end = -1
    for i, (_, offset, length, _) in enumerate(entries):
        if i > 0 and offset == prev_end:
            out += _varint(0)
        else:
            out += _varint(offset + 1)
        prev_end = offset + length
    return bytes(out)


def _feature_bbox_and_parts(geom: dict) -> Optional[Tuple[int, Tuple[float, float, float, float], List[List[Tuple[float, float]]]]]:
    gtype = geom.get("type", "")
    coords = geom.get("coordinates")
    if not coords:
        return None
    parts: List[List[Tuple[float, float]]] = []
    mvt_type = 0
    if gtype == "Point":
        mvt_type = 1
        parts = [[(float(coords[0]), float(coords[1]))]]
    elif gtype == "MultiPoint":
        mvt_type = 1
        parts = [[(float(c[0]), float(c[1])) for c in coords]]
    elif gtype == "LineString":
        mvt_type = 2
        parts = [[(float(c[0]), float(c[1])) for c in coords]]
    elif gtype == "MultiLineString":
        mvt_type = 2
        parts = [[(float(c[0]), float(c[1])) for c in line] for line in coords if line]
    elif gtype == "Polygon":
        mvt_type = 3
        parts = [[(float(c[0]), float(c[1])) for c in ring] for ring in coords if ring]
    elif gtype == "MultiPolygon":
        mvt_type = 3
        parts = [[(float(c[0]), float(c[1])) for c in ring] for poly in coords for ring in poly if ring]
    else:
        return None

    minx = miny = 1e9
    maxx = maxy = -1e9
    for part in parts:
        for x, y in part:
            if x < minx: minx = x
            if x > maxx: maxx = x
            if y < miny: miny = y
            if y > maxy: maxy = y
    if minx > maxx:
        return None
    return mvt_type, (minx, miny, maxx, maxy), parts


def export_vector_pmtiles(
    features_wgs84: Sequence[dict],
    dst_pmtiles: Path,
    layer_name: str,
    min_zoom: int = 10,
    max_zoom: int = 16,
    max_tiles_per_zoom: int = 4000,
) -> Optional[Path]:
    """
    Encode WGS84 GeoJSON features into a standards-compliant PMTiles v3 MVT archive
    with automatic zoom-level pixel-grid simplification.
    """
    if not features_wgs84:
        return None

    parsed = []
    g_minx = g_miny = 1e9
    g_maxx = g_maxy = -1e9
    for f in features_wgs84:
        geom = f.get("geometry")
        if not geom:
            continue
        res = _feature_bbox_and_parts(geom)
        if res is None:
            continue
        mvt_type, bb, parts = res
        props = f.get("properties") or {}
        parsed.append((mvt_type, bb, parts, props))
        if bb[0] < g_minx: g_minx = bb[0]
        if bb[1] < g_miny: g_miny = bb[1]
        if bb[2] > g_maxx: g_maxx = bb[2]
        if bb[3] > g_maxy: g_maxy = bb[3]

    if not parsed:
        return None

    tiles_dict: Dict[int, bytes] = {}
    for z in range(min_zoom, max_zoom + 1):
        buckets: Dict[Tuple[int, int], List[Tuple[int, List[List[Tuple[int, int]]], dict]]] = {}
        # Simplify stride at coarse zooms so dense contours/breaklines stay tiny
        stride = max(1, 1 << max(0, (max_zoom - 2 - z)))
        for mvt_type, (bx0, by0, bx1, by1), parts, props in parsed:
            tx0, ty1 = _lonlat_to_tile_xy(bx0, by0, z)
            tx1, ty0 = _lonlat_to_tile_xy(bx1, by1, z)
            if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 256:
                continue
            for tx in range(tx0, tx1 + 1):
                for ty in range(ty0, ty1 + 1):
                    key = (tx, ty)
                    if key not in buckets and len(buckets) >= max_tiles_per_zoom:
                        continue
                    px_parts = []
                    for part in parts:
                        pts = part if (stride == 1 or mvt_type == 1 or len(part) <= 4) else (part[::stride] + [part[-1]])
                        px_parts.append([_lonlat_to_tile_px(lon, lat, z, tx, ty) for lon, lat in pts])
                    buckets.setdefault(key, []).append((mvt_type, px_parts, props))

        for (tx, ty), tfeats in buckets.items():
            raw_mvt = _encode_mvt_tile(layer_name, tfeats)
            if not raw_mvt:
                continue
            gz_mvt = gzip.compress(raw_mvt, compresslevel=6)
            tid = _zxy_to_pmtiles_id(z, tx, ty)
            tiles_dict[tid] = gz_mvt

    if not tiles_dict:
        return None

    sorted_tids = sorted(tiles_dict.keys())
    tile_data = bytearray()
    dir_entries: List[Tuple[int, int, int, int]] = []
    for tid in sorted_tids:
        blob = tiles_dict[tid]
        offset = len(tile_data)
        tile_data += blob
        dir_entries.append((tid, offset, len(blob), 1))

    root_dir_gz = gzip.compress(_encode_pmtiles_directory(dir_entries), compresslevel=6)
    meta_obj = {
        "name": layer_name,
        "format": "pbf",
        "vector_layers": [{"id": layer_name, "minzoom": min_zoom, "maxzoom": max_zoom, "fields": {}}],
    }
    meta_gz = gzip.compress(json.dumps(meta_obj, separators=(",", ":")).encode("utf-8"), compresslevel=6)

    root_dir_offset = 127
    root_dir_len = len(root_dir_gz)
    meta_offset = root_dir_offset + root_dir_len
    meta_len = len(meta_gz)
    leaf_offset = meta_offset + meta_len
    leaf_len = 0
    tile_data_offset = leaf_offset
    tile_data_len = len(tile_data)

    cx = (g_minx + g_maxx) * 0.5
    cy = (g_miny + g_maxy) * 0.5
    cz = min(max_zoom, max(min_zoom, (min_zoom + max_zoom) // 2))

    # 127-byte PMTiles v3 binary header
    header = struct.pack(
        "<7sBQQQQQQQQQQQBBBBBBiiiiBii",
        b"PMTiles",
        3,                              # spec_version = 3
        root_dir_offset,
        root_dir_len,
        meta_offset,
        meta_len,
        leaf_offset,
        leaf_len,
        tile_data_offset,
        tile_data_len,
        len(sorted_tids),               # addressed_tiles_count
        len(sorted_tids),               # tile_entries_count
        len(sorted_tids),               # tile_contents_count
        1,                              # clustered = 1
        2,                              # internal_compression = gzip
        2,                              # tile_compression = gzip
        1,                              # tile_type = MVT
        min_zoom,
        max_zoom,
        int(round(g_minx * 1e7)),
        int(round(g_miny * 1e7)),
        int(round(g_maxx * 1e7)),
        int(round(g_maxy * 1e7)),
        cz,
        int(round(cx * 1e7)),
        int(round(cy * 1e7)),
    )
    assert len(header) == 127, f"PMTiles header size mismatch: {len(header)}"

    dst_pmtiles = Path(dst_pmtiles)
    dst_pmtiles.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_pmtiles, "wb") as fout:
        fout.write(header)
        fout.write(root_dir_gz)
        fout.write(meta_gz)
        fout.write(tile_data)
    return dst_pmtiles


# =============================================================================
# 4. NORMALIZED 3D PRODUCT WGS84 GEOJSON BUILDERS
# =============================================================================

def normalize_trees_wgs84_features(features_wgs84: Sequence[dict]) -> List[dict]:
    """
    Normalize forestry tree features into lightweight WGS84 Point features:
    feature_type="tree_crown", height_m, crown_diameter_m, ground_z, tree_type.
    """
    out: List[dict] = []
    for f in features_wgs84:
        g = f.get("geometry") or {}
        p = dict(f.get("properties") or {})
        gtype = g.get("type")
        lon = lat = None
        if gtype == "Point" and isinstance(g.get("coordinates"), (list, tuple)) and len(g["coordinates"]) >= 2:
            lon, lat = float(g["coordinates"][0]), float(g["coordinates"][1])
        elif gtype == "Polygon" and g.get("coordinates") and g["coordinates"][0]:
            ring = g["coordinates"][0]
            lon = sum(float(c[0]) for c in ring) / len(ring)
            lat = sum(float(c[1]) for c in ring) / len(ring)
        if lon is None or lat is None:
            continue

        hm = round(float(p.get("height_m", 10.0) or 10.0), 2)
        cd = round(float(p.get("crown_diameter_m", hm * 0.28) or (hm * 0.28)), 2)
        gz = round(float(p.get("ground_z", 0.0) or 0.0), 2)
        tt = str(p.get("tree_type", "")).strip().lower()
        if not tt:
            if hm < 4.5:
                tt = "shrub"
            elif (cd / max(hm, 0.5)) >= 0.36 or cd >= 7.0:
                tt = "deciduous"
            else:
                tt = "conifer"

        out.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
            "properties": {
                "feature_type": "tree_crown",
                "height_m": hm,
                "crown_diameter_m": cd,
                "ground_z": gz,
                "tree_type": tt,
            },
        })
    return out


def normalize_buildings_wgs84_features(features_wgs84: Sequence[dict]) -> List[dict]:
    """
    Normalize building footprints into clean 2D WGS84 Polygon features with
    height_m, ground_z, roof_z, roof_type for 3D extrusion.
    """
    out: List[dict] = []
    for f in features_wgs84:
        g = f.get("geometry") or {}
        p = dict(f.get("properties") or {})
        gtype = g.get("type")
        if gtype not in ("Polygon", "MultiPolygon"):
            continue
        hm = round(float(p.get("height_m", p.get("height", 7.5)) or 7.5), 2)
        gz = round(float(p.get("ground_z", p.get("z_min", 0.0)) or 0.0), 2)
        rz = round(float(p.get("roof_z", gz + hm) or (gz + hm)), 2)
        rt = str(p.get("roof_type", "flat") or "flat")

        # Strip Z from footprint ring to keep clean 2D WGS84 coordinates
        if gtype == "Polygon":
            coords = [[[round(float(c[0]), 7), round(float(c[1]), 7)] for c in ring] for ring in g["coordinates"]]
        else:
            coords = [[[[round(float(c[0]), 7), round(float(c[1]), 7)] for c in ring] for ring in poly] for poly in g["coordinates"]]

        out.append({
            "type": "Feature",
            "geometry": {"type": gtype, "coordinates": coords},
            "properties": {
                "feature_type": "building",
                "height_m": hm,
                "ground_z": gz,
                "roof_z": rz,
                "roof_type": rt,
                "stroke": "#ef4444",
                "fill": "#ef4444",
                "fill-opacity": 0.35,
            },
        })
    return out


def normalize_powerlines_wgs84_features(features_wgs84: Sequence[dict]) -> List[dict]:
    """
    Normalize powerline features into LineString wires + Point poles with
    height_m, ground_z, z_base, z_top.
    """
    out: List[dict] = []
    for f in features_wgs84:
        g = f.get("geometry") or {}
        p = dict(f.get("properties") or {})
        gtype = g.get("type")
        if gtype == "Point":
            zb = float(p.get("ground_z", p.get("z_base", 0.0)) or 0.0)
            hm = float(p.get("height_m", 0.0) or 0.0)
            zt = float(p.get("z_top", zb + hm) or (zb + hm))
            if hm <= 0.0 and zt > zb:
                hm = zt - zb
            p["feature_type"] = "pole"
            p["ground_z"] = round(zb, 2)
            p["z_base"] = round(zb, 2)
            p["z_top"] = round(zt, 2)
            p["height_m"] = round(max(3.0, hm), 2)
            out.append({"type": "Feature", "geometry": g, "properties": p})
        elif gtype in ("LineString", "MultiLineString"):
            p.setdefault("feature_type", "powerline")
            p.setdefault("stroke", "#facc15")
            p.setdefault("stroke-width", 2.5)
            out.append({"type": "Feature", "geometry": g, "properties": p})
    return out
