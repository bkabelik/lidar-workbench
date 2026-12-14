"""
LiDAR Workbench — Products & Feature Extraction Engine.

Generates survey-grade derived vector and 3D products from classified LiDAR point clouds:
  1. Contour Lines (from DTM -> 3D GeoJSON + DXF)
  2. Breaklines (automated slope/curvature ridge & edge extraction -> 3D GeoJSON + DXF)
  3. Volume Calculation (Cut/Fill vs reference plane or stockpile boundary -> JSON + CSV)
  4. Powerlines & Poles (ASPRS Class 14/15 clustering + 3D catenary curve fitting -> 3D GeoJSON + CSV)
  5. Buildings & LODs (ASPRS Class 6 -> 2D/2.5D Footprints GeoJSON + LOD1 & LOD2 3D OBJ + CityJSON)
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

logger = logging.getLogger("lidar_workbench.products")


# ═══════════════════════════════════════════════════════════════════════
# Shared Helpers (DTM Gridding, Connected Components, DXF & GeoJSON I/O)
# ═══════════════════════════════════════════════════════════════════════

def _build_dtm_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    resolution: float = 1.0,
    smooth_sigma: float = 0.8,
    max_gap_m: Optional[float] = None,
    grid_origin: Optional[Tuple[float, float]] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Fast vectorized cell-mean DTM grid with bounded hole fill, NaN-safe Gaussian
    smoothing, and optional master-grid snapping for seamless tiled contours.

    When *max_gap_m* is provided (e.g. ``5.0``), cells farther than *max_gap_m*
    from any real ground point remain ``NaN`` so contours stop cleanly at the
    actual data footprint instead of extrapolating long straight lines into
    empty corners.
    """
    if bounds is not None:
        x0, y0, x1, y1 = float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])
    else:
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())

    # Snap origin to a global master grid when provided (ensures seamless tile edges)
    if grid_origin is not None:
        gx0, gy0 = float(grid_origin[0]), float(grid_origin[1])
        x0 = gx0 + math.floor((x0 - gx0) / resolution) * resolution
        y0 = gy0 + math.floor((y0 - gy0) / resolution) * resolution

    nx = max(4, int(math.ceil((x1 - x0) / resolution)) + 1)
    ny = max(4, int(math.ceil((y1 - y0) / resolution)) + 1)
    # Guard extreme grid sizes
    if nx * ny > 16_000_000:
        scale = math.sqrt((nx * ny) / 16_000_000.0)
        resolution *= scale
        nx = max(4, int(math.ceil((x1 - x0) / resolution)) + 1)
        ny = max(4, int(math.ceil((y1 - y0) / resolution)) + 1)

    in_box = (xs >= x0) & (xs <= x0 + nx * resolution) & (ys >= y0) & (ys <= y0 + ny * resolution)
    if not np.all(in_box):
        xs, ys, zs = xs[in_box], ys[in_box], zs[in_box]

    ix = np.clip(np.floor((xs - x0) / resolution).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((ys - y0) / resolution).astype(np.int64), 0, ny - 1)
    flat = iy * nx + ix

    sums = np.bincount(flat, weights=zs, minlength=nx * ny)
    cnts = np.bincount(flat, minlength=nx * ny)
    valid_flat = cnts > 0
    grid = np.full(nx * ny, np.nan, dtype=np.float64)
    grid[valid_flat] = sums[valid_flat] / cnts[valid_flat]
    grid = grid.reshape((ny, nx))
    valid_2d = valid_flat.reshape((ny, nx))

    # Determine which cells are inside the allowed data footprint
    if max_gap_m is not None and max_gap_m >= 0.0:
        dist_m = distance_transform_edt(~valid_2d) * resolution
        footprint = dist_m <= float(max_gap_m)
    else:
        footprint = np.ones((ny, nx), dtype=bool)

    # Nearest-neighbor fill ONLY for interior holes within the footprint
    fill_mask = (~valid_2d) & footprint
    if np.any(fill_mask) and np.any(valid_2d):
        vy, vx = np.where(valid_2d)
        ny_idx, nx_idx = np.where(fill_mask)
        tree = cKDTree(np.column_stack((vx, vy)))
        _, nn = tree.query(np.column_stack((nx_idx, ny_idx)), workers=-1)
        grid[ny_idx, nx_idx] = grid[vy[nn], vx[nn]]

    # NaN-safe normalized Gaussian smoothing (never bleeds NaN or smooths against 0)
    if smooth_sigma > 0:
        if np.all(footprint):
            grid = gaussian_filter(grid, sigma=smooth_sigma)
        else:
            w = footprint.astype(np.float64)
            z_zero = np.where(footprint, grid, 0.0)
            num = gaussian_filter(z_zero, sigma=smooth_sigma)
            den = gaussian_filter(w, sigma=smooth_sigma)
            with np.errstate(invalid="ignore", divide="ignore"):
                smoothed = np.where(footprint & (den > 1e-6), num / den, np.nan)
            grid = smoothed

    x_centers = x0 + (np.arange(nx) + 0.5) * resolution
    y_centers = y0 + (np.arange(ny) + 0.5) * resolution
    return grid, x_centers, y_centers, x0, y0


def _sample_grid_z(
    px: np.ndarray,
    py: np.ndarray,
    grid_z: np.ndarray,
    x0: float,
    y0: float,
    resolution: float,
) -> np.ndarray:
    """Bilinearly sample elevation from a DTM grid at arbitrary (px, py)."""
    ny, nx = grid_z.shape
    fx = np.clip((px - x0) / resolution - 0.5, 0.0, nx - 1.0001)
    fy = np.clip((py - y0) / resolution - 0.5, 0.0, ny - 1.0001)
    x_i = np.floor(fx).astype(np.int64)
    y_i = np.floor(fy).astype(np.int64)
    tx = fx - x_i
    ty = fy - y_i
    z00 = grid_z[y_i, x_i]
    z10 = grid_z[y_i, x_i + 1]
    z01 = grid_z[y_i + 1, x_i]
    z11 = grid_z[y_i + 1, x_i + 1]
    return (
        z00 * (1 - tx) * (1 - ty)
        + z10 * tx * (1 - ty)
        + z01 * (1 - tx) * ty
        + z11 * tx * ty
    )


def _cluster_points_radius(pts: np.ndarray, eps: float, min_pts: int = 10) -> np.ndarray:
    """Fast Euclidean radius connected-component clustering using cKDTree + union-find."""
    n = len(pts)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=eps, output_type="ndarray")

    parent = np.arange(n, dtype=np.int32)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    uniq, inv, cnts = np.unique(roots, return_inverse=True, return_counts=True)
    labels = np.full(n, -1, dtype=np.int32)
    cid = 0
    for idx, c in enumerate(cnts):
        if c >= min_pts:
            labels[inv == idx] = cid
            cid += 1
    return labels


def _write_geojson(path: Path, features: List[dict], crs_epsg: Optional[int] = None) -> Path:
    fc: Dict[str, Any] = {"type": "FeatureCollection", "features": features}
    if crs_epsg:
        fc["crs"] = {
            "type": "name",
            "properties": {"name": f"urn:ogc:def:crs:EPSG::{int(crs_epsg)}"},
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return path


def _write_dxf_polylines(
    path: Path,
    polylines: Sequence[Tuple[str, np.ndarray]],
    layer_colors: Optional[Dict[str, str]] = None,
) -> Path:
    """
    Write strictly compliant DXF R12 (AC1009) with 3D POLYLINE entities,
    $EXTMIN/$EXTMAX, LTYPE, and colored LAYER definitions so AutoCAD,
    Civil 3D, QGIS/OGR, LibreCAD, and ArcGIS open it cleanly.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lcols = layer_colors or {}
    layers_seen: List[str] = ["0"]
    for layer, coords in polylines:
        if len(coords) >= 2 and str(layer) not in layers_seen:
            layers_seen.append(str(layer))

    valid_pts = [c for _, c in polylines if len(c) >= 2]
    if valid_pts:
        all_c = np.vstack([
            c if c.shape[1] >= 3 else np.column_stack((c[:, :2], np.zeros(len(c))))
            for c in valid_pts
        ])
        xmin, ymin, zmin = float(all_c[:, 0].min()), float(all_c[:, 1].min()), float(all_c[:, 2].min())
        xmax, ymax, zmax = float(all_c[:, 0].max()), float(all_c[:, 1].max()), float(all_c[:, 2].max())
    else:
        xmin = ymin = zmin = xmax = ymax = zmax = 0.0

    lines = [
        "0", "SECTION", "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "9", "$EXTMIN", "10", f"{xmin:.4f}", "20", f"{ymin:.4f}", "30", f"{zmin:.4f}",
        "9", "$EXTMAX", "10", f"{xmax:.4f}", "20", f"{ymax:.4f}", "30", f"{zmax:.4f}",
        "0", "ENDSEC",
        "0", "SECTION", "2", "TABLES",
        "0", "TABLE", "2", "LTYPE", "70", "1",
        "0", "LTYPE", "2", "CONTINUOUS", "70", "0", "3", "Solid line", "72", "65", "73", "0", "40", "0.0",
        "0", "ENDTAB",
        "0", "TABLE", "2", "LAYER", "70", str(len(layers_seen)),
    ]
    for lname in layers_seen:
        aci = _hex_to_aci(lcols[lname]) if lname in lcols else 7
        lines += ["0", "LAYER", "2", lname, "70", "0", "62", str(aci), "6", "CONTINUOUS"]
    lines += [
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]
    for layer, coords in polylines:
        if len(coords) < 2:
            continue
        lname = str(layer)
        aci = _hex_to_aci(lcols[lname]) if lname in lcols else 7
        lines += [
            "0", "POLYLINE", "8", lname, "62", str(aci),
            "66", "1", "10", "0.0", "20", "0.0", "30", "0.0", "70", "8",
        ]
        for pt in coords:
            z = float(pt[2]) if len(pt) >= 3 else 0.0
            lines += [
                "0", "VERTEX", "8", lname, "70", "32",
                "10", f"{float(pt[0]):.4f}",
                "20", f"{float(pt[1]):.4f}",
                "30", f"{z:.4f}",
            ]
        lines += ["0", "SEQEND", "8", lname]
    lines += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ═══════════════════════════════════════════════════════════════════════
# 1. Contour Lines (Masked DTM, Styled DXF/GeoJSON/QML, Tiled & Seamless)
# ═══════════════════════════════════════════════════════════════════════

def _hex_to_rgb24(hex_color: str) -> int:
    """Convert '#RRGGBB' to 24-bit integer 0xRRGGBB for DXF group code 420."""
    s = str(hex_color or "#FFFFFF").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return 0xFFFFFF
    try:
        return int(s, 16)
    except ValueError:
        return 0xFFFFFF


def _hex_to_aci(hex_color: str) -> int:
    """Map '#RRGGBB' to the closest standard AutoCAD Color Index (ACI 1–255) for DXF R12."""
    rgb = _hex_to_rgb24(hex_color)
    r, g, b = (rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255
    # Core + earth/topo/neutral ACI colors for accurate DXF R12 color matching
    palette = {
        1: (255, 0, 0),       # Red
        2: (255, 255, 0),     # Yellow
        3: (0, 255, 0),       # Green
        4: (0, 255, 255),     # Cyan
        5: (0, 0, 255),       # Blue
        6: (255, 0, 255),     # Magenta
        7: (255, 255, 255),   # White/Black
        8: (128, 128, 128),   # Dark grey
        9: (192, 192, 192),   # Light grey
        10: (255, 0, 0),
        12: (166, 0, 0),      # Dark red
        20: (255, 63, 0),     # Red-orange
        30: (255, 127, 0),    # Orange
        32: (204, 102, 0),    # Amber / dark orange
        34: (153, 76, 0),     # Saddle brown
        36: (102, 51, 0),     # Dark brown
        40: (255, 191, 0),    # Gold
        42: (204, 153, 51),   # Ochre / tan
        44: (153, 115, 51),   # Light brown
        50: (255, 255, 0),
        70: (127, 255, 0),
        90: (0, 255, 0),
        94: (0, 153, 0),      # Forest green
        130: (0, 255, 255),
        150: (0, 127, 255),   # Sky blue
        170: (0, 0, 255),
        210: (255, 0, 255),
        250: (51, 51, 51),    # Charcoal
        251: (91, 91, 91),
        252: (132, 132, 132), # Slate grey
        253: (173, 173, 173),
        254: (214, 214, 214),
    }
    return min(palette, key=lambda k: (r - palette[k][0]) ** 2 + (g - palette[k][1]) ** 2 + (b - palette[k][2]) ** 2)


def _mm_to_dxf_lineweight(width_mm: float) -> int:
    """Snap line width in mm to the nearest valid DXF lineweight (hundredths of mm)."""
    valid = (5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100, 106, 120, 140, 158, 200, 211)
    target = int(round(max(0.05, float(width_mm)) * 100.0))
    return min(valid, key=lambda v: abs(v - target))


def _format_elev_label(z_val: float) -> str:
    """Format contour elevation cleanly ('1250' instead of '1250.0', '1250.5' preserved)."""
    if abs(z_val - round(z_val)) < 1e-4:
        return str(int(round(z_val)))
    return f"{z_val:.2f}".rstrip("0").rstrip(".")


def _clip_segment_liang_barsky(
    x0: float, y0: float, x1: float, y1: float,
    xmin: float, ymin: float, xmax: float, ymax: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Exact Liang-Barsky 2D segment clipping against [xmin, xmax] x [ymin, ymax]."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _clip_polyline_to_bbox(
    seg: np.ndarray,
    bbox: Tuple[float, float, float, float],
) -> List[np.ndarray]:
    """Clip a 2D polyline (N, 2) to an axis-aligned bbox, splitting cleanly at exits."""
    xmin, ymin, xmax, ymax = bbox
    pieces: List[np.ndarray] = []
    current: List[Tuple[float, float]] = []

    for i in range(len(seg) - 1):
        x0, y0 = float(seg[i, 0]), float(seg[i, 1])
        x1, y1 = float(seg[i + 1, 0]), float(seg[i + 1, 1])
        clipped = _clip_segment_liang_barsky(x0, y0, x1, y1, xmin, ymin, xmax, ymax)
        if clipped is None:
            if len(current) >= 2:
                pieces.append(np.asarray(current, dtype=np.float64))
            current = []
            continue
        cx0, cy0, cx1, cy1 = clipped
        if not current:
            current.append((cx0, cy0))
            current.append((cx1, cy1))
        else:
            px, py = current[-1]
            if abs(px - cx0) > 1e-6 or abs(py - cy0) > 1e-6:
                if len(current) >= 2:
                    pieces.append(np.asarray(current, dtype=np.float64))
                current = [(cx0, cy0), (cx1, cy1)]
            else:
                current.append((cx1, cy1))
        # If the segment exited the box early, close this piece
        if abs(cx1 - x1) > 1e-6 or abs(cy1 - y1) > 1e-6:
            if len(current) >= 2:
                pieces.append(np.asarray(current, dtype=np.float64))
            current = []

    if len(current) >= 2:
        pieces.append(np.asarray(current, dtype=np.float64))
    return pieces


def _sample_label_placements(
    coords_3d: np.ndarray,
    spacing_m: float = 50.0,
) -> List[Tuple[float, float, float, float]]:
    """
    Compute (x, y, z, angle_deg) label anchor points along a 3D polyline.
    Places a label at the midpoint for short contours, or every *spacing_m*
    along longer contours, always keeping text upright (-90 < angle <= +90).
    """
    if len(coords_3d) < 2:
        return []
    diffs = np.diff(coords_3d[:, :2], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len < 1e-3:
        return []

    if total_len < spacing_m:
        sample_ds = [total_len * 0.5]
    else:
        n_labels = max(1, int(total_len // spacing_m))
        step = total_len / (n_labels + 1)
        sample_ds = [step * (k + 1) for k in range(n_labels)]

    out: List[Tuple[float, float, float, float]] = []
    for d in sample_ds:
        idx = int(np.searchsorted(cum, d, side="right")) - 1
        idx = max(0, min(idx, len(seg_lens) - 1))
        slen = float(seg_lens[idx])
        frac = (d - float(cum[idx])) / slen if slen > 1e-9 else 0.0
        p0 = coords_3d[idx]
        p1 = coords_3d[idx + 1]
        x = float(p0[0] + frac * (p1[0] - p0[0]))
        y = float(p0[1] + frac * (p1[1] - p0[1]))
        z = float(p0[2])
        ang = math.degrees(math.atan2(float(p1[1] - p0[1]), float(p1[0] - p0[0])))
        if ang > 90.0:
            ang -= 180.0
        elif ang <= -90.0:
            ang += 180.0
        out.append((x, y, z, ang))
    return out


def _write_dxf_contours(
    path: Path,
    polylines: Sequence[Tuple[str, np.ndarray, bool]],
    major_color: str = "#D97706",
    minor_color: str = "#94A3B8",
    major_width_mm: float = 0.60,
    minor_width_mm: float = 0.25,
    label_major: bool = True,
    label_minor: bool = False,
    label_height_m: float = 1.5,
    label_spacing_m: float = 50.0,
    label_position: str = "above",
) -> Path:
    """
    Write strictly compliant DXF R12 (AC1009) with styled Major/Minor layers,
    elevated 2D POLYLINEs (carrying constant elevation Z + CAD line width 40/41),
    and optional upright tangent-aligned elevation TEXT labels (above or on line).

    Uses pure R12 group codes (no post-R12 handles/subclass markers required) so
    AutoCAD, Civil 3D, BricsCAD, QGIS/OGR, LibreCAD, and ArcGIS open it cleanly.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    maj_aci = _hex_to_aci(major_color)
    min_aci = _hex_to_aci(minor_color)
    # Convert paper-mm thickness to clean model-space meters for R12 polyline width (40/41)
    maj_w_m = max(0.02, float(major_width_mm) * 0.25)
    min_w_m = max(0.01, float(minor_width_mm) * 0.25)

    # Compute extents for $EXTMIN / $EXTMAX so CAD zooms directly to the contours
    valid_pts = [c for _, c, _ in polylines if len(c) >= 2]
    if valid_pts:
        all_c = np.vstack(valid_pts)
        xmin, ymin, zmin = float(all_c[:, 0].min()), float(all_c[:, 1].min()), float(all_c[:, 2].min())
        xmax, ymax, zmax = float(all_c[:, 0].max()), float(all_c[:, 1].max()), float(all_c[:, 2].max())
    else:
        xmin = ymin = zmin = 0.0
        xmax = ymax = zmax = 0.0

    lines = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "9", "$EXTMIN", "10", f"{xmin:.4f}", "20", f"{ymin:.4f}", "30", f"{zmin:.4f}",
        "9", "$EXTMAX", "10", f"{xmax:.4f}", "20", f"{ymax:.4f}", "30", f"{zmax:.4f}",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "TABLES",
        # LTYPE table
        "0", "TABLE", "2", "LTYPE", "70", "1",
        "0", "LTYPE", "2", "CONTINUOUS", "70", "0", "3", "Solid line", "72", "65", "73", "0", "40", "0.0",
        "0", "ENDTAB",
        # LAYER table (pure R12 group codes only)
        "0", "TABLE", "2", "LAYER", "70", "5",
        "0", "LAYER", "2", "0", "70", "0", "62", "7", "6", "CONTINUOUS",
        "0", "LAYER", "2", "CONTOUR_MAJOR", "70", "0", "62", str(maj_aci), "6", "CONTINUOUS",
        "0", "LAYER", "2", "CONTOUR_MINOR", "70", "0", "62", str(min_aci), "6", "CONTINUOUS",
        "0", "LAYER", "2", "CONTOUR_MAJOR_LABEL", "70", "0", "62", str(maj_aci), "6", "CONTINUOUS",
        "0", "LAYER", "2", "CONTOUR_MINOR_LABEL", "70", "0", "62", str(min_aci), "6", "CONTINUOUS",
        "0", "ENDTAB",
        # STYLE table (required by AutoCAD/QGIS for TEXT entities)
        "0", "TABLE", "2", "STYLE", "70", "1",
        "0", "STYLE", "2", "STANDARD", "70", "0", "40", "0.0", "41", "1.0", "50", "0.0", "71", "0", "42", "1.0", "3", "txt", "4", "",
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ]

    above = (str(label_position).lower() == "above")
    v_align = "1" if above else "2"  # 1 = Bottom (sits above line), 2 = Middle (centered on line)

    for layer, coords, is_major in polylines:
        if len(coords) < 2:
            continue
        aci = maj_aci if is_major else min_aci
        w_m = maj_w_m if is_major else min_w_m
        elev = float(coords[0, 2]) if coords.shape[1] >= 3 else 0.0
        # Elevated 2D POLYLINE (70=0) at Z=elev supports R12 line width (40/41) in all CAD viewers
        lines += [
            "0", "POLYLINE",
            "8", str(layer),
            "62", str(aci),
            "66", "1",
            "10", "0.0", "20", "0.0", "30", f"{elev:.4f}",
            "70", "0",
            "40", f"{w_m:.4f}",
            "41", f"{w_m:.4f}",
        ]
        for pt in coords:
            lines += [
                "0", "VERTEX",
                "8", str(layer),
                "10", f"{float(pt[0]):.4f}",
                "20", f"{float(pt[1]):.4f}",
                "30", f"{elev:.4f}",
                "40", f"{w_m:.4f}",
                "41", f"{w_m:.4f}",
            ]
        lines += ["0", "SEQEND", "8", str(layer)]

        if (is_major and label_major) or ((not is_major) and label_minor):
            lbl_layer = "CONTOUR_MAJOR_LABEL" if is_major else "CONTOUR_MINOR_LABEL"
            lbl_text = _format_elev_label(elev)
            offset_m = (float(label_height_m) * 0.35 + w_m * 0.6) if above else 0.0
            for lx, ly, lz, ang in _sample_label_placements(coords, spacing_m=label_spacing_m):
                if above:
                    rad = math.radians(ang)
                    # Since ang in (-90, +90], (-sin, cos) always points to the readable "above" side
                    lx += -math.sin(rad) * offset_m
                    ly += math.cos(rad) * offset_m
                lines += [
                    "0", "TEXT",
                    "8", lbl_layer,
                    "62", str(aci),
                    "7", "STANDARD",
                    "10", f"{lx:.4f}", "20", f"{ly:.4f}", "30", f"{lz:.4f}",
                    "40", f"{float(label_height_m):.3f}",
                    "1", lbl_text,
                    "50", f"{ang:.2f}",
                    "72", "1", "73", v_align,
                    "11", f"{lx:.4f}", "21", f"{ly:.4f}", "31", f"{lz:.4f}",
                ]

    lines += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_contour_qml(
    path: Path,
    major_color: str = "#D97706",
    minor_color: str = "#94A3B8",
    major_width_mm: float = 0.60,
    minor_width_mm: float = 0.25,
    label_major: bool = True,
    label_minor: bool = False,
    label_position: str = "above",
) -> Path:
    """Write a companion QGIS (.qml) style with Major/Minor colors, widths, and curved labels."""
    def _rgb_csv(hex_c: str) -> str:
        v = _hex_to_rgb24(hex_c)
        return f"{(v >> 16) & 255},{(v >> 8) & 255},{v & 255},255"

    maj_rgba = _rgb_csv(major_color)
    min_rgba = _rgb_csv(minor_color)
    labeling_enabled = "1" if (label_major or label_minor) else "0"
    if label_major and label_minor:
        lbl_filter = "1"
    elif label_major:
        lbl_filter = "&quot;is_major&quot; = true"
    elif label_minor:
        lbl_filter = "&quot;is_major&quot; = false"
    else:
        lbl_filter = "0"

    # QGIS Curved placement (placement="3"): placementFlags 10 = Above line + map orientation, 1 = On line
    if str(label_position).lower() == "above":
        placement_xml = '<placement placement="3" placementFlags="10" dist="0.6" distUnits="MM" repeatDistance="80" repeatDistanceUnits="MM"/>'
    else:
        placement_xml = '<placement placement="3" placementFlags="1" dist="0" distUnits="MM" repeatDistance="80" repeatDistanceUnits="MM"/>'

    qml = f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology|Labeling" labelsEnabled="{labeling_enabled}">
  <renderer-v2 type="RuleRenderer" symbollevels="0" enableorderby="0">
    <rules key="{{contour-rules}}">
      <rule filter="&quot;is_major&quot; = true" key="{{major}}" symbol="0" label="Major Contour"/>
      <rule filter="&quot;is_major&quot; = false" key="{{minor}}" symbol="1" label="Minor Contour"/>
    </rules>
    <symbols>
      <symbol name="0" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="{maj_rgba}"/>
            <Option name="line_width" type="QString" value="{major_width_mm:.2f}"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="1" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="{min_rgba}"/>
            <Option name="line_width" type="QString" value="{minor_width_mm:.2f}"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
  <labeling type="rule-based">
    <rules key="{{contour-label-rules}}">
      <rule filter="{lbl_filter}" key="{{lbl-active}}" description="Contour Elevation">
        <settings calloutType="simple">
          <text-style fieldName="label" fontSize="9" fontFamily="Sans Serif" textColor="{maj_rgba}" isExpression="0">
            <text-buffer bufferDraw="1" bufferSize="0.8" bufferColor="255,255,255,230"/>
          </text-style>
          {placement_xml}
        </settings>
      </rule>
    </rules>
  </labeling>
</qgis>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qml, encoding="utf-8")
    return path


def _trace_contours_from_grid(
    grid_z: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
    interval: float,
    major_every: int,
    min_length: float,
    major_color: str,
    minor_color: str,
    major_width_mm: float,
    minor_width_mm: float,
    label_major: bool,
    label_minor: bool,
    clip_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[List[dict], List[Tuple[str, np.ndarray, bool]], int]:
    """Trace contour features + DXF polylines from a (possibly NaN-masked) DTM grid."""
    if not np.any(np.isfinite(grid_z)):
        return [], [], 0

    z_min = math.floor(float(np.nanmin(grid_z)) / interval) * interval
    z_max = math.ceil(float(np.nanmax(grid_z)) / interval) * interval
    levels = np.arange(z_min, z_max + interval * 0.5, interval)
    if len(levels) == 0:
        return [], [], 0

    import contourpy
    cg = contourpy.contour_generator(x=xc, y=yc, z=grid_z)

    features: List[dict] = []
    dxf_lines: List[Tuple[str, np.ndarray, bool]] = []
    major_step = interval * max(1, int(major_every))

    for lvl_val in levels:
        lvl_f = float(lvl_val)
        segs = cg.lines(lvl_f)
        is_major = abs((lvl_f / major_step) - round(lvl_f / major_step)) < 1e-4
        layer = "CONTOUR_MAJOR" if is_major else "CONTOUR_MINOR"
        color = major_color if is_major else minor_color
        width_mm = major_width_mm if is_major else minor_width_mm
        show_lbl = bool(label_major if is_major else label_minor)
        lbl_str = _format_elev_label(lvl_f)

        for seg in segs:
            if len(seg) < 2:
                continue
            pieces = _clip_polyline_to_bbox(seg, clip_bbox) if clip_bbox is not None else [seg]
            for piece in pieces:
                if len(piece) < 2:
                    continue
                diffs = np.diff(piece, axis=0)
                length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
                if length < min_length:
                    continue
                coords_3d = np.column_stack((piece[:, 0], piece[:, 1], np.full(len(piece), lvl_f)))
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
                            for p in coords_3d
                        ],
                    },
                    "properties": {
                        "elevation": round(lvl_f, 3),
                        "label": lbl_str,
                        "is_major": bool(is_major),
                        "show_label": show_lbl,
                        "stroke": color,
                        "stroke-width": round(float(width_mm * 3.0), 2),
                        "line_width_mm": round(float(width_mm), 2),
                        "length_m": round(length, 2),
                    },
                })
                dxf_lines.append((layer, coords_3d, is_major))

    return features, dxf_lines, len(levels)


def extract_contours(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    out_dir: str | Path,
    classifications: Optional[np.ndarray] = None,
    resolution: float = 1.0,
    interval: float = 1.0,
    major_every: int = 5,
    min_length: float = 5.0,
    smooth_sigma: float = 0.8,
    max_gap_m: Optional[float] = None,
    major_color: str = "#D97706",
    minor_color: str = "#94A3B8",
    major_width_mm: float = 0.60,
    minor_width_mm: float = 0.25,
    label_major: bool = True,
    label_minor: bool = False,
    label_height_m: float = 1.5,
    label_spacing_m: float = 50.0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """Extract smoothed, footprint-masked 3D contour lines (GeoJSON + styled DXF + QGIS QML)."""
    if progress_callback:
        progress_callback("Building masked DTM grid for contours…", 15.0)

    if classifications is not None:
        gmask = (classifications == 2)
        if np.count_nonzero(gmask) >= 50:
            xs, ys, zs = xs[gmask], ys[gmask], zs[gmask]

    gap_limit = float(max_gap_m) if max_gap_m is not None else max(4.0, resolution * 4.0)
    grid_z, xc, yc, x0, y0 = _build_dtm_grid(
        xs, ys, zs,
        resolution=resolution,
        smooth_sigma=smooth_sigma,
        max_gap_m=gap_limit,
    )

    if progress_callback:
        progress_callback("Tracing contour elevation levels…", 45.0)

    features, dxf_lines, n_levels = _trace_contours_from_grid(
        grid_z, xc, yc,
        interval=interval,
        major_every=major_every,
        min_length=min_length,
        major_color=major_color,
        minor_color=minor_color,
        major_width_mm=major_width_mm,
        minor_width_mm=minor_width_mm,
        label_major=label_major,
        label_minor=label_minor,
    )
    if not features:
        return {"count": 0, "levels": n_levels, "files": []}

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gj_path = _write_geojson(out_path / "contours.geojson", features, crs_epsg=crs_epsg)
    dxf_path = _write_dxf_contours(
        out_path / "contours.dxf",
        dxf_lines,
        major_color=major_color,
        minor_color=minor_color,
        major_width_mm=major_width_mm,
        minor_width_mm=minor_width_mm,
        label_major=label_major,
        label_minor=label_minor,
        label_height_m=label_height_m,
        label_spacing_m=label_spacing_m,
    )
    qml_path = _write_contour_qml(
        out_path / "contours.qml",
        major_color=major_color,
        minor_color=minor_color,
        major_width_mm=major_width_mm,
        minor_width_mm=minor_width_mm,
        label_major=label_major,
        label_minor=label_minor,
    )

    if progress_callback:
        progress_callback(f"Generated {len(features)} contour lines.", 100.0)

    return {
        "count": len(features),
        "levels": n_levels,
        "geojson": str(gj_path),
        "dxf": str(dxf_path),
        "qml": str(qml_path),
        "files": [str(gj_path), str(dxf_path), str(qml_path)],
    }


def _load_points_in_bbox(
    las_path: Path,
    bbox: Tuple[float, float, float, float],
    classes: Optional[Sequence[int]] = None,
    fallback_all_if_sparse: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Memory-efficient 8 MB buffered reader that extracts ONLY (x, y, z, classification)
    inside *bbox* (and optionally filtered to *classes*) from a single LAS/LAZ file.
    """
    import laspy

    xmin, ymin, xmax, ymax = bbox
    with open(las_path, "rb", buffering=8 * 1024 * 1024) as fin:
        with laspy.open(fin) as reader:
            las = reader.read()

    empty_f = np.empty(0, dtype=np.float64)
    empty_u = np.empty(0, dtype=np.uint8)
    if len(las.points) == 0:
        return empty_f, empty_f, empty_f, empty_u

    x_scale, y_scale = float(las.header.scales[0]), float(las.header.scales[1])
    x_off, y_off = float(las.header.offsets[0]), float(las.header.offsets[1])
    ix_lo = int(math.floor((xmin - x_off) / x_scale))
    ix_hi = int(math.ceil((xmax - x_off) / x_scale))
    iy_lo = int(math.floor((ymin - y_off) / y_scale))
    iy_hi = int(math.ceil((ymax - y_off) / y_scale))

    mask = (las.X >= ix_lo) & (las.X <= ix_hi) & (las.Y >= iy_lo) & (las.Y <= iy_hi)
    cls_full = (
        np.asarray(las.classification, dtype=np.uint8)
        if hasattr(las, "classification")
        else np.zeros(len(las.points), dtype=np.uint8)
    )
    if classes is not None and len(classes) > 0:
        cls_set = tuple(int(c) for c in classes)
        if len(cls_set) == 1:
            cmask = mask & (cls_full == cls_set[0])
        else:
            cmask = mask & np.isin(cls_full, cls_set)
        if fallback_all_if_sparse > 0 and np.count_nonzero(cmask) < fallback_all_if_sparse:
            pass  # keep spatial mask as fallback
        else:
            mask = cmask

    if not np.any(mask):
        return empty_f, empty_f, empty_f, empty_u

    xs = las.X[mask].astype(np.float64) * x_scale + x_off
    ys = las.Y[mask].astype(np.float64) * y_scale + y_off
    zs = las.Z[mask].astype(np.float64) * float(las.header.scales[2]) + float(las.header.offsets[2])
    return xs, ys, zs, cls_full[mask].copy()


def _build_tile_index(
    tile_manager,
    tile_ids: Sequence[str],
) -> Tuple[Dict[str, Tuple[Path, Tuple[float, float, float, float]]], List[str], Optional[Tuple[float, float, float, float]]]:
    """Build lightweight spatial index of all non-noise project tiles from SQLite metadata."""
    tiles_dir = tile_manager._pm.tiles_dir
    if tiles_dir is None:
        return {}, [], None

    all_tiles = tile_manager._db.get_all_tiles()
    tile_index: Dict[str, Tuple[Path, Tuple[float, float, float, float]]] = {}
    for t in all_tiles:
        tid = str(t["id"])
        if str(t.get("status", "")).upper() == "NOISE" or "_noise" in tid.lower():
            continue
        las_p = tiles_dir / t["filename"]
        if not las_p.is_file():
            continue
        b = (
            float(t["bbox_min_x"]), float(t["bbox_min_y"]),
            float(t["bbox_max_x"]), float(t["bbox_max_y"]),
        )
        tile_index[tid] = (las_p, b)

    target_ids = [str(tid) for tid in tile_ids if str(tid) in tile_index]
    if not target_ids:
        return tile_index, [], None

    global_bbox = (
        min(b[0] for _, b in tile_index.values()),
        min(b[1] for _, b in tile_index.values()),
        max(b[2] for _, b in tile_index.values()),
        max(b[3] for _, b in tile_index.values()),
    )
    return tile_index, target_ids, global_bbox


def _gather_buffered_tile_points(
    tile_index: Dict[str, Tuple[Path, Tuple[float, float, float, float]]],
    buf_bbox: Tuple[float, float, float, float],
    classes: Optional[Sequence[int]] = None,
    fallback_all_if_sparse: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load points from only the tiles intersecting *buf_bbox*, cropped tightly to *buf_bbox*."""
    xs_p, ys_p, zs_p, cs_p = [], [], [], []
    for _, (n_path, n_bbox) in tile_index.items():
        if (
            n_bbox[2] < buf_bbox[0] or n_bbox[0] > buf_bbox[2]
            or n_bbox[3] < buf_bbox[1] or n_bbox[1] > buf_bbox[3]
        ):
            continue
        px, py, pz, pc = _load_points_in_bbox(
            n_path, buf_bbox, classes=classes, fallback_all_if_sparse=fallback_all_if_sparse
        )
        if len(px) > 0:
            xs_p.append(px)
            ys_p.append(py)
            zs_p.append(pz)
            cs_p.append(pc)
    if not xs_p:
        ef = np.empty(0, dtype=np.float64)
        return ef, ef, ef, np.empty(0, dtype=np.uint8)
    return (
        np.concatenate(xs_p),
        np.concatenate(ys_p),
        np.concatenate(zs_p),
        np.concatenate(cs_p),
    )


def _load_ground_points_in_bbox(
    las_path: Path,
    bbox: Tuple[float, float, float, float],
    ground_only: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backwards-compatible wrapper returning (xs, ys, zs) for ground points in *bbox*."""
    xs, ys, zs, _ = _load_points_in_bbox(
        las_path,
        bbox,
        classes=(2,) if ground_only else None,
        fallback_all_if_sparse=10 if ground_only else 0,
    )
    return xs, ys, zs


def extract_contours_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    resolution: float = 1.0,
    interval: float = 1.0,
    major_every: int = 5,
    min_length: float = 5.0,
    smooth_sigma: float = 0.8,
    max_gap_m: Optional[float] = None,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    major_color: str = "#D97706",
    minor_color: str = "#94A3B8",
    major_width_mm: float = 0.60,
    minor_width_mm: float = 0.25,
    label_major: bool = True,
    label_minor: bool = False,
    label_height_m: float = 1.5,
    label_spacing_m: float = 50.0,
    label_position: str = "above",
    workers: int = 0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Parallel, memory-bounded, tile-by-tile seamless contour generator.

    Uses a bounded ThreadPoolExecutor (all LAS I/O, NumPy, SciPy, and contourpy
    work releases the GIL) so large multi-tile projects run 3–6x faster while
    keeping peak RAM bounded to *workers* tiles.
    """
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"count": 0, "tiles_exported": 0, "files": []}

    master_origin = (global_bbox[0], global_bbox[1])
    gap_limit = float(max_gap_m) if max_gap_m is not None else max(4.0, resolution * 4.0)
    buf_m = max(10.0, float(overlap_m), gap_limit + resolution * (4.0 * max(1.0, smooth_sigma) + 2.0))

    contours_dir = Path(out_dir) / "contours"
    contours_dir.mkdir(parents=True, exist_ok=True)

    max_workers = int(workers) if workers and workers > 0 else min(6, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, len(target_ids)))

    def _process_one_tile(tid: str) -> Tuple[str, int, List[str]]:
        _, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0
            else raw_bbox
        )
        buf_bbox = (
            core_bbox[0] - buf_m,
            core_bbox[1] - buf_m,
            core_bbox[2] + buf_m,
            core_bbox[3] + buf_m,
        )
        xs, ys, zs, _ = _gather_buffered_tile_points(
            tile_index, buf_bbox, classes=(2,), fallback_all_if_sparse=10
        )
        if len(xs) < 10:
            return tid, 0, []

        grid_z, xc, yc, _, _ = _build_dtm_grid(
            xs, ys, zs,
            resolution=resolution,
            smooth_sigma=smooth_sigma,
            max_gap_m=gap_limit,
            grid_origin=master_origin,
            bounds=buf_bbox,
        )
        del xs, ys, zs

        features, dxf_lines, _ = _trace_contours_from_grid(
            grid_z, xc, yc,
            interval=interval,
            major_every=major_every,
            min_length=min_length,
            major_color=major_color,
            minor_color=minor_color,
            major_width_mm=major_width_mm,
            minor_width_mm=minor_width_mm,
            label_major=label_major,
            label_minor=label_minor,
            clip_bbox=core_bbox,
        )
        del grid_z

        if not features:
            return tid, 0, []

        gj_p = _write_geojson(contours_dir / f"{tid}_contours.geojson", features, crs_epsg=crs_epsg)
        dxf_p = _write_dxf_contours(
            contours_dir / f"{tid}_contours.dxf",
            dxf_lines,
            major_color=major_color,
            minor_color=minor_color,
            major_width_mm=major_width_mm,
            minor_width_mm=minor_width_mm,
            label_major=label_major,
            label_minor=label_minor,
            label_height_m=label_height_m,
            label_spacing_m=label_spacing_m,
            label_position=label_position,
        )
        qml_p = _write_contour_qml(
            contours_dir / f"{tid}_contours.qml",
            major_color=major_color,
            minor_color=minor_color,
            major_width_mm=major_width_mm,
            minor_width_mm=minor_width_mm,
            label_major=label_major,
            label_minor=label_minor,
            label_position=label_position,
        )
        return tid, len(features), [str(gj_p), str(dxf_p), str(qml_p)]

    written_files: List[str] = []
    total_lines = 0
    tiles_exported = 0
    n_targets = len(target_ids)
    done = 0

    if progress_callback:
        progress_callback(f"Generating contours for {n_targets} tile(s) ({max_workers} workers)…", 2.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_tile, tid): tid for tid in target_ids}
        for fut in as_completed(futs):
            tid, n_lines, files = fut.result()
            done += 1
            if n_lines > 0:
                total_lines += n_lines
                tiles_exported += 1
                written_files.extend(files)
            if progress_callback:
                progress_callback(
                    f"Contours tile {done}/{n_targets} ({tid})…",
                    2.0 + 96.0 * (done / max(1, n_targets)),
                )

    if progress_callback:
        progress_callback(
            f"Generated {total_lines} contour lines across {tiles_exported} tile(s).",
            100.0,
        )

    return {
        "count": total_lines,
        "tiles_exported": tiles_exported,
        "output_dir": str(contours_dir),
        "files": written_files,
    }


# ═══════════════════════════════════════════════════════════════════════
# 2. Breaklines (Automated Ridge / Curvature / Slope-Edge Extraction)
# ═══════════════════════════════════════════════════════════════════════

def extract_breaklines(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    out_dir: str | Path,
    classifications: Optional[np.ndarray] = None,
    resolution: float = 0.5,
    curvature_percentile: float = 93.0,
    min_length: float = 4.0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Detect terrain breaklines (ridges, curbs, embankments, valleys) from DTM
    second-derivative curvature peaks and trace them into smoothed 3D polylines.
    """
    if progress_callback:
        progress_callback("Building DTM for breakline detection…", 15.0)

    if classifications is not None:
        gmask = (classifications == 2)
        if np.count_nonzero(gmask) >= 50:
            xs, ys, zs = xs[gmask], ys[gmask], zs[gmask]

    grid_z, xc, yc, x0, y0 = _build_dtm_grid(xs, ys, zs, resolution=resolution, smooth_sigma=0.6)
    res_actual = float(xc[1] - xc[0]) if len(xc) > 1 else resolution

    if progress_callback:
        progress_callback("Computing terrain slope & curvature ridges…", 45.0)

    gy, gx = np.gradient(grid_z, res_actual)
    slope_deg = np.rad2deg(np.arctan(np.hypot(gx, gy)))
    gxx = np.gradient(gx, res_actual, axis=1)
    gyy = np.gradient(gy, res_actual, axis=0)
    curv = np.abs(gxx + gyy)

    # Non-maximum suppression on curvature to get 1-pixel ridge crests
    local_max = (curv == maximum_filter(curv, size=3))
    thresh = float(np.percentile(curv, curvature_percentile))
    ridge_mask = local_max & (curv >= max(thresh, 1e-4)) & (slope_deg >= 3.0)

    ry, rx = np.where(ridge_mask)
    features: List[dict] = []
    dxf_lines: List[Tuple[str, np.ndarray]] = []

    if len(rx) >= 3:
        pts_xy = np.column_stack((xc[rx], yc[ry]))
        labels = _cluster_points_radius(pts_xy, eps=res_actual * 2.2, min_pts=max(3, int(min_length / res_actual)))
        unique_labels = [l for l in np.unique(labels) if l >= 0]

        for cid in unique_labels:
            c_idx = np.where(labels == cid)[0]
            c_xy = pts_xy[c_idx]
            # Order points along principal axis / greedy nearest-neighbor chain
            mean_xy = c_xy.mean(axis=0)
            _, _, vt = np.linalg.svd(c_xy - mean_xy, full_matrices=False)
            proj = (c_xy - mean_xy) @ vt[0]
            start_i = int(np.argmin(proj))

            ordered = [start_i]
            visited = np.zeros(len(c_xy), dtype=bool)
            visited[start_i] = True
            cur = start_i
            for _ in range(len(c_xy) - 1):
                dists = np.hypot(c_xy[:, 0] - c_xy[cur, 0], c_xy[:, 1] - c_xy[cur, 1])
                dists[visited] = np.inf
                nxt = int(np.argmin(dists))
                if dists[nxt] > res_actual * 4.0:
                    break
                visited[nxt] = True
                ordered.append(nxt)
                cur = nxt

            if len(ordered) < 3:
                continue
            chain_xy = c_xy[ordered]
            diffs = np.diff(chain_xy, axis=0)
            length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
            if length < min_length:
                continue

            # Light 3-point moving average smoothing on XY, then drape onto DTM Z
            if len(chain_xy) >= 5:
                sm = chain_xy.copy()
                sm[1:-1] = 0.25 * chain_xy[:-2] + 0.5 * chain_xy[1:-1] + 0.25 * chain_xy[2:]
                chain_xy = sm
            chain_z = _sample_grid_z(chain_xy[:, 0], chain_xy[:, 1], grid_z, x0, y0, res_actual)
            coords_3d = np.column_stack((chain_xy[:, 0], chain_xy[:, 1], chain_z))
            mean_slope = float(np.mean(slope_deg[ry[c_idx], rx[c_idx]]))

            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in coords_3d],
                },
                "properties": {
                    "breakline_id": int(cid) + 1,
                    "length_m": round(length, 2),
                    "mean_slope_deg": round(mean_slope, 1),
                },
            })
            dxf_lines.append(("BREAKLINE", coords_3d))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gj_path = _write_geojson(out_path / "breaklines.geojson", features, crs_epsg=crs_epsg)
    dxf_path = _write_dxf_polylines(out_path / "breaklines.dxf", dxf_lines)

    if progress_callback:
        progress_callback(f"Extracted {len(features)} breakline(s).", 100.0)

    return {
        "count": len(features),
        "geojson": str(gj_path),
        "dxf": str(dxf_path),
        "files": [str(gj_path), str(dxf_path)],
    }


# ═══════════════════════════════════════════════════════════════════════
# 3. Volume Calculation (Cut / Fill / Stockpile)
# ═══════════════════════════════════════════════════════════════════════

def calculate_volume(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    out_dir: str | Path,
    classifications: Optional[np.ndarray] = None,
    resolution: float = 0.5,
    ref_z: Optional[float] = None,
    polygon_xy: Optional[Sequence[Tuple[float, float]]] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Compute Cut, Fill, and Net Volume against either a constant reference elevation
    ``ref_z`` or an automatically fitted base plane (from perimeter / polygon boundary).
    """
    if progress_callback:
        progress_callback("Building surface grid for volume calculation…", 20.0)

    if classifications is not None:
        gmask = (classifications == 2)
        if np.count_nonzero(gmask) >= 50:
            xs, ys, zs = xs[gmask], ys[gmask], zs[gmask]

    grid_z, xc, yc, x0, y0 = _build_dtm_grid(xs, ys, zs, resolution=resolution, smooth_sigma=0.0)
    res_actual = float(xc[1] - xc[0]) if len(xc) > 1 else resolution
    cell_area = res_actual * res_actual

    gx, gy = np.meshgrid(xc, yc)
    mask = ~np.isnan(grid_z)

    if polygon_xy and len(polygon_xy) >= 3:
        from matplotlib.path import Path as MplPath
        poly = MplPath(np.asarray(polygon_xy, dtype=np.float64))
        pts = np.column_stack((gx.ravel(), gy.ravel()))
        in_poly = poly.contains_points(pts).reshape(grid_z.shape)
        mask &= in_poly

    if not np.any(mask):
        return {"cut_m3": 0.0, "fill_m3": 0.0, "net_m3": 0.0, "area_m2": 0.0, "files": []}

    if ref_z is not None:
        ref_surface = np.full_like(grid_z, float(ref_z))
        ref_mode = f"Constant plane Z = {float(ref_z):.3f} m"
    else:
        # Fit base plane a*x + b*y + c from perimeter cells of the active region
        from scipy.ndimage import binary_erosion
        border = mask & ~binary_erosion(mask)
        if np.count_nonzero(border) < 3:
            border = mask
        bx, by, bz = gx[border] - x0, gy[border] - y0, grid_z[border]
        A = np.column_stack((bx, by, np.ones_like(bx)))
        coeff, _, _, _ = np.linalg.lstsq(A, bz, rcond=None)
        ref_surface = coeff[0] * (gx - x0) + coeff[1] * (gy - y0) + coeff[2]
        ref_mode = "Auto-fitted boundary base plane"

    dz = grid_z[mask] - ref_surface[mask]
    cut_m3 = float(np.sum(dz[dz > 0.0]) * cell_area)
    fill_m3 = float(np.sum(-dz[dz < 0.0]) * cell_area)
    net_m3 = cut_m3 - fill_m3
    area_m2 = float(np.count_nonzero(mask) * cell_area)

    report = {
        "reference_mode": ref_mode,
        "resolution_m": round(res_actual, 3),
        "area_m2": round(area_m2, 2),
        "cut_volume_m3": round(cut_m3, 3),
        "fill_volume_m3": round(fill_m3, 3),
        "net_volume_m3": round(net_m3, 3),
        "min_dz_m": round(float(dz.min()), 3),
        "max_dz_m": round(float(dz.max()), 3),
        "mean_dz_m": round(float(dz.mean()), 3),
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "volume_report.json"
    csv_path = out_path / "volume_report.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Metric", "Value"])
        for k, v in report.items():
            w.writerow([k, v])

    if progress_callback:
        progress_callback(f"Volume: Cut={cut_m3:.1f} m³, Fill={fill_m3:.1f} m³, Net={net_m3:.1f} m³", 100.0)

    report["json"] = str(json_path)
    report["csv"] = str(csv_path)
    report["files"] = [str(json_path), str(csv_path)]
    return report


# ═══════════════════════════════════════════════════════════════════════
# 4. Powerlines & Poles (3D Catenary Curve Extraction)
# ═══════════════════════════════════════════════════════════════════════

def _catenary(s: np.ndarray, a: float, s0: float, c: float) -> np.ndarray:
    return a * np.cosh(np.clip((s - s0) / a, -20.0, 20.0)) + c


def extract_powerlines(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    classifications: np.ndarray,
    out_dir: str | Path,
    wire_cluster_eps: float = 2.5,
    pole_cluster_eps: float = 3.0,
    min_wire_pts: int = 15,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Extract powerline conductors (ASPRS Class 14) as fitted 3D catenary polylines
    and poles/towers (ASPRS Class 15) as 3D point features.
    """
    if progress_callback:
        progress_callback("Clustering powerline wires (Class 14) & poles (Class 15)…", 20.0)

    features: List[dict] = []
    dxf_lines: List[Tuple[str, np.ndarray]] = []
    rows: List[dict] = []

    # Poles / Towers (Class 15)
    pole_mask = (classifications == 15)
    pole_count = 0
    if np.count_nonzero(pole_mask) >= 5:
        p_pts = np.column_stack((xs[pole_mask], ys[pole_mask], zs[pole_mask]))
        p_labels = _cluster_points_radius(p_pts[:, :2], eps=pole_cluster_eps, min_pts=5)
        for pid in [l for l in np.unique(p_labels) if l >= 0]:
            sub = p_pts[p_labels == pid]
            cx, cy = float(sub[:, 0].mean()), float(sub[:, 1].mean())
            z_base, z_top = float(sub[:, 2].min()), float(sub[:, 2].max())
            pole_count += 1
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(cx, 3), round(cy, 3), round(z_top, 3)]},
                "properties": {
                    "feature_type": "pole",
                    "pole_id": pole_count,
                    "z_base": round(z_base, 3),
                    "z_top": round(z_top, 3),
                    "height_m": round(z_top - z_base, 2),
                },
            })

    # Powerlines / Conductors (Class 14)
    wire_mask = (classifications == 14)
    span_count = 0
    if np.count_nonzero(wire_mask) >= min_wire_pts:
        w_pts = np.column_stack((xs[wire_mask], ys[wire_mask], zs[wire_mask]))
        w_labels = _cluster_points_radius(w_pts, eps=wire_cluster_eps, min_pts=min_wire_pts)
        for wid in [l for l in np.unique(w_labels) if l >= 0]:
            sub = w_pts[w_labels == wid]
            xy = sub[:, :2]
            mean_xy = xy.mean(axis=0)
            _, _, vt = np.linalg.svd(xy - mean_xy, full_matrices=False)
            axis_dir = vt[0]
            s_vals = (xy - mean_xy) @ axis_dir
            s_min, s_max = float(s_vals.min()), float(s_vals.max())
            span_len = s_max - s_min
            if span_len < 3.0:
                continue

            s_sample = np.linspace(s_min, s_max, max(12, int(span_len / 2.0)))
            z_vals = sub[:, 2]

            # Fit 3D catenary z(s) = a*cosh((s-s0)/a) + c; fallback to quadratic parabola
            fit_type = "catenary"
            try:
                p0 = [max(span_len * 2.0, 50.0), 0.5 * (s_min + s_max), float(z_vals.min()) - max(span_len * 2.0, 50.0)]
                popt, _ = curve_fit(
                    _catenary, s_vals, z_vals, p0=p0,
                    bounds=([5.0, s_min - span_len, -1e6], [1e5, s_max + span_len, 1e6]),
                    maxfev=2000,
                )
                z_sample = _catenary(s_sample, *popt)
                z_pred = _catenary(s_vals, *popt)
            except Exception:
                fit_type = "parabola"
                poly = np.polyfit(s_vals, z_vals, deg=2)
                z_sample = np.polyval(poly, s_sample)
                z_pred = np.polyval(poly, s_vals)

            rmse = float(np.sqrt(np.mean((z_vals - z_pred) ** 2)))
            chord_z = np.linspace(float(z_sample[0]), float(z_sample[-1]), len(s_sample))
            max_sag = float(np.max(chord_z - z_sample))
            xy_sample = mean_xy + np.outer(s_sample, axis_dir)
            coords_3d = np.column_stack((xy_sample[:, 0], xy_sample[:, 1], z_sample))

            span_count += 1
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in coords_3d],
                },
                "properties": {
                    "feature_type": "powerline",
                    "span_id": span_count,
                    "fit_model": fit_type,
                    "length_m": round(span_len, 2),
                    "max_sag_m": round(max(0.0, max_sag), 3),
                    "fit_rmse_m": round(rmse, 3),
                    "min_z": round(float(z_sample.min()), 3),
                    "max_z": round(float(z_sample.max()), 3),
                },
            })
            dxf_lines.append(("POWERLINE", coords_3d))
            rows.append({
                "span_id": span_count, "fit_model": fit_type,
                "length_m": round(span_len, 2), "max_sag_m": round(max(0.0, max_sag), 3),
                "fit_rmse_m": round(rmse, 3), "min_z": round(float(z_sample.min()), 3),
                "max_z": round(float(z_sample.max()), 3),
            })

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gj_path = _write_geojson(out_path / "powerlines.geojson", features, crs_epsg=crs_epsg)
    dxf_path = _write_dxf_polylines(out_path / "powerlines.dxf", dxf_lines)
    csv_path = out_path / "powerlines_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["span_id", "fit_model", "length_m", "max_sag_m", "fit_rmse_m", "min_z", "max_z"])
        w.writeheader()
        w.writerows(rows)

    if progress_callback:
        progress_callback(f"Extracted {span_count} powerline span(s) and {pole_count} pole(s).", 100.0)

    return {
        "spans": span_count,
        "poles": pole_count,
        "geojson": str(gj_path),
        "dxf": str(dxf_path),
        "csv": str(csv_path),
        "files": [str(gj_path), str(dxf_path), str(csv_path)],
    }


# ═══════════════════════════════════════════════════════════════════════
# 5. Buildings: 2D Footprints + LOD1 & LOD2 3D Models (OBJ + CityJSON)
# ═══════════════════════════════════════════════════════════════════════

def _fit_ransac_planes(pts: np.ndarray, max_planes: int = 2, dist_thresh: float = 0.25, n_iter: int = 120):
    """Lightweight RANSAC planar roof segmentation returning list of (normal, d, inlier_mask)."""
    rng = np.random.default_rng(42)
    remaining = np.ones(len(pts), dtype=bool)
    planes = []
    for _ in range(max_planes):
        idx = np.where(remaining)[0]
        if len(idx) < 20:
            break
        sub = pts[idx]
        best_inliers = None
        best_count = 0
        best_model = None
        for _ in range(n_iter):
            sample = sub[rng.choice(len(sub), 3, replace=False)]
            v1 = sample[1] - sample[0]
            v2 = sample[2] - sample[0]
            n = np.cross(v1, v2)
            nrm = float(np.linalg.norm(n))
            if nrm < 1e-6:
                continue
            n /= nrm
            if n[2] < 0:
                n = -n
            # Ignore vertical walls (< 25 deg from vertical)
            if n[2] < 0.4:
                continue
            d = -float(np.dot(n, sample[0]))
            dists = np.abs(sub @ n + d)
            inl = dists < dist_thresh
            cnt = int(inl.sum())
            if cnt > best_count:
                best_count = cnt
                best_inliers = inl
                best_model = (n, d)
        if best_model is None or best_count < max(15, int(len(pts) * 0.15)):
            break
        # Refine plane via SVD on inliers
        inlier_pts = sub[best_inliers]
        centroid = inlier_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
        n = vt[-1]
        if n[2] < 0:
            n = -n
        d = -float(np.dot(n, centroid))
        full_mask = np.zeros(len(pts), dtype=bool)
        full_mask[idx[best_inliers]] = True
        planes.append((n, d, full_mask))
        remaining &= ~full_mask
    return planes


def _regularize_building_polygon(pts_xy: np.ndarray, min_area_m2: float = 12.0):
    """
    State-of-the-art building footprint extraction:
      1. Alpha-shape / Concave Hull (preserves L/U/T-shaped buildings & courtyards)
      2. Dominant-orientation wall angle estimation (weighted by edge length)
      3. Orthogonal edge snapping (clean 90 deg CAD corners) + topology-safe simplify
    """
    import shapely
    from shapely.geometry import MultiPoint, Polygon

    mp_pts = pts_xy
    if len(mp_pts) > 2500:
        # Grid-deduplicate to 0.35 m for fast, exact concave_hull on dense roofs
        qx = np.floor(mp_pts[:, 0] / 0.35).astype(np.int64)
        qy = np.floor(mp_pts[:, 1] / 0.35).astype(np.int64)
        _, uniq_idx = np.unique(qx * 1_000_003 + qy, return_index=True)
        mp_pts = mp_pts[uniq_idx]

    mp = MultiPoint(mp_pts)
    try:
        raw = shapely.concave_hull(mp, ratio=0.28, allow_holes=False)
    except Exception:
        raw = mp.convex_hull

    if raw.is_empty:
        return None
    if raw.geom_type == "MultiPolygon":
        raw = max(raw.geoms, key=lambda g: g.area)
    if raw.geom_type != "Polygon" or raw.area < min_area_m2:
        raw = mp.convex_hull
        if raw.is_empty or raw.geom_type != "Polygon" or raw.area < min_area_m2:
            return None

    simp = raw.simplify(0.45, preserve_topology=True)
    if simp.is_empty or simp.geom_type != "Polygon" or simp.area < min_area_m2:
        simp = raw

    # Dominant wall orientation via length-weighted circular mean of 4*theta (mod 90 deg)
    ring = np.asarray(simp.exterior.coords, dtype=np.float64)
    if len(ring) >= 4:
        diffs = np.diff(ring, axis=0)
        lens = np.hypot(diffs[:, 0], diffs[:, 1])
        angs = np.arctan2(diffs[:, 1], diffs[:, 0])
        # Weight longer edges quadratically so main walls dominate over jagged corners
        w = lens ** 2
        c4 = float(np.sum(w * np.cos(4.0 * angs)))
        s4 = float(np.sum(w * np.sin(4.0 * angs)))
        dom_ang = 0.25 * math.atan2(s4, c4)

        # Rotate into dominant wall frame, snap near-orthogonal segments (within 18 deg)
        ca, sa = math.cos(-dom_ang), math.sin(-dom_ang)
        cx, cy = float(ring[:-1, 0].mean()), float(ring[:-1, 1].mean())
        rel = ring[:-1] - np.array([cx, cy])
        loc = np.column_stack((rel[:, 0] * ca - rel[:, 1] * sa, rel[:, 0] * sa + rel[:, 1] * ca))

        m = len(loc)
        snapped = loc.copy()
        for i in range(m):
            j = (i + 1) % m
            dx = snapped[j, 0] - snapped[i, 0]
            dy = snapped[j, 1] - snapped[i, 1]
            elen = math.hypot(dx, dy)
            if elen < 0.3:
                continue
            a_deg = abs(math.degrees(math.atan2(dy, dx))) % 90.0
            if a_deg < 18.0 or a_deg > 72.0:
                if abs(dx) >= abs(dy):
                    mid_y = 0.5 * (snapped[i, 1] + snapped[j, 1])
                    snapped[i, 1] = mid_y
                    snapped[j, 1] = mid_y
                else:
                    mid_x = 0.5 * (snapped[i, 0] + snapped[j, 0])
                    snapped[i, 0] = mid_x
                    snapped[j, 0] = mid_x

        # Rotate back to world coordinates
        cb, sb = math.cos(dom_ang), math.sin(dom_ang)
        world = np.column_stack((
            snapped[:, 0] * cb - snapped[:, 1] * sb + cx,
            snapped[:, 0] * sb + snapped[:, 1] * cb + cy,
        ))
        cand = Polygon(world).buffer(0)
        if cand.geom_type == "MultiPolygon":
            cand = max(cand.geoms, key=lambda g: g.area)
        if (
            cand.is_valid
            and cand.geom_type == "Polygon"
            and cand.area >= min_area_m2
            and abs(cand.area - simp.area) / max(simp.area, 1.0) < 0.20
        ):
            simp = cand.simplify(0.25, preserve_topology=True)
            if simp.geom_type != "Polygon" or not simp.is_valid:
                simp = cand

    return simp


def _compute_roof_ridge_points(
    poly,
    planes: List[Tuple[np.ndarray, float, np.ndarray]],
) -> np.ndarray:
    """
    Compute exact 2D interior ridge / hip vertices from pairwise intersections of
    fitted 3D RANSAC roof planes clipped to the building footprint *poly*.
    Inserting these vertices into the constrained roof triangulation ensures
    LOD2 gable, hipped, and complex roofs have crisp, true pitched ridge lines
    instead of flattening across the eaves.
    """
    from shapely.geometry import LineString

    if not planes or len(planes) < 2:
        return np.empty((0, 2), dtype=np.float64)

    minx, miny, maxx, maxy = poly.bounds
    diag = math.hypot(maxx - minx, maxy - miny) + 10.0
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    ridge_pts: List[Tuple[float, float]] = []
    n_pl = len(planes)
    for i in range(n_pl):
        n1, d1, _ = planes[i]
        nz1 = max(float(n1[2]), 0.35)
        for j in range(i + 1, n_pl):
            n2, d2, _ = planes[j]
            nz2 = max(float(n2[2]), 0.35)
            # Plane i: z = a1*x + b1*y + c1 ; Plane j: z = a2*x + b2*y + c2
            # Intersection line in XY: (a1 - a2)*x + (b1 - b2)*y + (c1 - c2) = 0
            A = (-float(n1[0]) / nz1) - (-float(n2[0]) / nz2)
            B = (-float(n1[1]) / nz1) - (-float(n2[1]) / nz2)
            C = (-float(d1) / nz1) - (-float(d2) / nz2)
            norm = math.hypot(A, B)
            if norm < 1e-4:
                continue  # parallel planes
            # Point on line closest to polygon center (cx, cy)
            val = A * cx + B * cy + C
            px = cx - (val * A) / (norm * norm)
            py = cy - (val * B) / (norm * norm)
            dx, dy = -B / norm, A / norm
            ls = LineString([(px - dx * diag, py - dy * diag), (px + dx * diag, py + dy * diag)])
            inter = poly.intersection(ls)
            if inter.is_empty:
                continue
            geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
            for g in geoms:
                if g.geom_type == "LineString" and g.length >= 0.5:
                    coords = list(g.coords)
                    # Add endpoints + evenly spaced ridge samples (~2 m) for crisp triangulation
                    n_seg = max(2, int(math.ceil(g.length / 2.5)) + 1)
                    for k in range(n_seg):
                        pt = g.interpolate(k / (n_seg - 1), normalized=True)
                        ridge_pts.append((float(pt.x), float(pt.y)))
                elif g.geom_type == "Point":
                    ridge_pts.append((float(g.x), float(g.y)))

    if not ridge_pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(ridge_pts, dtype=np.float64)


def _extrude_polygon_mesh(
    ring_xy: np.ndarray,
    z_base: float,
    z_roof_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    interior_pts_xy: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a watertight, concave-safe triangulated 3D mesh (vertices, faces) for
    any simple building footprint (including L/U/T-shaped concave polygons)
    extruded from ``z_base`` up to ``z_roof_fn(x, y)``.

    When *interior_pts_xy* (e.g. exact 3D roof ridge/hip vertices) is supplied,
    those points are included in the roof Delaunay triangulation so pitched
    LOD2 roofs preserve crisp ridges and peaks.
    """
    from shapely.geometry import MultiPoint, Polygon
    from shapely.ops import triangulate

    if len(ring_xy) > 2 and np.allclose(ring_xy[0], ring_xy[-1]):
        ring_xy = ring_xy[:-1]
    m = len(ring_xy)
    if m < 3:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)

    poly = Polygon(ring_xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        ring_xy = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
        m = len(ring_xy)
        if m < 3:
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)

    # Constrained Delaunay triangulation of perimeter + interior ridge vertices (concave-safe!)
    if interior_pts_xy is not None and len(interior_pts_xy) > 0:
        tri_input = MultiPoint(np.vstack((ring_xy, interior_pts_xy)))
    else:
        tri_input = poly
    tris = [t for t in triangulate(tri_input) if poly.contains(t.representative_point())]

    # Vertex table: [0..m-1] base perimeter, [m..2m-1] roof perimeter, + any interior vertices
    roof_z_ring = np.maximum(z_roof_fn(ring_xy[:, 0], ring_xy[:, 1]), z_base + 1.0)
    verts_list: List[List[float]] = []
    for i in range(m):
        verts_list.append([float(ring_xy[i, 0]), float(ring_xy[i, 1]), float(z_base)])
    for i in range(m):
        verts_list.append([float(ring_xy[i, 0]), float(ring_xy[i, 1]), float(roof_z_ring[i])])

    # Map (round_x, round_y) -> (base_idx, roof_idx)
    coord_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for i in range(m):
        key = (int(round(ring_xy[i, 0] * 1000.0)), int(round(ring_xy[i, 1] * 1000.0)))
        coord_map[key] = (i, m + i)

    def _get_or_add(x: float, y: float) -> Tuple[int, int]:
        key = (int(round(x * 1000.0)), int(round(y * 1000.0)))
        if key in coord_map:
            return coord_map[key]
        rz = float(max(z_roof_fn(np.array([x]), np.array([y]))[0], z_base + 1.0))
        b_idx = len(verts_list)
        verts_list.append([x, y, float(z_base)])
        r_idx = len(verts_list)
        verts_list.append([x, y, rz])
        coord_map[key] = (b_idx, r_idx)
        return b_idx, r_idx

    faces: List[List[int]] = []
    # Side walls (2 triangles per perimeter edge)
    for i in range(m):
        j = (i + 1) % m
        faces.append([i, j, m + j])
        faces.append([i, m + j, m + i])

    # Roof & Base caps from interior triangles
    if tris:
        for tri in tris:
            tc = list(tri.exterior.coords)[:3]
            idxs = [_get_or_add(float(p[0]), float(p[1])) for p in tc]
            # Roof cap (CCW upward) & Base cap (CW downward)
            faces.append([idxs[0][1], idxs[1][1], idxs[2][1]])
            faces.append([idxs[2][0], idxs[1][0], idxs[0][0]])
    else:
        # Fallback fan for degenerate tiny triangles
        cx, cy = float(ring_xy[:, 0].mean()), float(ring_xy[:, 1].mean())
        cb_idx, cr_idx = _get_or_add(cx, cy)
        for i in range(m):
            j = (i + 1) % m
            faces.append([m + i, m + j, cr_idx])
            faces.append([j, i, cb_idx])

    return np.asarray(verts_list, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _write_obj(path: Path, meshes: List[Tuple[str, np.ndarray, np.ndarray]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    v_offset = 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("# LiDAR Workbench 3D Building Export\n")
        for name, verts, faces in meshes:
            if len(verts) == 0 or len(faces) == 0:
                continue
            f.write(f"o {name}\n")
            for v in verts:
                f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
            for tri in faces:
                f.write(f"f {tri[0] + v_offset} {tri[1] + v_offset} {tri[2] + v_offset}\n")
            v_offset += len(verts)
    return path


def _write_cityjson(path: Path, buildings_meta: List[dict], lod_tag: str, crs_epsg: Optional[int] = None) -> Path:
    """Write CityJSON 1.1 file with Solid/MultiSurface building geometries."""
    all_verts: List[List[float]] = []
    city_objects: Dict[str, Any] = {}
    for b in buildings_meta:
        verts = b["verts"]
        faces = b["faces"]
        if len(verts) == 0 or len(faces) == 0:
            continue
        v_off = len(all_verts)
        for v in verts:
            all_verts.append([round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)])
        boundaries = [[[int(tri[0] + v_off), int(tri[1] + v_off), int(tri[2] + v_off)]] for tri in faces]
        bid = f"building_{b['id']}"
        city_objects[bid] = {
            "type": "Building",
            "attributes": {
                "area_m2": b["area_m2"],
                "ground_z": b["ground_z"],
                "roof_z": b["roof_z"],
                "height_m": b["height_m"],
                "roof_type": b["roof_type"],
            },
            "geometry": [{
                "type": "MultiSurface",
                "lod": lod_tag,
                "boundaries": boundaries,
            }],
        }

    cj: Dict[str, Any] = {
        "type": "CityJSON",
        "version": "1.1",
        "metadata": {
            "referenceSystem": f"https://www.opengis.net/def/crs/EPSG/0/{int(crs_epsg)}" if crs_epsg else "",
        },
        "CityObjects": city_objects,
        "vertices": all_verts,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cj), encoding="utf-8")
    return path


def extract_buildings_and_lods(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    classifications: np.ndarray,
    out_dir: str | Path,
    cluster_eps: float = 1.5,
    min_pts: int = 40,
    min_area_m2: float = 12.0,
    build_lod1: bool = True,
    build_lod2: bool = True,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Extract building footprints (2D/2.5D GeoJSON) and 3D LOD1/LOD2 models (OBJ + CityJSON)
    from ASPRS Class 6 (Buildings) and Class 2 (Ground).
    """
    from shapely.geometry import MultiPoint

    if progress_callback:
        progress_callback("Clustering building points (ASPRS Class 6)…", 15.0)

    b_mask = (classifications == 6)
    if np.count_nonzero(b_mask) < min_pts:
        return {"count": 0, "files": []}

    g_mask = (classifications == 2)
    g_tree = None
    g_zs = None
    if np.count_nonzero(g_mask) >= 10:
        g_tree = cKDTree(np.column_stack((xs[g_mask], ys[g_mask])))
        g_zs = zs[g_mask]

    b_pts = np.column_stack((xs[b_mask], ys[b_mask], zs[b_mask]))
    labels = _cluster_points_radius(b_pts[:, :2], eps=cluster_eps, min_pts=min_pts)
    unique_ids = [l for l in np.unique(labels) if l >= 0]

    features: List[dict] = []
    lod1_meshes: List[Tuple[str, np.ndarray, np.ndarray]] = []
    lod2_meshes: List[Tuple[str, np.ndarray, np.ndarray]] = []
    lod1_cj: List[dict] = []
    lod2_cj: List[dict] = []

    b_counter = 0
    for idx, cid in enumerate(unique_ids):
        if progress_callback and idx % max(1, len(unique_ids) // 10) == 0:
            progress_callback(f"Reconstructing building {idx + 1}/{len(unique_ids)}…", 25.0 + 65.0 * (idx / max(1, len(unique_ids))))

        sub = b_pts[labels == cid]
        mp = MultiPoint(sub[:, :2])
        poly = mp.convex_hull.simplify(0.4, preserve_topology=True)
        if poly.is_empty or poly.geom_type != "Polygon" or poly.area < min_area_m2:
            continue

        ring = np.asarray(poly.exterior.coords, dtype=np.float64)
        roof_z = float(np.percentile(sub[:, 2], 85))
        eave_z = float(np.percentile(sub[:, 2], 25))
        if g_tree is not None and g_zs is not None:
            cx, cy = float(sub[:, 0].mean()), float(sub[:, 1].mean())
            _, nn = g_tree.query([cx, cy], k=min(10, len(g_zs)))
            ground_z = float(np.median(g_zs[nn]))
        else:
            ground_z = float(np.percentile(zs, 5))
        height_m = max(2.0, roof_z - ground_z)

        # Classify roof via RANSAC planes for LOD2
        planes = _fit_ransac_planes(sub, max_planes=2, dist_thresh=0.25) if build_lod2 else []
        if len(planes) >= 2:
            roof_type = "gable"
        elif len(planes) == 1 and planes[0][0][2] < 0.96:
            roof_type = "shed"
        else:
            roof_type = "flat"

        b_counter += 1
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[round(float(p[0]), 3), round(float(p[1]), 3), round(roof_z, 3)] for p in ring]],
            },
            "properties": {
                "building_id": b_counter,
                "area_m2": round(float(poly.area), 2),
                "ground_z": round(ground_z, 3),
                "eave_z": round(eave_z, 3),
                "roof_z": round(roof_z, 3),
                "height_m": round(height_m, 2),
                "roof_type": roof_type,
            },
        })

        if build_lod1:
            v1, f1 = _extrude_polygon_mesh(ring, ground_z, lambda x, y, rz=roof_z: np.full_like(x, rz))
            lod1_meshes.append((f"building_{b_counter}", v1, f1))
            lod1_cj.append({
                "id": b_counter, "verts": v1, "faces": f1,
                "area_m2": round(float(poly.area), 2), "ground_z": round(ground_z, 3),
                "roof_z": round(roof_z, 3), "height_m": round(height_m, 2), "roof_type": "flat",
            })

        if build_lod2:
            if planes:
                def _roof_fn(qx, qy, pl=planes, z_lo=eave_z, z_hi=float(sub[:, 2].max())):
                    # Evaluate each fitted plane z = -(nx*x + ny*y + d) / nz and take min (gable/hip envelope)
                    z_cands = []
                    for n_vec, d_val, _ in pl:
                        nz = max(float(n_vec[2]), 0.4)
                        z_cands.append(-(n_vec[0] * qx + n_vec[1] * qy + d_val) / nz)
                    z_out = np.minimum.reduce(z_cands) if len(z_cands) > 1 else z_cands[0]
                    return np.clip(z_out, z_lo - 0.5, z_hi + 0.5)
            else:
                def _roof_fn(qx, qy, rz=roof_z):
                    return np.full_like(qx, rz)

            v2, f2 = _extrude_polygon_mesh(ring, ground_z, _roof_fn)
            lod2_meshes.append((f"building_{b_counter}", v2, f2))
            lod2_cj.append({
                "id": b_counter, "verts": v2, "faces": f2,
                "area_m2": round(float(poly.area), 2), "ground_z": round(ground_z, 3),
                "roof_z": round(roof_z, 3), "height_m": round(height_m, 2), "roof_type": roof_type,
            })

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    files: List[str] = []
    gj_path = _write_geojson(out_path / "building_footprints.geojson", features, crs_epsg=crs_epsg)
    files.append(str(gj_path))

    res: Dict[str, Any] = {"count": b_counter, "footprints_geojson": str(gj_path)}
    if build_lod1 and lod1_meshes:
        o1 = _write_obj(out_path / "buildings_lod1.obj", lod1_meshes)
        c1 = _write_cityjson(out_path / "buildings_lod1.city.json", lod1_cj, "1.2", crs_epsg=crs_epsg)
        res["lod1_obj"] = str(o1)
        res["lod1_cityjson"] = str(c1)
        files.extend([str(o1), str(c1)])
    if build_lod2 and lod2_meshes:
        o2 = _write_obj(out_path / "buildings_lod2.obj", lod2_meshes)
        c2 = _write_cityjson(out_path / "buildings_lod2.city.json", lod2_cj, "2.2", crs_epsg=crs_epsg)
        res["lod2_obj"] = str(o2)
        res["lod2_cityjson"] = str(c2)
        files.extend([str(o2), str(c2)])

    res["files"] = files
    if progress_callback:
        progress_callback(f"Extracted {b_counter} building(s) with LOD1/LOD2 models.", 100.0)
    return res


# ═══════════════════════════════════════════════════════════════════════
# Tiled, Memory-Bounded Runners for Breaklines, Volume, Powerlines, Buildings
# ═══════════════════════════════════════════════════════════════════════

def _hessian_breakline_masks(
    grid_z: np.ndarray,
    res: float,
    curvature_percentile: float = 90.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    State-of-the-art multi-scale 2x2 Hessian eigenvalue analysis with 1D directional
    non-maximum suppression (Steger / Canny-style) and hysteresis thresholding.

    Returns ``(ridge_mask, valley_mask, slope_deg, z_filled)`` where:
      - ``ridge_mask``:  1-px continuous convex crests / top-of-slope breaklines (lambda1 < 0)
      - ``valley_mask``: 1-px continuous concave thalwegs / toe-of-slope breaklines (lambda1 > 0)
    """
    from scipy.ndimage import binary_erosion, binary_propagation, map_coordinates

    valid_g = np.isfinite(grid_z)
    ny, nx = grid_z.shape
    empty = np.zeros((ny, nx), dtype=bool)
    if np.count_nonzero(valid_g) < 36:
        return empty, empty, np.zeros((ny, nx), dtype=np.float64), np.zeros((ny, nx), dtype=np.float64)

    # NaN-safe fill for derivative evaluation; erode valid mask past 2.5*max_sigma to eliminate edge-cliff artifacts
    z_med = float(np.nanmedian(grid_z))
    z_filled = np.where(valid_g, grid_z, z_med)
    interior = binary_erosion(valid_g, iterations=6)
    if not np.any(interior):
        interior = binary_erosion(valid_g, iterations=2)
    if not np.any(interior):
        return empty, empty, np.zeros((ny, nx), dtype=np.float64), z_filled

    w_valid = valid_g.astype(np.float64)
    z_zero = np.where(valid_g, grid_z, 0.0)

    def _nan_safe_smooth(sig: float) -> np.ndarray:
        den = gaussian_filter(w_valid, sigma=sig)
        num = gaussian_filter(z_zero, sigma=sig)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(valid_g & (den > 1e-6), num / den, z_filled)

    gy0, gx0 = np.gradient(_nan_safe_smooth(0.7), res)
    slope_deg = np.rad2deg(np.arctan(np.hypot(gx0, gy0)))

    # Multi-scale scale-normalized Hessian: detects both sharp road/bank edges (sigma=1) and alpine ridges/valleys (sigma=2.2)
    best_mag = np.zeros((ny, nx), dtype=np.float64)
    best_sign = np.zeros((ny, nx), dtype=np.int8)   # -1 = ridge (convex), +1 = valley (concave)
    best_nx = np.zeros((ny, nx), dtype=np.float64)
    best_ny = np.zeros((ny, nx), dtype=np.float64)

    for sigma in (1.0, 2.2):
        zs = _nan_safe_smooth(sigma)
        zy, zx = np.gradient(zs, res)
        zxx = np.gradient(zx, res, axis=1)
        zyy = np.gradient(zy, res, axis=0)
        zxy = np.gradient(zx, res, axis=0)

        # Analytical eigenvalues of 2x2 symmetric Hessian [[zxx, zxy], [zxy, zyy]]
        tr = zxx + zyy
        diff = zxx - zyy
        disc = np.hypot(diff, 2.0 * zxy)
        l_plus = 0.5 * (tr + disc)
        l_minus = 0.5 * (tr - disc)

        # Dominant principal curvature lambda1 (largest magnitude) & minor lambda2
        use_plus = np.abs(l_plus) >= np.abs(l_minus)
        lam1 = np.where(use_plus, l_plus, l_minus)
        lam2 = np.where(use_plus, l_minus, l_plus)

        # Scale-normalized crease strength: suppress isotropic bumps (|lam2| ~ |lam1|), reward 1D creases
        anisotropy = np.clip(1.0 - np.abs(lam2) / (np.abs(lam1) + 1e-9), 0.15, 1.0)
        strength = (sigma ** 1.2) * np.abs(lam1) * anisotropy
        strength = np.where(interior, strength, 0.0)

        # Principal eigenvector (nx_v, ny_v) corresponding to lam1 (perpendicular to the breakline)
        theta = 0.5 * np.arctan2(2.0 * zxy, diff)
        ang = np.where(use_plus, theta, theta + 0.5 * math.pi)
        vx = np.cos(ang)
        vy = np.sin(ang)

        better = strength > best_mag
        best_mag = np.where(better, strength, best_mag)
        best_sign = np.where(better, np.where(lam1 < 0.0, -1, 1), best_sign)
        best_nx = np.where(better, vx, best_nx)
        best_ny = np.where(better, vy, best_ny)

    # Strict 1-pixel 1D Directional Non-Maximum Suppression (> on + side, >= on - side prevents 2-px ribbons!)
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    p_mag = map_coordinates(best_mag, [yy + best_ny, xx + best_nx], order=1, mode="nearest")
    m_mag = map_coordinates(best_mag, [yy - best_ny, xx - best_nx], order=1, mode="nearest")
    nms = interior & (best_mag > p_mag) & (best_mag >= m_mag) & (best_mag > 1e-4)

    # Hysteresis thresholding separately for ridges (-1) and valleys (+1)
    def _hysteresis(sign_val: int) -> np.ndarray:
        cand = nms & (best_sign == sign_val)
        vals = best_mag[cand]
        if len(vals) < 10:
            return np.zeros((ny, nx), dtype=bool)
        # Map UI percentile (e.g. 93%) onto NMS candidates so continuous ridges survive
        q_high = float(np.clip(curvature_percentile, 50.0, 99.5))
        # Since NMS already drops ~85% of pixels, scale threshold cleanly on interior magnitudes
        all_vals = best_mag[interior & (best_sign == sign_val)]
        high_th = max(float(np.percentile(all_vals, q_high)), 1e-4)
        low_th = high_th * 0.42
        strong = cand & (best_mag >= high_th)
        weak = cand & (best_mag >= low_th)
        if not np.any(strong):
            return np.zeros((ny, nx), dtype=bool)
        struct = np.ones((3, 3), dtype=bool)
        return binary_propagation(strong, structure=struct, mask=weak)

    ridge_mask = _hysteresis(-1)
    valley_mask = _hysteresis(+1)
    return ridge_mask, valley_mask, slope_deg, z_filled


def _trace_binary_polylines(
    mask: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
) -> List[np.ndarray]:
    """
    Junction-aware 8-connected graph tracer that converts a 1-pixel binary ridge/valley
    mask into clean, non-branching 2D polylines (splits cleanly at T/Y junctions).
    """
    ys, xs = np.where(mask)
    if len(xs) < 2:
        return []

    nodes = set(zip(ys.tolist(), xs.tolist()))
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for r, c in nodes:
        nbrs = [(r + dr, c + dc) for dr, dc in offsets if (r + dr, c + dc) in nodes]
        adj[(r, c)] = nbrs

    visited_edges: set = set()
    polylines: List[np.ndarray] = []

    def _edge_key(a, b):
        return (a, b) if a < b else (b, a)

    def _walk(start, nxt):
        chain = [start, nxt]
        visited_edges.add(_edge_key(start, nxt))
        prev, cur = start, nxt
        while len(adj[cur]) == 2:
            n0, n1 = adj[cur]
            cand = n1 if n0 == prev else n0
            ek = _edge_key(cur, cand)
            if ek in visited_edges:
                break
            visited_edges.add(ek)
            chain.append(cand)
            prev, cur = cur, cand
        return chain

    # 1. Start from all endpoints (deg == 1) and junctions (deg >= 3)
    special = [n for n, nbrs in adj.items() if len(nbrs) != 2]
    for s in special:
        for nb in adj[s]:
            if _edge_key(s, nb) not in visited_edges:
                chain = _walk(s, nb)
                if len(chain) >= 2:
                    arr = np.array([[xc[c], yc[r]] for r, c in chain], dtype=np.float64)
                    polylines.append(arr)

    # 2. Remaining closed loops (all deg == 2)
    for n, nbrs in adj.items():
        if len(nbrs) == 2:
            for nb in nbrs:
                if _edge_key(n, nb) not in visited_edges:
                    chain = _walk(n, nb)
                    if len(chain) >= 3:
                        arr = np.array([[xc[c], yc[r]] for r, c in chain], dtype=np.float64)
                        polylines.append(arr)

    return polylines


def _stitch_collinear_polylines(
    polylines: List[np.ndarray],
    max_gap_m: float = 2.5,
    max_angle_deg: float = 20.0,
    min_chain_len_m: float = 1.5,
) -> List[np.ndarray]:
    """
    Bridge small collinear breaks between 2D polylines of the same semantic type.
    Only stitches substantial chains (>= min_chain_len_m) whose endpoints are within
    *max_gap_m* AND whose outward tangents align tightly with both the bridge vector
    and each other (within *max_angle_deg*) — preventing hairpins or zig-zags.
    """
    if len(polylines) < 2:
        return polylines

    cos_thresh = math.cos(math.radians(max_angle_deg))
    chains: List[Optional[np.ndarray]] = []
    short_chains: List[np.ndarray] = []
    for p in polylines:
        arr = np.asarray(p, dtype=np.float64)
        if len(arr) < 2:
            continue
        diffs = np.diff(arr, axis=0)
        plen = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        if plen >= min_chain_len_m:
            chains.append(arr)
        else:
            short_chains.append(arr)

    if len(chains) < 2:
        return [c for c in chains if c is not None] + short_chains

    def _endpoint_tangent(arr: np.ndarray, at_end: bool) -> np.ndarray:
        """Unit outward tangent pointing away from the polyline at start (False) or end (True)."""
        k = min(4, len(arr) - 1)
        v = (arr[-1] - arr[-1 - k]) if at_end else (arr[0] - arr[k])
        n = float(math.hypot(v[0], v[1]))
        return v / n if n > 1e-9 else np.array([0.0, 0.0])

    merged_any = True
    while merged_any:
        merged_any = False
        ep_meta: List[Tuple[int, bool]] = []
        ep_xy: List[np.ndarray] = []
        for idx, ch in enumerate(chains):
            if ch is None or len(ch) < 2:
                continue
            ep_meta.append((idx, False))
            ep_xy.append(ch[0])
            ep_meta.append((idx, True))
            ep_xy.append(ch[-1])
        if len(ep_xy) < 2:
            break

        pts = np.asarray(ep_xy, dtype=np.float64)
        tree = cKDTree(pts)
        pairs = tree.query_pairs(r=max_gap_m, output_type="ndarray")
        if len(pairs) == 0:
            break

        cands: List[Tuple[float, int, bool, int, bool]] = []
        for a_i, b_i in pairs:
            ci, ei = ep_meta[int(a_i)]
            cj, ej = ep_meta[int(b_i)]
            if ci == cj:
                continue
            pa = pts[int(a_i)]
            pb = pts[int(b_i)]
            bridge = pb - pa
            dist = float(math.hypot(bridge[0], bridge[1]))
            ta = _endpoint_tangent(chains[ci], ei)
            tb = _endpoint_tangent(chains[cj], ej)
            # Mutual tangent alignment check (prevents hairpins even when dist ~ 0!)
            if float(np.dot(ta, -tb)) < cos_thresh:
                continue
            if dist < 1e-6:
                cands.append((0.0, ci, ei, cj, ej))
                continue
            b_unit = bridge / dist
            if float(np.dot(ta, b_unit)) >= cos_thresh and float(np.dot(tb, -b_unit)) >= cos_thresh:
                cands.append((dist, ci, ei, cj, ej))

        if not cands:
            break
        cands.sort(key=lambda t: t[0])

        used: set = set()
        for _, ci, ei, cj, ej in cands:
            if ci in used or cj in used or chains[ci] is None or chains[cj] is None:
                continue
            a_arr = chains[ci]
            b_arr = chains[cj]
            if not ei:
                a_arr = a_arr[::-1]
            if ej:
                b_arr = b_arr[::-1]
            chains[ci] = np.vstack((a_arr, b_arr))
            chains[cj] = None
            used.add(ci)
            used.add(cj)
            merged_any = True

    return [c for c in chains if c is not None and len(c) >= 2] + short_chains


def stream_merge_product_geojsons(
    product_dir: str | Path,
    pattern: str,
    merged_stem: str,
    crs_epsg: Optional[int] = None,
) -> Optional[Path]:
    """
    Stream-merge per-tile GeoJSON files in *product_dir* matching *pattern*
    into a single ``<merged_stem>.geojson`` (plus companion ``<merged_stem>.qml``
    if a tile QML exists) without ever holding all tiles in RAM at once.
    """
    import shutil

    pdir = Path(product_dir)
    if not pdir.is_dir():
        return None
    out_gj = pdir / f"{merged_stem}.geojson"
    tile_files = sorted(
        p for p in pdir.glob(pattern)
        if p.is_file() and p.name != out_gj.name
    )
    if not tile_files:
        return None

    first_feat = True
    n_written = 0
    with open(out_gj, "w", encoding="utf-8", buffering=4 * 1024 * 1024) as fout:
        fout.write('{"type":"FeatureCollection"')
        if crs_epsg:
            fout.write(f',"crs":{{"type":"name","properties":{{"name":"urn:ogc:def:crs:EPSG::{int(crs_epsg)}"}}}}')
        fout.write(',"features":[')
        for fp in tile_files:
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
                for feat in doc.get("features", []):
                    if not first_feat:
                        fout.write(",")
                    fout.write(json.dumps(feat, separators=(",", ":")))
                    first_feat = False
                    n_written += 1
            except Exception as exc:
                logger.warning("Skipping %s during stream-merge: %s", fp.name, exc)
        fout.write("]}\n")

    if n_written == 0:
        try:
            out_gj.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    # Copy first tile's companion QML style to <merged_stem>.qml so QGIS styles it automatically
    qml_cands = sorted(p for p in pdir.glob("*.qml") if p.name != f"{merged_stem}.qml")
    if qml_cands:
        try:
            shutil.copyfile(qml_cands[0], pdir / f"{merged_stem}.qml")
        except OSError:
            pass

    logger.info("Stream-merged %d feature(s) from %d tile(s) into %s", n_written, len(tile_files), out_gj)
    return out_gj


def _write_breaklines_qml(path: Path) -> Path:
    """Write companion QGIS (.qml) style for Ridge (red-orange) vs Valley (cyan) breaklines."""
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology">
  <renderer-v2 type="RuleRenderer" symbollevels="0" enableorderby="0">
    <rules key="{breakline-rules}">
      <rule filter="&quot;breakline_type&quot; = 'ridge'" key="{ridge}" symbol="0" label="Ridge / Crest"/>
      <rule filter="&quot;breakline_type&quot; = 'valley'" key="{valley}" symbol="1" label="Valley / Thalweg"/>
    </rules>
    <symbols>
      <symbol name="0" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="239,68,68,255"/>
            <Option name="line_width" type="QString" value="0.50"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="1" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="6,182,212,255"/>
            <Option name="line_width" type="QString" value="0.45"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qml, encoding="utf-8")
    return path


def _breaklines_tile_worker(args: tuple) -> Tuple[str, int, List[str]]:
    """
    Top-level picklable worker for true multi-process (GIL-free) breakline extraction.
    Each process handles one tile independently with bounded RAM.
    """
    from shapely.geometry import LineString

    (
        tid, las_paths, core_bbox, buf_bbox, master_origin,
        resolution, gap_limit, curvature_percentile, min_length,
        brk_dir_str, crs_epsg,
    ) = args

    xs_p, ys_p, zs_p = [], [], []
    for lp in las_paths:
        px, py, pz, _ = _load_points_in_bbox(Path(lp), buf_bbox, classes=(2,), fallback_all_if_sparse=10)
        if len(px) > 0:
            xs_p.append(px)
            ys_p.append(py)
            zs_p.append(pz)
    if not xs_p:
        return tid, 0, []

    xs = np.concatenate(xs_p)
    ys = np.concatenate(ys_p)
    zs = np.concatenate(zs_p)
    del xs_p, ys_p, zs_p
    if len(xs) < 30:
        return tid, 0, []

    grid_z, xc, yc, x0, y0 = _build_dtm_grid(
        xs, ys, zs,
        resolution=resolution,
        smooth_sigma=0.4,
        max_gap_m=gap_limit,
        grid_origin=master_origin,
        bounds=buf_bbox,
    )
    del xs, ys, zs
    res_actual = float(xc[1] - xc[0]) if len(xc) > 1 else resolution

    ridge_mask, valley_mask, slope_deg, z_filled = _hessian_breakline_masks(
        grid_z, res_actual, curvature_percentile=curvature_percentile
    )
    del grid_z

    features: List[dict] = []
    dxf_lines: List[Tuple[str, np.ndarray]] = []
    bid = 0

    for btype, bmask, dxf_layer, stroke_hex in (
        ("ridge", ridge_mask, "BREAKLINE_RIDGE", "#EF4444"),
        ("valley", valley_mask, "BREAKLINE_VALLEY", "#06B6D4"),
    ):
        raw_lines = _trace_binary_polylines(bmask, xc, yc)
        raw_lines = _stitch_collinear_polylines(
            raw_lines, max_gap_m=max(3.5, res_actual * 7.0), max_angle_deg=22.0, min_chain_len_m=1.5
        )
        for chain_xy in raw_lines:
            if len(chain_xy) < 2:
                continue
            if len(chain_xy) >= 4:
                sm = chain_xy.copy()
                sm[1:-1] = 0.25 * chain_xy[:-2] + 0.5 * chain_xy[1:-1] + 0.25 * chain_xy[2:]
                chain_xy = sm
            ls = LineString(chain_xy).simplify(res_actual * 0.65, preserve_topology=False)
            if ls.is_empty or len(ls.coords) < 2:
                continue
            simp_xy = np.asarray(ls.coords, dtype=np.float64)

            for piece in _clip_polyline_to_bbox(simp_xy, core_bbox):
                if len(piece) < 2:
                    continue
                diffs = np.diff(piece, axis=0)
                length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
                if length < min_length:
                    continue
                chain_z = _sample_grid_z(piece[:, 0], piece[:, 1], z_filled, x0, y0, res_actual)
                coords_3d = np.column_stack((piece[:, 0], piece[:, 1], chain_z))
                s_ix = np.clip(np.round((piece[:, 0] - x0) / res_actual - 0.5).astype(int), 0, slope_deg.shape[1] - 1)
                s_iy = np.clip(np.round((piece[:, 1] - y0) / res_actual - 0.5).astype(int), 0, slope_deg.shape[0] - 1)
                mean_slope = float(np.mean(slope_deg[s_iy, s_ix]))
                bid += 1
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in coords_3d],
                    },
                    "properties": {
                        "tile_id": tid,
                        "breakline_id": bid,
                        "breakline_type": btype,
                        "stroke": stroke_hex,
                        "length_m": round(length, 2),
                        "mean_slope_deg": round(mean_slope, 1),
                    },
                })
                dxf_lines.append((dxf_layer, coords_3d))

    if not features:
        return tid, 0, []

    brk_dir = Path(brk_dir_str)
    layer_colors = {"BREAKLINE_RIDGE": "#EF4444", "BREAKLINE_VALLEY": "#06B6D4"}
    gj_p = _write_geojson(brk_dir / f"{tid}_breaklines.geojson", features, crs_epsg=crs_epsg)
    dxf_p = _write_dxf_polylines(brk_dir / f"{tid}_breaklines.dxf", dxf_lines, layer_colors=layer_colors)
    qml_p = _write_breaklines_qml(brk_dir / f"{tid}_breaklines.qml")
    return tid, len(features), [str(gj_p), str(dxf_p), str(qml_p)]


def extract_breaklines_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    resolution: float = 0.5,
    curvature_percentile: float = 90.0,
    min_length: float = 4.0,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    workers: int = 0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    True multi-process (ProcessPoolExecutor, GIL-free), memory-bounded,
    state-of-the-art breakline extraction using multi-scale 2x2 Hessian
    eigenvalues, 1D directional NMS, hysteresis linking, junction-aware graph
    tracing, collinear gap-stitching, Douglas-Peucker simplification, and
    strict DXF R12 + QGIS QML output.
    """
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"count": 0, "tiles_exported": 0, "files": []}

    master_origin = (global_bbox[0], global_bbox[1])
    gap_limit = max(4.0, resolution * 4.0)
    # When tiles already carry >= 6 m overlap (>= 3 m per side), use the tile's own overlap band
    # so we don't re-read 8 neighbor LAS files over NAS per tile (5-8x faster I/O!).
    use_own_overlap = float(overlap_m) >= 6.0
    buf_m = (float(overlap_m) * 0.5) if use_own_overlap else max(6.0, gap_limit + resolution * 6.0)

    brk_dir = Path(out_dir) / "breaklines"
    brk_dir.mkdir(parents=True, exist_ok=True)

    max_workers = int(workers) if workers and workers > 0 else min(6, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, len(target_ids)))

    # Pre-build lightweight picklable job tuples
    job_args = []
    for tid in target_ids:
        las_p, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0 else raw_bbox
        )
        if use_own_overlap:
            buf_bbox = raw_bbox
            las_paths = [str(las_p)]
        else:
            buf_bbox = (core_bbox[0] - buf_m, core_bbox[1] - buf_m, core_bbox[2] + buf_m, core_bbox[3] + buf_m)
            las_paths = [
                str(n_path) for _, (n_path, n_bbox) in tile_index.items()
                if not (
                    n_bbox[2] < buf_bbox[0] or n_bbox[0] > buf_bbox[2]
                    or n_bbox[3] < buf_bbox[1] or n_bbox[1] > buf_bbox[3]
                )
            ]
        job_args.append((
            tid, las_paths, core_bbox, buf_bbox, master_origin,
            float(resolution), float(gap_limit), float(curvature_percentile), float(min_length),
            str(brk_dir), crs_epsg,
        ))

    written_files: List[str] = []
    total_lines = 0
    tiles_exported = 0
    n_targets = len(job_args)
    done = 0

    if progress_callback:
        progress_callback(f"Extracting Hessian breaklines for {n_targets} tile(s) ({max_workers} CPU processes)…", 2.0)

    if max_workers == 1:
        for arg in job_args:
            tid, n_lines, files = _breaklines_tile_worker(arg)
            done += 1
            if n_lines > 0:
                total_lines += n_lines
                tiles_exported += 1
                written_files.extend(files)
            if progress_callback:
                progress_callback(f"Breaklines tile {done}/{n_targets} ({tid})…", 2.0 + 96.0 * (done / max(1, n_targets)))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_breaklines_tile_worker, arg): arg[0] for arg in job_args}
            for fut in as_completed(futs):
                tid, n_lines, files = fut.result()
                done += 1
                if n_lines > 0:
                    total_lines += n_lines
                    tiles_exported += 1
                    written_files.extend(files)
                if progress_callback:
                    progress_callback(
                        f"Breaklines tile {done}/{n_targets} ({tid})…",
                        2.0 + 96.0 * (done / max(1, n_targets)),
                    )

    if progress_callback:
        progress_callback(f"Extracted {total_lines} breakline(s) across {tiles_exported} tile(s).", 100.0)
    return {
        "count": total_lines,
        "tiles_exported": tiles_exported,
        "output_dir": str(brk_dir),
        "files": written_files,
    }


def calculate_volume_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    resolution: float = 0.5,
    ref_z: Optional[float] = None,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Memory-bounded, tile-by-tile Cut/Fill volume calculation.
    Evaluates strictly inside each tile's non-overlapping core bbox so overlap
    bands are never double-counted, and writes combined + per-tile reports.
    """
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"cut_volume_m3": 0.0, "fill_volume_m3": 0.0, "net_volume_m3": 0.0, "area_m2": 0.0, "files": []}

    master_origin = (global_bbox[0], global_bbox[1])
    gap_limit = max(3.0, resolution * 3.0)

    # If auto-plane mode, stream a lightweight subsample of border points across tiles to fit global base plane
    plane_coeff = None
    gx0, gy0 = master_origin
    if ref_z is None:
        bx_list, by_list, bz_list = [], [], []
        for idx, tid in enumerate(target_ids):
            if progress_callback:
                progress_callback(f"Fitting base plane ({idx + 1}/{len(target_ids)})…", 2.0 + 18.0 * (idx / max(1, len(target_ids))))
            las_p, raw_bbox = tile_index[tid]
            core_bbox = (
                compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
                if overlap_m > 0.0 else raw_bbox
            )
            xs, ys, zs, _ = _load_points_in_bbox(las_p, core_bbox, classes=(2,), fallback_all_if_sparse=10)
            if len(xs) == 0:
                continue
            step = max(1, len(xs) // 500)
            bx_list.append(xs[::step] - gx0)
            by_list.append(ys[::step] - gy0)
            bz_list.append(zs[::step])
        if bx_list:
            A = np.column_stack((np.concatenate(bx_list), np.concatenate(by_list), np.ones(sum(len(a) for a in bx_list))))
            plane_coeff, _, _, _ = np.linalg.lstsq(A, np.concatenate(bz_list), rcond=None)
        ref_mode = "Auto-fitted global base plane"
    else:
        ref_mode = f"Constant plane Z = {float(ref_z):.3f} m"

    total_cut = 0.0
    total_fill = 0.0
    total_area = 0.0
    min_dz = float("inf")
    max_dz = float("-inf")
    sum_dz = 0.0
    total_cells = 0
    tile_rows: List[dict] = []

    for idx, tid in enumerate(target_ids):
        if progress_callback:
            progress_callback(
                f"Volume tile {idx + 1}/{len(target_ids)} ({tid})…",
                20.0 + 76.0 * (idx / max(1, len(target_ids))),
            )
        las_p, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0 else raw_bbox
        )
        xs, ys, zs, _ = _load_points_in_bbox(las_p, core_bbox, classes=(2,), fallback_all_if_sparse=10)
        if len(xs) < 4:
            continue

        grid_z, xc, yc, _, _ = _build_dtm_grid(
            xs, ys, zs,
            resolution=resolution,
            smooth_sigma=0.0,
            max_gap_m=gap_limit,
            grid_origin=master_origin,
            bounds=core_bbox,
        )
        del xs, ys, zs
        res_actual = float(xc[1] - xc[0]) if len(xc) > 1 else resolution
        cell_area = res_actual * res_actual

        gx, gy = np.meshgrid(xc, yc)
        in_core = (
            np.isfinite(grid_z)
            & (gx >= core_bbox[0]) & (gx < core_bbox[2])
            & (gy >= core_bbox[1]) & (gy < core_bbox[3])
        )
        if not np.any(in_core):
            continue

        if ref_z is not None:
            ref_surf = float(ref_z)
            dz = grid_z[in_core] - ref_surf
        elif plane_coeff is not None:
            ref_surf = plane_coeff[0] * (gx[in_core] - gx0) + plane_coeff[1] * (gy[in_core] - gy0) + plane_coeff[2]
            dz = grid_z[in_core] - ref_surf
        else:
            dz = grid_z[in_core] - float(np.nanmedian(grid_z[in_core]))

        t_cut = float(np.sum(dz[dz > 0.0]) * cell_area)
        t_fill = float(np.sum(-dz[dz < 0.0]) * cell_area)
        t_area = float(len(dz) * cell_area)
        total_cut += t_cut
        total_fill += t_fill
        total_area += t_area
        min_dz = min(min_dz, float(dz.min()))
        max_dz = max(max_dz, float(dz.max()))
        sum_dz += float(dz.sum())
        total_cells += len(dz)
        tile_rows.append({
            "tile_id": tid,
            "area_m2": round(t_area, 2),
            "cut_m3": round(t_cut, 3),
            "fill_m3": round(t_fill, 3),
            "net_m3": round(t_cut - t_fill, 3),
        })

    vol_dir = Path(out_dir) / "volume"
    vol_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "reference_mode": ref_mode,
        "resolution_m": round(float(resolution), 3),
        "tiles_processed": len(tile_rows),
        "area_m2": round(total_area, 2),
        "cut_volume_m3": round(total_cut, 3),
        "fill_volume_m3": round(total_fill, 3),
        "net_volume_m3": round(total_cut - total_fill, 3),
        "min_dz_m": round(min_dz, 3) if total_cells else 0.0,
        "max_dz_m": round(max_dz, 3) if total_cells else 0.0,
        "mean_dz_m": round(sum_dz / total_cells, 3) if total_cells else 0.0,
        "per_tile": tile_rows,
    }
    json_path = vol_dir / "volume_report.json"
    csv_path = vol_dir / "volume_report.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tile_id", "area_m2", "cut_m3", "fill_m3", "net_m3"])
        for row in tile_rows:
            w.writerow([row["tile_id"], row["area_m2"], row["cut_m3"], row["fill_m3"], row["net_m3"]])
        w.writerow(["TOTAL", report["area_m2"], report["cut_volume_m3"], report["fill_volume_m3"], report["net_volume_m3"]])

    if progress_callback:
        progress_callback(f"Volume ({len(tile_rows)} tiles): Cut={total_cut:.1f} m³, Fill={total_fill:.1f} m³", 100.0)
    report["json"] = str(json_path)
    report["csv"] = str(csv_path)
    report["files"] = [str(json_path), str(csv_path)]
    return report


def _write_powerlines_qml(path: Path) -> Path:
    """Write companion QGIS (.qml) style for Powerlines (Conductor yellow, Guard cyan)."""
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology">
  <renderer-v2 type="RuleRenderer" symbollevels="0" enableorderby="0">
    <rules key="{powerline-rules}">
      <rule filter="&quot;wire_type&quot; = 'conductor'" key="{cond}" symbol="0" label="Conductor (Class 14)"/>
      <rule filter="&quot;wire_type&quot; = 'guard_wire'" key="{guard}" symbol="1" label="Guard Wire (Class 13)"/>
    </rules>
    <symbols>
      <symbol name="0" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="250,204,21,255"/>
            <Option name="line_width" type="QString" value="0.55"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="1" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="56,189,248,255"/>
            <Option name="line_width" type="QString" value="0.35"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qml, encoding="utf-8")
    return path


def extract_powerlines_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    wire_cluster_eps: float = 2.5,
    pole_cluster_eps: float = 3.0,
    min_wire_pts: int = 15,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    workers: int = 0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Parallel, memory-bounded, state-of-the-art powerline & pole extraction:
      - Includes Class 14 (Conductor), Class 13 (Guard/Shield Wire), and Class 15 (Poles/Towers)
      - Pole-aware span splitting (fits true per-span catenaries between consecutive towers)
      - Cross-sectional sub-wire separation (separates parallel 3-phase conductors individually)
      - Strict DXF R12 (colored layers + 3D vertical pole masts) + GeoJSON + CSV + QGIS QML
    """
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"spans": 0, "poles": 0, "tiles_exported": 0, "files": []}

    buf_m = max(18.0, float(overlap_m), wire_cluster_eps * 5.0)
    pw_dir = Path(out_dir) / "powerlines"
    pw_dir.mkdir(parents=True, exist_ok=True)
    layer_colors = {
        "POWERLINE_CONDUCTOR": "#FACC15",
        "POWERLINE_GUARD": "#38BDF8",
        "POWERLINE_POLE": "#F97316",
    }

    max_workers = int(workers) if workers and workers > 0 else min(6, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, len(target_ids)))

    def _fit_and_emit_wire(
        sub: np.ndarray,
        tid: str,
        wire_type: str,
        dxf_layer: str,
        stroke_hex: str,
        core_bbox: Tuple[float, float, float, float],
        features: List[dict],
        dxf_lines: List[Tuple[str, np.ndarray]],
        rows: List[dict],
        span_counter: List[int],
    ) -> None:
        if len(sub) < min_wire_pts:
            return
        xy = sub[:, :2]
        mean_xy = xy.mean(axis=0)
        _, _, vt = np.linalg.svd(xy - mean_xy, full_matrices=False)
        axis_dir = vt[0]
        s_vals = (xy - mean_xy) @ axis_dir
        s_min, s_max = float(s_vals.min()), float(s_vals.max())
        span_len = s_max - s_min
        if span_len < 3.0:
            return

        s_sample = np.linspace(s_min, s_max, max(12, int(span_len / 2.0)))
        z_vals = sub[:, 2]
        fit_type = "catenary"
        try:
            p0 = [max(span_len * 2.0, 50.0), 0.5 * (s_min + s_max), float(z_vals.min()) - max(span_len * 2.0, 50.0)]
            popt, _ = curve_fit(
                _catenary, s_vals, z_vals, p0=p0,
                bounds=([5.0, s_min - span_len, -1e6], [1e5, s_max + span_len, 1e6]),
                maxfev=2000,
            )
            z_sample = _catenary(s_sample, *popt)
            z_pred = _catenary(s_vals, *popt)
        except Exception:
            fit_type = "parabola"
            poly = np.polyfit(s_vals, z_vals, deg=2)
            z_sample = np.polyval(poly, s_sample)
            z_pred = np.polyval(poly, s_vals)

        rmse = float(np.sqrt(np.mean((z_vals - z_pred) ** 2)))
        xy_sample = mean_xy + np.outer(s_sample, axis_dir)
        for piece in _clip_polyline_to_bbox(xy_sample, core_bbox):
            if len(piece) < 2:
                continue
            s_piece = (piece - mean_xy) @ axis_dir
            z_piece = np.interp(s_piece, s_sample, z_sample)
            p_len = float(np.sum(np.hypot(np.diff(piece[:, 0]), np.diff(piece[:, 1]))))
            if p_len < 2.0:
                continue
            chord_z = np.linspace(float(z_piece[0]), float(z_piece[-1]), len(z_piece))
            max_sag = float(np.max(chord_z - z_piece))
            coords_3d = np.column_stack((piece[:, 0], piece[:, 1], z_piece))
            span_counter[0] += 1
            sid = span_counter[0]
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in coords_3d],
                },
                "properties": {
                    "tile_id": tid, "feature_type": "powerline", "wire_type": wire_type,
                    "stroke": stroke_hex, "span_id": sid, "fit_model": fit_type,
                    "length_m": round(p_len, 2), "max_sag_m": round(max(0.0, max_sag), 3),
                    "fit_rmse_m": round(rmse, 3), "min_z": round(float(z_piece.min()), 3),
                    "max_z": round(float(z_piece.max()), 3),
                },
            })
            dxf_lines.append((dxf_layer, coords_3d))
            rows.append({
                "tile_id": tid, "span_id": sid, "wire_type": wire_type, "fit_model": fit_type,
                "length_m": round(p_len, 2), "max_sag_m": round(max(0.0, max_sag), 3),
                "fit_rmse_m": round(rmse, 3), "min_z": round(float(z_piece.min()), 3),
                "max_z": round(float(z_piece.max()), 3),
            })

    def _process_one_tile(tid: str) -> Tuple[str, int, int, List[str]]:
        _, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0 else raw_bbox
        )
        buf_bbox = (core_bbox[0] - buf_m, core_bbox[1] - buf_m, core_bbox[2] + buf_m, core_bbox[3] + buf_m)
        xs, ys, zs, cls = _gather_buffered_tile_points(tile_index, buf_bbox, classes=(13, 14, 15))
        if len(xs) < 5:
            return tid, 0, 0, []

        features: List[dict] = []
        dxf_lines: List[Tuple[str, np.ndarray]] = []
        rows: List[dict] = []

        # 1. Poles / Towers (Class 15) — detect all in buffer for span splitting, emit only those in core
        pole_xy_all: List[Tuple[float, float]] = []
        pole_mask = (cls == 15)
        pole_count = 0
        if np.count_nonzero(pole_mask) >= 5:
            p_pts = np.column_stack((xs[pole_mask], ys[pole_mask], zs[pole_mask]))
            p_labels = _cluster_points_radius(p_pts[:, :2], eps=pole_cluster_eps, min_pts=5)
            for pid in [l for l in np.unique(p_labels) if l >= 0]:
                sub = p_pts[p_labels == pid]
                cx, cy = float(sub[:, 0].mean()), float(sub[:, 1].mean())
                pole_xy_all.append((cx, cy))
                if not (core_bbox[0] <= cx < core_bbox[2] and core_bbox[1] <= cy < core_bbox[3]):
                    continue
                z_base, z_top = float(sub[:, 2].min()), float(sub[:, 2].max())
                pole_count += 1
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(cx, 3), round(cy, 3), round(z_top, 3)]},
                    "properties": {
                        "tile_id": tid, "feature_type": "pole", "pole_id": pole_count,
                        "z_base": round(z_base, 3), "z_top": round(z_top, 3), "height_m": round(z_top - z_base, 2),
                    },
                })
                # Vertical 3D pole mast polyline in DXF
                dxf_lines.append(("POWERLINE_POLE", np.array([[cx, cy, z_base], [cx, cy, z_top]], dtype=np.float64)))

        pole_xy_arr = np.asarray(pole_xy_all, dtype=np.float64) if pole_xy_all else np.empty((0, 2))

        # 2. Wires: Class 14 (Conductor) and Class 13 (Guard Wire)
        span_counter = [0]
        for cls_code, wtype, dxf_layer, stroke_hex in (
            (14, "conductor", "POWERLINE_CONDUCTOR", "#FACC15"),
            (13, "guard_wire", "POWERLINE_GUARD", "#38BDF8"),
        ):
            wmask = (cls == cls_code)
            if np.count_nonzero(wmask) < min_wire_pts:
                continue
            w_pts = np.column_stack((xs[wmask], ys[wmask], zs[wmask]))
            w_labels = _cluster_points_radius(w_pts, eps=wire_cluster_eps, min_pts=min_wire_pts)
            for wid in [l for l in np.unique(w_labels) if l >= 0]:
                corridor = w_pts[w_labels == wid]
                xy = corridor[:, :2]
                mean_xy = xy.mean(axis=0)
                _, _, vt = np.linalg.svd(xy - mean_xy, full_matrices=False)
                axis_dir = vt[0]
                perp_dir = np.array([-axis_dir[1], axis_dir[0]])
                s_all = (xy - mean_xy) @ axis_dir
                u_all = (xy - mean_xy) @ perp_dir

                # Pole-aware span splitting along s_all
                split_s: List[float] = [float(s_all.min()) - 0.1]
                if len(pole_xy_arr) > 0:
                    p_rel = pole_xy_arr - mean_xy
                    p_s = p_rel @ axis_dir
                    p_u = np.abs(p_rel @ perp_dir)
                    near = (p_u <= max(8.0, float(np.max(np.abs(u_all))) + 3.0)) & (p_s > s_all.min() + 4.0) & (p_s < s_all.max() - 4.0)
                    for ps_val in sorted(p_s[near].tolist()):
                        if ps_val - split_s[-1] > 4.0:
                            split_s.append(ps_val)
                split_s.append(float(s_all.max()) + 0.1)

                for si in range(len(split_s) - 1):
                    smask = (s_all >= split_s[si]) & (s_all <= split_s[si + 1])
                    span_pts = corridor[smask]
                    if len(span_pts) < min_wire_pts:
                        continue
                    # Cross-sectional sub-wire separation: cluster in (perp_xy, z_detrended) to isolate parallel phases!
                    sp_xy = span_pts[:, :2]
                    sp_s = (sp_xy - mean_xy) @ axis_dir
                    sp_u = (sp_xy - mean_xy) @ perp_dir
                    # Detrend parabolic sag so all points on the same wire share a tight z-residual
                    if len(span_pts) >= 6:
                        p_z = np.polyfit(sp_s, span_pts[:, 2], deg=min(2, len(span_pts) - 1))
                        z_res = span_pts[:, 2] - np.polyval(p_z, sp_s)
                    else:
                        z_res = span_pts[:, 2] - float(span_pts[:, 2].mean())
                    cross_2d = np.column_stack((sp_u, z_res))
                    sub_labels = _cluster_points_radius(cross_2d, eps=0.75, min_pts=min_wire_pts)
                    sub_ids = [l for l in np.unique(sub_labels) if l >= 0]
                    if not sub_ids:
                        _fit_and_emit_wire(span_pts, tid, wtype, dxf_layer, stroke_hex, core_bbox, features, dxf_lines, rows, span_counter)
                    else:
                        for sub_id in sub_ids:
                            _fit_and_emit_wire(
                                span_pts[sub_labels == sub_id], tid, wtype, dxf_layer, stroke_hex,
                                core_bbox, features, dxf_lines, rows, span_counter,
                            )

        if not features:
            return tid, 0, 0, []

        gj_p = _write_geojson(pw_dir / f"{tid}_powerlines.geojson", features, crs_epsg=crs_epsg)
        dxf_p = _write_dxf_polylines(pw_dir / f"{tid}_powerlines.dxf", dxf_lines, layer_colors=layer_colors)
        qml_p = _write_powerlines_qml(pw_dir / f"{tid}_powerlines.qml")
        csv_p = pw_dir / f"{tid}_powerlines_report.csv"
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["tile_id", "span_id", "wire_type", "fit_model", "length_m", "max_sag_m", "fit_rmse_m", "min_z", "max_z"])
            w.writeheader()
            w.writerows(rows)
        return tid, span_counter[0], pole_count, [str(gj_p), str(dxf_p), str(qml_p), str(csv_p)]

    written_files: List[str] = []
    total_spans = 0
    total_poles = 0
    tiles_exported = 0
    done = 0
    n_targets = len(target_ids)

    if progress_callback:
        progress_callback(f"Extracting powerlines for {n_targets} tile(s) ({max_workers} workers)…", 2.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_tile, tid): tid for tid in target_ids}
        for fut in as_completed(futs):
            tid, n_sp, n_po, files = fut.result()
            done += 1
            if files:
                total_spans += n_sp
                total_poles += n_po
                tiles_exported += 1
                written_files.extend(files)
            if progress_callback:
                progress_callback(
                    f"Powerlines tile {done}/{n_targets} ({tid})…",
                    2.0 + 96.0 * (done / max(1, n_targets)),
                )

    if progress_callback:
        progress_callback(f"Extracted {total_spans} span(s) & {total_poles} pole(s) across {tiles_exported} tile(s).", 100.0)
    return {
        "spans": total_spans,
        "poles": total_poles,
        "tiles_exported": tiles_exported,
        "output_dir": str(pw_dir),
        "files": written_files,
    }


def _write_buildings_qml(path: Path) -> Path:
    """Write companion QGIS (.qml) style for building footprints colored by roof type."""
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology">
  <renderer-v2 type="RuleRenderer" symbollevels="0" enableorderby="0">
    <rules key="{bld-rules}">
      <rule filter="&quot;roof_type&quot; = 'gable'" key="{gable}" symbol="0" label="Gable Roof"/>
      <rule filter="&quot;roof_type&quot; = 'hipped'" key="{hipped}" symbol="1" label="Hipped / Complex Roof"/>
      <rule filter="&quot;roof_type&quot; = 'shed'" key="{shed}" symbol="2" label="Shed Roof"/>
      <rule filter="ELSE" key="{flat}" symbol="3" label="Flat Roof"/>
    </rules>
    <symbols>
      <symbol name="0" type="fill" alpha="0.75">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="239,68,68,180"/>
            <Option name="outline_color" type="QString" value="153,27,27,255"/>
            <Option name="outline_width" type="QString" value="0.35"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="1" type="fill" alpha="0.75">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="249,115,22,180"/>
            <Option name="outline_color" type="QString" value="154,52,18,255"/>
            <Option name="outline_width" type="QString" value="0.35"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="2" type="fill" alpha="0.75">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="234,179,8,180"/>
            <Option name="outline_color" type="QString" value="133,77,14,255"/>
            <Option name="outline_width" type="QString" value="0.35"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="3" type="fill" alpha="0.75">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="148,163,184,180"/>
            <Option name="outline_color" type="QString" value="51,65,85,255"/>
            <Option name="outline_width" type="QString" value="0.35"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qml, encoding="utf-8")
    return path


def extract_buildings_and_lods_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    cluster_eps: float = 1.5,
    min_pts: int = 40,
    min_area_m2: float = 12.0,
    build_lod1: bool = True,
    build_lod2: bool = True,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    workers: int = 0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Parallel, memory-bounded, state-of-the-art building footprint & LOD1/LOD2 extraction:
      - Concave-hull footprints (preserves L/U/T-shaped buildings & courtyards)
      - Dominant-axis orthogonal wall regularization (CAD-clean corners)
      - Concave-safe constrained Delaunay 3D extrusion (watertight meshes)
      - Multi-plane RANSAC (up to 4 planes) for gable/hipped/shed/flat LOD2 roofs
      - Unique centroid assignment across tile cores (zero duplicates, zero sliced buildings)
    """
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"count": 0, "tiles_exported": 0, "files": []}

    buf_m = max(20.0, float(overlap_m), cluster_eps * 6.0)
    bld_dir = Path(out_dir) / "buildings"
    bld_dir.mkdir(parents=True, exist_ok=True)

    max_workers = int(workers) if workers and workers > 0 else min(6, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, len(target_ids)))

    def _process_one_tile(tid: str) -> Tuple[str, int, List[str]]:
        _, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0 else raw_bbox
        )
        buf_bbox = (core_bbox[0] - buf_m, core_bbox[1] - buf_m, core_bbox[2] + buf_m, core_bbox[3] + buf_m)
        xs, ys, zs, cls = _gather_buffered_tile_points(tile_index, buf_bbox, classes=(2, 6))
        b_mask = (cls == 6)
        if np.count_nonzero(b_mask) < min_pts:
            return tid, 0, []

        g_mask = (cls == 2)
        g_tree = cKDTree(np.column_stack((xs[g_mask], ys[g_mask]))) if np.count_nonzero(g_mask) >= 10 else None
        g_zs = zs[g_mask] if g_tree is not None else None

        b_pts = np.column_stack((xs[b_mask], ys[b_mask], zs[b_mask]))

        # 1. Strip low ground-bleed Class-6 points (HAG < 2.0 m) so driveways/courtyards
        #    cannot bridge adjacent houses together and ground bleed isn't turned into buildings.
        if g_tree is not None and g_zs is not None:
            _, g_nn = g_tree.query(b_pts[:, :2], k=1)
            hag = b_pts[:, 2] - g_zs[g_nn]
            b_pts = b_pts[hag >= 2.0]
            if len(b_pts) < min_pts:
                return tid, 0, []

        # 2. Tight 0.45 m occupancy-grid clustering WITHOUT any outward dilation:
        #    binary_fill_holes fills interior roof holes without EVER bridging adjacent houses!
        from scipy.ndimage import binary_fill_holes, label as nd_label
        cell = 0.45
        bx0, by0 = float(b_pts[:, 0].min()), float(b_pts[:, 1].min())
        gnx = max(2, int(math.ceil((float(b_pts[:, 0].max()) - bx0) / cell)) + 2)
        gny = max(2, int(math.ceil((float(b_pts[:, 1].max()) - by0) / cell)) + 2)
        bix = np.clip(np.floor((b_pts[:, 0] - bx0) / cell).astype(np.int64), 0, gnx - 1)
        biy = np.clip(np.floor((b_pts[:, 1] - by0) / cell).astype(np.int64), 0, gny - 1)
        occ = np.zeros((gny, gnx), dtype=bool)
        occ[biy, bix] = True
        occ_clean = binary_fill_holes(occ)
        # Strict 4-connectivity prevents diagonal corner-touching houses from merging
        comp_grid, _ = nd_label(occ_clean)
        raw_labels = comp_grid[biy, bix]
        comp_cnts = np.bincount(raw_labels)
        unique_ids = [int(cid) for cid in range(1, len(comp_cnts)) if comp_cnts[cid] >= min_pts]
        labels = raw_labels

        features: List[dict] = []
        lod1_meshes: List[Tuple[str, np.ndarray, np.ndarray]] = []
        lod2_meshes: List[Tuple[str, np.ndarray, np.ndarray]] = []
        lod1_cj: List[dict] = []
        lod2_cj: List[dict] = []
        b_counter = 0

        for cid in unique_ids:
            sub = b_pts[labels == cid]
            cx, cy = float(sub[:, 0].mean()), float(sub[:, 1].mean())
            if not (core_bbox[0] <= cx < core_bbox[2] and core_bbox[1] <= cy < core_bbox[3]):
                continue
            poly = _regularize_building_polygon(sub[:, :2], min_area_m2=min_area_m2)
            if poly is None or poly.is_empty or poly.area < min_area_m2:
                continue

            # 3. Reject thin roof-less walls / retaining walls (minimum footprint width < 2.2 m)
            mrr = poly.minimum_rotated_rectangle
            mc = np.asarray(mrr.exterior.coords, dtype=np.float64)
            if len(mc) >= 4:
                e1 = float(np.hypot(mc[1, 0] - mc[0, 0], mc[1, 1] - mc[0, 1]))
                e2 = float(np.hypot(mc[2, 0] - mc[1, 0], mc[2, 1] - mc[1, 1]))
                if min(e1, e2) < 2.2:
                    continue

            ring = np.asarray(poly.exterior.coords, dtype=np.float64)
            roof_z = float(np.percentile(sub[:, 2], 85))
            eave_z = float(np.percentile(sub[:, 2], 25))
            if g_tree is not None and g_zs is not None:
                _, nn = g_tree.query([cx, cy], k=min(10, len(g_zs)))
                ground_z = float(np.median(g_zs[nn]))
            else:
                ground_z = float(np.percentile(zs, 5))
            height_m = max(2.0, roof_z - ground_z)

            # Fit up to 4 RANSAC roof planes for gable / hipped / complex LOD2 roofs
            planes = _fit_ransac_planes(sub, max_planes=4, dist_thresh=0.25) if build_lod2 else []
            sloped_planes = [p for p in planes if p[0][2] < 0.97]
            if len(sloped_planes) >= 3:
                roof_type = "hipped"
            elif len(sloped_planes) == 2:
                roof_type = "gable"
            elif len(sloped_planes) == 1:
                roof_type = "shed"
            else:
                roof_type = "flat"

            b_counter += 1
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[round(float(p[0]), 3), round(float(p[1]), 3), round(roof_z, 3)] for p in ring]],
                },
                "properties": {
                    "tile_id": tid, "building_id": b_counter,
                    "area_m2": round(float(poly.area), 2), "ground_z": round(ground_z, 3),
                    "eave_z": round(eave_z, 3), "roof_z": round(roof_z, 3),
                    "height_m": round(height_m, 2), "roof_type": roof_type,
                    "roof_planes": len(planes),
                },
            })

            if build_lod1:
                v1, f1 = _extrude_polygon_mesh(ring, ground_z, lambda x, y, rz=roof_z: np.full_like(x, rz))
                lod1_meshes.append((f"{tid}_building_{b_counter}", v1, f1))
                lod1_cj.append({
                    "id": b_counter, "verts": v1, "faces": f1,
                    "area_m2": round(float(poly.area), 2), "ground_z": round(ground_z, 3),
                    "roof_z": round(roof_z, 3), "height_m": round(height_m, 2), "roof_type": "flat",
                })
            if build_lod2:
                ridge_pts = _compute_roof_ridge_points(poly, planes) if len(planes) >= 2 else None
                if planes:
                    def _roof_fn(qx, qy, pl=planes, z_lo=eave_z, z_hi=float(sub[:, 2].max())):
                        z_cands = [-(n_vec[0] * qx + n_vec[1] * qy + d_val) / max(float(n_vec[2]), 0.4) for n_vec, d_val, _ in pl]
                        z_out = np.minimum.reduce(z_cands) if len(z_cands) > 1 else z_cands[0]
                        return np.clip(z_out, z_lo - 0.5, z_hi + 0.5)
                else:
                    def _roof_fn(qx, qy, rz=roof_z):
                        return np.full_like(qx, rz)
                v2, f2 = _extrude_polygon_mesh(ring, ground_z, _roof_fn, interior_pts_xy=ridge_pts)
                lod2_meshes.append((f"{tid}_building_{b_counter}", v2, f2))
                lod2_cj.append({
                    "id": b_counter, "verts": v2, "faces": f2,
                    "area_m2": round(float(poly.area), 2), "ground_z": round(ground_z, 3),
                    "roof_z": round(roof_z, 3), "height_m": round(height_m, 2), "roof_type": roof_type,
                })

        if not features:
            return tid, 0, []

        t_files: List[str] = []
        t_files.append(str(_write_geojson(bld_dir / f"{tid}_building_footprints.geojson", features, crs_epsg=crs_epsg)))
        t_files.append(str(_write_buildings_qml(bld_dir / f"{tid}_building_footprints.qml")))
        if build_lod1 and lod1_meshes:
            t_files.append(str(_write_obj(bld_dir / f"{tid}_buildings_lod1.obj", lod1_meshes)))
            t_files.append(str(_write_cityjson(bld_dir / f"{tid}_buildings_lod1.city.json", lod1_cj, "1.2", crs_epsg=crs_epsg)))
        if build_lod2 and lod2_meshes:
            t_files.append(str(_write_obj(bld_dir / f"{tid}_buildings_lod2.obj", lod2_meshes)))
            t_files.append(str(_write_cityjson(bld_dir / f"{tid}_buildings_lod2.city.json", lod2_cj, "2.2", crs_epsg=crs_epsg)))
        return tid, b_counter, t_files

    written_files: List[str] = []
    total_buildings = 0
    tiles_exported = 0
    done = 0
    n_targets = len(target_ids)

    if progress_callback:
        progress_callback(f"Extracting buildings & LODs for {n_targets} tile(s) ({max_workers} workers)…", 2.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_tile, tid): tid for tid in target_ids}
        for fut in as_completed(futs):
            tid, n_b, files = fut.result()
            done += 1
            if files:
                total_buildings += n_b
                tiles_exported += 1
                written_files.extend(files)
            if progress_callback:
                progress_callback(
                    f"Buildings tile {done}/{n_targets} ({tid})…",
                    2.0 + 96.0 * (done / max(1, n_targets)),
                )

    if progress_callback:
        progress_callback(f"Extracted {total_buildings} building(s) across {tiles_exported} tile(s).", 100.0)
    return {
        "count": total_buildings,
        "tiles_exported": tiles_exported,
        "output_dir": str(bld_dir),
        "files": written_files,
    }


# ═══════════════════════════════════════════════════════════════════════
# 6. Powerline Clearance & Vegetation Encroachment (Danger-Tree Analysis)
# ═══════════════════════════════════════════════════════════════════════

def _write_clearance_qml(path: Path) -> Path:
    """Write companion QGIS (.qml) style for Powerline Clearance risk levels."""
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology">
  <renderer-v2 type="RuleRenderer" symbollevels="0" enableorderby="0">
    <rules key="{clearance-rules}">
      <rule filter="&quot;risk_level&quot; = 'critical'" key="{crit}" symbol="0" label="Critical Encroachment"/>
      <rule filter="&quot;risk_level&quot; = 'warning'" key="{warn}" symbol="1" label="Warning Encroachment"/>
      <rule filter="&quot;risk_level&quot; = 'fall_in'" key="{fall}" symbol="2" label="Fall-In Danger Tree"/>
      <rule filter="&quot;risk_level&quot; = 'low_ground'" key="{gnd}" symbol="3" label="Low Ground Clearance"/>
    </rules>
    <symbols>
      <symbol name="0" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="239,68,68,255"/>
            <Option name="line_width" type="QString" value="0.70"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="1" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="249,115,22,255"/>
            <Option name="line_width" type="QString" value="0.55"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="2" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="234,179,8,255"/>
            <Option name="line_width" type="QString" value="0.45"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="3" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="168,85,247,255"/>
            <Option name="line_width" type="QString" value="0.60"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qml, encoding="utf-8")
    return path


def extract_powerline_clearance_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    crit_dist_m: float = 3.0,
    warn_dist_m: float = 5.0,
    min_ground_clearance_m: float = 6.0,
    check_fall_in: bool = True,
    fall_in_corridor_m: float = 15.0,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    workers: int = 0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Parallel, memory-bounded 3D Powerline Clearance & Danger-Tree Analysis:
      - 3D wire-to-vegetation encroachment (Critical <= crit_dist_m, Warning <= warn_dist_m)
      - Fall-in danger trees (vegetation HAG > horizontal distance to conductor within corridor)
      - Low wire-to-ground clearance (< min_ground_clearance_m)
      - Exports 3D clearance vectors (GeoJSON + strict DXF R12 + QGIS QML + CSV risk report)
        into ``<out_dir>/powerline_clearance/``.
    """
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"encroachments": 0, "critical": 0, "warning": 0, "fall_in": 0, "low_ground": 0, "tiles_exported": 0, "files": []}

    buf_m = max(float(overlap_m), float(fall_in_corridor_m if check_fall_in else warn_dist_m) + 4.0)
    clr_dir = Path(out_dir) / "powerline_clearance"
    clr_dir.mkdir(parents=True, exist_ok=True)
    layer_colors = {
        "CLEARANCE_CRITICAL": "#EF4444",
        "CLEARANCE_WARNING": "#F97316",
        "CLEARANCE_FALLIN": "#EAB308",
        "CLEARANCE_LOW_GROUND": "#A855F7",
    }

    max_workers = int(workers) if workers and workers > 0 else min(6, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, len(target_ids)))

    def _process_one_tile(tid: str) -> Tuple[str, Dict[str, int], List[str]]:
        counts = {"critical": 0, "warning": 0, "fall_in": 0, "low_ground": 0}
        _, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0 else raw_bbox
        )
        buf_bbox = (core_bbox[0] - buf_m, core_bbox[1] - buf_m, core_bbox[2] + buf_m, core_bbox[3] + buf_m)
        xs, ys, zs, cls = _gather_buffered_tile_points(tile_index, buf_bbox, classes=(2, 3, 4, 5, 13, 14))
        w_mask = (cls == 13) | (cls == 14)
        if np.count_nonzero(w_mask) < 5:
            return tid, counts, []

        w_pts = np.column_stack((xs[w_mask], ys[w_mask], zs[w_mask]))
        w_tree_3d = cKDTree(w_pts)
        w_tree_2d = cKDTree(w_pts[:, :2])

        g_mask = (cls == 2)
        g_tree_2d = cKDTree(np.column_stack((xs[g_mask], ys[g_mask]))) if np.count_nonzero(g_mask) >= 5 else None
        g_zs = zs[g_mask] if g_tree_2d is not None else None

        features: List[dict] = []
        dxf_lines: List[Tuple[str, np.ndarray]] = []
        rows: List[dict] = []
        item_id = 0

        # 1. Vegetation encroachment + Fall-in danger trees (evaluated on veg points strictly in core_bbox)
        v_mask = ((cls == 3) | (cls == 4) | (cls == 5)) & (
            (xs >= core_bbox[0]) & (xs < core_bbox[2]) & (ys >= core_bbox[1]) & (ys < core_bbox[3])
        )
        if np.count_nonzero(v_mask) > 0:
            v_pts = np.column_stack((xs[v_mask], ys[v_mask], zs[v_mask]))
            d3, idx3 = w_tree_3d.query(v_pts, distance_upper_bound=max(warn_dist_m, 0.5))
            enc_mask = np.isfinite(d3) & (d3 <= warn_dist_m)

            # Fall-in candidates (outside warn_dist_m, inside fall_in_corridor_m)
            fall_mask = np.zeros(len(v_pts), dtype=bool)
            d2_all = None
            idx2_all = None
            hag_all = None
            if check_fall_in and g_tree_2d is not None and g_zs is not None:
                d2_all, idx2_all = w_tree_2d.query(v_pts[:, :2], distance_upper_bound=fall_in_corridor_m)
                in_corr = np.isfinite(d2_all) & (~enc_mask) & (d2_all > 0.5)
                if np.any(in_corr):
                    _, g_nn = g_tree_2d.query(v_pts[in_corr, :2], k=1)
                    hag = v_pts[in_corr, 2] - g_zs[g_nn]
                    fall_hits = hag > (d2_all[in_corr] * 1.05)
                    if np.any(fall_hits):
                        corr_indices = np.flatnonzero(in_corr)
                        fall_mask[corr_indices[fall_hits]] = True
                        hag_all = np.zeros(len(v_pts), dtype=np.float64)
                        hag_all[corr_indices[fall_hits]] = hag[fall_hits]

            # Cluster direct encroachments (critical/warning) into discrete danger zones
            if np.any(enc_mask):
                e_idx = np.flatnonzero(enc_mask)
                e_pts = v_pts[e_idx]
                e_labels = _cluster_points_radius(e_pts[:, :2], eps=2.2, min_pts=2)
                for cid in [l for l in np.unique(e_labels) if l >= 0]:
                    sub_i = e_idx[e_labels == cid]
                    best_k = sub_i[int(np.argmin(d3[sub_i]))]
                    dist_3d = float(d3[best_k])
                    vp = v_pts[best_k]
                    wp = w_pts[int(idx3[best_k])]
                    dist_xy = float(math.hypot(vp[0] - wp[0], vp[1] - wp[1]))
                    tree_h = 0.0
                    if g_tree_2d is not None and g_zs is not None:
                        _, gn = g_tree_2d.query(vp[:2], k=1)
                        tree_h = max(0.0, float(v_pts[sub_i, 2].max() - g_zs[gn]))

                    if dist_3d <= crit_dist_m:
                        rlvl, dxf_l, col = "critical", "CLEARANCE_CRITICAL", "#EF4444"
                        counts["critical"] += 1
                    else:
                        rlvl, dxf_l, col = "warning", "CLEARANCE_WARNING", "#F97316"
                        counts["warning"] += 1

                    item_id += 1
                    vec = np.array([vp, wp], dtype=np.float64)
                    features.append({
                        "type": "Feature",
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in vec],
                        },
                        "properties": {
                            "tile_id": tid, "risk_id": item_id, "risk_level": rlvl,
                            "stroke": col, "dist_3d_m": round(dist_3d, 2), "dist_xy_m": round(dist_xy, 2),
                            "tree_height_m": round(tree_h, 2), "veg_z": round(float(vp[2]), 2), "wire_z": round(float(wp[2]), 2),
                        },
                    })
                    dxf_lines.append((dxf_l, vec))
                    rows.append({
                        "tile_id": tid, "risk_id": item_id, "risk_level": rlvl,
                        "x": round(float(vp[0]), 3), "y": round(float(vp[1]), 3),
                        "dist_3d_m": round(dist_3d, 2), "dist_xy_m": round(dist_xy, 2),
                        "tree_height_m": round(tree_h, 2), "wire_z": round(float(wp[2]), 2),
                    })

            # Cluster fall-in danger trees
            if np.any(fall_mask) and d2_all is not None and idx2_all is not None and hag_all is not None:
                f_idx = np.flatnonzero(fall_mask)
                f_pts = v_pts[f_idx]
                f_labels = _cluster_points_radius(f_pts[:, :2], eps=3.0, min_pts=3)
                for cid in [l for l in np.unique(f_labels) if l >= 0]:
                    sub_i = f_idx[f_labels == cid]
                    best_k = sub_i[int(np.argmax(hag_all[sub_i] - d2_all[sub_i]))]
                    vp = v_pts[best_k]
                    wp = w_pts[int(idx2_all[best_k])]
                    dist_xy = float(d2_all[best_k])
                    dist_3d = float(np.linalg.norm(vp - wp))
                    tree_h = float(hag_all[best_k])
                    counts["fall_in"] += 1
                    item_id += 1
                    vec = np.array([vp, wp], dtype=np.float64)
                    features.append({
                        "type": "Feature",
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in vec],
                        },
                        "properties": {
                            "tile_id": tid, "risk_id": item_id, "risk_level": "fall_in",
                            "stroke": "#EAB308", "dist_3d_m": round(dist_3d, 2), "dist_xy_m": round(dist_xy, 2),
                            "tree_height_m": round(tree_h, 2), "veg_z": round(float(vp[2]), 2), "wire_z": round(float(wp[2]), 2),
                        },
                    })
                    dxf_lines.append(("CLEARANCE_FALLIN", vec))
                    rows.append({
                        "tile_id": tid, "risk_id": item_id, "risk_level": "fall_in",
                        "x": round(float(vp[0]), 3), "y": round(float(vp[1]), 3),
                        "dist_3d_m": round(dist_3d, 2), "dist_xy_m": round(dist_xy, 2),
                        "tree_height_m": round(tree_h, 2), "wire_z": round(float(wp[2]), 2),
                    })

        # 2. Low wire-to-ground clearance check (strictly on wire points inside core_bbox)
        if g_tree_2d is not None and g_zs is not None and min_ground_clearance_m > 0.0:
            w_in = (
                (w_pts[:, 0] >= core_bbox[0]) & (w_pts[:, 0] < core_bbox[2])
                & (w_pts[:, 1] >= core_bbox[1]) & (w_pts[:, 1] < core_bbox[3])
            )
            if np.any(w_in):
                wc = w_pts[w_in]
                gd, gn = g_tree_2d.query(wc[:, :2], distance_upper_bound=4.0)
                ok = np.isfinite(gd)
                if np.any(ok):
                    clr_z = wc[ok, 2] - g_zs[gn[ok]]
                    low_m = (clr_z > 0.5) & (clr_z < min_ground_clearance_m)
                    if np.any(low_m):
                        low_pts = wc[ok][low_m]
                        low_clr = clr_z[low_m]
                        low_gz = g_zs[gn[ok]][low_m]
                        l_labels = _cluster_points_radius(low_pts[:, :2], eps=4.0, min_pts=2)
                        for cid in [l for l in np.unique(l_labels) if l >= 0]:
                            sub_m = (l_labels == cid)
                            k = int(np.argmin(low_clr[sub_m]))
                            wp = low_pts[sub_m][k]
                            gz = float(low_gz[sub_m][k])
                            cz = float(low_clr[sub_m][k])
                            counts["low_ground"] += 1
                            item_id += 1
                            vec = np.array([[wp[0], wp[1], gz], wp], dtype=np.float64)
                            features.append({
                                "type": "Feature",
                                "geometry": {
                                    "type": "LineString",
                                    "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in vec],
                                },
                                "properties": {
                                    "tile_id": tid, "risk_id": item_id, "risk_level": "low_ground",
                                    "stroke": "#A855F7", "dist_3d_m": round(cz, 2), "dist_xy_m": 0.0,
                                    "tree_height_m": 0.0, "veg_z": round(gz, 2), "wire_z": round(float(wp[2]), 2),
                                },
                            })
                            dxf_lines.append(("CLEARANCE_LOW_GROUND", vec))
                            rows.append({
                                "tile_id": tid, "risk_id": item_id, "risk_level": "low_ground",
                                "x": round(float(wp[0]), 3), "y": round(float(wp[1]), 3),
                                "dist_3d_m": round(cz, 2), "dist_xy_m": 0.0,
                                "tree_height_m": 0.0, "wire_z": round(float(wp[2]), 2),
                            })

        if not features:
            return tid, counts, []

        gj_p = _write_geojson(clr_dir / f"{tid}_clearance.geojson", features, crs_epsg=crs_epsg)
        dxf_p = _write_dxf_polylines(clr_dir / f"{tid}_clearance.dxf", dxf_lines, layer_colors=layer_colors)
        qml_p = _write_clearance_qml(clr_dir / f"{tid}_clearance.qml")
        csv_p = clr_dir / f"{tid}_clearance_report.csv"
        sev_order = {"critical": 0, "low_ground": 1, "warning": 2, "fall_in": 3}
        rows.sort(key=lambda r: (sev_order.get(r["risk_level"], 9), r["dist_3d_m"]))
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["tile_id", "risk_id", "risk_level", "x", "y", "dist_3d_m", "dist_xy_m", "tree_height_m", "wire_z"])
            w.writeheader()
            w.writerows(rows)
        return tid, counts, [str(gj_p), str(dxf_p), str(qml_p), str(csv_p)]

    written_files: List[str] = []
    totals = {"critical": 0, "warning": 0, "fall_in": 0, "low_ground": 0}
    tiles_exported = 0
    done = 0
    n_targets = len(target_ids)

    if progress_callback:
        progress_callback(f"Analyzing powerline clearance across {n_targets} tile(s) ({max_workers} workers)…", 2.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_tile, tid): tid for tid in target_ids}
        for fut in as_completed(futs):
            tid, c, files = fut.result()
            done += 1
            if files:
                for k in totals:
                    totals[k] += c[k]
                tiles_exported += 1
                written_files.extend(files)
            if progress_callback:
                progress_callback(f"Clearance tile {done}/{n_targets} ({tid})…", 2.0 + 96.0 * (done / max(1, n_targets)))

    total_all = sum(totals.values())
    if progress_callback:
        progress_callback(
            f"Clearance complete: {totals['critical']} critical, {totals['warning']} warning, "
            f"{totals['fall_in']} fall-in, {totals['low_ground']} low-ground.",
            100.0,
        )
    return {
        "encroachments": total_all,
        **totals,
        "tiles_exported": tiles_exported,
        "output_dir": str(clr_dir),
        "files": written_files,
    }


# ═══════════════════════════════════════════════════════════════════════
# 7. Intensity Road Markings Extraction (Pure LiDAR)
# ═══════════════════════════════════════════════════════════════════════

def _load_ground_intensity_in_bbox(
    las_path: Path,
    bbox: Tuple[float, float, float, float],
    prefer_road_class: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """8 MB buffered reader returning (x, y, z, intensity) for road/ground points in *bbox*."""
    import laspy

    xmin, ymin, xmax, ymax = bbox
    with open(las_path, "rb", buffering=8 * 1024 * 1024) as fin:
        with laspy.open(fin) as reader:
            las = reader.read()

    ef = np.empty(0, dtype=np.float64)
    if len(las.points) == 0 or not hasattr(las, "intensity"):
        return ef, ef, ef, ef

    x_scale, y_scale = float(las.header.scales[0]), float(las.header.scales[1])
    x_off, y_off = float(las.header.offsets[0]), float(las.header.offsets[1])
    ix_lo = int(math.floor((xmin - x_off) / x_scale))
    ix_hi = int(math.ceil((xmax - x_off) / x_scale))
    iy_lo = int(math.floor((ymin - y_off) / y_scale))
    iy_hi = int(math.ceil((ymax - y_off) / y_scale))

    mask = (las.X >= ix_lo) & (las.X <= ix_hi) & (las.Y >= iy_lo) & (las.Y <= iy_hi)
    if hasattr(las, "classification"):
        cls = np.asarray(las.classification, dtype=np.uint8)
        if prefer_road_class and np.count_nonzero(mask & (cls == 11)) >= 100:
            mask &= (cls == 11)
        else:
            gm = mask & ((cls == 2) | (cls == 11))
            if np.count_nonzero(gm) >= 50:
                mask = gm

    if not np.any(mask):
        return ef, ef, ef, ef

    xs = las.X[mask].astype(np.float64) * x_scale + x_off
    ys = las.Y[mask].astype(np.float64) * y_scale + y_off
    zs = las.Z[mask].astype(np.float64) * float(las.header.scales[2]) + float(las.header.offsets[2])
    inten = np.asarray(las.intensity[mask], dtype=np.float64)
    return xs, ys, zs, inten


def _write_road_markings_qml(path: Path) -> Path:
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0">
    <symbols>
      <symbol name="0" type="fill" alpha="0.9">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="255,255,255,220"/>
            <Option name="outline_color" type="QString" value="250,204,21,255"/>
            <Option name="outline_width" type="QString" value="0.25"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qml, encoding="utf-8")
    return path


def extract_road_markings_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    resolution: float = 0.10,
    threshold_sigma: float = 2.2,
    min_boost_ratio: float = 1.35,
    min_area_m2: float = 0.12,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    workers: int = 0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Parallel, memory-bounded Intensity Road Markings extractor (pure LiDAR):
      - Rasterizes Ground/Road intensity at 5–20 cm resolution
      - Applies NaN-safe local Gaussian background subtraction (range/angle invariant!)
      - Adaptive local sigma + relative contrast threshold -> morphological cleanup
      - Traces 3D marking polygons via contourpy, clips to core bbox, classifies
        solid_line / dashed_line / crosswalk_or_symbol, exports GeoJSON + DXF R12 + QML.
    """
    from scipy.ndimage import binary_closing, binary_opening, label as nd_label
    from shapely.geometry import Polygon
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"count": 0, "tiles_exported": 0, "files": []}

    res = float(max(0.05, min(0.50, resolution)))
    master_origin = (global_bbox[0], global_bbox[1])
    buf_m = max(4.0, float(overlap_m), res * 25.0)

    rm_dir = Path(out_dir) / "road_markings"
    rm_dir.mkdir(parents=True, exist_ok=True)
    layer_colors = {"ROAD_MARKINGS": "#FFFFFF"}

    max_workers = int(workers) if workers and workers > 0 else min(6, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, len(target_ids)))

    def _process_one_tile(tid: str) -> Tuple[str, int, List[str]]:
        import contourpy

        _, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0 else raw_bbox
        )
        buf_bbox = (core_bbox[0] - buf_m, core_bbox[1] - buf_m, core_bbox[2] + buf_m, core_bbox[3] + buf_m)

        xs_p, ys_p, zs_p, in_p = [], [], [], []
        for _, (n_path, n_bbox) in tile_index.items():
            if (
                n_bbox[2] < buf_bbox[0] or n_bbox[0] > buf_bbox[2]
                or n_bbox[3] < buf_bbox[1] or n_bbox[1] > buf_bbox[3]
            ):
                continue
            px, py, pz, pi = _load_ground_intensity_in_bbox(n_path, buf_bbox, prefer_road_class=True)
            if len(px) > 0:
                xs_p.append(px); ys_p.append(py); zs_p.append(pz); in_p.append(pi)
        if not xs_p:
            return tid, 0, []

        xs = np.concatenate(xs_p); ys = np.concatenate(ys_p)
        zs = np.concatenate(zs_p); inten = np.concatenate(in_p)
        del xs_p, ys_p, zs_p, in_p
        if len(xs) < 100 or float(np.std(inten)) < 1e-3:
            return tid, 0, []

        # Build fine intensity & Z grids snapped to master origin
        gx0, gy0 = master_origin
        x0 = gx0 + math.floor((buf_bbox[0] - gx0) / res) * res
        y0 = gy0 + math.floor((buf_bbox[1] - gy0) / res) * res
        nx = max(8, int(math.ceil((buf_bbox[2] - x0) / res)) + 1)
        ny = max(8, int(math.ceil((buf_bbox[3] - y0) / res)) + 1)
        if nx * ny > 12_000_000:
            scale = math.sqrt((nx * ny) / 12_000_000.0)
            res_loc = res * scale
            nx = max(8, int(math.ceil((buf_bbox[2] - x0) / res_loc)) + 1)
            ny = max(8, int(math.ceil((buf_bbox[3] - y0) / res_loc)) + 1)
        else:
            res_loc = res

        ix = np.clip(np.floor((xs - x0) / res_loc).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.floor((ys - y0) / res_loc).astype(np.int64), 0, ny - 1)
        flat = iy * nx + ix
        cnts = np.bincount(flat, minlength=nx * ny)
        valid = (cnts > 0).reshape((ny, nx))
        if np.count_nonzero(valid) < 50:
            return tid, 0, []

        # Use MAX intensity per fine cell (a retroreflective paint hit mixed with an asphalt hit still pops!)
        i_grid_raw = np.full(nx * ny, -np.inf, dtype=np.float64)
        np.maximum.at(i_grid_raw, flat, inten)
        i_grid = np.where(valid, i_grid_raw.reshape((ny, nx)), 0.0)

        z_sum = np.bincount(flat, weights=zs, minlength=nx * ny)
        z_sq_sum = np.bincount(flat, weights=zs * zs, minlength=nx * ny)
        del xs, ys, zs, inten, ix, iy, flat

        z_grid = np.zeros((ny, nx), dtype=np.float64)
        z_var = np.zeros((ny, nx), dtype=np.float64)
        vf = valid.ravel()
        z_mean = z_sum[vf] / cnts[vf]
        z_grid.ravel()[vf] = z_mean
        z_var.ravel()[vf] = np.maximum(0.0, z_sq_sum[vf] / cnts[vf] - z_mean * z_mean)

        # 1. Fill tiny inter-return gaps (<= 0.30 m) so 20-50 pts/m² airborne highway stripes & arrows
        #    become continuous instead of isolated 1-px dots erased by morphological opening!
        dist_m, nn_idx = distance_transform_edt(~valid, return_indices=True)
        near_pts = (dist_m * res_loc) <= max(0.30, res_loc * 2.5)
        fill_m = (~valid) & near_pts
        if np.any(fill_m):
            i_grid[fill_m] = i_grid[nn_idx[0][fill_m], nn_idx[1][fill_m]]
            z_grid[fill_m] = z_grid[nn_idx[0][fill_m], nn_idx[1][fill_m]]
            z_var[fill_m] = z_var[nn_idx[0][fill_m], nn_idx[1][fill_m]]

        # 2. Smooth flat-road surface mask: rejects rough/steep alpine terrain (rock, scree, banks)
        w = near_pts.astype(np.float64)
        w_z = np.maximum(gaussian_filter(w, sigma=max(2.0, 0.6 / res_loc)), 1e-6)
        z_sm = gaussian_filter(z_grid * w, sigma=max(2.0, 0.6 / res_loc)) / w_z
        zy, zx = np.gradient(z_sm, res_loc)
        slope_deg = np.rad2deg(np.arctan(np.hypot(zx, zy)))
        rough_m = np.sqrt(np.maximum(z_var, (z_grid - z_sm) ** 2))
        road_like = near_pts & (slope_deg <= 12.0) & (rough_m <= 0.08)
        if np.count_nonzero(road_like) < 50:
            return tid, 0, []

        # 3. NaN-safe local asphalt background mean & std over wider 2.5 m window
        bg_sigma_px = max(5.0, 2.5 / res_loc)
        w_r = road_like.astype(np.float64)
        w_sm = np.maximum(gaussian_filter(w_r, sigma=bg_sigma_px), 1e-6)
        local_bg = gaussian_filter(i_grid * w_r, sigma=bg_sigma_px) / w_sm
        local_sq = gaussian_filter((i_grid ** 2) * w_r, sigma=bg_sigma_px) / w_sm
        local_std = np.sqrt(np.maximum(local_sq - local_bg ** 2, 1.0))

        bright = road_like & (i_grid > local_bg + threshold_sigma * local_std) & (i_grid > local_bg * min_boost_ratio)
        if not np.any(bright):
            return tid, 0, []

        # Close 1-px gaps inside stripes/arrows without deleting narrow 15 cm lines
        bright = binary_closing(bright, iterations=1)

        labeled, n_comp = nd_label(bright)
        if n_comp == 0:
            return tid, 0, []

        # Filter tiny components by area
        min_px = max(3, int(round(min_area_m2 / (res_loc * res_loc))))
        comp_sizes = np.bincount(labeled.ravel())
        keep_lut = comp_sizes >= min_px
        keep_lut[0] = False
        clean_mask = keep_lut[labeled].astype(np.float64)
        if not np.any(clean_mask):
            return tid, 0, []

        # Extract smooth polygon outlines via contourpy at 0.5
        xc = x0 + (np.arange(nx) + 0.5) * res_loc
        yc = y0 + (np.arange(ny) + 0.5) * res_loc
        cg = contourpy.contour_generator(x=xc, y=yc, z=clean_mask)
        segs = cg.lines(0.5)

        features: List[dict] = []
        dxf_lines: List[Tuple[str, np.ndarray]] = []
        mid = 0
        for seg in segs:
            if len(seg) < 4:
                continue
            poly = Polygon(seg).simplify(res_loc * 0.75, preserve_topology=True)
            if poly.is_empty or not poly.is_valid or poly.geom_type != "Polygon" or poly.area < min_area_m2:
                continue
            c = poly.centroid
            if not (core_bbox[0] <= c.x < core_bbox[2] and core_bbox[1] <= c.y < core_bbox[3]):
                continue
            mrr = poly.minimum_rotated_rectangle
            mc = np.asarray(mrr.exterior.coords, dtype=np.float64)
            e1 = float(np.hypot(mc[1, 0] - mc[0, 0], mc[1, 1] - mc[0, 1]))
            e2 = float(np.hypot(mc[2, 0] - mc[1, 0], mc[2, 1] - mc[1, 1]))
            length_m = max(e1, e2)
            width_m = min(e1, e2)
            if length_m >= 6.0 and width_m <= 0.7:
                mtype = "solid_line"
            elif length_m >= 1.0 and width_m <= 0.65:
                mtype = "dashed_line"
            else:
                mtype = "crosswalk_or_symbol"

            # CAD regularization: replace wavy pixel edges with straight lines!
            # - Rectangular stripes / dashed lines / crosswalk bars (high rectangularity) -> crisp MRR rectangle
            # - Curved solid lines & arrows -> clean Douglas-Peucker simplification
            rect_ratio = float(poly.area) / max(float(mrr.area), 1e-6)
            if width_m <= 0.70 and rect_ratio >= 0.55:
                poly = mrr
            else:
                simp_p = poly.simplify(max(0.18, res_loc * 1.8), preserve_topology=True)
                if not simp_p.is_empty and simp_p.is_valid and simp_p.geom_type == "Polygon":
                    poly = simp_p

            ring = np.asarray(poly.exterior.coords, dtype=np.float64)
            # Sample elevation from local Z grid
            rx = np.clip(np.round((ring[:, 0] - x0) / res_loc - 0.5).astype(int), 0, nx - 1)
            ry = np.clip(np.round((ring[:, 1] - y0) / res_loc - 0.5).astype(int), 0, ny - 1)
            rz = z_grid[ry, rx]
            valid_rz = rz[rz != 0.0]
            z_med = float(np.median(valid_rz)) if len(valid_rz) else 0.0
            rz = np.where(rz != 0.0, rz, z_med)
            coords_3d = np.column_stack((ring[:, 0], ring[:, 1], rz))

            cx_i = max(0, min(nx - 1, int(round((c.x - x0) / res_loc - 0.5))))
            cy_i = max(0, min(ny - 1, int(round((c.y - y0) / res_loc - 0.5))))
            mean_i = float(i_grid[cy_i, cx_i])
            bg_i = max(float(local_bg[cy_i, cx_i]), 1.0)

            mid += 1
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in coords_3d]],
                },
                "properties": {
                    "tile_id": tid, "marking_id": mid, "marking_type": mtype,
                    "area_m2": round(float(poly.area), 3), "length_m": round(length_m, 2),
                    "width_m": round(width_m, 2), "mean_intensity": round(mean_i, 1),
                    "contrast_ratio": round(mean_i / bg_i, 2),
                },
            })
            dxf_lines.append(("ROAD_MARKINGS", coords_3d))

        if not features:
            return tid, 0, []

        gj_p = _write_geojson(rm_dir / f"{tid}_road_markings.geojson", features, crs_epsg=crs_epsg)
        dxf_p = _write_dxf_polylines(rm_dir / f"{tid}_road_markings.dxf", dxf_lines, layer_colors=layer_colors)
        qml_p = _write_road_markings_qml(rm_dir / f"{tid}_road_markings.qml")
        return tid, len(features), [str(gj_p), str(dxf_p), str(qml_p)]

    written_files: List[str] = []
    total_markings = 0
    tiles_exported = 0
    done = 0
    n_targets = len(target_ids)

    if progress_callback:
        progress_callback(f"Extracting intensity road markings across {n_targets} tile(s) ({max_workers} workers)…", 2.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_tile, tid): tid for tid in target_ids}
        for fut in as_completed(futs):
            tid, n_m, files = fut.result()
            done += 1
            if files:
                total_markings += n_m
                tiles_exported += 1
                written_files.extend(files)
            if progress_callback:
                progress_callback(f"Road markings tile {done}/{n_targets} ({tid})…", 2.0 + 96.0 * (done / max(1, n_targets)))

    if progress_callback:
        progress_callback(f"Extracted {total_markings} road marking(s) across {tiles_exported} tile(s).", 100.0)
    return {
        "count": total_markings,
        "tiles_exported": tiles_exported,
        "output_dir": str(rm_dir),
        "files": written_files,
    }


# ═══════════════════════════════════════════════════════════════════════
# 8. Single-Tree Forestry Inventory (CHM + Crown Delineation)
# ═══════════════════════════════════════════════════════════════════════

def _write_forestry_qml(path: Path) -> Path:
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology">
  <renderer-v2 type="RuleRenderer" symbollevels="0" enableorderby="0">
    <rules key="{tree-rules}">
      <rule filter="&quot;height_m&quot; >= 25" key="{tall}" symbol="0" label="Tall Tree (>= 25 m)"/>
      <rule filter="&quot;height_m&quot; >= 12 AND &quot;height_m&quot; < 25" key="{med}" symbol="1" label="Medium Tree (12–25 m)"/>
      <rule filter="&quot;height_m&quot; < 12" key="{low}" symbol="2" label="Young Tree (< 12 m)"/>
    </rules>
    <symbols>
      <symbol name="0" type="fill" alpha="0.7">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="21,128,61,180"/>
            <Option name="outline_color" type="QString" value="20,83,45,255"/>
            <Option name="outline_width" type="QString" value="0.30"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="1" type="fill" alpha="0.7">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="34,197,94,170"/>
            <Option name="outline_color" type="QString" value="22,101,52,255"/>
            <Option name="outline_width" type="QString" value="0.25"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="2" type="fill" alpha="0.7">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="134,239,172,160"/>
            <Option name="outline_color" type="QString" value="22,163,74,255"/>
            <Option name="outline_width" type="QString" value="0.20"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qml, encoding="utf-8")
    return path


def extract_trees_chm_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    resolution: float = 0.5,
    min_tree_height_m: float = 3.0,
    min_crown_radius_m: float = 1.8,
    max_crown_radius_m: float = 8.0,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    workers: int = 0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Parallel, memory-bounded Single-Tree Forestry Inventory (CHM + Crown Segmentation):
      - Builds master-grid DTM (Class 2) and Vegetation DSM (max-Z Class 3/4/5)
      - Computes Canopy Height Model (CHM = max(0, DSM - DTM))
      - Local-maxima treetop detection + bounded nearest-treetop crown delineation
      - Deduplicates uniquely by treetop XY inside each tile's core bbox
      - Exports GeoJSON (crown polygons + treetop points) + DXF R12 + QML + CSV inventory.
    """
    import shapely
    from shapely.geometry import MultiPoint
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"count": 0, "tiles_exported": 0, "files": []}

    res = float(max(0.25, resolution))
    master_origin = (global_bbox[0], global_bbox[1])
    buf_m = max(12.0, float(overlap_m), float(max_crown_radius_m) + 4.0)

    for_dir = Path(out_dir) / "forestry"
    for_dir.mkdir(parents=True, exist_ok=True)
    layer_colors = {"TREE_CROWNS": "#22C55E", "TREE_TRUNKS": "#854D0E"}

    max_workers = int(workers) if workers and workers > 0 else min(6, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, len(target_ids)))

    def _process_one_tile(tid: str) -> Tuple[str, int, List[str]]:
        _, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0 else raw_bbox
        )
        buf_bbox = (core_bbox[0] - buf_m, core_bbox[1] - buf_m, core_bbox[2] + buf_m, core_bbox[3] + buf_m)
        xs, ys, zs, cls = _gather_buffered_tile_points(tile_index, buf_bbox, classes=(2, 3, 4, 5))
        g_mask = (cls == 2)
        v_mask = (cls == 3) | (cls == 4) | (cls == 5)
        if np.count_nonzero(g_mask) < 20 or np.count_nonzero(v_mask) < 20:
            return tid, 0, []

        dtm, xc, yc, x0, y0 = _build_dtm_grid(
            xs[g_mask], ys[g_mask], zs[g_mask],
            resolution=res, smooth_sigma=0.6, max_gap_m=max(6.0, res * 8.0),
            grid_origin=master_origin, bounds=buf_bbox,
        )
        ny, nx = dtm.shape
        res_actual = float(xc[1] - xc[0]) if len(xc) > 1 else res

        # Build max-Z vegetation DSM on the exact same grid
        vx, vy, vz = xs[v_mask], ys[v_mask], zs[v_mask]
        del xs, ys, zs, cls
        in_g = (vx >= x0) & (vx <= x0 + nx * res_actual) & (vy >= y0) & (vy <= y0 + ny * res_actual)
        vx, vy, vz = vx[in_g], vy[in_g], vz[in_g]
        if len(vx) < 10:
            return tid, 0, []

        ix = np.clip(np.floor((vx - x0) / res_actual).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.floor((vy - y0) / res_actual).astype(np.int64), 0, ny - 1)
        flat = iy * nx + ix
        veg_dsm = np.full(nx * ny, -np.inf, dtype=np.float64)
        np.maximum.at(veg_dsm, flat, vz)
        veg_dsm = veg_dsm.reshape((ny, nx))
        has_veg = np.isfinite(veg_dsm) & np.isfinite(dtm)
        chm = np.where(has_veg, np.maximum(0.0, veg_dsm - dtm), 0.0)
        chm_sm = gaussian_filter(chm, sigma=0.8)

        # Local-maxima treetop detection
        win = max(3, int(round((2.0 * min_crown_radius_m) / res_actual)) | 1)
        loc_max = (chm_sm == maximum_filter(chm_sm, size=win)) & (chm_sm >= min_tree_height_m) & has_veg
        ty, tx = np.where(loc_max)
        if len(tx) == 0:
            return tid, 0, []

        top_xy = np.column_stack((xc[tx], yc[ty]))
        top_h = chm[ty, tx]
        top_g = dtm[ty, tx]
        top_z = top_g + top_h

        # Segment canopy pixels to nearest treetop within max_crown_radius_m
        can_y, can_x = np.where(chm_sm >= max(1.5, min_tree_height_m * 0.45))
        can_xy = np.column_stack((xc[can_x], yc[can_y]))
        can_h = chm_sm[can_y, can_x]
        top_tree = cKDTree(top_xy)
        dists, owner = top_tree.query(can_xy, distance_upper_bound=max_crown_radius_m)
        valid_c = np.isfinite(dists) & (can_h >= 0.30 * top_h[np.minimum(owner, len(top_h) - 1)])

        # Group canopy pixels by owner tree index
        crown_buckets: Dict[int, List[int]] = {}
        for ci in np.flatnonzero(valid_c):
            oi = int(owner[ci])
            crown_buckets.setdefault(oi, []).append(int(ci))

        features: List[dict] = []
        dxf_lines: List[Tuple[str, np.ndarray]] = []
        rows: List[dict] = []
        tree_id = 0
        cell_area = res_actual * res_actual

        for oi in range(len(top_xy)):
            cx, cy = float(top_xy[oi, 0]), float(top_xy[oi, 1])
            if not (core_bbox[0] <= cx < core_bbox[2] and core_bbox[1] <= cy < core_bbox[3]):
                continue
            h_m = float(top_h[oi])
            gz = float(top_g[oi])
            tz = float(top_z[oi])
            c_idxs = crown_buckets.get(oi, [])
            if len(c_idxs) >= 4:
                c_pts = can_xy[c_idxs]
                c_h = can_h[c_idxs]
                mp = MultiPoint(c_pts)
                try:
                    poly = shapely.concave_hull(mp, ratio=0.4, allow_holes=False)
                except Exception:
                    poly = mp.convex_hull
                if poly.is_empty or poly.geom_type != "Polygon" or poly.area < cell_area * 2.0:
                    poly = mp.buffer(res_actual * 0.75)
                poly = poly.simplify(res_actual * 0.6, preserve_topology=True)
                crown_area = float(poly.area)
                crown_fullness = float(np.mean(c_h) / max(h_m, 0.1))
                upper_frac = float(np.mean(c_h >= 0.72 * h_m))
            else:
                r_est = max(0.8, min(max_crown_radius_m, h_m * 0.14))
                poly = shapely.Point(cx, cy).buffer(r_est, quad_segs=6)
                crown_area = float(poly.area)
                crown_fullness = 0.55
                upper_frac = 0.25

            if poly.geom_type == "MultiPolygon":
                poly = max(poly.geoms, key=lambda g: g.area)
            crown_diam = 2.0 * math.sqrt(crown_area / math.pi)
            aspect_ratio = crown_diam / max(h_m, 0.5)

            # Classify tree species group from CHM crown profile + slenderness
            # Conifers: conical profile (low fullness & small upper-crown area, slender)
            # Deciduous/broadleaf: domed/rounded crown (high fullness, broad upper canopy, wider aspect)
            if h_m < 4.5:
                tree_type = "shrub"
            else:
                f_score = max(0.0, min(1.0, (crown_fullness - 0.56) / 0.16))
                u_score = max(0.0, min(1.0, (upper_frac - 0.24) / 0.18))
                a_score = max(0.0, min(1.0, (aspect_ratio - 0.36) / 0.20))
                broadleaf_prob = 0.45 * f_score + 0.35 * u_score + 0.20 * a_score
                tree_type = "deciduous" if broadleaf_prob >= 0.50 else "conifer"

            ring = np.asarray(poly.exterior.coords, dtype=np.float64)
            crown_z = gz + h_m * 0.70
            coords_3d = np.column_stack((ring[:, 0], ring[:, 1], np.full(len(ring), crown_z)))

            tree_id += 1
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in coords_3d]],
                },
                "properties": {
                    "tile_id": tid, "tree_id": tree_id, "feature_type": "tree_crown",
                    "tree_type": tree_type,
                    "top_x": round(cx, 3), "top_y": round(cy, 3),
                    "ground_z": round(gz, 2), "top_z": round(tz, 2),
                    "height_m": round(h_m, 2), "crown_diameter_m": round(crown_diam, 2),
                    "crown_area_m2": round(crown_area, 2),
                    "crown_fullness": round(crown_fullness, 3),
                },
            })
            dxf_lines.append(("TREE_CROWNS", coords_3d))
            dxf_lines.append(("TREE_TRUNKS", np.array([[cx, cy, gz], [cx, cy, tz]], dtype=np.float64)))
            rows.append({
                "tile_id": tid, "tree_id": tree_id, "tree_type": tree_type,
                "x": round(cx, 3), "y": round(cy, 3),
                "ground_z": round(gz, 2), "top_z": round(tz, 2),
                "height_m": round(h_m, 2), "crown_diameter_m": round(crown_diam, 2),
                "crown_area_m2": round(crown_area, 2), "crown_fullness": round(crown_fullness, 3),
            })

        if not features:
            return tid, 0, []

        gj_p = _write_geojson(for_dir / f"{tid}_trees.geojson", features, crs_epsg=crs_epsg)
        dxf_p = _write_dxf_polylines(for_dir / f"{tid}_trees.dxf", dxf_lines, layer_colors=layer_colors)
        qml_p = _write_forestry_qml(for_dir / f"{tid}_trees.qml")
        csv_p = for_dir / f"{tid}_trees_inventory.csv"
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["tile_id", "tree_id", "tree_type", "x", "y", "ground_z", "top_z", "height_m", "crown_diameter_m", "crown_area_m2", "crown_fullness"])
            w.writeheader()
            w.writerows(rows)
        return tid, tree_id, [str(gj_p), str(dxf_p), str(qml_p), str(csv_p)]

    written_files: List[str] = []
    total_trees = 0
    tiles_exported = 0
    done = 0
    n_targets = len(target_ids)

    if progress_callback:
        progress_callback(f"Running Single-Tree CHM inventory across {n_targets} tile(s) ({max_workers} workers)…", 2.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_tile, tid): tid for tid in target_ids}
        for fut in as_completed(futs):
            tid, n_t, files = fut.result()
            done += 1
            if files:
                total_trees += n_t
                tiles_exported += 1
                written_files.extend(files)
            if progress_callback:
                progress_callback(f"Forestry tile {done}/{n_targets} ({tid})…", 2.0 + 96.0 * (done / max(1, n_targets)))

    if progress_callback:
        progress_callback(f"Inventoried {total_trees} tree(s) across {tiles_exported} tile(s).", 100.0)
    return {
        "count": total_trees,
        "tiles_exported": tiles_exported,
        "output_dir": str(for_dir),
        "files": written_files,
    }


# ═══════════════════════════════════════════════════════════════════════
# 9. Hydrology: D8 Stream Network & Automated River Cross-Sections
# ═══════════════════════════════════════════════════════════════════════

def _write_hydrology_qml(path: Path) -> Path:
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology">
  <renderer-v2 type="RuleRenderer" symbollevels="0" enableorderby="0">
    <rules key="{hydro-rules}">
      <rule filter="&quot;feature_type&quot; = 'stream'" key="{stream}" symbol="0" label="Stream / Channel"/>
      <rule filter="&quot;feature_type&quot; = 'cross_section'" key="{xs}" symbol="1" label="River Cross-Section"/>
    </rules>
    <symbols>
      <symbol name="0" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="14,165,233,255"/>
            <Option name="line_width" type="QString" value="0.65"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="1" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="20,184,166,255"/>
            <Option name="line_width" type="QString" value="0.40"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qml, encoding="utf-8")
    return path


def _d8_flow_accumulation(grid_z: np.ndarray, res: float) -> np.ndarray:
    """
    Fast D8 steepest-descent flow direction + topological O(N) flow accumulation.
    Includes micro-pit conditioning so drainage channels remain continuous.
    Returns contributing area in m² for every cell.
    """
    ny, nx = grid_z.shape
    valid = np.isfinite(grid_z)
    if np.count_nonzero(valid) < 25:
        return np.zeros((ny, nx), dtype=np.float64)

    # Light Gaussian conditioning reduces micro-pits while preserving true valley thalwegs
    z = np.where(valid, grid_z, np.inf)
    # Fill isolated 1-cell sinks to min neighbor + eps
    from scipy.ndimage import minimum_filter
    nb_min = minimum_filter(z, size=3, mode="nearest")
    z = np.where(valid & (z < nb_min), nb_min + 1e-4, z)

    # Steepest descent among 8 neighbors (vectorized)
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    dists = (math.sqrt(2.0), 1.0, math.sqrt(2.0), 1.0, 1.0, math.sqrt(2.0), 1.0, math.sqrt(2.0))

    best_slope = np.zeros((ny, nx), dtype=np.float64)
    down_flat = np.full((ny, nx), -1, dtype=np.int64)

    rr, cc = np.meshgrid(np.arange(ny, dtype=np.int64), np.arange(nx, dtype=np.int64), indexing="ij")
    for (dr, dc), d_mult in zip(offsets, dists):
        nr = np.clip(rr + dr, 0, ny - 1)
        nc = np.clip(cc + dc, 0, nx - 1)
        nz = z[nr, nc]
        with np.errstate(invalid="ignore"):
            slope = np.where(valid & np.isfinite(nz) & ((nr != rr) | (nc != cc)), (z - nz) / (d_mult * res), -1.0)
        better = slope > best_slope
        best_slope = np.where(better, slope, best_slope)
        down_flat = np.where(better, nr * nx + nc, down_flat)

    # Propagate accumulation in descending elevation order (topological O(N) pass)
    valid_flat = np.flatnonzero(valid)
    z_flat = z.ravel()
    order = valid_flat[np.argsort(z_flat[valid_flat])[::-1]]
    acc = np.zeros(ny * nx, dtype=np.float64)
    acc[valid_flat] = 1.0
    df = down_flat.ravel()
    for idx in order:
        nxt = int(df[idx])
        if nxt >= 0:
            acc[nxt] += acc[idx]

    return (acc * (res * res)).reshape((ny, nx))


def extract_hydrology_tiled(
    tile_manager,
    tile_ids: Sequence[str],
    out_dir: str | Path,
    resolution: float = 1.0,
    min_catchment_m2: float = 2000.0,
    min_stream_length_m: float = 10.0,
    generate_cross_sections: bool = True,
    cross_section_spacing_m: float = 25.0,
    cross_section_width_m: float = 30.0,
    overlap_m: float = 0.0,
    tile_size_m: Optional[float] = None,
    workers: int = 0,
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Parallel, memory-bounded Hydrology extractor (D8 Stream Network + River Cross-Sections):
      - Master-grid-aligned, NaN-masked DTM -> D8 flow accumulation (contributing area m²)
      - Extracts continuous 3D stream polylines above *min_catchment_m2*
      - Optionally generates perpendicular 3D river cross-sections every N meters (HEC-RAS ready)
      - Exports GeoJSON + strict DXF R12 + QGIS QML into ``<out_dir>/hydrology/``.
    """
    from shapely.geometry import LineString
    from .export_manager import compute_core_bbox

    tile_index, target_ids, global_bbox = _build_tile_index(tile_manager, tile_ids)
    if not target_ids or global_bbox is None:
        return {"streams": 0, "cross_sections": 0, "tiles_exported": 0, "files": []}

    res = float(max(0.5, resolution))
    master_origin = (global_bbox[0], global_bbox[1])
    buf_m = max(25.0, float(overlap_m), float(cross_section_width_m) * 0.75)

    hyd_dir = Path(out_dir) / "hydrology"
    hyd_dir.mkdir(parents=True, exist_ok=True)
    layer_colors = {"HYDRO_STREAMS": "#0EA5E9", "HYDRO_CROSS_SECTIONS": "#14B8A6"}

    max_workers = int(workers) if workers and workers > 0 else min(6, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, len(target_ids)))

    def _process_one_tile(tid: str) -> Tuple[str, int, int, List[str]]:
        _, raw_bbox = tile_index[tid]
        core_bbox = (
            compute_core_bbox(raw_bbox, global_bbox, overlap_m, tile_size_m=tile_size_m)
            if overlap_m > 0.0 else raw_bbox
        )
        buf_bbox = (core_bbox[0] - buf_m, core_bbox[1] - buf_m, core_bbox[2] + buf_m, core_bbox[3] + buf_m)
        xs, ys, zs, _ = _gather_buffered_tile_points(tile_index, buf_bbox, classes=(2,), fallback_all_if_sparse=10)
        if len(xs) < 30:
            return tid, 0, 0, []

        grid_z, xc, yc, x0, y0 = _build_dtm_grid(
            xs, ys, zs,
            resolution=res, smooth_sigma=0.8, max_gap_m=max(5.0, res * 5.0),
            grid_origin=master_origin, bounds=buf_bbox,
        )
        del xs, ys, zs
        res_actual = float(xc[1] - xc[0]) if len(xc) > 1 else res
        valid_g = np.isfinite(grid_z)
        if np.count_nonzero(valid_g) < 36:
            return tid, 0, 0, []

        z_filled = np.where(valid_g, grid_z, float(np.nanmedian(grid_z)))
        acc_m2 = _d8_flow_accumulation(grid_z, res_actual)
        stream_mask = valid_g & (acc_m2 >= float(min_catchment_m2))
        if not np.any(stream_mask):
            return tid, 0, 0, []

        raw_streams = _trace_binary_polylines(stream_mask, xc, yc)
        features: List[dict] = []
        dxf_lines: List[Tuple[str, np.ndarray]] = []
        stream_id = 0
        xs_id = 0
        half_w = float(cross_section_width_m) * 0.5
        n_xs_pts = max(11, int(round(cross_section_width_m / max(res_actual * 0.5, 0.5))) | 1)

        for chain_xy in raw_streams:
            if len(chain_xy) < 2:
                continue
            ls = LineString(chain_xy).simplify(res_actual * 0.7, preserve_topology=False)
            if ls.is_empty or len(ls.coords) < 2:
                continue
            simp_xy = np.asarray(ls.coords, dtype=np.float64)

            for piece in _clip_polyline_to_bbox(simp_xy, core_bbox):
                if len(piece) < 2:
                    continue
                diffs = np.diff(piece, axis=0)
                seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
                total_len = float(np.sum(seg_lens))
                if total_len < min_stream_length_m:
                    continue

                pz = _sample_grid_z(piece[:, 0], piece[:, 1], z_filled, x0, y0, res_actual)
                coords_3d = np.column_stack((piece[:, 0], piece[:, 1], pz))
                ix_s = np.clip(np.round((piece[:, 0] - x0) / res_actual - 0.5).astype(int), 0, acc_m2.shape[1] - 1)
                iy_s = np.clip(np.round((piece[:, 1] - y0) / res_actual - 0.5).astype(int), 0, acc_m2.shape[0] - 1)
                max_acc = float(np.max(acc_m2[iy_s, ix_s]))

                stream_id += 1
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in coords_3d],
                    },
                    "properties": {
                        "tile_id": tid, "feature_type": "stream", "stream_id": stream_id,
                        "length_m": round(total_len, 2), "max_catchment_m2": round(max_acc, 1),
                        "min_z": round(float(pz.min()), 2), "max_z": round(float(pz.max()), 2),
                    },
                })
                dxf_lines.append(("HYDRO_STREAMS", coords_3d))

                # Automated perpendicular 3D river cross-sections every cross_section_spacing_m
                if generate_cross_sections and cross_section_spacing_m > 0.0:
                    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
                    stations = np.arange(cross_section_spacing_m * 0.5, total_len, cross_section_spacing_m)
                    for st in stations:
                        si = max(0, min(len(seg_lens) - 1, int(np.searchsorted(cum, st, side="right")) - 1))
                        slen = float(seg_lens[si])
                        if slen < 1e-6:
                            continue
                        frac = (float(st) - float(cum[si])) / slen
                        cx = float(piece[si, 0] + frac * diffs[si, 0])
                        cy = float(piece[si, 1] + frac * diffs[si, 1])
                        # Unit normal perpendicular to stream tangent
                        nx_u = -float(diffs[si, 1]) / slen
                        ny_u = float(diffs[si, 0]) / slen
                        offsets_w = np.linspace(-half_w, half_w, n_xs_pts)
                        qx = cx + offsets_w * nx_u
                        qy = cy + offsets_w * ny_u
                        qz = _sample_grid_z(qx, qy, z_filled, x0, y0, res_actual)
                        xs_3d = np.column_stack((qx, qy, qz))
                        xs_id += 1
                        features.append({
                            "type": "Feature",
                            "geometry": {
                                "type": "LineString",
                                "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in xs_3d],
                            },
                            "properties": {
                                "tile_id": tid, "feature_type": "cross_section",
                                "stream_id": stream_id, "cross_section_id": xs_id,
                                "station_m": round(float(st), 1), "width_m": round(float(cross_section_width_m), 1),
                                "thalweg_z": round(float(qz.min()), 2), "bank_max_z": round(float(qz.max()), 2),
                            },
                        })
                        dxf_lines.append(("HYDRO_CROSS_SECTIONS", xs_3d))

        if not features:
            return tid, 0, 0, []

        gj_p = _write_geojson(hyd_dir / f"{tid}_hydrology.geojson", features, crs_epsg=crs_epsg)
        dxf_p = _write_dxf_polylines(hyd_dir / f"{tid}_hydrology.dxf", dxf_lines, layer_colors=layer_colors)
        qml_p = _write_hydrology_qml(hyd_dir / f"{tid}_hydrology.qml")
        return tid, stream_id, xs_id, [str(gj_p), str(dxf_p), str(qml_p)]

    written_files: List[str] = []
    total_streams = 0
    total_xs = 0
    tiles_exported = 0
    done = 0
    n_targets = len(target_ids)

    if progress_callback:
        progress_callback(f"Running Hydrology (D8 streams & cross-sections) across {n_targets} tile(s) ({max_workers} workers)…", 2.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_tile, tid): tid for tid in target_ids}
        for fut in as_completed(futs):
            tid, n_s, n_x, files = fut.result()
            done += 1
            if files:
                total_streams += n_s
                total_xs += n_x
                tiles_exported += 1
                written_files.extend(files)
            if progress_callback:
                progress_callback(f"Hydrology tile {done}/{n_targets} ({tid})…", 2.0 + 96.0 * (done / max(1, n_targets)))

    if progress_callback:
        progress_callback(f"Extracted {total_streams} stream(s) & {total_xs} cross-section(s) across {tiles_exported} tile(s).", 100.0)
    return {
        "streams": total_streams,
        "cross_sections": total_xs,
        "tiles_exported": tiles_exported,
        "output_dir": str(hyd_dir),
        "files": written_files,
    }
