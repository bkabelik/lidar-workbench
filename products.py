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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Fast vectorized cell-mean DTM grid with nearest-neighbor hole fill and optional Gaussian smoothing.
    Returns ``(grid_z, x_centers, y_centers, x0, y0)`` where ``grid_z`` has shape ``(ny, nx)``.
    """
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    nx = max(4, int(math.ceil((x1 - x0) / resolution)) + 1)
    ny = max(4, int(math.ceil((y1 - y0) / resolution)) + 1)
    # Guard extreme grid sizes
    if nx * ny > 16_000_000:
        scale = math.sqrt((nx * ny) / 16_000_000.0)
        resolution *= scale
        nx = max(4, int(math.ceil((x1 - x0) / resolution)) + 1)
        ny = max(4, int(math.ceil((y1 - y0) / resolution)) + 1)

    ix = np.clip(np.floor((xs - x0) / resolution).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((ys - y0) / resolution).astype(np.int64), 0, ny - 1)
    flat = iy * nx + ix

    sums = np.bincount(flat, weights=zs, minlength=nx * ny)
    cnts = np.bincount(flat, minlength=nx * ny)
    valid = cnts > 0
    grid = np.full(nx * ny, np.nan, dtype=np.float64)
    grid[valid] = sums[valid] / cnts[valid]
    grid = grid.reshape((ny, nx))

    # Nearest-neighbor fill for empty cells
    if not np.all(valid):
        vy, vx = np.where(~np.isnan(grid))
        ny_idx, nx_idx = np.where(np.isnan(grid))
        if len(vy) > 0 and len(ny_idx) > 0:
            tree = cKDTree(np.column_stack((vx, vy)))
            _, nn = tree.query(np.column_stack((nx_idx, ny_idx)), workers=-1)
            grid[ny_idx, nx_idx] = grid[vy[nn], vx[nn]]

    if smooth_sigma > 0:
        grid = gaussian_filter(grid, sigma=smooth_sigma)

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


def _write_dxf_polylines(path: Path, polylines: Sequence[Tuple[str, np.ndarray]]) -> Path:
    """Write minimal, CAD-compliant ASCII DXF with 3D POLYLINE entities."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "0", "SECTION", "2", "HEADER", "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]
    for layer, coords in polylines:
        if len(coords) < 2:
            continue
        lines += ["0", "POLYLINE", "8", str(layer), "66", "1", "70", "8"]
        for pt in coords:
            z = float(pt[2]) if len(pt) >= 3 else 0.0
            lines += [
                "0", "VERTEX", "8", str(layer), "70", "32",
                "10", f"{float(pt[0]):.4f}",
                "20", f"{float(pt[1]):.4f}",
                "30", f"{z:.4f}",
            ]
        lines += ["0", "SEQEND", "8", str(layer)]
    lines += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ═══════════════════════════════════════════════════════════════════════
# 1. Contour Lines
# ═══════════════════════════════════════════════════════════════════════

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
    crs_epsg: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """Extract smoothed 3D contour lines from ground points (or all points)."""
    if progress_callback:
        progress_callback("Building DTM grid for contours…", 15.0)

    if classifications is not None:
        gmask = (classifications == 2)
        if np.count_nonzero(gmask) >= 50:
            xs, ys, zs = xs[gmask], ys[gmask], zs[gmask]

    grid_z, xc, yc, x0, y0 = _build_dtm_grid(xs, ys, zs, resolution=resolution, smooth_sigma=smooth_sigma)
    z_min = math.floor(float(np.nanmin(grid_z)) / interval) * interval
    z_max = math.ceil(float(np.nanmax(grid_z)) / interval) * interval
    levels = np.arange(z_min, z_max + interval * 0.5, interval)
    if len(levels) == 0:
        return {"count": 0, "files": []}

    if progress_callback:
        progress_callback(f"Tracing {len(levels)} contour elevation levels…", 45.0)

    import contourpy
    cg = contourpy.contour_generator(x=xc, y=yc, z=grid_z)

    features: List[dict] = []
    dxf_lines: List[Tuple[str, np.ndarray]] = []
    major_step = interval * max(1, int(major_every))

    for lvl_val in levels:
        segs = cg.lines(float(lvl_val))
        is_major = abs((lvl_val / major_step) - round(lvl_val / major_step)) < 1e-4
        layer = "CONTOUR_MAJOR" if is_major else "CONTOUR_MINOR"
        for seg in segs:
            if len(seg) < 2:
                continue
            diffs = np.diff(seg, axis=0)
            length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
            if length < min_length:
                continue
            coords_3d = np.column_stack((seg[:, 0], seg[:, 1], np.full(len(seg), float(lvl_val))))
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in coords_3d],
                },
                "properties": {
                    "elevation": round(float(lvl_val), 3),
                    "is_major": bool(is_major),
                    "length_m": round(length, 2),
                },
            })
            dxf_lines.append((layer, coords_3d))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gj_path = _write_geojson(out_path / "contours.geojson", features, crs_epsg=crs_epsg)
    dxf_path = _write_dxf_polylines(out_path / "contours.dxf", dxf_lines)

    if progress_callback:
        progress_callback(f"Generated {len(features)} contour lines.", 100.0)

    return {
        "count": len(features),
        "levels": len(levels),
        "geojson": str(gj_path),
        "dxf": str(dxf_path),
        "files": [str(gj_path), str(dxf_path)],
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


def _extrude_polygon_mesh(
    ring_xy: np.ndarray,
    z_base: float,
    z_roof_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a watertight triangulated 3D mesh (vertices, faces) for a building footprint
    extruded from ``z_base`` up to ``z_roof_fn(x, y)``.
    """
    # Remove duplicate closing vertex
    if len(ring_xy) > 2 and np.allclose(ring_xy[0], ring_xy[-1]):
        ring_xy = ring_xy[:-1]
    m = len(ring_xy)
    if m < 3:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)

    roof_z = z_roof_fn(ring_xy[:, 0], ring_xy[:, 1])
    roof_z = np.maximum(roof_z, z_base + 1.0)
    cx, cy = float(ring_xy[:, 0].mean()), float(ring_xy[:, 1].mean())
    cz_roof = float(z_roof_fn(np.array([cx]), np.array([cy]))[0])
    cz_roof = max(cz_roof, z_base + 1.0)

    # Vertices: [0..m-1] base, [m..2m-1] roof perimeter, [2m] base center, [2m+1] roof center
    verts = np.zeros((2 * m + 2, 3), dtype=np.float64)
    verts[:m, :2] = ring_xy
    verts[:m, 2] = z_base
    verts[m:2 * m, :2] = ring_xy
    verts[m:2 * m, 2] = roof_z
    verts[2 * m] = [cx, cy, z_base]
    verts[2 * m + 1] = [cx, cy, cz_roof]

    faces = []
    for i in range(m):
        j = (i + 1) % m
        # Wall quad -> 2 triangles
        faces.append([i, j, m + j])
        faces.append([i, m + j, m + i])
        # Roof fan triangle
        faces.append([m + i, m + j, 2 * m + 1])
        # Base fan triangle
        faces.append([j, i, 2 * m])

    return verts, np.asarray(faces, dtype=np.int32)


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
