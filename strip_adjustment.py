"""
LiDAR Strip Adjustment Engine (StripAdj).

Provides rigorous alignment of overlapping LiDAR flightlines/strips:
- Trajectory parsing and time-indexed pose interpolation (scanner center X, Y, Z, Roll, Pitch, Yaw).
- Automated extraction of stable planar tie-patches (roofs, roads, flat ground) in overlap zones.
- 3-Step adjustment solver:
    * Step 1: Bulk XYZ translations (ΔX, ΔY, ΔZ per strip).
    * Step 2: Boresight misalignments (ΔRoll, ΔPitch, ΔYaw per strip around scanner center).
    * Step 3: Dynamic trajectory drift (time-dependent spline/piecewise drift correction).
- Application of solved corrections to point clouds and project tiles.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Trajectory Representation & Parsing
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class TrajectoryPose:
    time: float
    x: float
    y: float
    z: float
    roll: float = 0.0   # degrees (positive = right wing down)
    pitch: float = 0.0  # degrees (positive = nose up)
    yaw: float = 0.0    # degrees (0 = North, 90 = East, azimuth / heading)


class Trajectory:
    """
    Time-indexed sensor trajectory for a LiDAR scanner.

    Supports interpolation of scanner center position (x, y, z) and attitude
    (roll, pitch, yaw) at any laser pulse `gps_time`.
    """

    def __init__(self, times: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                 zs: np.ndarray, rolls: Optional[np.ndarray] = None,
                 pitches: Optional[np.ndarray] = None,
                 yaws: Optional[np.ndarray] = None,
                 filepath: Optional[str] = None):
        sort_idx = np.argsort(times)
        self.times = np.asarray(times[sort_idx], dtype=np.float64)
        self.xs = np.asarray(xs[sort_idx], dtype=np.float64)
        self.ys = np.asarray(ys[sort_idx], dtype=np.float64)
        self.zs = np.asarray(zs[sort_idx], dtype=np.float64)

        n = len(self.times)
        self.rolls = np.asarray(rolls[sort_idx] if rolls is not None else np.zeros(n), dtype=np.float64)
        self.pitches = np.asarray(pitches[sort_idx] if pitches is not None else np.zeros(n), dtype=np.float64)
        self.yaws = np.asarray(yaws[sort_idx] if yaws is not None else np.zeros(n), dtype=np.float64)
        yaw_rad = np.deg2rad(self.yaws)
        self._sin_yaw = np.sin(yaw_rad)
        self._cos_yaw = np.cos(yaw_rad)
        self.filepath = filepath

    @property
    def t_min(self) -> float:
        return float(self.times[0]) if len(self.times) else 0.0

    @property
    def t_max(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0

    def interpolate_position(self, query_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate scanner center XYZ at query_times."""
        qx = np.interp(query_times, self.times, self.xs)
        qy = np.interp(query_times, self.times, self.ys)
        qz = np.interp(query_times, self.times, self.zs)
        return qx, qy, qz

    def interpolate_attitude(self, query_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate roll, pitch, yaw in degrees at query_times."""
        q_roll = np.interp(query_times, self.times, self.rolls)
        q_pitch = np.interp(query_times, self.times, self.pitches)

        # Yaw has circular wrap-around at 360 deg (precomputed in __init__ for 100-1000x speedup)
        sin_y = np.interp(query_times, self.times, self._sin_yaw)
        cos_y = np.interp(query_times, self.times, self._cos_yaw)
        q_yaw = np.rad2deg(np.arctan2(sin_y, cos_y)) % 360.0
        return q_roll, q_pitch, q_yaw

    @classmethod
    def from_file(cls, filepath: Union[str, Path]) -> "Trajectory":
        """
        Parse a trajectory file.

        Supports:
        - OPALS ASCII / Riegl trajectory format: [GPSTime, x, y, z, roll, pitch, yaw]
        - Standard space-, comma-, or tab-delimited trajectory files.
        """
        filepath = str(filepath)
        # Fast NumPy loader for standard whitespace/comma ASCII trajectories (15x faster on 700k+ rows)
        try:
            arr = np.loadtxt(filepath, comments=("#", "%", "/", "<"), dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 4:
                n = arr.shape[0]
                rolls_a = arr[:, 4] if arr.shape[1] > 4 else np.zeros(n, dtype=np.float64)
                pitches_a = arr[:, 5] if arr.shape[1] > 5 else np.zeros(n, dtype=np.float64)
                yaws_a = arr[:, 6] if arr.shape[1] > 6 else np.zeros(n, dtype=np.float64)
                return cls(
                    arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3],
                    rolls_a, pitches_a, yaws_a,
                    filepath=filepath,
                )
        except Exception:
            pass

        times, xs, ys, zs = [], [], [], []
        rolls, pitches, yaws = [], [], []

        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(("#", "%", "//", "<")):
                    continue
                # Replace comma decimals if necessary, or split by comma/whitespace
                if "," in line and "\t" not in line and " " not in line:
                    parts = line.split(",")
                else:
                    parts = line.split()

                if len(parts) < 4:
                    continue

                try:
                    # Typical columns: time, x, y, z, [roll, pitch, yaw]
                    t = float(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    z = float(parts[3])
                    r = float(parts[4]) if len(parts) > 4 else 0.0
                    p = float(parts[5]) if len(parts) > 5 else 0.0
                    yw = float(parts[6]) if len(parts) > 6 else 0.0

                    times.append(t)
                    xs.append(x)
                    ys.append(y)
                    zs.append(z)
                    rolls.append(r)
                    pitches.append(p)
                    yaws.append(yw)
                except ValueError:
                    continue

        if not times:
            raise ValueError(f"No valid trajectory records found in {filepath}")

        return cls(
            np.array(times), np.array(xs), np.array(ys), np.array(zs),
            np.array(rolls), np.array(pitches), np.array(yaws),
            filepath=filepath,
        )


# ═══════════════════════════════════════════════════════════════════════
# Tie-Plane & Overlap Extraction
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class TieSurface:
    """
    Planar tie-surface patch between Strip A and Strip B.

    Point `p_a` in Strip A corresponds to planar facet with centroid `centroid_b`
    and unit normal `normal_b` in Strip B.
    """
    strip_a: int
    strip_b: int
    point_a: np.ndarray      # (3,) xyz in Strip A
    centroid_b: np.ndarray   # (3,) xyz centroid of facet in Strip B
    normal_b: np.ndarray     # (3,) unit normal of facet in Strip B
    time_a: float            # gps_time of point A
    time_b: float            # gps_time of facet B
    roughness: float = 0.0   # residual standard deviation around facet B

    @property
    def residual(self) -> float:
        """Signed point-to-plane distance: (p_a - c_b) · n_b."""
        return float(np.dot(self.point_a - self.centroid_b, self.normal_b))


def extract_tie_planes(
    strip_a_data: dict,
    strip_b_data: dict,
    strip_a_id: int,
    strip_b_id: int,
    patch_radius: float = 1.5,
    min_patch_pts: int = 15,
    max_roughness: float = 0.04,
    max_samples: int = 2000,
    tree_a: Optional[cKDTree] = None,
    tree_b: Optional[cKDTree] = None,
    min_normal_z: float = 0.70,
    max_residual: float = 0.15,
) -> List[TieSurface]:
    """
    Extract robust Patch-to-Patch (Plane-to-Plane) planar tie-patches between two overlapping strips.

    Both Strip A and Strip B local neighborhoods must form clean, low-roughness planes
    with agreeing surface normals (cos >= 0.96). Comparing local plane centroids instead
    of single raw points cuts single-point laser noise by ~4x and rejects grass, roof edges,
    and shallow-water penetration mismatches.
    """
    xa, ya, za = strip_a_data["x"], strip_a_data["y"], strip_a_data["z"]
    ta = strip_a_data.get("gps_time", np.zeros_like(za))

    xb, yb, zb = strip_b_data["x"], strip_b_data["y"], strip_b_data["z"]
    tb = strip_b_data.get("gps_time", np.zeros_like(zb))

    if len(xa) == 0 or len(xb) == 0:
        return []

    # 1. Bounding box intersection
    min_x = max(float(xa.min()), float(xb.min()))
    max_x = min(float(xa.max()), float(xb.max()))
    min_y = max(float(ya.min()), float(yb.min()))
    max_y = min(float(ya.max()), float(yb.max()))

    if min_x >= max_x or min_y >= max_y:
        return []  # no horizontal overlap

    if tree_a is not None and tree_b is not None:
        # Fast path using prebuilt per-strip KD-trees
        sub_xa, sub_ya, sub_za, sub_ta = xa, ya, za, ta
        sub_xb, sub_yb, sub_zb, sub_tb = xb, yb, zb, tb
        ma_idx = np.flatnonzero((xa >= min_x) & (xa <= max_x) & (ya >= min_y) & (ya <= max_y))
        if len(ma_idx) < min_patch_pts:
            return []
        if len(ma_idx) > max_samples:
            step = max(1, len(ma_idx) // max_samples)
            cand_indices = ma_idx[::step][:max_samples]
        else:
            cand_indices = ma_idx
    else:
        # Margin filter for overlap
        mask_a = (xa >= min_x) & (xa <= max_x) & (ya >= min_y) & (ya <= max_y)
        mask_b = (xb >= min_x) & (xb <= max_x) & (yb >= min_y) & (yb <= max_y)

        if int(mask_a.sum()) < min_patch_pts or int(mask_b.sum()) < min_patch_pts:
            return []

        sub_xa, sub_ya, sub_za, sub_ta = xa[mask_a], ya[mask_a], za[mask_a], ta[mask_a]
        sub_xb, sub_yb, sub_zb, sub_tb = xb[mask_b], yb[mask_b], zb[mask_b], tb[mask_b]

        tree_a = cKDTree(np.column_stack((sub_xa, sub_ya)))
        tree_b = cKDTree(np.column_stack((sub_xb, sub_yb)))

        n_cand = len(sub_xa)
        if n_cand > max_samples:
            step = max(1, n_cand // max_samples)
            cand_indices = np.arange(0, n_cand, step)[:max_samples]
        else:
            cand_indices = np.arange(n_cand)

    tie_surfaces: List[TieSurface] = []

    for idx in cand_indices:
        px = float(sub_xa[idx])
        py = float(sub_ya[idx])

        # Find points in Strip B within patch_radius
        b_indices = tree_b.query_ball_point([px, py], patch_radius)
        if len(b_indices) < min_patch_pts:
            continue

        # Find points in Strip A within patch_radius (Plane-to-Plane validation)
        a_indices = tree_a.query_ball_point([px, py], patch_radius)
        if len(a_indices) < min_patch_pts:
            continue

        b_pts = np.column_stack((sub_xb[b_indices], sub_yb[b_indices], sub_zb[b_indices]))
        if (b_pts[:, 2].max() - b_pts[:, 2].min()) > patch_radius * 1.2:
            continue

        a_pts = np.column_stack((sub_xa[a_indices], sub_ya[a_indices], sub_za[a_indices]))
        if (a_pts[:, 2].max() - a_pts[:, 2].min()) > patch_radius * 1.2:
            continue

        # Fit plane to B points via SVD
        centroid_b = b_pts.mean(axis=0)
        centered_b = b_pts - centroid_b
        cov_b = np.dot(centered_b.T, centered_b) / len(b_pts)
        evals_b, evecs_b = np.linalg.eigh(cov_b)
        if (evals_b[0] + evals_b[1] + evals_b[2]) < 1e-9:
            continue
        rough_b = math.sqrt(max(0.0, float(evals_b[0])))
        if rough_b > max_roughness:
            continue

        normal_b = evecs_b[:, 0]
        nrm_b = float(np.linalg.norm(normal_b))
        if nrm_b < 1e-6:
            continue
        normal_b = normal_b / nrm_b
        if normal_b[2] < 0:
            normal_b = -normal_b
        if normal_b[2] < min_normal_z:
            continue

        # Fit plane to A points via SVD
        centroid_a = a_pts.mean(axis=0)
        centered_a = a_pts - centroid_a
        cov_a = np.dot(centered_a.T, centered_a) / len(a_pts)
        evals_a, evecs_a = np.linalg.eigh(cov_a)
        if (evals_a[0] + evals_a[1] + evals_a[2]) < 1e-9:
            continue
        rough_a = math.sqrt(max(0.0, float(evals_a[0])))
        if rough_a > max_roughness:
            continue

        normal_a = evecs_a[:, 0]
        nrm_a = float(np.linalg.norm(normal_a))
        if nrm_a < 1e-6:
            continue
        normal_a = normal_a / nrm_a
        if normal_a[2] < 0:
            normal_a = -normal_a

        # Surface normals of A and B must agree (< 16 deg) — rejects roof edges, banks, water edges
        if float(np.dot(normal_a, normal_b)) < 0.96:
            continue

        res = float(np.dot(centroid_a - centroid_b, normal_b))
        if abs(res) > max_residual:
            continue

        t_a = float(np.median(sub_ta[a_indices]))
        t_b = float(np.median(sub_tb[b_indices]))

        tie_surfaces.append(TieSurface(
            strip_a=strip_a_id,
            strip_b=strip_b_id,
            point_a=centroid_a,
            centroid_b=centroid_b,
            normal_b=normal_b,
            time_a=t_a,
            time_b=t_b,
            roughness=max(rough_a, rough_b),
        ))

    return tie_surfaces


# ═══════════════════════════════════════════════════════════════════════
# 3-Step Strip Adjustment Solver
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class StripCorrection:
    """Correction parameters for a single flightline strip."""
    strip_id: int
    dx: float = 0.0          # metres (add to point X)
    dy: float = 0.0          # metres (add to point Y)
    dz: float = 0.0          # metres (add to point Z)
    droll: float = 0.0       # degrees
    dpitch: float = 0.0      # degrees
    dyaw: float = 0.0        # degrees
    # Step 3 drift nodes: list of (time, dx, dy, dz) or 6-DOF (time, dx, dy, dz, droll_deg, dpitch_deg, dyaw_deg)
    drift_nodes: List[Tuple[float, ...]] = field(default_factory=list)
    # Step 4 non-rigid spatial residual smoothing field (TPS / RBF)
    spatial_field: Optional["SpatialResidualField"] = None


class SpatialResidualField:
    """
    Smooth, non-oscillating 2D Gaussian-RBF residual displacement field (dx, dy, dz)
    fitted on 25 m spatially binned median tie-residuals.

    Unlike unnormalized Thin-Plate Splines (which can oscillate on nearby noisy
    patches and extrapolate linearly at strip edges), a scale-normalized Gaussian RBF
    stays bounded everywhere and smoothly decays to zero outside overlap zones.
    """

    def __init__(
        self,
        ctrl_xy: np.ndarray,
        ctrl_dxyz: np.ndarray,
        smoothing: float = 2.0,
        max_shift_m: float = 0.25,
        bin_size_m: float = 25.0,
        corr_length_m: float = 120.0,
    ):
        from scipy.interpolate import RBFInterpolator

        self.origin_xy = np.mean(ctrl_xy, axis=0).astype(np.float64)
        self.max_shift_m = float(max_shift_m)
        self.corr_length_m = float(max(30.0, corr_length_m))
        local_xy = (ctrl_xy - self.origin_xy).astype(np.float64)

        # Spatially bin control points into bin_size_m cells using robust median
        # to eliminate coincident-point singularities and per-patch noise
        gx = np.floor(local_xy[:, 0] / bin_size_m).astype(np.int64)
        gy = np.floor(local_xy[:, 1] / bin_size_m).astype(np.int64)
        cell_keys = np.ascontiguousarray(np.column_stack((gx, gy))).view(
            np.dtype((np.void, 16))
        ).ravel()
        _, inv = np.unique(cell_keys, return_inverse=True)
        n_cells = int(inv.max()) + 1
        binned_xy = np.empty((n_cells, 2), dtype=np.float64)
        binned_dxyz = np.empty((n_cells, 3), dtype=np.float64)
        for c in range(n_cells):
            m = (inv == c)
            binned_xy[c] = np.median(local_xy[m], axis=0)
            binned_dxyz[c] = np.median(ctrl_dxyz[m], axis=0)

        # Subsample if still very large (>500 cells)
        if len(binned_xy) > 500:
            step = max(1, len(binned_xy) // 500)
            binned_xy = binned_xy[::step][:500]
            binned_dxyz = binned_dxyz[::step][:500]

        scaled_xy = binned_xy / self.corr_length_m
        self._rbf = RBFInterpolator(
            scaled_xy,
            binned_dxyz,
            kernel="gaussian",
            epsilon=1.0,
            smoothing=float(max(0.05, smoothing)),
            degree=-1,  # pure zero-mean Gaussian RBF -> decays to 0 outside overlap
        )
        self.n_control = len(binned_xy)
        self.rms_dz_mm = float(np.sqrt(np.mean(binned_dxyz[:, 2] ** 2)) * 1000.0) if len(binned_dxyz) else 0.0

    def evaluate(self, xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(xs)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z
        out = np.empty((n, 3), dtype=np.float64)
        chunk = 100_000
        ox, oy = float(self.origin_xy[0]), float(self.origin_xy[1])
        inv_l = 1.0 / self.corr_length_m
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            q = np.column_stack(((xs[s:e] - ox) * inv_l, (ys[s:e] - oy) * inv_l))
            out[s:e] = self._rbf(q)
        if self.max_shift_m > 0:
            np.clip(out, -self.max_shift_m, self.max_shift_m, out=out)
        return out[:, 0], out[:, 1], out[:, 2]


class StripAdjustmentSolver:
    """
    Multi-strip least-squares optimization solver.

    Step 1: Bulk XYZ shift (ΔX, ΔY, ΔZ per strip)
    Step 2: Boresight angles (ΔRoll, ΔPitch, ΔYaw per strip around scanner center)
    Step 3: Trajectory drift (time-varying smooth spline drift)
    """

    def __init__(self, strip_ids: Sequence[int],
                 trajectories: Optional[Dict[int, Trajectory]] = None,
                 ref_strip_id: Optional[int] = None):
        self.strip_ids = list(sorted(strip_ids))
        self.trajectories = trajectories or {}
        # Reference strip held fixed as datum, or None for zero-mean network datum
        self.ref_strip_id = ref_strip_id if (ref_strip_id is not None and ref_strip_id in self.strip_ids) else None
        self.strip_idx_map = {sid: i for i, sid in enumerate(self.strip_ids)}

    def solve_step1_xyz(self, tie_surfaces: Sequence[TieSurface]) -> Dict[int, Tuple[float, float, float]]:
        """
        Solve Step 1: Global rigid XYZ translation for each strip.

        Residual for tie observation between Strip A and Strip B:
            r = ((p_A + d_A) - (c_B + d_B)) · n_B = 0
            n_B · d_A - n_B · d_B = -(p_A - c_B) · n_B
        """
        n_strips = len(self.strip_ids)
        if n_strips <= 1 or not tie_surfaces:
            return {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}

        valid_ties = [
            ts for ts in tie_surfaces
            if ts.strip_a in self.strip_idx_map and ts.strip_b in self.strip_idx_map
        ]
        n_ties = len(valid_ties)
        if n_ties == 0:
            return {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}

        if n_ties > 25000:
            keep_idx = np.linspace(0, n_ties - 1, 25000, dtype=np.int64)
            valid_ties = [valid_ties[int(i)] for i in keep_idx]
            n_ties = len(valid_ties)

        n_params = 3 * n_strips
        A = np.zeros((n_ties, n_params), dtype=np.float64)
        b = np.zeros(n_ties, dtype=np.float64)

        for i, ts in enumerate(valid_ties):
            ia = self.strip_idx_map[ts.strip_a]
            ib = self.strip_idx_map[ts.strip_b]

            A[i, ia * 3 : ia * 3 + 3] = ts.normal_b
            A[i, ib * 3 : ib * 3 + 3] = -ts.normal_b
            b[i] = -ts.residual

        # Count tie-surface support per strip (under-observed strips stay at 0)
        strip_tie_counts = np.zeros(n_strips, dtype=np.int32)
        for ts in valid_ties:
            strip_tie_counts[self.strip_idx_map[ts.strip_a]] += 1
            strip_tie_counts[self.strip_idx_map[ts.strip_b]] += 1

        # Datum constraint: either pin explicit reference strip, or zero-mean network datum
        # (Zero-mean prevents chain drift across 100+ strip corridors and keeps unobserved strips aligned!)
        use_zero_mean = (self.ref_strip_id is None)
        fix_A = np.zeros((3, n_params), dtype=np.float64)
        if use_zero_mean:
            for idx in range(n_strips):
                if strip_tie_counts[idx] >= 10:
                    for k in range(3):
                        fix_A[k, idx * 3 + k] = 5.0
        else:
            ref_idx = self.strip_idx_map[self.ref_strip_id]
            for k in range(3):
                fix_A[k, ref_idx * 3 + k] = 1e4
        fix_b = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        # Anisotropic Tikhonov regularization: strong XY damping prevents ±10 cm horizontal
        # hallucinations on flat/valley terrain where normals are mostly vertical.
        min_ties_s1 = 10 if n_strips >= 4 else 5
        xy_reg = 2.0 if n_strips >= 4 else 0.15
        z_reg = 0.15 if n_strips >= 4 else 0.02
        reg_diag = np.empty(n_params, dtype=np.float64)
        for idx in range(n_strips):
            weak = strip_tie_counts[idx] < min_ties_s1
            reg_diag[idx * 3 + 0] = 1e3 if weak else xy_reg
            reg_diag[idx * 3 + 1] = 1e3 if weak else xy_reg
            reg_diag[idx * 3 + 2] = 1e3 if weak else z_reg
        reg_A = np.diag(reg_diag)
        reg_b = np.zeros(n_params, dtype=np.float64)

        # Tight Huber IRLS (5 iterations, delta=2 cm) rejects river water-penetration & canopy outliers
        huber_delta = 0.02 if n_strips >= 4 else 0.08
        weights = np.ones(n_ties, dtype=np.float64)
        solution = np.zeros(n_params, dtype=np.float64)
        for _ in range(5):
            sw = np.sqrt(weights)
            A_w = A * sw[:, None]
            b_w = b * sw
            A_full = np.vstack((A_w, fix_A, reg_A))
            b_full = np.concatenate((b_w, fix_b, reg_b))
            solution, _, _, _ = np.linalg.lstsq(A_full, b_full, rcond=None)
            res = np.abs(A @ solution - b)
            weights = np.where(res <= huber_delta, 1.0, huber_delta / np.maximum(res, 1e-6))

        results = {}
        for sid, idx in self.strip_idx_map.items():
            if strip_tie_counts[idx] < min_ties_s1:
                results[sid] = (0.0, 0.0, 0.0)
                continue
            dx = float(np.clip(solution[idx * 3 + 0], -0.5, 0.5))
            dy = float(np.clip(solution[idx * 3 + 1], -0.5, 0.5))
            dz = float(np.clip(solution[idx * 3 + 2], -0.35, 0.35))
            results[sid] = (dx, dy, dz)

        return results

    def _get_sensor_pose(self, strip_id: int, time_val: float,
                          point: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (sensor_pos, a_roll, a_pitch, a_yaw) for a point in strip_id.
        a_roll: along-track axis (flight direction)
        a_pitch: cross-track axis (wing axis)
        a_yaw: vertical axis (up)
        """
        traj = self.trajectories.get(strip_id)
        if traj is not None and len(traj.times) > 0:
            xs, ys, zs = traj.interpolate_position(np.array([time_val]))
            sensor_pos = np.array([xs[0], ys[0], zs[0]])
            _, _, q_yaw = traj.interpolate_attitude(np.array([time_val]))
            yaw_deg = float(q_yaw[0])
            yaw_rad = math.radians(yaw_deg)
            # Along track vector (azimuth clockwise from North / Y axis)
            # sin(yaw) is East (X), cos(yaw) is North (Y)
            a_roll = np.array([math.sin(yaw_rad), math.cos(yaw_rad), 0.0])
            a_pitch = np.array([math.cos(yaw_rad), -math.sin(yaw_rad), 0.0])
        else:
            # Fallback when no trajectory: assume default flight along Y (or estimated from centroid)
            sensor_pos = point + np.array([0.0, 0.0, 400.0])
            a_roll = np.array([0.0, 1.0, 0.0])
            a_pitch = np.array([1.0, 0.0, 0.0])

        a_yaw = np.array([0.0, 0.0, 1.0])
        return sensor_pos, a_roll, a_pitch, a_yaw

    def solve_step2_boresight(
        self,
        tie_surfaces: Sequence[TieSurface],
        current_shifts: Optional[Dict[int, Tuple[float, float, float]]] = None,
    ) -> Dict[int, Tuple[float, float, float]]:
        """
        Solve Step 2: Roll, Pitch, and Yaw boresight angles per strip.

        Displacement under small rotation vector around sensor center:
            δp = (θ_roll * a_roll + θ_pitch * a_pitch + θ_yaw * a_yaw) × r
        """
        n_strips = len(self.strip_ids)
        if n_strips <= 1 or not tie_surfaces:
            return {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}

        n_params = 3 * n_strips
        shifts = current_shifts or {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}

        valid_ties = [
            ts for ts in tie_surfaces
            if ts.strip_a in self.strip_idx_map and ts.strip_b in self.strip_idx_map
        ]
        n_ties = len(valid_ties)
        if n_ties == 0:
            return {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}

        # Subsample if excessively large to keep solving instantaneous (max 10,000)
        if n_ties > 25000:
            keep_idx = np.linspace(0, n_ties - 1, 25000, dtype=np.int64)
            valid_ties = [valid_ties[int(i)] for i in keep_idx]
            n_ties = len(valid_ties)

        # Vectorized batch-interpolation of sensor poses grouped by strip
        poses_a: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [None] * n_ties
        poses_b: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [None] * n_ties

        strip_a_map: Dict[int, List[Tuple[int, float]]] = {}
        strip_b_map: Dict[int, List[Tuple[int, float]]] = {}
        for i, ts in enumerate(valid_ties):
            strip_a_map.setdefault(ts.strip_a, []).append((i, ts.time_a))
            strip_b_map.setdefault(ts.strip_b, []).append((i, ts.time_b))

        for sid in self.strip_ids:
            traj = self.trajectories.get(sid)
            has_traj = (traj is not None and len(traj.times) > 0)

            # Strip A occurrences
            if sid in strip_a_map:
                items_a = strip_a_map[sid]
                sa = np.array(shifts.get(sid, (0.0, 0.0, 0.0)))
                if has_traj:
                    t_lo, t_hi = float(traj.times[0]) - 5.0, float(traj.times[-1]) + 5.0
                    q_times_a = np.array([t for _, t in items_a], dtype=np.float64)
                    xs, ys, zs = traj.interpolate_position(q_times_a)
                    _, _, yaws = traj.interpolate_attitude(q_times_a)
                    rads = np.deg2rad(yaws)
                    sin_y = np.sin(rads)
                    cos_y = np.cos(rads)
                    for k, (ts_idx, tv) in enumerate(items_a):
                        pa = valid_ties[ts_idx].point_a + sa
                        sp = np.array([xs[k], ys[k], zs[k]])
                        # Guard against mismatched trajectory (time outside traj or > 3 km away)
                        if tv < t_lo or tv > t_hi or float(np.linalg.norm(pa - sp)) > 3000.0:
                            poses_a[ts_idx] = (pa + np.array([0.0, 0.0, 400.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
                        else:
                            poses_a[ts_idx] = (sp, np.array([sin_y[k], cos_y[k], 0.0]), np.array([cos_y[k], -sin_y[k], 0.0]))
                else:
                    for ts_idx, _ in items_a:
                        pa = valid_ties[ts_idx].point_a + sa
                        sp = pa + np.array([0.0, 0.0, 400.0])
                        poses_a[ts_idx] = (sp, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))

            # Strip B occurrences
            if sid in strip_b_map:
                items_b = strip_b_map[sid]
                sb = np.array(shifts.get(sid, (0.0, 0.0, 0.0)))
                if has_traj:
                    t_lo, t_hi = float(traj.times[0]) - 5.0, float(traj.times[-1]) + 5.0
                    q_times_b = np.array([t for _, t in items_b], dtype=np.float64)
                    xs, ys, zs = traj.interpolate_position(q_times_b)
                    _, _, yaws = traj.interpolate_attitude(q_times_b)
                    rads = np.deg2rad(yaws)
                    sin_y = np.sin(rads)
                    cos_y = np.cos(rads)
                    for k, (ts_idx, tv) in enumerate(items_b):
                        cb = valid_ties[ts_idx].centroid_b + sb
                        sp = np.array([xs[k], ys[k], zs[k]])
                        if tv < t_lo or tv > t_hi or float(np.linalg.norm(cb - sp)) > 3000.0:
                            poses_b[ts_idx] = (cb + np.array([0.0, 0.0, 400.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
                        else:
                            poses_b[ts_idx] = (sp, np.array([sin_y[k], cos_y[k], 0.0]), np.array([cos_y[k], -sin_y[k], 0.0]))
                else:
                    for ts_idx, _ in items_b:
                        cb = valid_ties[ts_idx].centroid_b + sb
                        sp = cb + np.array([0.0, 0.0, 400.0])
                        poses_b[ts_idx] = (sp, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))

        # Fast pre-allocated matrix assembly
        A = np.zeros((n_ties, n_params), dtype=np.float64)
        b = np.zeros(n_ties, dtype=np.float64)
        a_yaw = np.array([0.0, 0.0, 1.0])

        for i, ts in enumerate(valid_ties):
            ia = self.strip_idx_map[ts.strip_a]
            ib = self.strip_idx_map[ts.strip_b]

            sa = np.array(shifts.get(ts.strip_a, (0.0, 0.0, 0.0)))
            sb = np.array(shifts.get(ts.strip_b, (0.0, 0.0, 0.0)))
            pa = ts.point_a + sa
            cb = ts.centroid_b + sb

            sensor_a, ar_a, ap_a = poses_a[i]
            sensor_b, ar_b, ap_b = poses_b[i]

            ra = pa - sensor_a
            rb = cb - sensor_b

            # Gradients along normal: (a_axis × r) · n
            A[i, ia * 3 + 0] = float(np.dot(np.cross(ar_a, ra), ts.normal_b))
            A[i, ia * 3 + 1] = float(np.dot(np.cross(ap_a, ra), ts.normal_b))
            A[i, ia * 3 + 2] = float(np.dot(np.cross(a_yaw, ra), ts.normal_b))

            A[i, ib * 3 + 0] = -float(np.dot(np.cross(ar_b, rb), ts.normal_b))
            A[i, ib * 3 + 1] = -float(np.dot(np.cross(ap_b, rb), ts.normal_b))
            A[i, ib * 3 + 2] = -float(np.dot(np.cross(a_yaw, rb), ts.normal_b))

            b[i] = -float(np.dot(pa - cb, ts.normal_b))

        # Count tie-surface support per strip (require >= 25 ties for 3-DOF boresight)
        strip_tie_counts = np.zeros(n_strips, dtype=np.int32)
        for ts in valid_ties:
            strip_tie_counts[self.strip_idx_map[ts.strip_a]] += 1
            strip_tie_counts[self.strip_idx_map[ts.strip_b]] += 1

        # Fix reference strip rotation to 0 if explicitly specified (zero-mean via ridge otherwise)
        fix_A = np.zeros((3, n_params), dtype=np.float64)
        if self.ref_strip_id is not None:
            ref_idx = self.strip_idx_map[self.ref_strip_id]
            for k in range(3):
                fix_A[k, ref_idx * 3 + k] = 1e5
        fix_b = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        # Strong radian-scaled Tikhonov damping prevents noisy angular overfitting on multi-strip surveys
        rp_reg = 80.0 if n_strips >= 4 else 15.0
        y_reg = 150.0 if n_strips >= 4 else 45.0
        reg_diag = np.empty(n_params, dtype=np.float64)
        for idx in range(n_strips):
            weak = strip_tie_counts[idx] < 25
            reg_diag[idx * 3 + 0] = 1e4 if weak else rp_reg   # Roll (rad)
            reg_diag[idx * 3 + 1] = 1e4 if weak else rp_reg   # Pitch (rad)
            reg_diag[idx * 3 + 2] = 1e4 if weak else y_reg    # Yaw (rad)
        reg_A = np.diag(reg_diag)
        reg_b = np.zeros(n_params, dtype=np.float64)

        # Tight Huber IRLS (5 iterations, delta=2 cm) rejects outlier tie-surfaces
        huber_delta = 0.02 if n_strips >= 4 else 0.08
        weights = np.ones(n_ties, dtype=np.float64)
        solution = np.zeros(n_params, dtype=np.float64)
        for _ in range(5):
            sw = np.sqrt(weights)
            A_w = A * sw[:, None]
            b_w = b * sw
            A_full = np.vstack((A_w, fix_A, reg_A))
            b_full = np.concatenate((b_w, fix_b, reg_b))
            solution, _, _, _ = np.linalg.lstsq(A_full, b_full, rcond=None)
            res = np.abs(A @ solution - b)
            weights = np.where(res <= huber_delta, 1.0, huber_delta / np.maximum(res, 1e-6))

        results = {}
        for sid, idx in self.strip_idx_map.items():
            if strip_tie_counts[idx] < 25:
                results[sid] = (0.0, 0.0, 0.0)
                continue
            # Convert solved radians to degrees with physical boresight sanity bounds
            droll = float(np.clip(np.rad2deg(solution[idx * 3 + 0]), -0.5, 0.5))
            dpitch = float(np.clip(np.rad2deg(solution[idx * 3 + 1]), -0.5, 0.5))
            dyaw = float(np.clip(np.rad2deg(solution[idx * 3 + 2]), -0.5, 0.5))
            results[sid] = (droll, dpitch, dyaw)

        return results

    def solve_step3_drift(
        self,
        tie_surfaces: Sequence[TieSurface],
        current_shifts: Optional[Dict[int, Tuple[float, float, float]]] = None,
        current_boresight: Optional[Dict[int, Tuple[float, float, float]]] = None,
        time_knot_interval: float = 10.0,
        smooth_weight: float = 1.0,
        huber_delta: float = 0.08,
    ) -> Dict[int, List[Tuple[float, ...]]]:
        """
        Solve Step 3: Regularized 6-DOF time-varying trajectory spline drift
        (ΔX(t), ΔY(t), ΔZ(t), ΔRoll(t), ΔPitch(t), ΔYaw(t)) with Huber IRLS.

        Handles dynamic IMU/GPS accuracy errors caused by strong aircraft movement
        or turbulence. When a trajectory is available for a strip, all 6 DOFs are
        solved smoothly along GPS time; without a trajectory, 3D XYZ drift is solved.
        """
        results: Dict[int, List[Tuple[float, ...]]] = {}
        shifts = current_shifts or {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}
        boresight = current_boresight or {sid: (0.0, 0.0, 0.0) for sid in self.strip_ids}
        from scipy import sparse
        from scipy.sparse.linalg import lsqr

        ayaw = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # 1. Allocate joint spline knot layout across all non-reference strips simultaneously
        # (Solving strips jointly eliminates the 2x overshoot bug where independent strips
        # both move toward each other's unadjusted positions!)
        multi_strip = (len(self.strip_ids) >= 4)
        min_obs_s3 = 25 if multi_strip else 15
        strip_layout: Dict[int, dict] = {}
        col_cursor = 0
        for sid in self.strip_ids:
            results[sid] = []
            if self.ref_strip_id is not None and sid == self.ref_strip_id:
                continue
            obs = [ts for ts in tie_surfaces if ts.strip_a == sid or ts.strip_b == sid]
            if len(obs) < min_obs_s3:
                continue
            times = [ts.time_a if ts.strip_a == sid else ts.time_b for ts in obs]
            t_min, t_max = min(times), max(times)
            duration = t_max - t_min
            if duration < max(time_knot_interval * 0.5, 1e-3):
                continue
            traj = self.trajectories.get(sid)
            has_traj = (traj is not None and len(traj.times) > 0)
            dof = 6 if has_traj else 3
            # Cap knots by observation density (~10 ties/knot) so knots never under-constrain & oscillate
            max_k_by_obs = max(2, len(obs) // 10)
            n_knots = max(2, min(30, max_k_by_obs, int(math.ceil(duration / max(time_knot_interval, 2.0))) + 1))
            strip_layout[sid] = {
                "col0": col_cursor,
                "dof": dof,
                "has_traj": has_traj,
                "n_knots": n_knots,
                "t_min": t_min,
                "t_max": t_max,
                "knot_times": np.linspace(t_min, t_max, n_knots),
            }
            col_cursor += n_knots * dof

        total_cols = col_cursor
        if total_cols == 0:
            return results

        # 2. Build joint observation sparse matrix A_obs and RHS b_obs
        valid_ties = [
            ts for ts in tie_surfaces
            if (ts.strip_a in strip_layout or ts.strip_b in strip_layout)
        ]
        n_obs = len(valid_ties)
        if n_obs == 0:
            return results

        obs_rows: List[int] = []
        obs_cols: List[int] = []
        obs_vals: List[float] = []
        b_obs = np.zeros(n_obs, dtype=np.float64)

        def _safe_sensor_pose(sid: int, t_val: float, pt: np.ndarray):
            traj = self.trajectories.get(sid)
            if traj is not None and len(traj.times) > 0:
                if float(traj.times[0]) - 5.0 <= t_val <= float(traj.times[-1]) + 5.0:
                    sp, ar, ap, _ = self._get_sensor_pose(sid, t_val, pt)
                    if float(np.linalg.norm(pt - sp)) <= 3000.0:
                        return sp, ar, ap
            return pt + np.array([0.0, 0.0, 400.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])

        for row_i, ts in enumerate(valid_ties):
            sa = np.array(shifts.get(ts.strip_a, (0.0, 0.0, 0.0)))
            sb = np.array(shifts.get(ts.strip_b, (0.0, 0.0, 0.0)))
            pa = ts.point_a + sa
            cb = ts.centroid_b + sb

            ba = boresight.get(ts.strip_a, (0.0, 0.0, 0.0))
            if abs(ba[0]) > 1e-6 or abs(ba[1]) > 1e-6 or abs(ba[2]) > 1e-6:
                sensor_a, ar_a, ap_a = _safe_sensor_pose(ts.strip_a, ts.time_a, pa)
                ra = pa - sensor_a
                pa += np.cross(math.radians(ba[0]) * ar_a + math.radians(ba[1]) * ap_a + math.radians(ba[2]) * ayaw, ra)

            bb = boresight.get(ts.strip_b, (0.0, 0.0, 0.0))
            if abs(bb[0]) > 1e-6 or abs(bb[1]) > 1e-6 or abs(bb[2]) > 1e-6:
                sensor_b, ar_b, ap_b = _safe_sensor_pose(ts.strip_b, ts.time_b, cb)
                rb = cb - sensor_b
                cb += np.cross(math.radians(bb[0]) * ar_b + math.radians(bb[1]) * ap_b + math.radians(bb[2]) * ayaw, rb)

            n_vec = ts.normal_b
            b_obs[row_i] = -float(np.dot(pa - cb, n_vec))

            for sid, t_obs, sign, pt_ref in (
                (ts.strip_a, ts.time_a, +1.0, pa),
                (ts.strip_b, ts.time_b, -1.0, cb),
            ):
                lay = strip_layout.get(sid)
                if lay is None:
                    continue
                n_k = lay["n_knots"]
                dof = lay["dof"]
                c0 = lay["col0"]
                pos = (t_obs - lay["t_min"]) / (lay["t_max"] - lay["t_min"] + 1e-9) * (n_k - 1)
                k0 = min(max(0, int(math.floor(pos))), n_k - 2)
                alpha = pos - k0
                w0, w1 = 1.0 - alpha, alpha
                base0 = c0 + k0 * dof
                base1 = c0 + (k0 + 1) * dof

                for c in range(3):
                    nv = float(n_vec[c])
                    if nv != 0.0:
                        obs_rows.append(row_i); obs_cols.append(base0 + c); obs_vals.append(sign * w0 * nv)
                        obs_rows.append(row_i); obs_cols.append(base1 + c); obs_vals.append(sign * w1 * nv)

                if lay["has_traj"]:
                    sensor_p, ar, ap = _safe_sensor_pose(sid, t_obs, pt_ref)
                    r_vec = pt_ref - sensor_p
                    g_r = float(np.dot(np.cross(ar, r_vec), n_vec))
                    g_p = float(np.dot(np.cross(ap, r_vec), n_vec))
                    g_y = float(np.dot(np.cross(ayaw, r_vec), n_vec))
                    for d_off, g_val in ((3, g_r), (4, g_p), (5, g_y)):
                        if g_val != 0.0:
                            obs_rows.append(row_i); obs_cols.append(base0 + d_off); obs_vals.append(sign * w0 * g_val)
                            obs_rows.append(row_i); obs_cols.append(base1 + d_off); obs_vals.append(sign * w1 * g_val)

        A_obs = sparse.csr_matrix((obs_vals, (obs_rows, obs_cols)), shape=(n_obs, total_cols), dtype=np.float64)

        # 3. Build joint smoothness (1st + 2nd derivative) + physical Tikhonov ridge matrix
        reg_rows: List[int] = []
        reg_cols: List[int] = []
        reg_vals: List[float] = []
        r_cur = 0
        if multi_strip:
            dof_smooth = [smooth_weight * 6.0, smooth_weight * 6.0, smooth_weight * 3.0,
                          smooth_weight * 120.0, smooth_weight * 120.0, smooth_weight * 180.0]
            dof_ridge = [3.0, 3.0, 1.0, 100.0, 100.0, 180.0]
            eff_huber = min(huber_delta, 0.02)
        else:
            dof_smooth = [smooth_weight * 3.0, smooth_weight * 3.0, smooth_weight * 1.5,
                          smooth_weight * 50.0, smooth_weight * 50.0, smooth_weight * 50.0]
            dof_ridge = [0.8, 0.8, 0.25, 25.0, 25.0, 45.0]
            eff_huber = huber_delta

        for sid, lay in strip_layout.items():
            n_k = lay["n_knots"]
            dof = lay["dof"]
            c0 = lay["col0"]
            # 2nd derivative curvature penalty
            for k in range(max(0, n_k - 2)):
                for d in range(dof):
                    sw = dof_smooth[d]
                    reg_rows.extend((r_cur, r_cur, r_cur))
                    reg_cols.extend((c0 + k * dof + d, c0 + (k + 1) * dof + d, c0 + (k + 2) * dof + d))
                    reg_vals.extend((sw, -2.0 * sw, sw))
                    r_cur += 1
            # 1st derivative slope penalty (prevents wild knot-to-knot jumps on multi-strip surveys)
            if multi_strip:
                for k in range(max(0, n_k - 1)):
                    for d in range(dof):
                        sw = dof_smooth[d] * 0.5
                        reg_rows.extend((r_cur, r_cur))
                        reg_cols.extend((c0 + k * dof + d, c0 + (k + 1) * dof + d))
                        reg_vals.extend((sw, -sw))
                        r_cur += 1
            # Tikhonov ridge toward zero drift
            for k in range(n_k):
                for d in range(dof):
                    reg_rows.append(r_cur)
                    reg_cols.append(c0 + k * dof + d)
                    reg_vals.append(dof_ridge[d])
                    r_cur += 1

        A_reg = sparse.csr_matrix((reg_vals, (reg_rows, reg_cols)), shape=(r_cur, total_cols), dtype=np.float64)
        b_reg = np.zeros(r_cur, dtype=np.float64)

        # 4. Joint Robust Huber IRLS via sparse LSQR (4 iterations)
        weights = np.ones(n_obs, dtype=np.float64)
        sol = np.zeros(total_cols, dtype=np.float64)
        for _ in range(4):
            sw_diag = sparse.diags(np.sqrt(weights))
            A_full = sparse.vstack((sw_diag @ A_obs, A_reg), format="csc")
            b_full = np.concatenate((np.sqrt(weights) * b_obs, b_reg))
            sol = lsqr(A_full, b_full, atol=1e-7, btol=1e-7, iter_lim=400)[0]
            res = np.abs(A_obs @ sol - b_obs)
            weights = np.where(res <= eff_huber, 1.0, eff_huber / np.maximum(res, 1e-9))

        # 5. Extract per-strip bounded spline knots
        max_xy = 0.15 if multi_strip else 0.25
        max_z = 0.12 if multi_strip else 0.15
        max_ang = 0.15 if multi_strip else 0.25
        for sid, lay in strip_layout.items():
            n_k = lay["n_knots"]
            dof = lay["dof"]
            c0 = lay["col0"]
            k_times = lay["knot_times"]
            nodes: List[Tuple[float, ...]] = []
            for k in range(n_k):
                base = c0 + k * dof
                dx_k = float(np.clip(sol[base + 0], -max_xy, max_xy))
                dy_k = float(np.clip(sol[base + 1], -max_xy, max_xy))
                dz_k = float(np.clip(sol[base + 2], -max_z, max_z))
                if lay["has_traj"]:
                    dr_k = float(np.clip(np.rad2deg(sol[base + 3]), -max_ang, max_ang))
                    dp_k = float(np.clip(np.rad2deg(sol[base + 4]), -max_ang, max_ang))
                    dyw_k = float(np.clip(np.rad2deg(sol[base + 5]), -max_ang, max_ang))
                    nodes.append((float(k_times[k]), dx_k, dy_k, dz_k, dr_k, dp_k, dyw_k))
                else:
                    nodes.append((float(k_times[k]), dx_k, dy_k, dz_k))
            results[sid] = nodes

        return results

    def solve_step4_spatial_smoothing(
        self,
        tie_surfaces: Sequence[TieSurface],
        corrections: Dict[int, StripCorrection],
        smoothing: float = 2.0,
        max_shift_m: float = 0.5,
    ) -> Dict[int, Optional[SpatialResidualField]]:
        """
        Solve Step 4: Non-rigid 2D Thin-Plate Spline (TPS) spatial residual smoothing.

        Computes post-Step-1/2/3 tie residuals and fits a smooth 2D displacement field
        (dx, dy, dz) per non-reference strip to eliminate remaining local surface ripples
        or align strips when no trajectory is available.
        """
        fields: Dict[int, Optional[SpatialResidualField]] = {sid: None for sid in self.strip_ids}
        if not tie_surfaces:
            return fields

        # Precompute post-Step-1/2/3 tie residuals
        per_strip_xy: Dict[int, List[np.ndarray]] = {sid: [] for sid in self.strip_ids}
        per_strip_dxyz: Dict[int, List[np.ndarray]] = {sid: [] for sid in self.strip_ids}

        for ts in tie_surfaces:
            ca = corrections.get(ts.strip_a)
            cb = corrections.get(ts.strip_b)
            if ca is None or cb is None:
                continue

            xa, ya, za = apply_strip_corrections(
                np.array([ts.point_a[0]]), np.array([ts.point_a[1]]), np.array([ts.point_a[2]]),
                np.array([ts.time_a]), ca, trajectory=self.trajectories.get(ts.strip_a),
            )
            xb, yb, zb = apply_strip_corrections(
                np.array([ts.centroid_b[0]]), np.array([ts.centroid_b[1]]), np.array([ts.centroid_b[2]]),
                np.array([ts.time_b]), cb, trajectory=self.trajectories.get(ts.strip_b),
            )
            pa = np.array([xa[0], ya[0], za[0]])
            pb = np.array([xb[0], yb[0], zb[0]])
            res = float(np.dot(pa - pb, ts.normal_b))
            # Ignore extreme outliers (> max_shift_m * 2)
            if abs(res) > max_shift_m * 2.0:
                continue
            corr_vec = -res * ts.normal_b
            if ts.strip_a != self.ref_strip_id:
                w = 1.0 if ts.strip_b == self.ref_strip_id else 0.5
                per_strip_xy[ts.strip_a].append(pa[:2])
                per_strip_dxyz[ts.strip_a].append(w * corr_vec)
            if ts.strip_b != self.ref_strip_id:
                w = 1.0 if ts.strip_a == self.ref_strip_id else 0.5
                per_strip_xy[ts.strip_b].append(pb[:2])
                per_strip_dxyz[ts.strip_b].append(-w * corr_vec)

        for sid in self.strip_ids:
            if sid == self.ref_strip_id:
                continue
            if len(per_strip_xy[sid]) < 6:
                continue
            try:
                xy = np.vstack(per_strip_xy[sid])
                dxyz = np.vstack(per_strip_dxyz[sid])
                fields[sid] = SpatialResidualField(xy, dxyz, smoothing=smoothing, max_shift_m=max_shift_m)
            except Exception as exc:
                logger.warning("Step 4 TPS fit failed for strip %s: %s", sid, exc)
        return fields


# ═══════════════════════════════════════════════════════════════════════
# Point Cloud Transformation
# ═══════════════════════════════════════════════════════════════════════

def rodrigues_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """3D rotation matrix for a rotation of angle_rad around unit axis."""
    nrm = np.linalg.norm(axis)
    if nrm < 1e-9 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = axis / nrm
    K = np.array([
        [0, -u[2], u[1]],
        [u[2], 0, -u[0]],
        [-u[1], u[0], 0]
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def apply_strip_corrections(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    times: np.ndarray,
    correction: StripCorrection,
    trajectory: Optional[Trajectory] = None,
    strip_origin: Optional[Tuple[float, float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply solved Step 1 (XYZ), Step 2 (Boresight), and Step 3 (Drift) corrections
    to a set of points belonging to a specific strip.
    """
    out_x = xs.copy()
    out_y = ys.copy()
    out_z = zs.copy()

    # Step 2: Boresight rotations around scanner center (per-point heading, matches Step 2 Jacobian exactly)
    if abs(correction.droll) > 1e-6 or abs(correction.dpitch) > 1e-6 or abs(correction.dyaw) > 1e-6:
        roll_rad = math.radians(correction.droll)
        pitch_rad = math.radians(correction.dpitch)
        yaw_rad = math.radians(correction.dyaw)

        if trajectory is not None and len(times) > 0 and len(trajectory.times) > 0:
            tx, ty, tz = trajectory.interpolate_position(times)
            _, _, q_yaw = trajectory.interpolate_attitude(times)
            t_lo, t_hi = float(trajectory.times[0]) - 5.0, float(trajectory.times[-1]) + 5.0
            dist_sq = (out_x - tx) ** 2 + (out_y - ty) ** 2 + (out_z - tz) ** 2
            bad = (times < t_lo) | (times > t_hi) | (dist_sq > 9_000_000.0)
            if np.any(bad):
                tx = np.where(bad, out_x, tx)
                ty = np.where(bad, out_y, ty)
                tz = np.where(bad, out_z + 400.0, tz)
                q_yaw = np.where(bad, 0.0, q_yaw)
            y_rad = np.deg2rad(q_yaw)
            sin_y = np.sin(y_rad)
            cos_y = np.cos(y_rad)
        else:
            tx = out_x.copy()
            ty = out_y.copy()
            tz = out_z + 400.0
            sin_y = np.zeros_like(out_x)
            cos_y = np.ones_like(out_x)

        # Small-angle rotation vector ω = roll*a_roll + pitch*a_pitch + yaw*a_yaw
        # Matches Step 2 Jacobian: δp = ω × r (exact per-point heading, zero 0°/360° wraparound bug)
        wx = roll_rad * sin_y + pitch_rad * cos_y
        wy = roll_rad * cos_y - pitch_rad * sin_y
        wz = np.full_like(out_x, yaw_rad)

        rx = out_x - tx
        ry = out_y - ty
        rz = out_z - tz

        out_x = out_x + (wy * rz - wz * ry)
        out_y = out_y + (wz * rx - wx * rz)
        out_z = out_z + (wx * ry - wy * rx)

    # Step 1: Bulk XYZ shift
    out_x += correction.dx
    out_y += correction.dy
    out_z += correction.dz

    # Step 3: Trajectory drift spline (3-DOF XYZ or 6-DOF XYZ + RPY)
    # Taper smoothly to 0 over 5 s outside observed [t_min, t_max] so unobserved strip ends never extrapolate!
    if correction.drift_nodes and len(times) > 0:
        knot_times = np.array([node[0] for node in correction.drift_nodes], dtype=np.float64)
        knot_dx = np.array([node[1] for node in correction.drift_nodes], dtype=np.float64)
        knot_dy = np.array([node[2] for node in correction.drift_nodes], dtype=np.float64)
        knot_dz = np.array([node[3] for node in correction.drift_nodes], dtype=np.float64)
        kt_pad = np.concatenate(([knot_times[0] - 5.0], knot_times, [knot_times[-1] + 5.0]))
        out_x += np.interp(times, kt_pad, np.concatenate(([0.0], knot_dx, [0.0])))
        out_y += np.interp(times, kt_pad, np.concatenate(([0.0], knot_dy, [0.0])))
        out_z += np.interp(times, kt_pad, np.concatenate(([0.0], knot_dz, [0.0])))

        if len(correction.drift_nodes[0]) >= 7 and trajectory is not None and len(trajectory.times) > 0:
            k_dr = np.deg2rad(np.array([node[4] for node in correction.drift_nodes], dtype=np.float64))
            k_dp = np.deg2rad(np.array([node[5] for node in correction.drift_nodes], dtype=np.float64))
            k_dyw = np.deg2rad(np.array([node[6] for node in correction.drift_nodes], dtype=np.float64))
            dr_t = np.interp(times, kt_pad, np.concatenate(([0.0], k_dr, [0.0])))
            dp_t = np.interp(times, kt_pad, np.concatenate(([0.0], k_dp, [0.0])))
            dyw_t = np.interp(times, kt_pad, np.concatenate(([0.0], k_dyw, [0.0])))
            if np.max(np.abs(dr_t)) > 1e-8 or np.max(np.abs(dp_t)) > 1e-8 or np.max(np.abs(dyw_t)) > 1e-8:
                tx, ty, tz = trajectory.interpolate_position(times)
                _, _, q_yaw = trajectory.interpolate_attitude(times)
                t_lo, t_hi = float(trajectory.times[0]) - 5.0, float(trajectory.times[-1]) + 5.0
                dist_sq = (out_x - tx) ** 2 + (out_y - ty) ** 2 + (out_z - tz) ** 2
                bad = (times < t_lo) | (times > t_hi) | (dist_sq > 9_000_000.0)
                if np.any(bad):
                    dr_t = np.where(bad, 0.0, dr_t)
                    dp_t = np.where(bad, 0.0, dp_t)
                    dyw_t = np.where(bad, 0.0, dyw_t)
                yaw_r = np.deg2rad(q_yaw)
                sy, cy = np.sin(yaw_r), np.cos(yaw_r)
                rx, ry, rz = out_x - tx, out_y - ty, out_z - tz
                # Linearized small-angle rotation vector ω(t) = dr*a_roll + dp*a_pitch + dyw*a_yaw
                wx = dr_t * sy + dp_t * cy
                wy = dr_t * cy - dp_t * sy
                wz = dyw_t
                # δp = ω × r
                out_x += wy * rz - wz * ry
                out_y += wz * rx - wx * rz
                out_z += wx * ry - wy * rx

    # Step 4: Non-rigid spatial residual smoothing (TPS)
    if correction.spatial_field is not None and len(out_x) > 0:
        sdx, sdy, sdz = correction.spatial_field.evaluate(out_x, out_y)
        out_x += sdx
        out_y += sdy
        out_z += sdz

    return out_x, out_y, out_z
