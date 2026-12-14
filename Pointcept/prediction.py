import argparse
import json
import os
import sys
import glob
import numpy as np
import torch
import torch.nn.functional as F
import copy
from collections import OrderedDict
import laspy

# Pointcept imports
from pointcept.engines.defaults import default_config_parser, default_setup
from pointcept.models.builder import build_model
from pointcept.utils.logger import get_root_logger
from pointcept.datasets.transform import Compose
from pointcept.datasets import collate_fn

from scipy.spatial import cKDTree
from noisefilter import (build_ground_model, get_heights_above_ground, get_ground_elevation,
                        apply_headless_filter, run_interactive_filter, get_interactive_sample,
                        load_filter_settings, save_filter_settings)
from postclassification import refine_classifications

def parse_args():
    parser = argparse.ArgumentParser("Pointcept Predictor for LAS files")
    parser.add_argument("--folder", type=str, default="", help="Folder containing .las files")
    parser.add_argument("--worker_stdin", action="store_true", help="Persistent worker mode: read JSON-line tile jobs from stdin")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint (e.g., model_best.pth)")
    parser.add_argument("--config_file", type=str, default="configs/dales/ptv3_als_7ch_7cls.py", help="Model config file")
    parser.add_argument("--noise_filter", choices=["yes", "no", "interactive"], default="interactive", help="Enable noise filtering")
    parser.add_argument("--smoothing", choices=["yes", "no"], default="yes", help="Enable majority voting smoothing")
    parser.add_argument("--post_process", choices=["yes", "no"], default="no", help="Enable post-classification geometric refinement")
    parser.add_argument("--show_thinned", choices=["yes", "no"], default="no", help="Show the thinned point cloud before prediction")
    parser.add_argument("--show_predicted", choices=["yes", "no"], default="no", help="Show the thinned cloud with predictions before saving")
    parser.add_argument("--voxel_size", type=float, default=0.15, help="Voxel size for density normalization (use > line spacing)")
    parser.add_argument("--sample_mode", choices=["voxel", "random", "fps", "poisson"], default="voxel", help="Sampling strategy for density normalization")
    parser.add_argument("--target_pts", type=int, default=1000000, help="Target number of points for random/fps sampling")
    parser.add_argument("--intensity_scale", type=float, default=61430.0, help="Physical max intensity of your scanner to normalize to 0-1.")
    parser.add_argument("--tta", type=int, choices=[1, 2, 4], default=1, help="Test-time Z-rotation augmentation passes (1, 2, or 4)")
    parser.add_argument("--min_confidence", type=float, default=0.0, help="Minimum softmax probability (0.0-0.99); points below this threshold are assigned to ASPRS Class 1 (Unclassified)")
    parser.add_argument("--options", nargs="+", action="append", help="override some settings in the used config")
    return parser.parse_args()

def _show_pcd_worker(points, colors, window_name):
    import open3d as o3d
    pcd_show = o3d.geometry.PointCloud()
    pcd_show.points = o3d.utility.Vector3dVector(points)
    if colors is not None:
        pcd_show.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd_show], window_name=window_name)

def show_pcd_isolated(points, colors, window_name):
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    p = ctx.Process(target=_show_pcd_worker, args=(points, colors, window_name))
    p.start()
    p.join()

def smooth_predictions(points, preds, k=15, z_threshold=1.5, num_classes=8, protected_classes=()):
    """
    Vectorized edge-preserving k-NN majority voting smoothing.
    Protects thin utility classes (Power lines, Poles) from being erased by nearby trees/ground.
    """
    n = len(preds)
    if n <= 1:
        return preds.copy()
    k_eff = min(k, n)
    print(f"Applying edge-preserving k-NN (k={k_eff}, dZ={z_threshold}m, protected={protected_classes}) smoothing...")
    tree = cKDTree(points)
    _, indices = tree.query(points, k=k_eff, workers=-1)
    if k_eff == 1:
        return preds.copy()

    n_cls = max(int(num_classes), int(preds.max()) + 1)
    z_all = points[:, 2]
    smoothed = np.empty_like(preds)
    chunk = 100_000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        idx_c = indices[start:end]
        valid = np.abs(z_all[idx_c] - z_all[start:end, None]) < z_threshold
        nbr_preds = preds[idx_c]
        votes = np.zeros((end - start, n_cls), dtype=np.int16)
        for c in range(n_cls):
            votes[:, c] = ((nbr_preds == c) & valid).sum(axis=1)
        has_valid = valid.any(axis=1)
        best = np.argmax(votes, axis=1).astype(preds.dtype)
        smoothed[start:end] = np.where(has_valid, best, preds[start:end])

    if protected_classes:
        prot_mask = np.isin(preds, protected_classes)
        smoothed[prot_mask] = preds[prot_mask]
    return smoothed


def _voxel_downsample_numpy(points_f64, intensities_f32, voxel_size, returns_f32=None):
    """
    Single-pass O(N) vectorized centroid + intensity (+ optional return features) averaging in float64.
    Also returns `inverse` mapping each original point directly to its exact voxel index.
    """
    min_c = points_f64.min(axis=0)
    gc = np.floor((points_f64 - min_c) / voxel_size).astype(np.int64)
    # Contiguous 24-byte structured view for exact collision-free 3D integer hashing
    gc_c = np.ascontiguousarray(gc)
    keys = gc_c.view(np.dtype((np.void, gc_c.dtype.itemsize * 3))).ravel()
    _, first_idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    n_vox = len(first_idx)
    pts_out = np.empty((n_vox, 3), dtype=np.float64)
    # Subtract min_c before bincount weighting to keep full float64 precision on UTM coords
    rel = points_f64 - min_c
    for ax in range(3):
        pts_out[:, ax] = (np.bincount(inverse, weights=rel[:, ax]) / counts) + min_c[ax]
    int_out = (np.bincount(inverse, weights=intensities_f32.astype(np.float64)) / counts).astype(np.float32)
    if returns_f32 is None:
        return pts_out, int_out, None, inverse
    ret_out = np.empty((n_vox, returns_f32.shape[1]), dtype=np.float32)
    for ch in range(returns_f32.shape[1]):
        ret_out[:, ch] = (np.bincount(inverse, weights=returns_f32[:, ch].astype(np.float64)) / counts).astype(np.float32)
    return pts_out, int_out, ret_out, inverse


def _upsample_predictions_knn(valid_points, pred_classes, full_points, k=5, num_classes=8):
    """Multi-threaded cKDTree + vectorized majority-vote upsampling (replaces slow scipy.stats.mode)."""
    n_full = len(full_points)
    k_eff = min(k, len(valid_points))
    tree = cKDTree(valid_points)
    _, ii = tree.query(full_points, k=k_eff, workers=-1)
    if k_eff == 1:
        return pred_classes[ii]
    n_cls = max(int(num_classes), int(pred_classes.max()) + 1)
    out = np.empty(n_full, dtype=pred_classes.dtype)
    chunk = 200_000
    for start in range(0, n_full, chunk):
        end = min(start + chunk, n_full)
        nbr = pred_classes[ii[start:end]]
        votes = np.zeros((end - start, n_cls), dtype=np.int16)
        for c in range(n_cls):
            votes[:, c] = (nbr == c).sum(axis=1)
        out[start:end] = np.argmax(votes, axis=1)
    return out

# Global state to store persistent filter parameters across tiles
persistent_filter_config = {
    "params": None,
    "active": None,
    "apply_to_all": False,
    "max_gui_points": 25000000
}

def predict_las(las_file_path, model, transform, cfg, args, out_path_override=None):
    print(f"Loading {las_file_path}...")
    las = laspy.read(las_file_path)
    
    points = np.array(las.xyz, dtype=np.float64)
    intensities = np.array(las.intensity, dtype=np.float32)
    if len(points) == 0:
        return None
    
    try:
        return_num = np.array(las.return_number.array if hasattr(las.return_number, 'array') else las.return_number)
        total_returns = np.array(las.number_of_returns.array if hasattr(las.number_of_returns, 'array') else las.number_of_returns)
    except Exception:
        print("  ! Warning: Return number information missing.")
        return_num = np.ones(len(points), dtype=np.uint8)
        total_returns = np.ones(len(points), dtype=np.uint8)

    global persistent_filter_config
    if persistent_filter_config["params"] is None:
        saved = load_filter_settings()
        if saved:
            persistent_filter_config["params"] = saved.get("params")
            persistent_filter_config["active"] = saved.get("active")
            persistent_filter_config["max_gui_points"] = max(saved.get("max_gui_points", 25000000), 25000000)

    if args.noise_filter == "yes":
        keep_mask, ground_model = apply_headless_filter(points, intensities, 
                                         persistent_filter_config["params"], 
                                         persistent_filter_config["active"],
                                         return_num=return_num,
                                         total_returns=total_returns)
    elif args.noise_filter == "interactive":
        if persistent_filter_config["apply_to_all"]:
            keep_mask, ground_model = apply_headless_filter(points, intensities, 
                                             persistent_filter_config["params"], 
                                             persistent_filter_config["active"],
                                             return_num=return_num,
                                             total_returns=total_returns)
        else:
            gui_pts, gui_int, gui_ret, gui_tot, is_sampled = get_interactive_sample(
                points, intensities, return_num, total_returns,
                max_points=persistent_filter_config["max_gui_points"]
            )
            keep_mask_gui, params, active, apply_to_all = run_interactive_filter(
                gui_pts, gui_int,
                initial_params=persistent_filter_config["params"],
                initial_active=persistent_filter_config["active"],
                return_num=gui_ret,
                total_returns=gui_tot
            )
            if params:
                persistent_filter_config["params"] = params
                persistent_filter_config["active"] = active
                save_filter_settings({
                    "params": params, 
                    "active": active,
                    "max_gui_points": persistent_filter_config["max_gui_points"]
                }) 
            if apply_to_all:
                persistent_filter_config["apply_to_all"] = True
            
            keep_mask, ground_model = apply_headless_filter(points, intensities, 
                                             persistent_filter_config["params"], 
                                             persistent_filter_config["active"],
                                             return_num=return_num,
                                             total_returns=total_returns)
    else:
        keep_mask = None
        ground_model = build_ground_model(points, return_num, total_returns)

    # Build per-point return features [return_ratio, is_multi_return] for 7-channel models
    ret_ratio_all = np.clip(
        return_num.astype(np.float32) / np.maximum(total_returns, 1).astype(np.float32), 0.0, 1.0
    )
    is_multi_all = (total_returns > 1).astype(np.float32)
    returns_all = np.stack([ret_ratio_all, is_multi_all], axis=1)

    if keep_mask is None:
        valid_points_full = points
        valid_intensities_full = intensities
        valid_returns_full = returns_all
        valid_indices_full = None
    else:
        valid_points_full = points[keep_mask]
        valid_intensities_full = intensities[keep_mask]
        valid_returns_full = returns_all[keep_mask]
        valid_indices_full = np.where(keep_mask)[0]

    use_hag_feature = getattr(cfg.model.backbone, "in_channels", 4) >= 5
    use_returns_feature = getattr(cfg.model.backbone, "in_channels", 4) >= 7

    # Adaptive Density Normalization
    print(f"Normalizing density (mode: {args.sample_mode})...")
    voxel_inverse = None
    if args.sample_mode in ("voxel", "poisson"):
        valid_points, valid_intensities, valid_returns, voxel_inverse = _voxel_downsample_numpy(
            valid_points_full,
            valid_intensities_full,
            args.voxel_size,
            returns_f32=valid_returns_full if use_returns_feature else None,
        )
        subsampled = True
    elif args.sample_mode == "random":
        target_n = min(args.target_pts, len(valid_points_full))
        idx = np.random.choice(len(valid_points_full), target_n, replace=False)
        valid_points = valid_points_full[idx]
        valid_intensities = valid_intensities_full[idx].astype(np.float32)
        valid_returns = valid_returns_full[idx] if use_returns_feature else None
        subsampled = True
    else:
        valid_points = valid_points_full
        valid_intensities = valid_intensities_full
        valid_returns = valid_returns_full if use_returns_feature else None
        subsampled = False

    if args.show_thinned == "yes":
        print("Displaying thinned point cloud (Close window to continue)...")
        colors = np.tile([0.5, 0.5, 0.5], (len(valid_points), 1))
        show_pcd_isolated(valid_points, colors, "Thinned Point Cloud")

    # Prediction (pre-bucketed 25m cells + zero redundant trailing blocks + optional Z-rotation TTA)
    global_pred_logits = np.zeros((len(valid_points), cfg.data.num_classes), dtype=np.float32)
    visited = np.zeros(len(valid_points), dtype=bool)
    model.eval()
    tta_angles = (0.0,) if args.tta == 1 else ((0.0, np.pi) if args.tta == 2 else (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi))

    min_x, max_x = float(np.min(valid_points[:, 0])), float(np.max(valid_points[:, 0]))
    min_y, max_y = float(np.min(valid_points[:, 1])), float(np.max(valid_points[:, 1]))
    block_size = 50.0
    stride = 25.0

    blocks_x = max(1, int(np.ceil(max(0.0, (max_x - min_x) - block_size) / stride)) + 1)
    blocks_y = max(1, int(np.ceil(max(0.0, (max_y - min_y) - block_size) / stride)) + 1)
    print(f"Processing {blocks_x * blocks_y} blocks (50m size, 25m stride, TTA={args.tta})...")

    # Pre-bucket points into 25m x 25m stride cells once (O(N) instead of O(blocks * N))
    cell_x = np.floor((valid_points[:, 0] - min_x) / stride).astype(np.int32)
    cell_y = np.floor((valid_points[:, 1] - min_y) / stride).astype(np.int32)
    n_cx = int(cell_x.max()) + 1
    n_cy = int(cell_y.max()) + 1
    cell_id = cell_x * n_cy + cell_y
    c_order = np.argsort(cell_id)
    c_sorted = cell_id[c_order]
    c_uniq, c_starts = np.unique(c_sorted, return_index=True)
    c_ends = np.append(c_starts[1:], len(c_order))
    cell_buckets = {int(cid): c_order[s:e] for cid, s, e in zip(c_uniq, c_starts, c_ends)}

    for bx in range(blocks_x):
        for by in range(blocks_y):
            x_start = min_x + bx * stride
            y_start = min_y + by * stride

            # A 50m block at (bx, by) spans 25m cells {bx, bx+1} x {by, by+1}
            parts = []
            for dcx in (0, 1):
                for dcy in (0, 1):
                    b_arr = cell_buckets.get((bx + dcx) * n_cy + (by + dcy))
                    if b_arr is not None:
                        parts.append(b_arr)
            if not parts:
                continue
            block_idx = np.concatenate(parts) if len(parts) > 1 else parts[0]
            if len(block_idx) < 10:
                continue

            block_points = valid_points[block_idx].copy()
            block_intensities = valid_intensities[block_idx]
            block_returns = valid_returns[block_idx] if valid_returns is not None else None

            z_floors = get_ground_elevation(block_points, ground_model)

            # Normalization to match training data observed in coord.npy (-25 to 25 range)
            block_points[:, 0] -= (x_start + 25.0)
            block_points[:, 1] -= (y_start + 25.0)

            if use_hag_feature:
                # 5-channel unified mode: keep coord[:, 2] unwarped (Z - robust_block_min_Z) and pass HAG separately.
                # Use min(z_floors) instead of raw min(Z) so a single underground noise outlier (e.g. Z=-373m)
                # cannot shift the entire 50m block to the upper Z clip!
                block_hag = np.clip(block_points[:, 2] - z_floors, 0.0, 100.0).reshape(-1, 1).astype(np.float32)
                z_ref = float(np.min(z_floors))
                block_points[:, 2] = np.clip(block_points[:, 2] - z_ref, 0.0, 120.0)
            else:
                # Legacy 4-channel mode: Z Normalization via Height Above Ground (HAG)
                block_hag = None
                block_points[:, 2] -= z_floors
                block_points[:, 2] = np.clip(block_points[:, 2], 0, 100.0)

            dist_x = np.abs(block_points[:, 0]) / (block_size / 2)
            dist_y = np.abs(block_points[:, 1]) / (block_size / 2)
            weights = (1.0 - np.maximum(dist_x, dist_y)) ** 2
            weights = np.clip(weights, 0.01, 1.0)

            norm_intensities = np.clip(block_intensities / args.intensity_scale, 0, 1).reshape([-1, 1]).astype(np.float32)
            base_coord = block_points.astype(np.float32)

            block_probs = np.zeros((len(block_points), cfg.data.num_classes), dtype=np.float32)
            for ang in tta_angles:
                if ang == 0.0:
                    rot_coord = base_coord
                else:
                    c, s = float(np.cos(ang)), float(np.sin(ang))
                    rot_coord = base_coord.copy()
                    rot_coord[:, 0] = c * base_coord[:, 0] - s * base_coord[:, 1]
                    rot_coord[:, 1] = s * base_coord[:, 0] + c * base_coord[:, 1]

                data_dict = {
                    "coord": rot_coord,
                    "strength": norm_intensities,
                    "segment": np.zeros(len(block_points), dtype=np.int32),
                }
                if block_hag is not None:
                    data_dict["hag"] = block_hag
                if block_returns is not None:
                    data_dict["returns"] = block_returns

                data_dict = transform(data_dict)
                fragment_list = data_dict["fragment_list"]
                segment = data_dict["segment"]

                pred = torch.zeros((segment.shape[0], cfg.data.num_classes), device="cuda", dtype=torch.float32)
                with torch.inference_mode():
                    for i in range(len(fragment_list)):
                        input_dict = collate_fn([fragment_list[i]])
                        for key in list(input_dict.keys()):
                            if isinstance(input_dict[key], torch.Tensor):
                                input_dict[key] = input_dict[key].cuda(non_blocking=True)
                        input_dict.pop("segment", None)
                        pred_part = model(input_dict)["seg_logits"]
                        pred_part = F.softmax(pred_part.float(), -1)
                        bs = 0
                        for be in input_dict["offset"]:
                            pred[input_dict["index"][bs:be], :] += pred_part[bs:be]
                            bs = be

                pred_part = pred.cpu().numpy()
                if "inverse" in data_dict.keys():
                    inv = data_dict["inverse"]
                    if isinstance(inv, torch.Tensor):
                        inv = inv.cpu().numpy()
                    pred_part = pred_part[inv]
                block_probs += pred_part

            block_probs /= float(len(tta_angles))
            global_pred_logits[block_idx] += (block_probs * weights[:, np.newaxis])
            visited[block_idx] = True

    pred_classes = np.argmax(global_pred_logits, axis=1)
    # Per-point max softmax confidence across weighted overlapping blocks
    prob_sum = global_pred_logits.sum(axis=1)
    max_conf = np.zeros(len(global_pred_logits), dtype=np.float32)
    has_prob = prob_sum > 1e-8
    if np.any(has_prob):
        max_conf[has_prob] = global_pred_logits[has_prob].max(axis=1) / prob_sum[has_prob]

    if args.show_predicted == "yes":
        print("Displaying raw predictions (Close window to continue)...")
        cmap = np.array([[0.5, 0.5, 0.5], [0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
        colors = cmap[pred_classes % len(cmap)]
        show_pcd_isolated(valid_points, colors, "Raw Predictions")

    if args.smoothing == "yes":
        # Protect thin utility classes (Power lines, Poles) from being erased by nearby vegetation/ground
        protected = (3, 5) if cfg.data.num_classes == 7 else (4, 6)
        pred_classes = smooth_predictions(
            valid_points,
            pred_classes,
            k=15,
            z_threshold=1.5,
            num_classes=cfg.data.num_classes,
            protected_classes=protected,
        )

    # Mapping back to full cloud
    max_conf_full = None
    if subsampled:
        if voxel_inverse is not None:
            print("Mapping predictions back to full density (exact voxel inverse)...")
            pred_classes_full = pred_classes[voxel_inverse]
            visited_full = visited[voxel_inverse]
            max_conf_full = max_conf[voxel_inverse]
        else:
            print("Mapping predictions back to full density (k-NN)...")
            pred_classes_full = _upsample_predictions_knn(
                valid_points, pred_classes, valid_points_full, k=5, num_classes=cfg.data.num_classes
            )
            visited_full = None
    else:
        pred_classes_full = pred_classes
        visited_full = visited
        max_conf_full = max_conf

    # Post-classification (only compute HAG on full cloud when post_process is enabled)
    if args.post_process == "yes":
        h_above = get_heights_above_ground(valid_points_full, ground_model)
        pred_classes_full = refine_classifications(valid_points_full, pred_classes_full, h_above)

    # Remap to ASPRS (supports both unified 7-class and legacy 8-class checkpoints)
    if cfg.data.num_classes == 7:
        # 0:Ground, 1:Veg, 2:Vehicles, 3:PowerLines, 4:Fences, 5:Poles, 6:Buildings
        id2asprs = np.array([2, 5, 20, 14, 19, 15, 6], dtype=np.uint8)
    else:
        # 0:Ground, 1:Veg, 2:Cars, 3:Trucks, 4:PowerLines, 5:Fences, 6:Poles, 7:Buildings
        id2asprs = np.array([2, 5, 20, 20, 14, 19, 15, 6], dtype=np.uint8)
    asprs_preds = id2asprs[pred_classes_full]
    if visited_full is not None and not visited_full.all():
        asprs_preds = np.where(visited_full, asprs_preds, np.uint8(1))

    min_conf = float(getattr(args, "min_confidence", 0.0) or 0.0)
    if min_conf > 0.0 and max_conf_full is not None:
        low_conf = max_conf_full < min_conf
        n_low = int(np.count_nonzero(low_conf))
        if n_low > 0:
            asprs_preds = np.where(low_conf, np.uint8(1), asprs_preds)
            print(f"Confidence filter (< {min_conf * 100:.0f}%): {n_low:,} pts -> Class 1 (Unclassified)")

    if valid_indices_full is None:
        final_classes = asprs_preds
    else:
        final_classes = np.full(len(points), 7, dtype=np.uint8)  # 7: Low Noise
        final_classes[valid_indices_full] = asprs_preds

    las.classification = final_classes
    if out_path_override:
        out_path = out_path_override
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp_out = out_path + ".tmp.las"
        las.write(tmp_out)
        os.replace(tmp_out, out_path)
    else:
        out_dir = os.path.join(args.folder, "predictions")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(las_file_path))
        las.write(out_path)
    print(f"Saved: {out_path}")
    return out_path

def main():
    args = parse_args()
    cfg = default_config_parser(args.config_file, args.options)
    cfg = default_setup(cfg)
    
    print("=> Building model ...")
    model = build_model(cfg.model).cuda()
    checkpoint = torch.load(args.model_path, weights_only=False)
    weight = OrderedDict()
    for key, value in checkpoint["state_dict"].items():
        if key.startswith("module."): key = key[7:]
        weight[key] = value
    model.load_state_dict(weight, strict=True)
    
    # Setup transform
    # Setup transform - Dynamically inject return_inverse for GridSample and remove CenterShift
    val_transform_cfg = []
    for t in copy.deepcopy(cfg.data.val.transform):
        if t["type"] == "CenterShift":
            continue # We already do absolute grid centering in the inference loop
        if t["type"] == "GridSample":
            t["return_inverse"] = True
        if t["type"] == "Collect":
            if "keys" in t:
                t["keys"] = list(t["keys"])
                if "inverse" not in t["keys"]:
                    t["keys"].append("inverse")
        val_transform_cfg.append(t)
    
    transform = Compose(val_transform_cfg)
    class TestWrapper:
        def __init__(self, transform, test_cfg):
            self.transform = transform
            self.test_cfg = test_cfg
        def __call__(self, data_dict):
            data_dict = self.transform(data_dict)
            # val_transform already runs GridSample(return_inverse=True) -> ToTensor -> Collect,
            # so data_dict is already voxelized and tensorized. Only run test_cfg.voxelize if
            # coord is still a numpy array (not yet tensorized).
            if self.test_cfg is not None and not isinstance(data_dict["coord"], torch.Tensor):
                voxelize_op = Compose([self.test_cfg.voxelize])
                post_transform = Compose(self.test_cfg.post_transform)
                fragment_list = []
                data_part_list = voxelize_op(copy.deepcopy(data_dict))
                if isinstance(data_part_list, list):
                    for data_part in data_part_list: fragment_list.append(post_transform(data_part))
                else: fragment_list.append(post_transform(data_part_list))
                data_dict["fragment_list"] = fragment_list
            else:
                fragment = data_dict.copy()
                fragment.pop("fragment_list", None)
                fragment["segment"] = np.zeros(len(fragment["coord"]), dtype=np.int32)
                fragment["index"] = torch.arange(len(fragment["coord"]))
                data_dict["fragment_list"] = [fragment]
            return data_dict
            
    test_cfg = getattr(cfg.data.test, "test_cfg", None)
    test_transform = TestWrapper(transform, test_cfg)
    
    if args.worker_stdin:
        print("__READY__", flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                job = json.loads(line)
                if job.get("cmd") == "quit":
                    break
                if "intensity_scale" in job:
                    args.intensity_scale = float(job["intensity_scale"])
                if "voxel_size" in job:
                    args.voxel_size = float(job["voxel_size"])
                if "smoothing" in job:
                    args.smoothing = str(job["smoothing"])
                if "tta" in job:
                    args.tta = int(job["tta"])
                if "min_confidence" in job:
                    args.min_confidence = float(job["min_confidence"])
                las_path = job["las_path"]
                out_path = job.get("out_path") or las_path
                predict_las(las_path, model, test_transform, cfg, args, out_path_override=out_path)
                print("__RESULT__:" + json.dumps({"ok": True, "las_path": las_path, "out_path": out_path}), flush=True)
            except Exception as exc:
                print("__RESULT__:" + json.dumps({"ok": False, "error": str(exc)}), flush=True)
        return

    las_files = glob.glob(os.path.join(args.folder, "*.las")) + glob.glob(os.path.join(args.folder, "*.laz"))
    for las_file in las_files:
        predict_las(las_file, model, test_transform, cfg, args)
        
if __name__ == "__main__":
    main()
