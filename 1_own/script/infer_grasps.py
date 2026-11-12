"""Offline AnyDexGrasp candidates from a saved D435 scene; no robot imports."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "models", ROOT / "utils", ROOT / "pointnet2", ROOT / "knn"):
    sys.path.insert(0, str(directory))


def inference_points(scene, z_min, z_max, roi=None):
    points = np.asarray(scene, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("scene.npy must be a nonempty finite Nx3 array in metres")
    if not np.isfinite([z_min, z_max]).all() or not 0 < z_min < z_max:
        raise ValueError("Require 0 < z-min < z-max in metres")
    mask = (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    if roi is not None:
        x0, x1, y0, y1 = roi
        if not np.isfinite(roi).all() or x0 >= x1 or y0 >= y1:
            raise ValueError("ROI must be finite XMIN XMAX YMIN YMAX with increasing bounds")
        mask &= (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    result = points[mask]
    if len(result) < 16:
        raise ValueError("Too few points in inference range; inspect scene / adjust --z-min, --z-max or --roi")
    return result


def decode_predictions(end_points):
    """Decode batch size 1, 48 angles x 5 depths into native GraspNet Nx17.

    Keep the original symmetric score/width and depth-bin conventions, but
    actually apply the predicted objectness mask to exclude background seeds.
    """
    import torch

    scores = end_points["stage3_grasp_scores"][0]
    if tuple(scores.shape[1:]) != (48, 5):
        raise ValueError("Expected the checkpoint's 48-angle, 5-depth outputs")
    widths = 0.1 * end_points["stage3_normalized_grasp_widths"][0].clamp(0, 1)
    paired = torch.minimum(scores[:, :24], scores[:, 24:])
    best_per_depth, angle_per_depth = paired.max(dim=1)
    best_score, depth_class = best_per_depth.max(dim=1)
    rows = torch.arange(len(scores), device=scores.device)
    angle_class = angle_per_depth[rows, depth_class]
    angle = (angle_class.float() - 12) / 24 * np.pi
    width = widths[rows, angle_class, depth_class] + widths[rows, angle_class + 24, depth_class]
    depth = depth_class.float() * 0.01
    depth[depth_class == 0] = 0.005
    # Explicit vector dimension avoids the upstream helper's ambiguous
    # torch.cross default when a batch itself happens to have length three.
    axis_x = -end_points["stage2_view_xyz"][0]
    axis_x = axis_x / torch.linalg.vector_norm(axis_x, dim=1, keepdim=True)
    zeros, ones = torch.zeros_like(angle), torch.ones_like(angle)
    axis_y = torch.stack([-axis_x[:, 1], axis_x[:, 0], zeros], dim=1)
    axis_y[torch.linalg.vector_norm(axis_y, dim=1) == 0, 1] = 1
    axis_y = axis_y / torch.linalg.vector_norm(axis_y, dim=1, keepdim=True)
    axis_z = torch.cross(axis_x, axis_y, dim=1)
    c, s = torch.cos(angle), torch.sin(angle)
    roll = torch.stack([ones, zeros, zeros, zeros, c, -s, zeros, s, c], dim=1).reshape(-1, 3, 3)
    rotation = torch.stack([axis_x, axis_y, axis_z], dim=2) @ roll
    seeds = end_points["stage2_seed_xyz"][0]
    coordinates = end_points["sinput"].C
    obj = end_points["stage1_objectness_pred"][coordinates[:, 0] == 0].argmax(dim=1).bool()
    keep = obj[end_points["stage2_seed_inds"][0].long()]
    height = torch.full_like(depth, 0.03)
    object_id = torch.full_like(depth, -1)
    result = torch.cat([best_score[:, None], width[:, None], height[:, None], depth[:, None],
                        rotation.reshape(-1, 9), seeds, object_id[:, None]], dim=1)
    return result[keep].detach().cpu().numpy().astype(np.float64)


def contact_centered(grasps):
    """Consume native depth once: t_contact = t_seed + R[:,0] * depth."""
    result = np.asarray(grasps, dtype=np.float64).copy()
    if result.ndim != 2 or result.shape[1] != 17 or not np.isfinite(result).all():
        raise ValueError("Expected finite Nx17 candidates")
    result[:, 13:16] += result[:, 4:13].reshape(-1, 3, 3)[:, :, 0] * result[:, 3:4]
    result[:, 3] = 0  # source depth remains available in raw_grasps.npy
    return result


def compatible_widths(raw, maximum_opening_m, margin_m):
    """Reject impossible openings before NMS/top-k, preserving rejection info."""
    requested = raw[:, 1] + margin_m
    keep = requested <= maximum_opening_m + 1e-12
    rejected = [{"pre_nms_input_index": int(i), "score": float(raw[i, 0]),
                 "width_m": float(raw[i, 1]), "requested_opening_m": float(requested[i]),
                 "reason": "Requested opening exceeds RH56F1 model maximum %.3f mm" % (maximum_opening_m * 1000)}
                for i in np.flatnonzero(~keep)]
    return raw[keep], rejected


def preview(scene, colors, raw, count):
    import open3d as o3d
    from graspnetAPI import GraspGroup
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene))
    if colors is not None:
        cloud.colors = o3d.utility.Vector3dVector(colors)
    else:
        cloud.paint_uniform_color([0.6, 0.6, 0.6])
    geometries = [cloud, o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)]
    geometries.extend(GraspGroup(raw[:count]).to_open3d_geometry_list())
    o3d.visualization.draw_geometries(geometries, window_name="D435 / raw two-finger candidates / camera frame")


def infer(args):
    import torch
    import MinkowskiEngine as ME
    from graspnetAPI import GraspGroup
    from models.minkowski_graspnet_single_point import MinkowskiGraspNet
    from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter

    if args.output.exists():
        raise ValueError("Output already exists; choose a new --output directory: %s" % args.output)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run in the anydex environment in your GPU-enabled terminal")
    scene = np.load(args.capture / "scene.npy", allow_pickle=False)
    camera = json.loads((args.capture / "camera.json").read_text(encoding="utf-8"))
    if camera.get("units") != "metres" or camera.get("coordinate_frame") != "aligned_color_optical":
        raise ValueError("Expected capture_scene.py data in the aligned camera optical frame, metres")
    colors_path = args.capture / "colors.npy"
    colors = np.load(colors_path, allow_pickle=False) if colors_path.exists() else None
    if colors is not None and (colors.shape != scene.shape or not np.isfinite(colors).all()):
        raise ValueError("colors.npy must match scene.npy and be finite")
    points = inference_points(scene, args.z_min, args.z_max, args.roi)
    # Match original preprocessing: truncation toward zero and XYZ features.
    coords = np.ascontiguousarray(points / args.voxel_size, dtype=np.int32)
    _, indices = ME.utils.sparse_quantize(coords, return_index=True)
    indices = np.asarray(indices)
    coords, points = coords[indices], points[indices]
    voxel_count = len(points)
    if len(points) > args.max_points:
        chosen = np.sort(np.random.default_rng(args.seed).choice(len(points), args.max_points, replace=False))
        coords, points = coords[chosen], points[chosen]
    if len(points) < 16:
        raise ValueError("Too few distinct input voxels; widen the inference range")
    print("Scene points: %d; inference voxels: %d; used: %d" % (len(scene), voxel_count, len(points)), flush=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = MinkowskiGraspNet(num_depth=5, num_seed=args.num_seed, is_training=False, half_views=False)
    checkpoint = torch.load(str(args.checkpoint), map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to("cuda:0").eval()
    del checkpoint
    coordinates, features = ME.utils.sparse_collate([coords], [torch.from_numpy(points)])
    sparse = ME.SparseTensor(features, coordinates, device=torch.device("cuda:0"))
    print("Weights loaded (5 depths); running GPU inference...", flush=True)
    with torch.no_grad():
        raw = decode_predictions(model({"sinput": sparse, "point_clouds": [sparse.F]}))
    raw_count = len(raw)
    mask = np.isfinite(raw).all(axis=1) & (raw[:, 0] >= args.min_score) & (raw[:, 1] > 0.01) & (raw[:, 1] < 0.1)
    if args.min_approach_z is not None:
        mask &= raw[:, 10] >= args.min_approach_z  # R[2,0] in flattened row-major R
    raw = raw[mask]
    converter = RH56F1Converter()
    raw, width_rejected = compatible_widths(raw, float(converter.widths[-1]), args.opening_margin_mm / 1000)
    # NMS and score sorting retain the exact same row pairing in both exports.
    if len(raw):
        group = GraspGroup(raw).nms(translation_thresh=0.02, rotation_thresh=np.deg2rad(20))
        group.sort_by_score()
        raw = np.asarray(group.grasp_group_array[:args.top_k], dtype=np.float64)
    adapted = contact_centered(raw)
    converted = converter.from_numpy(adapted, opening_margin_m=args.opening_margin_mm / 1000)
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    metadata = {
        "capture": str(args.capture.resolve()), "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest.hexdigest(), "coordinate_frame": camera["coordinate_frame"],
        "units": "metres", "network": {"num_depth": 5, "num_angle": 48, "half_views": False, "num_seed": args.num_seed},
        "inference": {"z_min_m": args.z_min, "z_max_m": args.z_max, "roi_xy_m": args.roi,
                      "voxel_size_m": args.voxel_size, "max_points": args.max_points,
                      "seed": args.seed, "min_score": args.min_score, "min_approach_z": args.min_approach_z,
                      "top_k": args.top_k, "nms_translation_m": 0.02, "nms_rotation_deg": 20},
        "scene_points": len(scene), "input_points": len(points), "decoded_object_candidates": raw_count,
        "exported_candidates": len(raw), "convertible_candidates": len(converted["converted"]),
        "width_rejected_before_nms": width_rejected,
        "maximum_model_opening_m": float(converter.widths[-1]),
        "opening_margin_mm": args.opening_margin_mm,
        "raw_grasps.npy": "Native GraspNet Nx17: translation is seed; depth retained.",
        "grasps.npy": "RH56F1 input Nx17: translation = seed + rotation[:,0] * native_depth; depth = 0.",
        "depth_offset_consumed": True, "additional_approach_offset_m": 0,
        "collision_scene": str((args.capture / "scene.npy").resolve()),
        "scope": "Offline candidates only. No arm/hand commands, no learned RH56F1 decision model.",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "raw_grasps.npy", raw)
    np.save(args.output / "grasps.npy", adapted)
    (args.output / "inference.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "rh56f1_candidates.json").write_text(json.dumps(converted, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Exported: %d; RH56F1 convertible: %d; conversion rejected: %d" % (
        len(raw), len(converted["converted"]), len(converted["rejected"])))
    print("Width rejected before NMS/top-k:", len(width_rejected))
    print("Results:", args.output.resolve())
    if not len(raw):
        print("No compatible candidates. Inspect the scene, inference range and width_rejected_before_nms in inference.json; do not generate collision caches yet.")
    elif not converted["converted"]:
        print("No RH56F1-compatible widths. Inspect rh56f1_candidates.json before generating caches.")
    if args.preview:
        preview(scene, colors, raw, args.preview_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="Directory produced by capture_scene.py")
    parser.add_argument("--output", type=Path, required=True, help="New inference output directory")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "logs/model/checkpoint.tar.18")
    parser.add_argument("--z-min", type=float, default=0.25)
    parser.add_argument("--z-max", type=float, default=1.0)
    parser.add_argument("--roi", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"), help="Optional camera XY bounds, metres; inference only")
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--max-points", type=int, default=40000)
    parser.add_argument("--num-seed", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=0)
    parser.add_argument("--min-approach-z", type=float, help="Optional lower bound on approach-axis camera Z component [-1,1]")
    parser.add_argument("--opening-margin-mm", type=float, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--preview-count", type=int, default=5)
    args = parser.parse_args()
    if not np.isfinite([args.voxel_size, args.min_score, args.opening_margin_mm]).all() or args.voxel_size <= 0 or args.opening_margin_mm < 0:
        parser.error("Voxel size must be positive; margin nonnegative; parameters finite")
    if min(args.max_points, args.num_seed, args.top_k, args.preview_count) <= 0:
        parser.error("Point/seed/candidate counts must be positive")
    if args.num_seed < 16:
        parser.error("num-seed must be at least 16 for the network's grouping operation")
    if args.seed < 0 or not 0 <= args.min_score <= 1:
        parser.error("Seed must be nonnegative and min-score in [0,1]")
    if args.min_approach_z is not None and not -1 <= args.min_approach_z <= 1:
        parser.error("min-approach-z must be in [-1,1]")
    try:
        infer(args)
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as exc:
        message = str(exc)
        if "out of memory" in message.lower():
            message += "\nRetry with --max-points 20000 --num-seed 1024, or a tighter --roi."
        parser.exit(1, "Inference failed: %s\n" % message)


if __name__ == "__main__":
    main()
