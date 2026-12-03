"""Offline full-hand occupancy checks at the pregrasp and along its approach.

Runtime: numpy only; optional Open3D to read PLY/PCD files or show a preview.
The scene and GraspNet candidates must share one coordinate frame and metres.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .collision_cache import CollisionCache
from .convert_candidate import RH56F1Converter, finite_scalar
from .paths import DEFAULT_CACHE, GRASP_TYPES, cache_path as cache_dir_for, table_path as lookup_path


def row_keys(cells):
    cells = np.ascontiguousarray(cells, dtype=np.int64)
    return cells.view(np.dtype([("x", "<i8"), ("y", "<i8"), ("z", "<i8")])).reshape(-1)


def membership_sorted(query, occupied):
    """Sorted-array membership check equivalent to np.isin(query, occupied)."""
    if not len(query) or not len(occupied):
        return np.zeros(len(query), dtype=bool)
    positions = np.searchsorted(occupied, query)
    inside = positions < len(occupied)
    matched = np.zeros(len(query), dtype=bool)
    matched[inside] = occupied[positions[inside]] == query[inside]
    return matched


def valid_points(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Scene must be a nonempty Nx3 point cloud in metres")
    if not np.isfinite(points).all():
        raise ValueError("Scene contains NaN/Inf; remove invalid depth pixels before filtering")
    return points


class RH56F1CollisionFilter:
    def __init__(self, cache, approach_distance_m=0.04, path_step_m=0.002, max_hit_voxels=0):
        self.cache = cache
        self.approach_distance_m = finite_scalar(approach_distance_m, "approach distance")
        self.path_step_m = finite_scalar(path_step_m, "path step", positive=True)
        if self.approach_distance_m < 0:
            raise ValueError("Approach distance must be nonnegative")
        if isinstance(max_hit_voxels, bool) or int(max_hit_voxels) != max_hit_voxels or max_hit_voxels < 0:
            raise ValueError("max_hit_voxels must be a nonnegative integer")
        self.max_hit_voxels = int(max_hit_voxels)
        # Descending backoff: start at the preapproach, end at the final pose.
        count = int(np.ceil(self.approach_distance_m / self.path_step_m))
        self.backoffs = np.linspace(self.approach_distance_m, 0, count + 1) if count else np.array([0.0])
        self.prepared = {}

    def geometry(self, key):
        if key not in self.prepared:
            geometry = self.cache.get(key)
            cells = np.asarray(geometry["voxel_indices"], dtype=np.int64)
            size = float(geometry["voxel_size_m"])
            if cells.ndim != 2 or cells.shape[1] != 3 or not len(cells) or not np.isfinite(size) or size <= 0:
                raise ValueError("Invalid cached occupancy for %s" % key)
            self.prepared[key] = (geometry, np.sort(row_keys(cells)), cells.min(0), cells.max(0), size)
        return self.prepared[key]

    def _count_hits(self, final_local, backoff, local_direction, occupied, low, high, size):
        if not len(final_local):
            return 0
        local = final_local + backoff * local_direction
        cells = np.floor(local / size).astype(np.int64)
        cells = cells[np.all((cells >= low) & (cells <= high), axis=1)]
        if not len(cells):
            return 0
        # Count distinct occupied hand cells hit by scene data, not raw
        # points: duplicating depth points must not change the decision.
        query = np.unique(row_keys(cells))
        return int(membership_sorted(query, occupied).sum())

    def check(self, scene_points, candidate, *, full_report=True):
        scene_points = valid_points(scene_points)
        key = candidate["lookup_key"]
        geometry, occupied, low, high, size = self.geometry(key)
        if list(geometry["controls"]) != list(candidate["controls"]):
            raise ValueError("Candidate controls do not match cache for %s" % key)
        hand = np.asarray(candidate["T_scene_hand"], dtype=float)
        grasp = np.asarray(candidate["T_scene_grasp"], dtype=float)
        for transform in (hand, grasp):
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError("Invalid candidate transformation")
            rotation = transform[:3, :3]
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
                raise ValueError("Candidate transformation must contain a proper rotation")
            if not np.allclose(transform[3], [0, 0, 0, 1]):
                raise ValueError("Invalid homogeneous transformation bottom row")
        # Inverse row-vector transform at the final pose. For a hand shifted
        # backwards by d along grasp X, scene points shift forwards by d in hand.
        final_local = (scene_points - hand[:3, 3]) @ hand[:3, :3]
        local_direction = grasp[:3, 0] @ hand[:3, :3]
        sweep = local_direction * self.approach_distance_m
        lower = low * size - np.maximum(sweep, 0)
        upper = (high + 1) * size - np.minimum(sweep, 0)
        final_local = final_local[np.all((final_local >= lower) & (final_local <= upper), axis=1)]
        if not full_report:
            # Screening mode: check the final pose first (highest rejection
            # rate), then the approach start, then interior samples, stopping
            # on the first pose exceeding allowed hit voxels.
            if not len(final_local):
                return {
                    "collision": False, "final_collision": False,
                    "path_only_collision": False,
                    "max_hit_voxels": 0, "final_hit_voxels": 0,
                    "first_collision_backoff_m": None,
                    "checked_poses": len(self.backoffs),
                    "early_stopped": False, "voxel_size_m": size,
                    "allowed_hit_voxels": self.max_hit_voxels,
                }
            if len(self.backoffs) > 1:
                order = [len(self.backoffs) - 1, 0] + list(range(1, len(self.backoffs) - 1))
            else:
                order = [0]
            max_hits = 0
            final_hits = 0
            checked = 0
            for idx in order:
                backoff = float(self.backoffs[idx])
                count = self._count_hits(final_local, backoff, local_direction, occupied, low, high, size)
                checked += 1
                if idx == len(self.backoffs) - 1:
                    final_hits = count
                if count > max_hits:
                    max_hits = count
                if count > self.max_hit_voxels:
                    final_hit = bool(final_hits > self.max_hit_voxels)
                    return {
                        "collision": True, "final_collision": final_hit,
                        "path_only_collision": bool(not final_hit),
                        "max_hit_voxels": max_hits, "final_hit_voxels": final_hits,
                        "first_collision_backoff_m": backoff,
                        "checked_poses": checked,
                        "early_stopped": checked < len(self.backoffs),
                        "voxel_size_m": size,
                        "allowed_hit_voxels": self.max_hit_voxels,
                    }
            return {
                "collision": False, "final_collision": False,
                "path_only_collision": False,
                "max_hit_voxels": max_hits, "final_hit_voxels": final_hits,
                "first_collision_backoff_m": None,
                "checked_poses": checked,
                "early_stopped": False, "voxel_size_m": size,
                "allowed_hit_voxels": self.max_hit_voxels,
            }
        counts = [
            self._count_hits(final_local, backoff, local_direction, occupied, low, high, size)
            for backoff in self.backoffs
        ]
        hits = np.array(counts) > self.max_hit_voxels
        first = np.flatnonzero(hits)
        return {
            "collision": bool(hits.any()), "final_collision": bool(hits[-1]),
            "path_only_collision": bool(hits.any() and not hits[-1]),
            "max_hit_voxels": max(counts), "final_hit_voxels": counts[-1],
            "first_collision_backoff_m": float(self.backoffs[first[0]]) if len(first) else None,
            "checked_poses": len(self.backoffs), "backoffs_m": self.backoffs.tolist(),
            "hit_voxels_per_pose": counts, "voxel_size_m": size,
            "allowed_hit_voxels": self.max_hit_voxels,
        }

    def hit_points(self, scene_points, candidate, backoff_m=0, limit=128):
        """Diagnostic scene samples, one per hit cell; not penetration depths."""
        scene = valid_points(scene_points)
        _, occupied, low, high, size = self.geometry(candidate['lookup_key'])
        hand = np.asarray(candidate['T_scene_hand'])
        direction = np.asarray(candidate['T_scene_grasp'])[:3, 0] @ hand[:3, :3]
        cells = np.floor(((scene-hand[:3, 3]) @ hand[:3, :3] + backoff_m*direction)/size).astype(np.int64)
        rows = np.flatnonzero(np.all((cells >= low) & (cells <= high), axis=1))
        keys, first = np.unique(row_keys(cells[rows]), return_index=True)
        rows = rows[first[membership_sorted(keys, occupied)]]
        if len(rows) > limit:
            rows = rows[np.linspace(0, len(rows)-1, limit, dtype=int)]
        return scene[rows]

    def filter_numpy(self, scene_points, grasps, converter=None, **conversion_options):
        scene_points = valid_points(scene_points)
        converter = converter or RH56F1Converter()
        batch = converter.from_numpy(grasps, **conversion_options)
        checked, accepted, colliding = [], [], []
        for candidate in batch["converted"]:
            collision = self.check(scene_points, candidate)
            candidate = dict(candidate, collision_check=collision)
            checked.append(candidate)
            (colliding if collision["collision"] else accepted).append(candidate["input_index"])
        return {
            "scene_points": len(scene_points), "length_unit": "metre",
            "parameters": {"approach_distance_m": self.approach_distance_m, "path_step_m": self.path_step_m,
                           "allowed_hit_voxels": self.max_hit_voxels},
            "accepted_input_indices": accepted, "collision_input_indices": colliding,
            "conversion_rejected": batch["rejected"], "checked_candidates": checked,
            "scope": "Discrete pregrasp/straight approach occupancy screening of observed scene points. Does not check finger closure, self collision, NERO arm, IK or unobserved space; passing is not a full motion safety guarantee.",
        }


def read_scene(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return valid_points(np.load(path, allow_pickle=False))
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return valid_points(data["points"])
    if path.suffix.lower() in (".ply", ".pcd"):
        import open3d as o3d
        return valid_points(np.asarray(o3d.io.read_point_cloud(str(path)).points))
    raise ValueError("Scene format must be .npy (Nx3), .npz (points), .ply or .pcd")


def preview_result(scene, candidate, cache):
    import open3d as o3d
    geometry = cache.get(candidate["lookup_key"])
    points = geometry["points_hand_m"]
    transform = np.asarray(candidate["T_scene_hand"])
    final = points @ transform[:3, :3].T + transform[:3, 3]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene))
    cloud.paint_uniform_color([0.55, 0.55, 0.55])
    final_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(final))
    final_cloud.paint_uniform_color([1, 0.15, 0.1] if candidate["collision_check"]["collision"] else [0, 0.8, 0.2])
    initial_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
        final - np.asarray(candidate["T_scene_grasp"])[:3, 0] * max(candidate["collision_check"]["backoffs_m"])))
    initial_cloud.paint_uniform_color([0.2, 0.5, 1])
    o3d.visualization.draw_geometries([cloud, final_cloud, initial_cloud], window_name="RH56F1: scene grey / final red or green / start blue")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--grasps", type=Path, required=True, help="Nx17 GraspNet .npy; same frame as scene")
    parser.add_argument("--grasp-type", default="thumb_index", choices=list(GRASP_TYPES))
    parser.add_argument("--table", type=Path, help="Override the per-type lookup path")
    parser.add_argument("--cache", type=Path, help="Override the per-type cache directory")
    parser.add_argument("--output", type=Path, required=True, help="Result JSON")
    parser.add_argument("--approach-mm", type=float, default=40)
    parser.add_argument("--path-step-mm", type=float, default=2)
    parser.add_argument("--max-hit-voxels", type=int, default=0)
    parser.add_argument("--opening-margin-mm", type=float, default=0)
    parser.add_argument("--approach-offset-mm", type=float, default=0)
    parser.add_argument("--preview-index", type=int, help="Preview this original input index after writing results")
    args = parser.parse_args()
    try:
        table = args.table or lookup_path(args.grasp_type)
        directory = args.cache or cache_dir_for(args.grasp_type)
        scene = read_scene(args.scene)
        grasps = np.load(args.grasps, allow_pickle=False)
        cache = CollisionCache(directory, table)
        detector = RH56F1CollisionFilter(cache, args.approach_mm / 1000, args.path_step_mm / 1000, args.max_hit_voxels)
        result = detector.filter_numpy(scene, grasps, RH56F1Converter(table, grasp_type=args.grasp_type),
                                       opening_margin_m=args.opening_margin_mm / 1000,
                                       approach_offset_m=args.approach_offset_mm / 1000)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("Accepted: %d; collision: %d; conversion rejected: %d" % (
            len(result["accepted_input_indices"]), len(result["collision_input_indices"]), len(result["conversion_rejected"])))
        print("Result:", args.output)
        if args.preview_index is not None:
            candidates = [c for c in result["checked_candidates"] if c["input_index"] == args.preview_index]
            if not candidates:
                raise ValueError("Preview index was not converted: %d" % args.preview_index)
            preview_result(scene, candidates[0], cache)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
