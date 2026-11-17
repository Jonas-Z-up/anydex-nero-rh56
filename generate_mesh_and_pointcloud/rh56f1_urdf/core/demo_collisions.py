"""Create reproducible clear, final-collision and approach-only scenes offline."""

import argparse
import json
from pathlib import Path

import numpy as np

from .collision_cache import CollisionCache
from .convert_candidate import RH56F1Converter
from .filter_collisions import RH56F1CollisionFilter
from .paths import GRASP_TYPES, RESULTS, cache_path as cache_dir_for, table_path as lookup_path


def box_points(centre, half_size=0.004, step=0.001):
    values = np.arange(-half_size, half_size + step / 2, step)
    return np.stack(np.meshgrid(values, values, values, indexing="ij"), axis=-1).reshape(-1, 3) + centre


def run_demo(output=RESULTS / "collision_demo", cache_directory=None, grasp_type="thumb_index"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    converter = RH56F1Converter(grasp_type=grasp_type)
    cache = CollisionCache(cache_directory or cache_dir_for(grasp_type), lookup_path(grasp_type))
    detector = RH56F1CollisionFilter(cache)
    # Rotate approach X onto scene +Y, so the demo also exercises transforms.
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([0.4, 0.1, 0.3])
    grasp = np.r_[0.9, 0.06, 0.02, 0, rotation.ravel(), translation, -1].reshape(1, 17)
    np.save(output / "grasps.npy", grasp)
    candidate = converter.from_numpy(grasp)["converted"][0]
    geometry = cache.get(candidate["lookup_key"])
    points = geometry["points_hand_m"]
    transform = np.asarray(candidate["T_scene_hand"])
    def scene(points_hand):
        return points_hand @ transform[:3, :3].T + transform[:3, 3]
    # A small solid obstacle intersecting the cached palm region.
    palm = points[np.argmin(np.linalg.norm(points - [0, 0, 0.075], axis=1))]
    direction = rotation[:, 0]
    # Pick the rearmost occupied cell. At the start of a 40 mm approach its
    # obstacle lies behind the entire final hand, so a final-only test misses it.
    local_approach = direction @ transform[:3, :3]
    rear = points[np.argmin(points @ local_approach)]
    scenes = {
        "clear": box_points([1.5, 1.5, 1.5], half_size=0.01, step=0.005),
        "final_collision": scene(box_points(palm)),
        "approach_only": scene(box_points(rear)) - 0.04 * direction,
    }
    expected = {"clear": (False, False), "final_collision": (True, True), "approach_only": (True, False)}
    summary = {}
    for name, points_scene in scenes.items():
        np.save(output / ("scene_%s.npy" % name), points_scene)
        result = detector.filter_numpy(points_scene, grasp, converter)
        check = result["checked_candidates"][0]["collision_check"]
        actual = (check["collision"], check["final_collision"])
        if actual != expected[name]:
            raise AssertionError("%s expected %s, got %s" % (name, expected[name], actual))
        (output / ("result_%s.json" % name)).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        summary[name] = {"collision": check["collision"], "final_collision": check["final_collision"],
                         "path_only_collision": check["path_only_collision"], "max_hit_voxels": check["max_hit_voxels"],
                         "accepted_input_indices": result["accepted_input_indices"]}
        print("%s: collision=%s, final_collision=%s, accepted=%s" % (
            name, check["collision"], check["final_collision"], result["accepted_input_indices"]))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Demo files:", output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp-type", default="thumb_index", choices=list(GRASP_TYPES))
    parser.add_argument("--cache", type=Path, help="Override the per-type cache directory")
    parser.add_argument("--output", type=Path, default=RESULTS / "collision_demo")
    args = parser.parse_args()
    try:
        run_demo(args.output, args.cache, args.grasp_type)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
