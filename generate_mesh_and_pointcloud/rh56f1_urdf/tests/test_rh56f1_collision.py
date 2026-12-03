"""Analytic occupancy/transform/path tests, independent of RH56F1 sampling."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions import RH56F1CollisionFilter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.collision_cache import CollisionCache, file_digest, fingerprint


class CubeCache:
    """One independently defined 10 mm solid cell in the hand frame."""
    def __init__(self, controls=None):
        self.controls = [1740, 1740, 1740, 1449, 1350, 900] if controls is None else controls

    def get(self, key):
        return {"voxel_indices": np.array([[0, 0, 0]]), "voxel_size_m": 0.01,
                "points_hand_m": np.array([[0.005, 0.005, 0.005]]),
                "controls": self.controls}


def candidate(rotation=None, translation=None):
    transform = np.eye(4)
    transform[:3, :3] = np.eye(3) if rotation is None else rotation
    transform[:3, 3] = [0, 0, 0] if translation is None else translation
    return {"lookup_key": "index_1449", "controls": CubeCache().get("")["controls"],
            "T_scene_hand": transform.tolist(), "T_scene_grasp": transform.tolist()}


class RH56F1CollisionTests(unittest.TestCase):
    def test_final_collision_and_clear_points(self):
        detector = RH56F1CollisionFilter(CubeCache(), approach_distance_m=0)
        hit = detector.check([[0.005, 0.005, 0.005]], candidate())
        clear = detector.check([[0.03, 0.005, 0.005]], candidate())
        self.assertTrue(hit["final_collision"])
        self.assertFalse(clear["collision"])
        self.assertEqual(hit["checked_poses"], 1)

    def test_rotated_translated_hand_and_scene_approach_direction(self):
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        translation = np.array([0.4, -0.2, 0.3])
        detector = RH56F1CollisionFilter(CubeCache(), approach_distance_m=0.04, path_step_m=0.002)
        # With the rotated X axis, a point 35 mm behind the hand is along scene
        # -Y, not -X. It occupies the cube at the start, not at the final pose.
        scene = rotation @ np.array([-0.035, 0.005, 0.005]) + translation
        result = detector.check([scene], candidate(rotation, translation))
        self.assertTrue(result["path_only_collision"])
        self.assertFalse(result["final_collision"])
        self.assertEqual(result["first_collision_backoff_m"], 0.04)

    def test_intermediate_collision_missed_by_both_endpoints(self):
        detector = RH56F1CollisionFilter(CubeCache(), approach_distance_m=0.04, path_step_m=0.002)
        result = detector.check([[-0.015, 0.005, 0.005]], candidate())
        self.assertTrue(result["path_only_collision"])
        self.assertEqual(result["hit_voxels_per_pose"][0], 0)
        self.assertEqual(result["hit_voxels_per_pose"][-1], 0)
        self.assertGreater(max(result["hit_voxels_per_pose"]), 0)

    def test_early_stop_matches_full_report_and_short_circuits(self):
        detector = RH56F1CollisionFilter(CubeCache(), approach_distance_m=0.04, path_step_m=0.002)
        cases = [
            ([[0.005, 0.005, 0.005]], True, True, 1),          # final pose hits immediately
            ([[-0.035, 0.005, 0.005]], True, False, 2),        # final clear, start hits
            ([[-0.015, 0.005, 0.005]], True, False, None),     # interior pose hits early
            ([[0.5, 0.5, 0.5]], False, False, len(detector.backoffs)),  # clear
        ]
        for scene, expect_collision, expect_final, expect_checked in cases:
            full = detector.check(scene, candidate(), full_report=True)
            fast = detector.check(scene, candidate(), full_report=False)
            self.assertEqual(fast["collision"], full["collision"])
            self.assertEqual(fast["collision"], expect_collision)
            self.assertEqual(fast["final_collision"], expect_final)
            if expect_checked is not None:
                self.assertEqual(fast["checked_poses"], expect_checked)
            if expect_collision:
                self.assertLess(fast["checked_poses"], len(detector.backoffs))
                self.assertTrue(fast["early_stopped"])
            else:
                self.assertFalse(fast["early_stopped"])

    def test_diagnostic_hits_are_observed_points_in_distinct_cells_at_the_reported_pose(self):
        rotation=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        translation=np.array([.4,-.2,.3])
        local=np.array([[-.035,.005,.005],[-.034,.006,.005],[.1,.005,.005]])
        scene=local@rotation.T+translation;original=scene.copy()
        detector=RH56F1CollisionFilter(CubeCache())
        hand=candidate(rotation,translation)
        self.assertEqual(len(detector.hit_points(scene,hand,0)),0)
        hits=detector.hit_points(scene,hand,.04)
        self.assertEqual(len(hits),1)
        self.assertTrue(any(np.array_equal(hits[0],point) for point in scene[:2]))
        np.testing.assert_array_equal(scene,original)

    def test_nondivisible_approach_includes_exact_endpoints(self):
        detector = RH56F1CollisionFilter(CubeCache(), approach_distance_m=0.041, path_step_m=0.003)
        self.assertEqual(detector.backoffs[0], 0.041)
        self.assertEqual(detector.backoffs[-1], 0)
        self.assertLessEqual(np.abs(np.diff(detector.backoffs)).max(), 0.003)

    def test_threshold_counts_unique_cells_not_duplicated_points(self):
        scene = np.tile([0.005, 0.005, 0.005], (100, 1))
        strict = RH56F1CollisionFilter(CubeCache(), approach_distance_m=0)
        tolerant = RH56F1CollisionFilter(CubeCache(), approach_distance_m=0, max_hit_voxels=1)
        result = strict.check(scene, candidate())
        self.assertEqual(result["max_hit_voxels"], 1)
        self.assertTrue(result["collision"])
        self.assertFalse(tolerant.check(scene, candidate())["collision"])

    def test_two_cell_tolerance_still_rejects_three_cells(self):
        class ThreeCellCache(CubeCache):
            def get(self,key):
                value=super().get(key)
                value['voxel_indices']=np.array([[0,0,0],[1,0,0],[2,0,0]])
                return value
        detector=RH56F1CollisionFilter(ThreeCellCache(),approach_distance_m=0,max_hit_voxels=2)
        scene=np.array([[.005,.005,.005],[.015,.005,.005],[.025,.005,.005]])
        self.assertFalse(detector.check(np.repeat(scene[:2],100,axis=0),candidate())['collision'])
        self.assertTrue(detector.check(scene,candidate())['collision'])

    def test_filter_preserves_original_indices_and_conversion_rejections(self):
        converter = RH56F1Converter()
        row = np.r_[0.9, 0.06, 0.02, 0, np.eye(3).ravel(), [0.4, 0, 0.3], -1]
        rows = np.tile(row, (3, 1))
        rows[1, 13] += 1
        rows[2, 1] = 0.2
        first = converter.from_numpy(rows[:1])["converted"][0]
        hand = np.array(first["T_scene_hand"])
        scene = [np.array([0.005, 0.005, 0.005]) @ hand[:3, :3].T + hand[:3, 3]]
        detector = RH56F1CollisionFilter(CubeCache(first["controls"]), approach_distance_m=0)
        result = detector.filter_numpy(scene, rows, converter)
        self.assertEqual(result["accepted_input_indices"], [1])
        self.assertEqual(result["collision_input_indices"], [0])
        self.assertEqual(result["conversion_rejected"][0]["input_index"], 2)

    def test_empty_invalid_scenes_and_wrong_cache_controls_are_rejected(self):
        detector = RH56F1CollisionFilter(CubeCache())
        for scene in (np.empty((0, 3)), [[0, 1]], [[float("nan"), 0, 0]]):
            with self.assertRaises(ValueError):
                detector.check(scene, candidate())
        changed = candidate()
        changed["controls"][3] = 1500
        with self.assertRaises(ValueError):
            detector.check([[0, 0, 0]], changed)

    def test_cache_rejects_changed_sources_and_damaged_entry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            table = root / "table.json"
            table.write_text("{}")
            source = root / "source.txt"
            source.write_text("initial geometry")
            sources = [{"path": str(source), "sha256": file_digest(source)}]
            signature = fingerprint(sources)
            entry = root / "index_1449.npz"
            metadata = {"key": "index_1449", "fingerprint": signature,
                        "controls": CubeCache().get("")["controls"]}
            np.savez_compressed(entry, voxel_indices=np.array([[0, 0, 0]]), voxel_size_m=np.array(0.01),
                                points_hand_m=np.array([[0.005, 0.005, 0.005]]),
                                metadata_json=np.array(json.dumps(metadata)))
            manifest = {"sources": sources, "fingerprint": signature, "width_lookup_sha256": file_digest(table),
                        "entries": {"index_1449": {"npz": entry.name, "sha256": file_digest(entry)}}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            cache = CollisionCache(root, table)
            self.assertEqual(cache.get("index_1449")["controls"][3], 1449)
            with self.assertRaises(ValueError):
                cache.get("index_1500")
            source.write_text("changed geometry")
            with self.assertRaises(ValueError):
                CollisionCache(root, table)
            source.write_text("initial geometry")
            entry.write_bytes(b"damaged cache")
            with self.assertRaises(ValueError):
                CollisionCache(root, table).get("index_1449")

    def test_cache_rejects_a_rebuilt_width_table(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            table = root / "table.json"
            table.write_text("original table")
            manifest = {"width_lookup_sha256": file_digest(table), "sources": [], "fingerprint": fingerprint([])}
            (root / "manifest.json").write_text(json.dumps(manifest))
            table.write_text("different controls or references")
            with self.assertRaises(ValueError):
                CollisionCache(root, table)


if __name__ == "__main__":
    unittest.main()
