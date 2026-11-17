"""Verify model lookup, geometry-consistent selection and candidate placement."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.paths import GRASP_TYPES


class RH56F1CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.converter = RH56F1Converter()
        cls.converters = {grasp_type: RH56F1Converter(grasp_type=grasp_type) for grasp_type in GRASP_TYPES}

    def test_model_width_selection(self):
        for grasp_type, converter in self.converters.items():
            result = converter.convert(0.06, [0, 0, 0], np.eye(3))
            selected_index = next(i for i, entry in enumerate(converter.entries)
                                  if entry["key"] == result["lookup_key"])
            self.assertGreater(selected_index, 0, grasp_type)
            self.assertLess(converter.widths[selected_index - 1], 0.06, grasp_type)
            self.assertGreaterEqual(result["model_reference_width_m"], 0.06, grasp_type)
            # One millimetre bins, so the overshoot stays inside a single bin.
            self.assertLess(result["extra_opening_m"], 0.001 + 1e-9, grasp_type)

    def test_selection_never_underopens_and_observes_bounds(self):
        for grasp_type, converter in self.converters.items():
            widths = converter.widths
            self.assertGreater(len(widths), 1, grasp_type)
            for index in range(len(widths) - 1):
                requested = (widths[index] + widths[index + 1]) / 2
                entry = converter.select_opening(requested)
                self.assertEqual(entry["key"], converter.entries[index + 1]["key"], grasp_type)
            small = converter.convert(0.005, [0, 0, 0], np.eye(3))
            self.assertTrue(small["uses_minimum_opening"], grasp_type)
            self.assertEqual(small["lookup_key"], converter.entries[0]["key"], grasp_type)
            self.assertLessEqual(small["sweep_control"], converter.entries[0]["sweep_control"], grasp_type)
            self.assertEqual(converter.select_opening(widths[-1])["key"], converter.entries[-1]["key"])
            with self.assertRaises(ValueError):
                converter.select_opening(widths[-1] + 0.001)

    def test_pose_and_margin_with_extra_approach_displacement(self):
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        centre = np.array([0.4, -0.2, 0.3])
        result = self.converter.convert(0.06, centre, rotation, opening_margin_m=0.005, approach_offset_m=0.02)
        self.assertGreaterEqual(result["selected_opening_m"], 0.065)
        scene_hand = np.array(result["T_scene_hand"])
        np.testing.assert_allclose(scene_hand @ result["T_hand_grasp"], result["T_scene_grasp"], atol=1e-12)
        expected_centre = centre + rotation[:, 0] * 0.02
        centroid = result["closing_centroid_hand_m"]
        thumb = result["reference_points_hand_m"]["thumb"]
        np.testing.assert_allclose(
            (scene_hand @ np.r_[thumb, 1])[:3],
            expected_centre + rotation[:, 1] * result["model_reference_width_m"] / 2, atol=1e-12)
        np.testing.assert_allclose(
            (scene_hand @ np.r_[centroid, 1])[:3],
            expected_centre - rotation[:, 1] * result["model_reference_width_m"] / 2, atol=1e-12)

    def test_sdk_object_and_batch_indices_preserve_metadata(self):
        rotation, centre = np.eye(3), np.array([0.4, 0.2, 0.3])
        grasp = SimpleNamespace(width=0.06, translation=centre, rotation_matrix=rotation,
                                score=0.9, object_id=4, depth=0.02)
        result = self.converter.from_grasp(grasp)
        self.assertEqual(result["source_depth_m"], 0.02)
        self.assertEqual(result["approach_offset_m"], 0)
        np.testing.assert_allclose(np.array(result["T_scene_grasp"])[:3, 3], centre)
        row = np.r_[0.9, 0.06, 0.02, 0.02, rotation.ravel(), centre, 4]
        rows = np.tile(row, (3, 1))
        rows[0, 1], rows[2, 4] = 0.2, float("nan")
        batch = self.converter.from_numpy(rows)
        self.assertEqual([item["input_index"] for item in batch["converted"]], [1])
        self.assertEqual([item["input_index"] for item in batch["rejected"]], [0, 2])
        self.assertEqual(batch["converted"][0]["object_id"], 4)
        self.assertEqual(json.loads(json.dumps(batch, allow_nan=False)), batch)
        self.assertEqual(self.converter.from_numpy(np.empty((0, 17))), {"converted": [], "rejected": []})

    def test_invalid_candidate_data_are_rejected(self):
        for width, position, rotation, options in [
            (0, [0, 0, 0], np.eye(3), {}),
            (float("nan"), [0, 0, 0], np.eye(3), {}),
            (0.06, [0, 0], np.eye(3), {}),
            (0.06, [0, 0, 0], np.diag([1, 1, -1]), {}),
            (0.06, [0, 0, 0], np.eye(3), {"opening_margin_m": -0.01}),
        ]:
            with self.assertRaises(ValueError):
                self.converter.convert(width, position, rotation, **options)

    def test_intermediate_table_frame_matches_forward_kinematics(self):
        from generate_mesh_and_pointcloud.rh56f1_urdf.core.generate_geometry import HandGeometry
        for grasp_type, converter in self.converters.items():
            hand = HandGeometry(grasp_type=grasp_type)
            entry = converter.select_opening(0.06)
            frame = hand.frame_from_controls(entry["controls"])
            np.testing.assert_allclose(entry["T_hand_grasp"], frame["T_hand_grasp"], atol=1e-12)
            self.assertEqual(list(entry["controls"]), list(frame["controls"]))

    def test_tables_are_1mm_and_match_their_templates(self):
        for grasp_type, converter in self.converters.items():
            table = converter.table
            self.assertEqual(table["grasp_type"], grasp_type)
            self.assertEqual(table["width_bins_mm"], 1)
            bins = [entry["width_bin_mm"] for entry in table["entries"]]
            self.assertEqual(bins, list(range(bins[0], bins[-1] + 1)), grasp_type)
            for entry in table["entries"]:
                self.assertGreaterEqual(entry["model_reference_width_m"] * 1000, entry["width_bin_mm"] - 1e-9)
                self.assertLess(entry["model_reference_width_m"] * 1000, entry["width_bin_mm"] + 1, grasp_type)


if __name__ == "__main__":
    unittest.main()
