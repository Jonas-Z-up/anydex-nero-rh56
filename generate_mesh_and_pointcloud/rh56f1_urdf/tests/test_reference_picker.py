"""Reference selection contracts; run in anydex, no display or hardware needed."""

import copy
import sys
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from generate_mesh_and_pointcloud.rh56f1_urdf.core import pick_references as PICKER


class ReferencePickerTests(unittest.TestCase):
    def test_sampled_point_and_face_remain_paired(self):
        triangles = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0]],
                              [[0., 0, 1], [1, 0, 1], [0, 1, 1]]])
        points, ids = PICKER.sample_triangles(triangles, 100, 0)
        for point, face in zip(points, ids):
            PICKER.validate_reference({"point_local_m": point.tolist(), "surface_triangle_id": int(face)}, triangles)
        self.assertEqual(set(ids), {0, 1})

    def test_context_marker_or_ambiguous_selection_rejected(self):
        reference = {"link": "pad", "point_local_m": [0, 0, 0], "surface_triangle_id": 0}
        original = copy.deepcopy(reference)
        points, ids = np.array([[0.1, 0.2, 0.3]]), np.array([7])
        for selection in ([], [0, 0], [1], [-1]):
            with self.assertRaises(ValueError):
                PICKER.chosen_reference(reference, points, ids, selection)
        result = PICKER.chosen_reference(reference, points, ids, [0])
        self.assertEqual(reference, original)
        self.assertEqual(result["surface_triangle_id"], 7)
        self.assertEqual(result["point_local_m"], [0.1, 0.2, 0.3])

    def test_off_surface_and_wrong_face_rejected(self):
        triangles = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0]]])
        for point in ([0.2, 0.2, 0.1], [0.8, 0.8, 0], [float("nan"), 0, 0]):
            with self.assertRaises(ValueError):
                PICKER.validate_reference({"point_local_m": point, "surface_triangle_id": 0}, triangles)

    def test_real_backend_exports_local_points_and_both_pose_frames(self):
        template = json.loads(PICKER.LIVE_TEMPLATE.read_text())
        with tempfile.TemporaryDirectory(prefix="rh56_picker_test_") as directory:
            assets = PICKER.load_assets(PICKER.LIVE_TEMPLATE, PICKER.MUJOCO_PYTHON, directory, "assets")
        # The picker exports the whole sweep so a proposal can be re-checked.
        self.assertEqual(assets["widths"].shape, (441,))
        self.assertTrue(np.all(np.diff(assets["widths"]) > 0))
        fingers = tuple(template["closing_fingers"])
        for finger in fingers:
            original = template["references"][finger]
            PICKER.validate_reference(original, assets[finger + "_triangles"])
            for index in (0, 456, 49999):
                reference = PICKER.chosen_reference(original, assets[finger + "_local"], assets[finger + "_ids"], [index])
                PICKER.validate_reference(reference, assets[finger + "_triangles"])
        for pose in template["poses"]:
            points = []
            for finger in fingers + ("thumb",):
                local = np.array([template["references"][finger]["point_local_m"]])
                points.append(PICKER.transform_points(local, assets[pose + "_" + finger + "_transform"])[0])
            thumb, closing = points[-1], np.mean(points[:-1], axis=0)
            frame = assets[pose + "_frame"]
            np.testing.assert_allclose((thumb + closing) / 2, frame[:3, 3], atol=1e-12)
            expected_y = (thumb - closing) / np.linalg.norm(thumb - closing)
            np.testing.assert_allclose(expected_y, frame[:3, 1], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
