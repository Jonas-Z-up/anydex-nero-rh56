"""Geometry/decoder contracts for the standalone camera pipeline (no hardware)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


OWN = Path(__file__).resolve().parents[2]


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = load_script("capture_scene", OWN / "D435/capture_scene.py")
inference = load_script("infer_grasps", OWN / "script/infer_grasps.py")


class OfflinePipelineTests(unittest.TestCase):
    def test_invalid_depth_and_matching_color_rows(self):
        vertices = np.array([[0, 0, 0.5], [0, 0, 0], [np.nan, 0, 0.5], [0.1, 0.2, 0.8]])
        depth = np.array([[500, 0], [500, 800]], dtype=np.uint16)
        bgr = np.array([[[0, 0, 255], [0, 255, 0]], [[255, 0, 0], [255, 255, 255]]], dtype=np.uint8)
        points, rgb = capture.valid_scene(vertices, depth, bgr)
        np.testing.assert_allclose(points, [[0, 0, 0.5], [0.1, 0.2, 0.8]])
        np.testing.assert_allclose(rgb, [[1, 0, 0], [1, 1, 1]])
        with self.assertRaises(ValueError):
            capture.valid_scene(vertices, np.zeros_like(depth), bgr)

    def test_inference_crop_keeps_collision_scene_intact(self):
        points = np.tile([[0, 0, 0.5]], (20, 1)).astype(np.float32)
        scene = np.vstack([points, [0, 0, 1.5], [0.5, 0, 0.5]])
        original = scene.copy()
        result = inference.inference_points(scene, 0.25, 1.0, [-0.1, 0.1, -0.1, 0.1])
        self.assertEqual(len(result), 20)
        np.testing.assert_array_equal(scene, original)
        with self.assertRaises(ValueError):
            inference.inference_points(scene, 1, 0.25)

    def test_depth_is_consumed_once_along_rotated_approach(self):
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        raw = np.r_[0.9, 0.06, 0.03, 0.02, rotation.ravel(), [0.4, 0.1, 0.3], -1].reshape(1, 17)
        result = inference.contact_centered(raw)
        np.testing.assert_allclose(result[0, 13:16], [0.4, 0.12, 0.3])
        self.assertEqual(result[0, 3], 0)
        self.assertEqual(raw[0, 3], 0.02)
        np.testing.assert_allclose(inference.contact_centered(result), result)
        from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
        converted = RH56F1Converter().from_numpy(result)["converted"][0]
        np.testing.assert_allclose(np.array(converted["T_scene_grasp"])[:3, 3], [0.4, 0.12, 0.3])

    def test_unreachable_high_score_width_cannot_fill_top_k(self):
        raw = np.zeros((3, 17))
        raw[:, 0] = [0.9, 0.8, 0.7]
        raw[:, 1] = [0.098, 0.0875, 0.06]
        accepted, rejected = inference.compatible_widths(raw, 0.0925, 0.005)
        np.testing.assert_allclose(accepted[:, 0], [0.8, 0.7])
        self.assertEqual([item["pre_nms_input_index"] for item in rejected], [0])
        self.assertAlmostEqual(rejected[0]["requested_opening_m"], 0.103)

    def test_symmetric_decode_width_depth_rotation_and_objectness(self):
        import torch
        scores = torch.full((1, 3, 48, 5), 0.01)
        widths = torch.full_like(scores, 0.1)
        scores[0, 0, 12, 3], scores[0, 0, 36, 3] = 0.9, 0.7
        scores[0, 0, 13, 4], scores[0, 0, 37, 4] = 1.0, 0.1
        widths[0, 0, 12, 3], widths[0, 0, 36, 3] = 0.2, 0.3
        scores[0, 1, :, :] = 1  # background seed must still be excluded
        scores[0, 2, 12, 0], scores[0, 2, 36, 0] = 0.6, 0.6
        data = {
            "stage3_grasp_scores": scores, "stage3_normalized_grasp_widths": widths,
            "stage2_view_xyz": torch.tensor([[[-1., 0, 0]] * 3]),
            "stage2_seed_xyz": torch.tensor([[[0., 0, 0.5], [0.1, 0, 0.5], [0.2, 0, 0.5]]]),
            "stage2_seed_inds": torch.tensor([[2, 0, 1]]),
            "stage1_objectness_pred": torch.tensor([[1., 0], [0, 1.], [0, 1.]]),
            "sinput": SimpleNamespace(C=torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [0, 2, 0, 0]])),
        }
        result = inference.decode_predictions(data)
        self.assertEqual(result.shape, (2, 17))
        np.testing.assert_allclose(result[:, 0], [0.7, 0.6], atol=1e-7)
        np.testing.assert_allclose(result[:, 1], [0.05, 0.02], atol=1e-7)
        np.testing.assert_allclose(result[:, 3], [0.03, 0.005], atol=1e-7)
        np.testing.assert_allclose(result[0, 4:13].reshape(3, 3), np.eye(3), atol=1e-7)
        np.testing.assert_allclose(result[:, 13], [0, 0.2], atol=1e-7)
        data["stage1_objectness_pred"] = torch.tensor([[1., 0]] * 3)
        self.assertEqual(inference.decode_predictions(data).shape, (0, 17))


if __name__ == "__main__":
    unittest.main()
