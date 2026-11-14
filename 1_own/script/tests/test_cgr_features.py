"""Decision-feature fidelity and identity across the actual native NMS."""

import ast
import copy
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("infer_cgr", str(ROOT / "1_own/script/infer_grasps.py"))
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)


def upstream_function(path, name, class_name=None):
    """Load only the pure function: avoid upstream argparse and robot imports."""
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {"np": np, "copy": copy}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


class CGRFeatureTests(unittest.TestCase):
    def test_exact_upstream_inference_convention_for_every_angle_and_flip(self):
        reference = upstream_function(ROOT / "robot_inspire.py", "get_graspgroup_features")
        rng = np.random.default_rng(43)
        raw = rng.normal(size=(96, 480)).astype(np.float32)
        angles = np.tile(np.arange(48), 2)
        flips = np.repeat([False, True], 48)
        # Reconstruct upstream parse_preds' feature record, including tail metadata.
        record = np.zeros((96, 240 + 480 + 3 * 512 + 6), dtype=np.float32)
        record[:, 240:720] = raw
        record[:, -3] = angles
        record[:, -2] = 0.02
        record[:, -1] = flips
        original = record.copy()
        actual = inference.canonicalize_grasp_features(raw, angles, flips)
        expected = reference(record, [])['grasp_preds_features']
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(raw, original[:, 240:720])

    def test_same_inputs_as_upstream_training_loader(self):
        reference = upstream_function(ROOT / "dataset/multifinger_hand.py", "__getitem__", "MultifingerDataset")
        raw = np.arange(480, dtype=np.float32).reshape(1, 480) - 240
        for angle_type in range(-6, 6):
            for flipped in [False, True]:
                info = dict(two_fingers_pose_angle_type=angle_type, two_fingers_pose_depth_type=0,
                            InspiredHandR_pose_finger_type=1, InspiredHandR_pose_depth_type=0,
                            if_flip=flipped, grasp_preds_features=raw[0].tolist(), result=True)
                dataset = SimpleNamespace(data=['sample'], informations={'sample': info}, multifinger_type='Inspire')
                expected = reference(dataset, 0)['grasp_preds_features']
                actual = inference.canonicalize_grasp_features(raw, np.array([12 + 2 * angle_type]), [flipped])[0]
                np.testing.assert_array_equal(actual, expected)

    def test_all_seed_logits_survive_background_filter_and_archive(self):
        import torch
        logits = torch.arange(3 * 480, dtype=torch.float32).reshape(1, 3, 480) / 100 - 5
        logits[0, 0, 0] = -30  # sigmoid inversion would lose extreme logit accuracy
        data = {
            'stage3_grasp_scores': torch.sigmoid(logits[:, :, :240]).reshape(1, 3, 48, 5),
            'stage3_normalized_grasp_widths': torch.sigmoid(logits[:, :, 240:]).reshape(1, 3, 48, 5),
            'stage3_grasp_features': torch.cat([logits, torch.zeros(1, 3, 512)], dim=2),
            'stage2_view_xyz': torch.tensor([[[-1., 0, 0]] * 3]),
            'stage2_view_inds': torch.tensor([[7, 4, 7]]),
            'stage2_view_scores': torch.tensor([[0.8, 0.9, 0.8]]),
            'stage2_seed_xyz': torch.tensor([[[0., 0, 0.5], [0.1, 0, 0.5], [0., 0, 0.5]]]),
            'stage2_seed_inds': torch.tensor([[2, 0, 2]]),  # two distinct seed rows share one point
            'stage1_objectness_pred': torch.tensor([[1., 0], [0, 1.], [0, 1.]]),
            'sinput': SimpleNamespace(C=torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [0, 2, 0, 0]])),
        }
        raw, features = inference.decode_predictions(data, return_features=True)
        np.testing.assert_array_equal(features['raw_logits'], logits[0].numpy())
        np.testing.assert_array_equal(features['decoded_seed_rows'], [0, 2])
        np.testing.assert_array_equal(raw, features['decoded_grasps'][[0, 2]])
        np.testing.assert_array_equal(features['sparse_point_indices'], [2, 0, 2])
        np.testing.assert_array_equal(features['view_indices'], [7, 4, 7])
        np.testing.assert_allclose(features['depth_m'][[0, 2]], raw[:, 3])
        for output_rows in [np.array([2, 0]), np.array([], dtype=np.int64)]:
            archive = inference.prepare_feature_export(features, output_rows)
            with TemporaryDirectory() as temp:
                path = Path(temp) / 'cgr_features.npz'
                np.savez_compressed(path, **archive)
                with np.load(path, allow_pickle=False) as saved:
                    self.assertEqual(saved['grasp_preds_features'].shape, (len(output_rows), 480))
                    np.testing.assert_array_equal(saved['raw_logits'], logits[0].numpy())
                    np.testing.assert_array_equal(saved['decoded_grasps'][saved['output_seed_rows']],
                                                  features['decoded_grasps'][output_rows])
                    np.testing.assert_array_equal(saved['grasp_preds_features'],
                        inference.canonicalize_grasp_features(saved['raw_logits'][output_rows],
                                                             saved['angle_classes'][output_rows], saved['output_if_flip']))
                    self.assertFalse(saved['output_if_flip'].any())
        data['stage1_objectness_pred'] = torch.tensor([[1., 0]] * 3)
        empty, preserved = inference.decode_predictions(data, return_features=True)
        self.assertEqual(empty.shape, (0, 17))
        self.assertEqual(preserved['raw_logits'].shape, (3, 480))

    def test_native_nms_matches_baseline_and_preserves_nonmonotonic_seed_rows(self):
        from graspnetAPI import GraspGroup
        raw = np.tile(np.r_[0.1, 0.05, 0.03, 0.02, np.eye(3).ravel(), [0, 0, 0.5], -1], (5, 1))
        raw[:, 0] = [0.4, 0.9, 0.8, 0.7, 0.6]
        raw[:, 13] = [0.3, 0, 0, 0.1, 0.2]  # row 2 suppressed by row 1
        raw[:, 16] = [91, 92, 93, 94, 95]  # original object labels must be restored
        seed_rows = np.array([11, 3, 8, 1, 6])
        before = raw.copy()
        selected, output_rows, nms_rows = inference.nms_with_seed_rows(raw, seed_rows, 2)
        baseline = GraspGroup(raw.copy()).nms(translation_thresh=0.02, rotation_thresh=np.deg2rad(20)).sort_by_score()
        np.testing.assert_array_equal(selected, baseline.grasp_group_array[:2])
        np.testing.assert_array_equal(output_rows, [3, 1])
        np.testing.assert_array_equal(nms_rows, [3, 1, 6, 11])
        np.testing.assert_array_equal(raw, before)
        empty, ids, all_ids = inference.nms_with_seed_rows(raw[:0], seed_rows[:0], 2)
        self.assertEqual(empty.shape, (0, 17))
        self.assertEqual(len(ids) + len(all_ids), 0)

    def test_invalid_features_and_conventions_are_rejected(self):
        for raw, angles, flips in [
            (np.zeros((1, 479)), [0], None),
            (np.full((1, 480), np.nan), [0], None),
            (np.zeros((1, 480)), [48], None),
            (np.zeros((1, 480)), [0.5], None),
            (np.zeros((1, 480)), [0], [2]),
        ]:
            with self.assertRaises(ValueError):
                inference.canonicalize_grasp_features(raw, angles, flips)


if __name__ == '__main__':
    unittest.main()
