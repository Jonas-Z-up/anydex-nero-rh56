"""Offline numerical checks for the RH56F1 model mapping."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "rh56f1_urdf" / "rh56f1_kinematics.py"
SPEC = importlib.util.spec_from_file_location("rh56f1_kinematics", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class RH56F1KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = MODULE.RH56F1Kinematics()

    def test_open_pose_and_channel_order(self):
        result = self.model.control_to_joint_angles([1740] * 4 + [1350, 900])
        self.assertEqual(len(result.active_joint_angles_rad), 6)
        self.assertEqual(len(result.joint_angles_rad), 12)
        for name, value in result.joint_angles_rad.items():
            self.assertAlmostEqual(value, math.pi / 2 if name == "right_thumb_1_joint" else 0)

    def test_existing_index_samples(self):
        for control, expected_degrees in [(1740, 0), (1700, 4), (1650, 9), (1600, 14),
                                          (1500, 24), (1400, 34), (1300, 44)]:
            with self.subTest(control=control):
                q = self.model.control_to_joint_angles([1740, 1740, 1740, control, 1350, 900]).joint_angles_rad
                self.assertAlmostEqual(math.degrees(q["right_index_1_joint"]), expected_degrees)
                self.assertAlmostEqual(math.degrees(q["right_index_2_joint"]), expected_degrees * 1.1545)
                self.assertEqual(q["right_thumb_2_joint"], 0)

    def test_independent_channel_routing(self):
        pose = [1730, 1720, 1710, 1700, 1340, 1790]
        q = self.model.control_to_joint_angles(pose).active_joint_angles_rad
        for joint, degrees in [("right_little_1_joint", 1), ("right_ring_1_joint", 2),
                               ("right_middle_1_joint", 3), ("right_index_1_joint", 4),
                               ("right_thumb_2_joint", 1), ("right_thumb_1_joint", 1)]:
            self.assertAlmostEqual(math.degrees(q[joint]), degrees)

    def test_closed_endpoints_and_nested_thumb_mimic(self):
        q = self.model.control_to_joint_angles([900] * 4 + [1100, 600]).joint_angles_rad
        self.assertAlmostEqual(math.degrees(q["right_index_1_joint"]), 84)
        self.assertAlmostEqual(math.degrees(q["right_thumb_1_joint"]), 120)
        self.assertAlmostEqual(math.degrees(q["right_thumb_2_joint"]), 25)
        self.assertAlmostEqual(q["right_thumb_3_joint"], q["right_thumb_2_joint"] * 1.2953)
        self.assertAlmostEqual(q["right_thumb_4_joint"], q["right_thumb_2_joint"] * 1.2953 * 0.8962)

    def test_reject_undefined_or_invalid_inputs(self):
        poses = [[1740] * 5, [1740] * 7, [1740, 1740, 1740, -1, 1350, 900],
                 [174, 174, 174, 174, 135, 90], [1740, 1740, 1740, 1744, 1350, 900],
                 [1740, 1740, 1740, float("nan"), 1350, 900],
                 [1740, 1740, 1740, float("inf"), 1350, 900],
                 [1740, 1740, 1740, True, 1350, 900]]
        for pose in poses:
            with self.subTest(pose=pose), self.assertRaises(ValueError):
                self.model.control_to_joint_angles(pose)

    def test_measured_open_feedback_preserved_and_reported(self):
        pose = [1742, 1742, 1742, 1744, 1350, 900]
        result = self.model.control_to_joint_angles(pose, feedback=True)
        self.assertEqual(result.requested_controls, pose)
        self.assertEqual(result.effective_controls, [1740] * 4 + [1350, 900])
        self.assertEqual(len(result.feedback_adjustments), 4)
        self.assertEqual(result.joint_angles_rad["right_index_1_joint"], 0)
        with self.assertRaises(ValueError):
            self.model.control_to_joint_angles([1740, 1740, 1740, 1746, 1350, 900], feedback=True)

    def test_full_legal_ranges_stay_inside_model_limits(self):
        for index, channel in enumerate(self.model.channels):
            for value in range(channel["range"][0], channel["range"][1] + 1):
                pose = [1740] * 4 + [1350, 900]
                pose[index] = value
                result = self.model.control_to_joint_angles(pose)
                self.assertEqual(len(result.joint_angles_rad), 12)


if __name__ == "__main__":
    unittest.main()
