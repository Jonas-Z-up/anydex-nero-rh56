"""Check surface references and the grasp/hand transform used by candidate conversion."""

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from generate_mesh_and_pointcloud.rh56f1_urdf.core import generate_geometry as MODULE
from generate_mesh_and_pointcloud.rh56f1_urdf.core.paths import GRASP_TYPES, template_path


class RH56F1GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hands = {grasp_type: MODULE.HandGeometry(template_path(grasp_type)) for grasp_type in GRASP_TYPES}
        cls.hand = cls.hands["thumb_index"]

    def test_references_are_on_the_named_pad_surfaces(self):
        for grasp_type, hand in self.hands.items():
            for finger, reference in hand.template["references"].items():
                triangles = next(mesh for link, mesh in hand.visuals if link == reference["link"])
                triangle = triangles[reference["surface_triangle_id"]]
                point = np.array(reference["point_local_m"])
                edges = np.column_stack((triangle[1] - triangle[0], triangle[2] - triangle[0]))
                uv = np.linalg.lstsq(edges, point - triangle[0], rcond=None)[0]
                np.testing.assert_allclose(triangle[0] + edges @ uv, point, atol=1e-9)
                self.assertTrue((uv >= -1e-8).all() and uv.sum() <= 1 + 1e-8, grasp_type)

    def test_frame_places_thumb_and_closing_group_symmetrically(self):
        for grasp_type, hand in self.hands.items():
            for name in hand.template["poses"]:
                frame, _ = hand.pose(name)
                transform = np.array(frame["T_hand_grasp"])
                rotation = transform[:3, :3]
                np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(rotation), 1)
                inverse = np.array(frame["T_grasp_hand"])
                width = frame["reference_separation_m"]
                thumb = np.r_[frame["reference_points_hand_m"]["thumb"], 1]
                centroid = np.r_[frame["closing_centroid_hand_m"], 1]
                np.testing.assert_allclose(inverse @ thumb, [0, width / 2, 0, 1], atol=1e-12)
                np.testing.assert_allclose(inverse @ centroid, [0, -width / 2, 0, 1], atol=1e-12)
                # An arbitrary scene grasp must map the source-hand centre back to
                # that scene grasp centre; this catches transform inversion errors.
                world_grasp = np.eye(4)
                world_grasp[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
                world_grasp[:3, 3] = [0.4, -0.2, 0.3]
                world_hand = world_grasp @ inverse
                np.testing.assert_allclose(world_hand @ transform, world_grasp, atol=1e-12)
                self.assertGreater(np.dot(rotation[:, 0], hand.template["approach_hint_in_hand"]), 0)

    def test_closing_reduces_width_and_keeps_the_thumb_fixed(self):
        for grasp_type, hand in self.hands.items():
            opened, mesh = hand.pose("pregrasp")
            closed, _ = hand.pose("close")
            np.testing.assert_allclose(opened["reference_points_hand_m"]["thumb"],
                                       closed["reference_points_hand_m"]["thumb"])
            self.assertLess(closed["reference_separation_m"], opened["reference_separation_m"], grasp_type)
            links = {link for link, _ in hand.visuals}
            for link in ("base_link", "plam_1", "right_middle_2", "right_ring_2", "right_little_2"):
                self.assertIn(link, links)
            self.assertTrue(np.isfinite(mesh).all())
            self.assertGreater(len(mesh), 1000)

    def test_unused_fingers_stay_open_in_tripod(self):
        hand = self.hands["tripod"]
        for name in ("pregrasp", "close"):
            controls = hand.template["poses"][name]["controls"]
            # little and ring stay at the fully open control in every pose.
            self.assertEqual(controls[0], 1740, name)
            self.assertEqual(controls[1], 1740, name)


if __name__ == "__main__":
    unittest.main()
