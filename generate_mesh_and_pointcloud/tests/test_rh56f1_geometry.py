"""Check surface references and the grasp/hand transform used by candidate conversion."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


MODULE_DIR = Path(__file__).resolve().parents[1] / "rh56f1_urdf"
sys.path.insert(0, str(MODULE_DIR))
SPEC = importlib.util.spec_from_file_location("rh56f1_geometry", MODULE_DIR / "generate_geometry.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RH56F1GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hand = MODULE.HandGeometry()

    def test_references_are_on_the_named_pad_surfaces(self):
        for reference in self.hand.template["references"].values():
            triangles = next(mesh for link, mesh in self.hand.visuals if link == reference["link"])
            triangle = triangles[reference["surface_triangle_id"]]
            point = np.array(reference["point_local_m"])
            edges = np.column_stack((triangle[1] - triangle[0], triangle[2] - triangle[0]))
            uv = np.linalg.lstsq(edges, point - triangle[0], rcond=None)[0]
            np.testing.assert_allclose(triangle[0] + edges @ uv, point, atol=1e-9)
            self.assertTrue((uv >= -1e-8).all() and uv.sum() <= 1 + 1e-8)

    def test_frame_and_candidate_placement_convention(self):
        for name in self.hand.template["poses"]:
            frame, _ = self.hand.pose(name)
            transform = np.array(frame["T_hand_grasp"])
            rotation = transform[:3, :3]
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rotation), 1)
            inverse = np.array(frame["T_grasp_hand"])
            width = frame["reference_separation_m"]
            for finger, sign in (("thumb", 1), ("index", -1)):
                point = np.r_[frame["reference_points_hand_m"][finger], 1]
                np.testing.assert_allclose(inverse @ point, [0, sign * width / 2, 0, 1], atol=1e-12)
            # An arbitrary scene grasp must map the source-hand centre back to
            # that scene grasp centre; this catches transform inversion errors.
            world_grasp = np.eye(4)
            world_grasp[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
            world_grasp[:3, 3] = [0.4, -0.2, 0.3]
            world_hand = world_grasp @ inverse
            np.testing.assert_allclose(world_hand @ transform, world_grasp, atol=1e-12)
            self.assertGreater(np.dot(rotation[:, 0], self.hand.template["approach_hint_in_hand"]), 0)

    def test_partial_closing_and_whole_hand_geometry(self):
        opened, mesh = self.hand.pose("open")
        closed, _ = self.hand.pose("index_1500")
        np.testing.assert_allclose(opened["reference_points_hand_m"]["thumb"], closed["reference_points_hand_m"]["thumb"])
        self.assertLess(closed["reference_separation_m"], opened["reference_separation_m"])
        links = {link for link, _ in self.hand.visuals}
        for link in ("base_link", "plam_1", "right_middle_2", "right_ring_2", "right_little_2"):
            self.assertIn(link, links)
        self.assertTrue(np.isfinite(mesh).all())
        self.assertGreater(len(mesh), 1000)


if __name__ == "__main__":
    unittest.main()
