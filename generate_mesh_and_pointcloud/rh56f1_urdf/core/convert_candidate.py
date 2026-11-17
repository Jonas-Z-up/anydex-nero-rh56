"""Offline GraspNet-style candidate to RH56F1 base_link pose and controls.

Requires only numpy plus the generated width table, including in the anydex
environment. No MuJoCo, arm SDK or hand driver is imported here.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


from .paths import DEFAULT_GRASP_TYPE, GRASP_TYPES, table_path as lookup_path
WIDTH_FIELDS = {
    "model_reference": "model_reference_width_m",
}


def finite_scalar(value, name, positive=False):
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError("%s must be finite%s" % (name, " and positive" if positive else ""))
    return value


class RH56F1Converter:
    def __init__(self, table_path=None, width_basis="model_reference", grasp_type=None):
        if width_basis not in WIDTH_FIELDS:
            raise ValueError("Unknown width basis: %s" % width_basis)
        if table_path is None:
            table_path = lookup_path(grasp_type or DEFAULT_GRASP_TYPE)
        self.table = json.loads(Path(table_path).read_text(encoding="utf-8"))
        # Keep this table's own type; callers may pass a matching --grasp-type.
        if grasp_type is not None and self.table.get("grasp_type") != grasp_type:
            raise ValueError("Table %s belongs to %s, not %s" % (
                table_path, self.table.get("grasp_type"), grasp_type))
        self.grasp_type = self.table.get("grasp_type")
        self.width_basis = width_basis
        self.entries = self.table["entries"]
        self.widths = np.array([entry[WIDTH_FIELDS[width_basis]] for entry in self.entries])
        if not len(self.widths) or not np.isfinite(self.widths).all() or not (np.diff(self.widths) > 0).all():
            raise ValueError("Width lookup entries must be finite and strictly increasing")

    def select_opening(self, opening_m):
        opening_m = finite_scalar(opening_m, "opening_m", positive=True)
        if opening_m > self.widths[-1] + 1e-12:
            raise ValueError("Requested opening %.3f mm exceeds %s maximum %.3f mm" % (
                opening_m * 1000, self.width_basis, self.widths[-1] * 1000))
        index = min(int(np.searchsorted(self.widths, opening_m - 1e-12)), len(self.entries) - 1)
        return self.entries[index]

    def convert(self, width_m, translation, rotation, *, opening_margin_m=0, approach_offset_m=0):
        width_m = finite_scalar(width_m, "candidate width", positive=True)
        opening_margin_m = finite_scalar(opening_margin_m, "opening margin")
        approach_offset_m = finite_scalar(approach_offset_m, "approach offset")
        if opening_margin_m < 0:
            raise ValueError("opening margin must be nonnegative")
        translation = np.asarray(translation, dtype=float)
        rotation = np.asarray(rotation, dtype=float)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("translation must contain three finite values in metres")
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError("rotation must be a finite 3x3 matrix")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
            raise ValueError("rotation must be a right-handed orthonormal matrix")
        requested = width_m + opening_margin_m
        entry = self.select_opening(requested)
        scene_grasp = np.eye(4)
        scene_grasp[:3, :3] = rotation
        scene_grasp[:3, 3] = translation + rotation[:, 0] * approach_offset_m
        scene_hand = scene_grasp @ np.asarray(entry["T_grasp_hand"])
        selected = entry[WIDTH_FIELDS[self.width_basis]]
        return {
            "grasp_type": self.table["grasp_type"],
            "hand_frame": self.table["hand_frame"],
            "lookup_key": entry["key"],
            "width_basis": self.width_basis,
            "candidate_width_m": width_m,
            "opening_margin_m": opening_margin_m,
            "requested_opening_m": requested,
            "selected_opening_m": selected,
            "extra_opening_m": max(0, selected - requested),
            "uses_minimum_opening": bool(requested < self.widths[0]),
            "model_reference_width_m": entry["model_reference_width_m"],
            "controls": entry["controls"],
            "sweep_control": entry["sweep_control"],
            "width_bin_mm": entry["width_bin_mm"],
            "joint_angles_rad": entry["joint_angles_rad"],
            "approach_offset_m": approach_offset_m,
            "T_scene_grasp": scene_grasp.tolist(),
            "T_hand_grasp": entry["T_hand_grasp"],
            "T_scene_hand": scene_hand.tolist(),
            "translation": scene_hand[:3, 3].tolist(),
            "rotation_matrix": scene_hand[:3, :3].tolist(),
            "reference_points_hand_m": entry["reference_points_hand_m"],
            "closing_centroid_hand_m": entry["closing_centroid_hand_m"],
            "scope": "Offline pregrasp conversion in the candidate's scene frame. Not a NERO flange/TCP pose; no closing motion, collision result or force command is supplied.",
        }

    def from_grasp(self, grasp, **kwargs):
        """Accept a graspnetAPI.Grasp-like object without depending on that SDK."""
        result = self.convert(grasp.width, grasp.translation, grasp.rotation_matrix, **kwargs)
        result["score"] = finite_scalar(grasp.score, "score")
        result["object_id"] = int(grasp.object_id)
        # Preserve depth as metadata. Extra approach displacement is exclusively
        # controlled by approach_offset_m, preventing accidental double offsets.
        result["source_depth_m"] = finite_scalar(grasp.depth, "source depth")
        return result

    def from_numpy(self, rows, **kwargs):
        """Convert Nx17 GraspNet rows; preserve input indices for later filtering."""
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != 17:
            raise ValueError("Expected an Nx17 GraspNet candidate array")
        converted, rejected = [], []
        for index, row in enumerate(rows):
            try:
                if not np.isfinite(row).all():
                    raise ValueError("Candidate contains non-finite values")
                result = self.convert(row[1], row[13:16], row[4:13].reshape(3, 3), **kwargs)
                result.update(input_index=index, score=float(row[0]), source_height_m=float(row[2]),
                              source_depth_m=float(row[3]), object_id=int(row[16]))
                converted.append(result)
            except ValueError as exc:
                rejected.append({"input_index": index, "reason": str(exc)})
        return {"converted": converted, "rejected": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--width-mm", type=float, help="Single candidate's object/grasp width")
    source.add_argument("--input-grasps", type=Path, help="Offline Nx17 .npy array from GraspNet")
    parser.add_argument("--translation", nargs=3, type=float, default=[0, 0, 0], help="Scene grasp centre, metres")
    parser.add_argument("--rotation", nargs=9, type=float, default=np.eye(3).ravel().tolist(), help="Row-major 3x3; columns X approach/Y closing/Z")
    parser.add_argument("--width-basis", choices=list(WIDTH_FIELDS), default="model_reference")
    parser.add_argument("--opening-margin-mm", type=float, default=0, help="Total extra opening; not per-finger")
    parser.add_argument("--approach-offset-mm", type=float, default=0, help="Additional displacement along candidate +X")
    parser.add_argument("--grasp-type", default=DEFAULT_GRASP_TYPE, choices=list(GRASP_TYPES))
    parser.add_argument("--table", type=Path, help="Override the per-type lookup path")
    args = parser.parse_args()
    try:
        converter = RH56F1Converter(args.table, args.width_basis, grasp_type=args.grasp_type)
        options = dict(opening_margin_m=args.opening_margin_mm / 1000, approach_offset_m=args.approach_offset_mm / 1000)
        if args.input_grasps is not None:
            result = converter.from_numpy(np.load(args.input_grasps, allow_pickle=False), **options)
        else:
            result = converter.convert(args.width_mm / 1000, args.translation, np.array(args.rotation).reshape(3, 3), **options)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
