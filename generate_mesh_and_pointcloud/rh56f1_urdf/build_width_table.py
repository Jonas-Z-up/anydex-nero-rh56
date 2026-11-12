"""Build integer-control RH56F1 pregrasp entries using the accepted geometry."""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .generate_geometry import HandGeometry
    from .rh56f1_kinematics import HERE
except ImportError:
    from generate_geometry import HandGeometry
    from rh56f1_kinematics import HERE


def build_table(output_path=HERE / "width_lookup.json"):
    hand = HandGeometry()
    entries = []
    for control in range(1300, 1741):
        pose = list(hand.template["poses"]["open"]["controls"])
        pose[3] = control
        frame = hand.frame_from_controls(pose)
        entries.append({
            "key": "index_%d" % control,
            "controls": pose,
            "model_reference_width_m": frame["reference_separation_m"],
            "joint_angles_rad": frame["joint_angles_rad"],
            "reference_points_hand_m": frame["reference_points_hand_m"],
            "T_hand_grasp": frame["T_hand_grasp"],
            "T_grasp_hand": frame["T_grasp_hand"],
        })
    model_widths = np.array([entry["model_reference_width_m"] for entry in entries])
    if not (np.diff(model_widths) > 0).all():
        raise ValueError("Model reference width must increase monotonically over this control range")
    result = {
        "schema_version": 1,
        "grasp_type": hand.template["name"],
        "hand_frame": hand.template["hand_frame"],
        "default_width_basis": "model_reference",
        "width_definitions": {
            "model_reference": "Distance between the accepted model pad references; used by default to keep candidate width and model placement consistent.",
        },
        "selection_policy": "Choose the smallest table opening >= candidate width + explicit opening margin. A request below the table minimum uses the minimum opening; a request above the maximum is rejected. No control extrapolation and no interpolation of rotation matrices.",
        "control_order": [channel["name"] for channel in hand.mapper.channels],
        "geometry_template": hand.template,
        "model_reference_range_m": [float(model_widths[0]), float(model_widths[-1])],
        "maximum_model_width_step_m": float(np.diff(model_widths).max()),
        "geometry_note": "Each entry has exact FK at its integer controls. Dense mesh/pointcloud files are not generated for these entries yet. Rebuild this table after changing the mapping, references, model or measurements.",
        "entries": entries,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote %d entries: %s" % (len(entries), output_path))
    print("Model reference opening: %.2f..%.2f mm" % (model_widths[0] * 1000, model_widths[-1] * 1000))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "width_lookup.json")
    args = parser.parse_args()
    build_table(args.output)


if __name__ == "__main__":
    main()
