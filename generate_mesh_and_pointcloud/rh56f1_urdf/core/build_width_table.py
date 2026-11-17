"""Build integer-width RH56F1 pregrasp entries using the accepted geometry.

Bins are 1 mm wide, matching the upstream width table, and each entry stores the
exact FK pose at its integer controls rather than an interpolated one.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .generate_geometry import HandGeometry
from .templates import sweep_controls, sweep_entry
from .paths import DEFAULT_TABLE, check_grasp_type, table_path, template_path


def build_table(output_path=DEFAULT_TABLE, template_file=None, bins_mm=None):
    hand = HandGeometry(template_path=template_file)
    template = hand.template
    bins_mm = int(template["width_bins_mm"] if bins_mm is None else bins_mm)
    if bins_mm <= 0:
        raise ValueError("Width bins must be a positive integer number of millimetres")

    samples = []
    for control in sweep_controls(template):
        frame = hand.frame_from_controls(sweep_entry(template, control))
        samples.append((control, frame))
    widths = np.array([frame["reference_separation_m"] for _, frame in samples])
    if not (np.diff(widths) > 0).all():
        raise ValueError("Model reference width must increase monotonically over the sweep range")

    # One entry per whole millimetre: the smallest sampled control whose width
    # already reaches the bin, so a request never opens narrower than asked.
    entries, previous_key = [], None
    for target_mm in range(int(np.ceil(widths.min() * 1000)), int(np.floor(widths.max() * 1000)) + 1, bins_mm):
        index = int(np.argmax(widths >= target_mm / 1000 - 1e-12))
        control, frame = samples[index]
        key = "%s_%d" % (template["grasp_type"], target_mm)
        if key == previous_key:
            continue
        previous_key = key
        entries.append({
            "key": key,
            "width_bin_mm": target_mm,
            "sweep_control": control,
            "controls": frame["controls"],
            "model_reference_width_m": frame["reference_separation_m"],
            "joint_angles_rad": frame["joint_angles_rad"],
            "reference_points_hand_m": frame["reference_points_hand_m"],
            "closing_centroid_hand_m": frame["closing_centroid_hand_m"],
            "T_hand_grasp": frame["T_hand_grasp"],
            "T_grasp_hand": frame["T_grasp_hand"],
        })
    if not entries:
        raise ValueError("Sweep range is narrower than one width bin")

    result = {
        "schema_version": 2,
        "grasp_type": template["grasp_type"],
        "name": template["name"],
        "hand_frame": template["hand_frame"],
        "default_width_basis": "model_reference",
        "width_bins_mm": bins_mm,
        "width_definition": template["width_definition"],
        "closing_fingers": list(template["closing_fingers"]),
        "approach_rule": template.get("approach_rule", "hint_projection"),
        "sweep": dict(template["sweep"]),
        "width_definitions": {
            "model_reference": "Distance between the thumb pad reference and the closing-finger pad centroid; used by default so candidate width and model placement stay consistent.",
        },
        "selection_policy": "Choose the smallest lookup width >= candidate width + explicit opening margin. A request below the lookup minimum uses the minimum opening; a request above the maximum is rejected. No control extrapolation and no interpolation of rotation matrices.",
        "control_order": [channel["name"] for channel in hand.mapper.channels],
        "geometry_template": template,
        "model_reference_range_m": [float(entries[0]["model_reference_width_m"]), float(entries[-1]["model_reference_width_m"])],
        "maximum_model_width_step_m": float(np.max(np.diff([entry["model_reference_width_m"] for entry in entries]))) if len(entries) > 1 else 0.0,
        "geometry_note": "Each entry is exact FK at its integer controls, so the grasp frame follows the hand as it closes. Rebuild this table after changing the mapping, references, model or bins.",
        "entries": entries,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote %d entries (%d mm bins): %s" % (len(entries), bins_mm, output_path))
    print("Model reference opening: %.2f..%.2f mm over sweep controls %d..%d" % (
        entries[0]["model_reference_width_m"] * 1000, entries[-1]["model_reference_width_m"] * 1000,
        entries[0]["sweep_control"], entries[-1]["sweep_control"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp-type", default="thumb_index", choices=["thumb_index", "tripod", "envelope"])
    parser.add_argument("--output", type=Path, help="Override the per-type table path")
    parser.add_argument("--bins-mm", type=int, help="Override the template's width bin size")
    args = parser.parse_args()
    try:
        output = args.output or table_path(check_grasp_type(args.grasp_type))
        result = build_table(output, template_file=template_path(args.grasp_type), bins_mm=args.bins_mm)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print("Grasp type:", result["grasp_type"])


if __name__ == "__main__":
    main()
