"""Offline six-channel RH56F1 control values to right-hand URDF angles.

Only Python's standard library is needed. This module never connects to hardware.
The initial zero convention is configurable; see README.md.
"""

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_MAPPING = HERE / "control_mapping.json"
DEFAULT_URDF = (
    HERE.parents[2]
    / "NERO&RH56F1/RH56F1_SDK/SDK/urdf/urdf/RH56F1/RH56F1_R/urdf/RH56F1_R.urdf"
)


@dataclass
class MappingResult:
    requested_controls: list
    effective_controls: list
    feedback_adjustments: list
    active_joint_angles_rad: dict
    joint_angles_rad: dict

    def to_dict(self):
        return {
            "requested_controls": self.requested_controls,
            "effective_controls": self.effective_controls,
            "feedback_adjustments": self.feedback_adjustments,
            "active_joint_angles_rad": self.active_joint_angles_rad,
            "joint_angles_rad": self.joint_angles_rad,
            "joint_angles_deg": {
                name: math.degrees(angle)
                for name, angle in self.joint_angles_rad.items()
            },
        }


class RH56F1Kinematics:
    """Map controls in little/ring/middle/index/thumb-bend/thumb-rotation order.

    Output contains all 12 movable joint names, including recursively resolved
    mimic joints. Fixed joints are omitted. Set every returned joint angle when
    a downstream FK engine does not implement URDF mimic automatically.
    """

    def __init__(self, urdf_path=DEFAULT_URDF, mapping_path=DEFAULT_MAPPING):
        self.urdf_path = Path(urdf_path)
        self.mapping_path = Path(mapping_path)
        self.mapping = json.loads(self.mapping_path.read_text(encoding="utf-8"))
        self.channels = self.mapping["channels"]
        self.joints = {
            joint.attrib["name"]: joint
            for joint in ET.parse(self.urdf_path).getroot().findall("joint")
            if joint.attrib["type"] != "fixed"
        }
        active_names = {
            name for name, joint in self.joints.items()
            if joint.find("mimic") is None
        }
        configured = [channel["joint"] for channel in self.channels]
        if len(configured) != 6 or len(set(configured)) != 6 or set(configured) != active_names:
            raise ValueError("Mapping must specify the six independent URDF joints exactly once")

    def control_to_joint_angles(self, controls, *, feedback=False):
        """Convert one complete pose; reject -1 (hold has no unique pose).

        Target inputs must be in range. Explicit feedback mode tolerates only
        the small endpoint excess configured in control_mapping.json, returning
        both the original readings and any endpoint adjustments.
        """
        requested = list(controls)
        if len(requested) != 6:
            raise ValueError("Expected six controls: little, ring, middle, index, thumb bend, thumb rotation")
        effective, adjustments, angles = [], [], {}
        for channel, value in zip(self.channels, requested):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("%s: control must be a finite number in 0.1 degree units" % channel["name"])
            if value == -1:
                raise ValueError("%s: -1 means hold; supply the actual angle or a complete target pose" % channel["name"])
            lo, hi = channel["range"]
            tolerance = self.mapping["feedback_tolerance"] if feedback else 0
            if not lo - tolerance <= value <= hi + tolerance:
                raise ValueError("%s: %s outside %s..%s%s" % (
                    channel["name"], value, lo, hi,
                    " (including feedback tolerance)" if feedback else "",
                ))
            bounded = max(lo, min(hi, value))
            if bounded != value:
                adjustments.append({"channel": channel["name"], "measured": value, "used": bounded})
            effective.append(bounded)
            angle = math.radians(channel["direction"] * (bounded - channel["zero_control"]) / 10.0)
            angles[channel["joint"]] = angle + channel["joint_offset_rad"]

        active_angles = angles.copy()

        def resolve(name, visiting):
            if name in angles:
                return angles[name]
            if name in visiting:
                raise ValueError("URDF mimic cycle at %s" % name)
            if name not in self.joints:
                raise ValueError("Unknown URDF mimic parent: %s" % name)
            mimic = self.joints[name].find("mimic")
            if mimic is None:
                raise ValueError("No mapped control for independent joint %s" % name)
            parent_angle = resolve(mimic.attrib["joint"], visiting | {name})
            angles[name] = (
                float(mimic.attrib.get("multiplier", "1")) * parent_angle
                + float(mimic.attrib.get("offset", "0"))
            )
            return angles[name]

        ordered_angles = {}
        for name, joint in self.joints.items():
            angle = resolve(name, set())
            limit = joint.find("limit")
            if not math.isfinite(angle):
                raise ValueError("Non-finite model angle for %s" % name)
            if limit is not None and joint.attrib["type"] != "continuous":
                lo, hi = float(limit.attrib["lower"]), float(limit.attrib["upper"])
                if not lo - 1e-10 <= angle <= hi + 1e-10:
                    raise ValueError("%s: %.6f rad outside URDF limits %.6f..%.6f" % (name, angle, lo, hi))
            ordered_angles[name] = angle

        return MappingResult(requested, effective, adjustments, active_angles, ordered_angles)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", nargs=6, type=float, required=True,
                        metavar=("LITTLE", "RING", "MIDDLE", "INDEX", "THUMB_BEND", "THUMB_ROTATION"))
    parser.add_argument("--feedback", action="store_true", help="Allow and report small feedback endpoint excess")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    args = parser.parse_args(argv)
    try:
        model = RH56F1Kinematics(args.urdf, args.mapping)
        result = model.control_to_joint_angles(args.controls, feedback=args.feedback)
    except (ValueError, OSError, ET.ParseError, KeyError) as exc:
        parser.error(str(exc))
    json.dump(result.to_dict(), sys.stdout, ensure_ascii=False, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
