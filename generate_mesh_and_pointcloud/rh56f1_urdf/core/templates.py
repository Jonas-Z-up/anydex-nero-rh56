"""Load and validate one grasp-type template.

Both the offline geometry tools and the runtime collection config read the same
file, so a pose or a closing direction can never be described twice. Only the
standard library is needed here; MuJoCo stays in generate_geometry.
"""

import json
from pathlib import Path

from .paths import check_grasp_type, template_path

FINGERS = ("thumb", "index", "middle", "ring", "little")
# Six-channel order used by the hand driver and the width table.
CONTROL_ORDER = ("little", "ring", "middle", "index")
# SDK and URDF agree on these ranges; see config/control_mapping.json.
CONTROL_BOUNDS = ((900, 1740),) * 4 + ((1100, 1350), (600, 1800))
REQUIRED_POSES = ("observe", "pregrasp", "close")


def validate_controls(controls, label):
    if len(controls) != 6:
        raise ValueError("%s: expected six hand controls" % label)
    for value, (low, high) in zip(controls, CONTROL_BOUNDS):
        if type(value) is not int or not low <= value <= high:
            raise ValueError("%s: %r outside %d..%d" % (label, value, low, high))
    return list(controls)


def validate(template):
    if template.get("schema_version") != 2:
        raise ValueError("Unsupported grasp template schema; expected schema_version 2")
    grasp_type = check_grasp_type(template.get("grasp_type"))
    closing = template.get("closing_fingers")
    if not isinstance(closing, list) or not closing:
        raise ValueError("%s: closing_fingers must be a nonempty list" % grasp_type)
    if any(finger not in FINGERS[1:] for finger in closing) or len(set(closing)) != len(closing):
        raise ValueError("%s: closing_fingers must be distinct non-thumb fingers" % grasp_type)
    references = template.get("references") or {}
    for finger in ["thumb"] + closing:
        reference = references.get(finger)
        if not reference or len(reference.get("point_local_m", [])) != 3:
            raise ValueError("%s: missing pad reference for %s" % (grasp_type, finger))
    if template.get("approach_rule", "hint_projection") not in ("hint_projection", "contact_plane"):
        raise ValueError("%s: approach_rule must be hint_projection or contact_plane" % grasp_type)
    for name in REQUIRED_POSES:
        pose = (template.get("poses") or {}).get(name)
        if not pose:
            raise ValueError("%s: missing pose %s" % (grasp_type, name))
        validate_controls(pose.get("controls"), "%s.%s" % (grasp_type, name))
    sweep = template.get("sweep") or {}
    channels = sweep.get("channels")
    if not isinstance(channels, list) or not channels or any(c not in FINGERS[1:] for c in channels):
        raise ValueError("%s: sweep.channels must list distinct non-thumb fingers" % grasp_type)
    low, high = sweep.get("range", [None, None])
    if type(low) is not int or type(high) is not int or not (900 <= low < high <= 1740):
        raise ValueError("%s: sweep.range must be two increasing controls in 900..1740" % grasp_type)
    bins = template.get("width_bins_mm")
    if type(bins) is not int or bins <= 0:
        raise ValueError("%s: width_bins_mm must be a positive integer" % grasp_type)
    step = template.get("transition_step_units")
    if type(step) is not int or not 1 <= step <= 100:
        raise ValueError("%s: transition_step_units must be an integer in 1..100" % grasp_type)
    if not 0 < float(template.get("collision_voxel_size_m", 0)) < 0.05:
        raise ValueError("%s: collision_voxel_size_m must be in (0, 0.05)" % grasp_type)
    return template


def load_template(grasp_type_or_path=None):
    """Accept a registered grasp type, a template path, or nothing (thumb_index)."""
    if isinstance(grasp_type_or_path, Path):
        path = grasp_type_or_path
    elif grasp_type_or_path is None:
        path = template_path()
    else:
        path = template_path(check_grasp_type(grasp_type_or_path))
    template = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(template)
    return template


def pose_controls(template, name):
    return list(template["poses"][name]["controls"])


def closing_centroid_controls(template):
    """Channels moved together to change the opening of the sweep."""
    return list(template["sweep"]["channels"])


def sweep_entry(template, control):
    """One full six-channel pose with every sweep channel at `control`."""
    controls = pose_controls(template, "pregrasp")
    for channel in template["sweep"]["channels"]:
        controls[CONTROL_ORDER.index(channel)] = control
    return controls


def sweep_controls(template):
    low, high = template["sweep"]["range"]
    return list(range(low, high + 1))


def transition_path(template, step=None):
    """Observe -> pregrasp control samples, matching nero.planning.hand_control_path."""
    import numpy as np

    step = template["transition_step_units"] if step is None else step
    start = np.asarray(pose_controls(template, "observe"), dtype=float)
    end = np.asarray(pose_controls(template, "pregrasp"), dtype=float)
    count = max(1, int(np.ceil(np.max(np.abs(end - start)) / step)))
    return np.rint(np.linspace(start, end, count + 1)).astype(int).tolist()
