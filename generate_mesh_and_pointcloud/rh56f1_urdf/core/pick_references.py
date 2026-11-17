"""Pick RH56F1 pad references and save a proposed template, never the live one.

Run in anydex (Open3D); a short subprocess in mujoco supplies existing FK and
mesh geometry. No hand or arm driver is imported.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


from .templates import load_template, sweep_controls, sweep_entry
from .paths import HERE, CONFIG, RESULTS, template_path as template_file_for

LIVE_TEMPLATE = template_file_for()
DEFAULT_OUTPUT = RESULTS / "reference_selection/grasp_template.proposed.json"
MUJOCO_PYTHON = Path("/home/jonas/miniconda3/envs/mujoco/bin/python")
FINGERS = ("thumb", "index", "middle", "ring", "little")
# Pad selection happens in the open-handed pregrasp pose, where pads are visible.
PICK_POSE = "pregrasp"


def sample_triangles(triangles, count, seed):
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(triangles), count, p=area / area.sum())
    u, v = rng.random((2, count))
    root = np.sqrt(u)
    weights = np.column_stack([1 - root, root * (1 - v), root * v])
    return np.sum(triangles[ids] * weights[:, :, None], axis=1), ids


def transform_points(points, transform):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def chosen_reference(reference, local_points, triangle_ids, picked):
    if len(picked) != 1:
        raise ValueError("Pick exactly ONE point on the orange pad (selected %d)." % len(picked))
    index = picked[0]
    if index < 0 or index >= len(local_points):
        raise ValueError("Selected grey context/old marker. Pick an ORANGE pad point only.")
    result = copy.deepcopy(reference)
    result["point_local_m"] = local_points[index].tolist()
    result["surface_triangle_id"] = int(triangle_ids[index])
    return result


def validate_reference(reference, triangles):
    point = np.asarray(reference["point_local_m"], dtype=float)
    triangle_id = reference["surface_triangle_id"]
    if point.shape != (3,) or not np.isfinite(point).all() or not isinstance(triangle_id, int) or not 0 <= triangle_id < len(triangles):
        raise ValueError("Invalid reference point or triangle ID")
    triangle = triangles[triangle_id]
    edges = np.column_stack([triangle[1] - triangle[0], triangle[2] - triangle[0]])
    uv = np.linalg.lstsq(edges, point - triangle[0], rcond=None)[0]
    if not np.allclose(triangle[0] + edges @ uv, point, atol=1e-9, rtol=0) or np.any(uv < -1e-8) or uv.sum() > 1 + 1e-8:
        raise ValueError("Reference is not on its recorded pad triangle")


def prepare(template_path, output):
    """MuJoCo-only backend; exports temporary assets in exact link coordinates."""
    from .generate_geometry import HandGeometry

    hand = HandGeometry(template_path=template_path)
    meshes = dict(hand.visuals)
    # Pick every finger that defines the closing geometry, plus the thumb that
    # opposes it, so a proposal can be re-checked against its own width rule.
    closing = tuple(hand.template["closing_fingers"])
    fingers = closing + ("thumb",)
    data = {}
    for finger in closing:
        reference = hand.template["references"][finger]
        triangles = meshes[reference["link"]]
        validate_reference(reference, triangles)
        points, ids = sample_triangles(triangles, 50000, FINGERS.index(finger))
        data[finger + "_local"] = points
        data[finger + "_ids"] = ids
        data[finger + "_triangles"] = triangles
    # Evaluate the full sweep to check that the proposed width definition
    # remains usable, without touching the official lookup or dense cache.
    widths = []
    for control in sweep_controls(hand.template):
        widths.append(hand.frame_from_controls(sweep_entry(hand.template, control))["reference_separation_m"])
    data["widths"] = np.asarray(widths)
    for pose in hand.template["poses"]:
        frame, triangles = hand.pose(pose)
        data[pose + "_context"], _ = sample_triangles(triangles, 60000, 5)
        data[pose + "_frame"] = np.array(frame["T_hand_grasp"])
        root_inverse = np.linalg.inv(hand.body_transform(hand.template["hand_frame"]))
        for finger in fingers:
            data[pose + "_" + finger + "_transform"] = root_inverse @ hand.body_transform(hand.template["references"][finger]["link"])
    np.savez_compressed(output, **data)


def load_assets(template, mujoco_python, directory, label):
    path = Path(directory) / (label + ".npz")
    subprocess.run([str(mujoco_python), "-B", str(HERE / "1_pick_references.py"),
                    "--template", str(template), "--prepare", str(path)], check=True)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def cloud(points, colors):
    import open3d as o3d
    result = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    result.colors = o3d.utility.Vector3dVector(colors)
    return result


def initial_camera(view, centre, approach, closing):
    # Look into the pinch space from between approach and closing directions.
    front = approach + closing * 0.5
    front /= np.linalg.norm(front)
    up = np.cross(approach, closing)
    view.set_lookat(centre)
    view.set_front(front)
    view.set_up(up)
    view.set_zoom(0.7)


def pick_one(finger, template, assets):
    import open3d as o3d
    reference = template["references"][finger]
    pose = PICK_POSE
    transform = assets[pose + "_" + finger + "_transform"]
    local, ids = assets[finger + "_local"], assets[finger + "_ids"]
    target = transform_points(local, transform)
    context = assets[pose + "_context"]
    old = transform_points(np.array([reference["point_local_m"]]), transform)[0]
    # Marker is part of the editable cloud, but its rows are deliberately
    # outside the selectable pad range and will be rejected if picked.
    rng = np.random.default_rng(11)
    directions = rng.normal(size=(600, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    marker = old + directions * 0.0012
    points = np.concatenate([target, context, marker])
    colors = np.vstack([np.tile([1, 0.55, 0.05], (len(target), 1)),
                        np.tile([0.65, 0.65, 0.65], (len(context), 1)),
                        np.tile([1, 0, 1], (len(marker), 1))])
    geometry = cloud(points, colors)
    while True:
        print("\n%s: orange=selectable pad, grey=whole hand, magenta=old reference." % finger, flush=True)
        print("Rotate/zoom first; Shift+LEFT click ONE orange point. Shift+RIGHT click undoes.", flush=True)
        print("Press Q to finish this finger. Closing without a selection cancels the session.", flush=True)
        viewer = o3d.visualization.VisualizerWithEditing()
        if not viewer.create_window("Pick %s / Shift+left ONE orange point / Q finish" % finger, width=1100, height=800):
            raise RuntimeError("Cannot create Open3D window; run in a desktop terminal")
        try:
            viewer.add_geometry(geometry)
            viewer.get_render_option().point_size = 3
            viewer.get_render_option().background_color = np.array([0.1, 0.1, 0.12])
            frame = assets[pose + "_frame"]
            sign = -1 if finger == "thumb" else 1
            initial_camera(viewer.get_view_control(), old, frame[:3, 0], frame[:3, 1] * sign)
            viewer.run()
            picked = viewer.get_picked_points()
        finally:
            viewer.destroy_window()
        if not picked:
            raise ValueError("Cancelled: no point picked for %s; no proposal written" % finger)
        try:
            result = chosen_reference(reference, local, ids, picked)
            validate_reference(result, assets[finger + "_triangles"])
            print("%s local point (m): %s; triangle=%d" % (finger, result["point_local_m"], result["surface_triangle_id"]), flush=True)
            return result
        except ValueError as exc:
            print("Invalid selection: %s Reopening this finger..." % exc, flush=True)


def sphere(point, color, radius=0.0015):
    import open3d as o3d
    result = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    result.translate(point)
    result.paint_uniform_color(color)
    result.compute_vertex_normals()
    return result


def compare(original, proposed, old_assets, new_assets):
    import open3d as o3d
    reports = {}
    print("\nComparison: OLD thumb=magenta, index=cyan, centre=white; NEW thumb=red, index=yellow, centre=green.", flush=True)
    print("Thin grey line=old closing line; green line=new closing line. RGB axes=new grasp frame.", flush=True)
    for pose in original["poses"]:
        context = old_assets[pose + "_context"]
        geometries = [cloud(context, np.tile([0.65, 0.65, 0.65], (len(context), 1)))]
        positions = []
        for template, assets, palette in [(original, old_assets, [[0, 1, 1], [1, 0, 1], [0.6, 0.4, 1], [1, 0.5, 0.6]]),
                                           (proposed, new_assets, [[1, 0.85, 0], [1, 0.15, 0.1], [1, 0.6, 0.2], [0.7, 0.2, 0.2]])]:
            pair = []
            for index, finger in enumerate(template["closing_fingers"] + ["thumb"]):
                reference = template["references"][finger]
                point = transform_points(np.array([reference["point_local_m"]]), assets[pose + "_" + finger + "_transform"])[0]
                pair.append(point)
                geometries.append(sphere(point, palette[index % len(palette)]))
            positions.append(pair)
        for i, pair in enumerate(positions):
            # Draw the thumb-to-each-closing-pad closing lines of both templates.
            centroid = np.mean(np.array(pair[:-1]), axis=0)
            line = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.array([pair[-1], centroid])),
                                        o3d.utility.Vector2iVector([[0, 1]]))
            line.paint_uniform_color([0, 0.8, 0] if i else [0.4, 0.4, 0.4])
            geometries.append(line)
        old_frame, new_frame = old_assets[pose + "_frame"], new_assets[pose + "_frame"]
        geometries.extend([sphere(old_frame[:3, 3], [1, 1, 1], 0.002), sphere(new_frame[:3, 3], [0, 1, 0], 0.002)])
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.025)
        axes.transform(new_frame)
        geometries.append(axes)
        old_width, new_width = [float(np.linalg.norm(np.mean(np.array(pair[:-1]), axis=0) - pair[-1]))
                                for pair in positions]
        report = {"old_width_mm": old_width * 1000, "new_width_mm": new_width * 1000,
                  "centre_shift_hand_mm": ((new_frame[:3, 3] - old_frame[:3, 3]) * 1000).tolist(),
                  "T_hand_grasp": new_frame.tolist()}
        reports[pose] = report
        print("%s: old width=%.2f mm, new width=%.2f mm; centre shift (hand XYZ)=%s mm" % (
            pose, report["old_width_mm"], report["new_width_mm"], np.round(report["centre_shift_hand_mm"], 2).tolist()), flush=True)
        viewer = o3d.visualization.Visualizer()
        if not viewer.create_window("%s / OLD magenta+cyan / NEW red+yellow / centre green" % pose, width=1100, height=800):
            raise RuntimeError("Cannot create comparison window")
        try:
            for geometry in geometries:
                viewer.add_geometry(geometry)
            viewer.get_render_option().point_size = 2
            viewer.get_render_option().background_color = np.array([0.1, 0.1, 0.12])
            initial_camera(viewer.get_view_control(), new_frame[:3, 3], new_frame[:3, 0], new_frame[:3, 1])
            viewer.run()
        finally:
            viewer.destroy_window()
    return reports


def run(args):
    original = json.loads(args.template.read_text(encoding="utf-8"))
    if args.output.resolve() == args.template.resolve() or args.output.resolve() == LIVE_TEMPLATE.resolve():
        raise ValueError("Output must be a separate proposal, never the source/live template")
    if not args.review and args.output.exists():
        raise ValueError("Proposal already exists; use --review or choose a new --output")
    fingers = tuple(original["closing_fingers"])
    for name in ("observe", "pregrasp", "close"):
        if name not in original["poses"]:
            raise ValueError("Template must define the %s pose" % name)
    with tempfile.TemporaryDirectory(prefix="rh56f1_pick_") as directory:
        assets = load_assets(args.template.resolve(), args.mujoco_python, directory, "old")
        if args.review:
            proposed = json.loads(args.output.read_text(encoding="utf-8"))
            review = proposed.get("reference_selection_review", {})
            expected = review.get("source_template_sha256")
            if expected != hashlib.sha256(args.template.read_bytes()).hexdigest():
                raise ValueError("Source template changed since this proposal; compare against the original template")
            for finger in fingers:
                if proposed["references"][finger]["link"] != original["references"][finger]["link"]:
                    raise ValueError("Proposal must keep the same pad links")
                validate_reference(proposed["references"][finger], assets[finger + "_triangles"])
        else:
            proposed = copy.deepcopy(original)
            for finger in fingers:
                proposed["references"][finger] = pick_one(finger, original, assets)
            proposed["status"] = "User-picked proposal; awaiting reference/frame review. Not applied to the live width lookup or collision cache."
            proposed["reference_selection"] = "User selected one sampled surface point per pad in the open pose. Local link coordinates and the containing triangle are recorded; points follow FK in other poses."
            proposed["reference_selection_review"] = {
                "source_template": str(args.template.resolve()),
                "source_template_sha256": hashlib.sha256(args.template.read_bytes()).hexdigest(),
                "old_references": original["references"],
            }
        temporary_template = Path(directory) / "proposed.json"
        temporary_template.write_text(json.dumps(proposed, indent=2) + "\n", encoding="utf-8")
        new_assets = load_assets(temporary_template, args.mujoco_python, directory, "new")
        widths = new_assets["widths"]
        monotonic = bool(np.all(np.diff(widths) > 0))
        print("\nProposed width range: %.2f..%.2f mm; strictly increasing: %s" % (widths.min() * 1000, widths.max() * 1000, monotonic), flush=True)
        if not monotonic:
            print("This selection cannot use the current width-table selection policy. Re-select points before rebuilding.", flush=True)
        reports = compare(original, proposed, assets, new_assets)
        if not args.review:
            proposed["reference_selection_review"].update(
                pose_comparison=reports, width_strictly_increasing=monotonic,
                width_range_m=[float(widths.min()), float(widths.max())])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(proposed, indent=2, allow_nan=False) + "\n")
            print("\nProposal saved:", args.output, flush=True)
            print("The live template, its width lookup and its collision cache were not changed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=LIVE_TEMPLATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Separate proposed template")
    parser.add_argument("--review", action="store_true", help="Review saved proposal without picking or writing")
    parser.add_argument("--mujoco-python", type=Path, default=MUJOCO_PYTHON)
    parser.add_argument("--prepare", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.prepare:
            prepare(args.template, args.prepare)
        else:
            run(args)
    except (ValueError, RuntimeError, OSError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(1, "Reference picker: %s\n" % exc)


if __name__ == "__main__":
    main()
