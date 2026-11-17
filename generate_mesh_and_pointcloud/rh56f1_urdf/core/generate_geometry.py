"""Generate and preview offline RH56F1 geometry in the URDF base_link frame.

Requires numpy and mujoco (available in the local mujoco environment).
Never imports a hardware driver or advances a dynamics simulation.
"""

import argparse
import json
import struct
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from .rh56f1_kinematics import RH56F1Kinematics
from .templates import load_template
from .paths import HERE, CONFIG, GENERATED, template_path as template_path_for


DEFAULT_MODEL = HERE.parents[2] / "NERO&RH56F1/simulation/models/rh56f1_right_kinematic.xml"
STL_DTYPE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if length < 1e-10:
        raise ValueError("Cannot define a grasp axis from a zero-length vector")
    return vector / length


def read_stl(path):
    """Read the supplied SDK binary STL files without remeshing their surfaces."""
    content = Path(path).read_bytes()
    if len(content) < 84:
        raise ValueError("Invalid binary STL: %s" % path)
    count = struct.unpack_from("<I", content, 80)[0]
    if len(content) != 84 + count * STL_DTYPE.itemsize:
        raise ValueError("Expected an SDK binary STL: %s" % path)
    return np.frombuffer(content, dtype=STL_DTYPE, count=count, offset=84)["vertices"].astype(float)


def face_geometry(triangles):
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(lengths[:, None], 1e-30)
    return normals, lengths / 2


def write_stl(path, triangles):
    path.parent.mkdir(parents=True, exist_ok=True)
    records = np.zeros(len(triangles), dtype=STL_DTYPE)
    records["vertices"] = triangles
    records["normal"] = face_geometry(triangles)[0]
    with path.open("wb") as stream:
        stream.write(b"RH56F1 full hand; metres; base_link frame".ljust(80, b" "))
        stream.write(struct.pack("<I", len(records)))
        stream.write(records.tobytes())


def write_ply(path, points, normals=None):
    """Binary little-endian PLY, readable by Open3D and other mesh tools."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["x", "y", "z"] + (["nx", "ny", "nz"] if normals is not None else [])
    values = points if normals is None else np.column_stack((points, normals))
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(points)
    header += "".join("property float %s\n" % column for column in columns) + "end_header\n"
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(np.asarray(values, dtype="<f4").tobytes())


def surface_samples(triangles, count, seed):
    normals, areas = face_geometry(triangles)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(triangles), size=count, p=areas / areas.sum())
    uv = rng.random((count, 2))
    root = np.sqrt(uv[:, 0])
    weights = np.column_stack((1 - root, root * (1 - uv[:, 1]), root * uv[:, 1]))
    return (triangles[ids] * weights[:, :, None]).sum(axis=1), normals[ids]


def voxel_centres(points, size):
    """Use per-voxel point centroids, matching voxel-downsample semantics."""
    cells = np.floor(points / size).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def visual_origin(visual):
    """URDF origin uses fixed-axis RPY: Rz(yaw) Ry(pitch) Rx(roll)."""
    origin = visual.find("origin")
    if origin is None:
        return np.eye(4)
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    r, p, y = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    transform = np.eye(4)
    transform[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    transform[:3, 3] = xyz
    return transform


class HandGeometry:
    def __init__(self, template_path=None, model_path=DEFAULT_MODEL, grasp_type=None):
        if template_path is None and grasp_type is not None:
            template_path = template_path_for(grasp_type)
        self.template = load_template(template_path)
        self.mapper = RH56F1Kinematics()
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.visuals = []
        package = self.mapper.urdf_path.parent.parent
        root = ET.parse(self.mapper.urdf_path).getroot()
        prefix = "package://%s/" % package.name
        for link in root.findall("link"):
            name = link.get("name")
            if name in self.template["exclude_duplicate_tip_links"]:
                continue
            self.model.body(name)  # Fail clearly if the MJCF fused a required link.
            for visual in link.findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None:
                    raise ValueError("Expected mesh geometry on %s" % name)
                filename = mesh.get("filename")
                if not filename.startswith(prefix):
                    raise ValueError("Unsupported mesh package: %s" % filename)
                scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
                triangles = read_stl(package / filename[len(prefix):]) * scale
                origin = visual_origin(visual)
                triangles = triangles @ origin[:3, :3].T + origin[:3, 3]
                self.visuals.append((name, triangles))

    def body_transform(self, name):
        body = self.model.body(name).id
        transform = np.eye(4)
        transform[:3, :3] = self.data.xmat[body].reshape(3, 3)
        transform[:3, 3] = self.data.xpos[body]
        return transform

    def frame_from_controls(self, controls):
        """Evaluate a complete pose without transforming the dense hand meshes."""
        angles = self.mapper.control_to_joint_angles(controls)
        mujoco.mj_resetData(self.model, self.data)
        for joint, angle in angles.joint_angles_rad.items():
            self.data.qpos[self.model.jnt_qposadr[self.model.joint(joint).id]] = angle
        mujoco.mj_forward(self.model, self.data)
        root_inverse = np.linalg.inv(self.body_transform(self.template["hand_frame"]))
        references = {}
        for finger, reference in self.template["references"].items():
            transform = root_inverse @ self.body_transform(reference["link"])
            references[finger] = transform[:3, :3] @ reference["point_local_m"] + transform[:3, 3]
        thumb = references["thumb"]
        closing = [references[finger] for finger in self.template["closing_fingers"]]
        # The closing group is replaced by its pad centroid, so a two-finger
        # pinch and a four-finger wrap share one width definition.
        centroid = np.mean(closing, axis=0)
        centre = (thumb + centroid) / 2
        y = unit(thumb - centroid)
        hint = unit(self.template["approach_hint_in_hand"])
        rule = self.template.get("approach_rule", "hint_projection")
        if rule == "contact_plane":
            # Plane through every engaged pad; its normal is the natural way in.
            points = np.vstack(([thumb], closing))
            normal = unit(np.linalg.svd(points - points.mean(axis=0))[2][-1])
            x = normal if np.dot(normal, hint) > 0 else -normal
            x = unit(x - np.dot(x, y) * y)
        elif rule == "hint_projection":
            x = unit(hint - np.dot(hint, y) * y)
        else:
            raise ValueError("Unknown approach_rule: %s" % rule)
        z = unit(np.cross(x, y))
        rotation = np.column_stack((x, y, z))
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation, centre
        frame = {
            "controls": list(controls),
            "joint_angles_rad": angles.joint_angles_rad,
            "translation": centre.tolist(),
            "rotation": rotation.tolist(),
            "T_hand_grasp": transform.tolist(),
            "T_grasp_hand": np.linalg.inv(transform).tolist(),
            "reference_points_hand_m": {k: v.tolist() for k, v in references.items()},
            "closing_centroid_hand_m": centroid.tolist(),
            "reference_separation_m": float(np.linalg.norm(thumb - centroid)),
        }
        return frame

    def mesh_in_hand_frame(self):
        root_inverse = np.linalg.inv(self.body_transform(self.template["hand_frame"]))
        meshes = []
        for link, triangles in self.visuals:
            transform = root_inverse @ self.body_transform(link)
            meshes.append(triangles @ transform[:3, :3].T + transform[:3, 3])
        return np.concatenate(meshes)

    def pose(self, name):
        sample = self.template["poses"][name]
        frame = self.frame_from_controls(sample["controls"])
        frame["pose_name"] = name
        return frame, self.mesh_in_hand_frame()


def export_samples(hand, names, output):
    output = Path(output)
    config = hand.template
    records = {}
    for name in names:
        frame, triangles = hand.pose(name)
        points, normals = surface_samples(triangles, config["surface_samples"], config["random_seed"])
        thickened = np.concatenate([points - normals * offset for offset in config["inward_offsets_m"]])
        collision = voxel_centres(thickened, config["collision_voxel_size_m"])
        mesh_path = Path("source") / config["grasp_type"] / (name + ".STL")
        surface_path = Path("surface_pointclouds") / config["grasp_type"] / (name + ".ply")
        voxel_mm = config["collision_voxel_size_m"] * 1000
        collision_path = Path("source_pointclouds") / ("voxel_size_%g" % voxel_mm) / config["grasp_type"] / (name + ".ply")
        write_stl(output / mesh_path, triangles)
        write_ply(output / surface_path, points, normals)
        write_ply(output / collision_path, collision)
        frame.update(
            mesh=str(mesh_path), surface_pointcloud=str(surface_path), collision_pointcloud=str(collision_path),
            triangles=len(triangles), surface_points=len(points), collision_points=len(collision),
        )
        records[name] = frame
        print("%s: reference separation %.2f mm; %d triangles; %d collision points" % (
            name, frame["reference_separation_m"] * 1000, len(triangles), len(collision)))
    metadata = {
        "grasp_type": config["grasp_type"], "name": config["name"],
        "geometry_frame": config["hand_frame"], "length_unit": "metre",
        "transform_rule": "T_world_hand = T_world_grasp @ T_grasp_hand; source mesh/pointcloud remains in hand frame.",
        "axis_convention": config["frame_convention"],
        "closing_fingers": list(config["closing_fingers"]),
        "approach_rule": config.get("approach_rule", "hint_projection"),
        "reference_status": config["status"],
        "width_note": "Reference separation is a model pad-reference distance, not the user's measured fingertip distance. Pose names are not width-table keys.",
        "collision_voxel_size_m": config["collision_voxel_size_m"],
        "inward_offsets_m": config["inward_offsets_m"],
        "collision_note": config["collision_note"],
        "included_links": list(dict.fromkeys(link for link, _ in hand.visuals)),
        "excluded_duplicate_tip_links": config["exclude_duplicate_tip_links"],
        "poses": records,
    }
    (output / "grasp_frames.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Output:", output)


def add_sphere(scene, position, colour, radius=0.0025):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), position, np.eye(3).ravel(), np.array(colour))
    scene.ngeom += 1


def add_arrow(scene, start, end, colour, width=0.001):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(colour))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, width, start, end)
    scene.ngeom += 1


def draw_frame(hand, frame, scene, reset=True):
    if reset:
        scene.ngeom = 0
    root = hand.body_transform(hand.template["hand_frame"])
    def world(point):
        return root[:3, :3] @ np.asarray(point) + root[:3, 3]
    thumb = world(frame["reference_points_hand_m"]["thumb"])
    centroid = world(frame["closing_centroid_hand_m"])
    centre = world(frame["translation"])
    rotation = root[:3, :3] @ np.array(frame["rotation"])
    add_sphere(scene, thumb, [1, 0, 1, 1])
    for finger in hand.template["closing_fingers"]:
        add_sphere(scene, world(frame["reference_points_hand_m"][finger]), [0, 1, 1, 1], radius=0.0018)
    add_sphere(scene, centroid, [1, 0.85, 0, 1], radius=0.0022)
    add_sphere(scene, centre, [1, 1, 1, 1], radius=0.002)
    add_arrow(scene, centroid, thumb, [1, 1, 0, 1], width=0.0005)
    for i, colour in enumerate(([1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1])):
        add_arrow(scene, centre, centre + 0.03 * rotation[:, i], colour)


def preview(hand, names):
    import mujoco.viewer
    print("Magenta: thumb; cyan: closing pads; yellow: their centroid; white: centre.")
    print("RGB arrows: X approach / Y closing line / Z. Grasp type: %s" % hand.template["grasp_type"])
    for name in names:
        frame, _ = hand.pose(name)
        print("%s: model reference separation %.2f mm; close window to continue." % (
            name, frame["reference_separation_m"] * 1000), flush=True)
        with mujoco.viewer.launch_passive(hand.model, hand.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.03, 0, 0.13]
                viewer.cam.distance = 0.36
                viewer.cam.azimuth, viewer.cam.elevation = -90, -15
                viewer.opt.geomgroup[1] = 0
                draw_frame(hand, frame, viewer.user_scn)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp-type", default="thumb_index", choices=["thumb_index", "tripod", "envelope"])
    parser.add_argument("--template", type=Path, help="Override the per-type template path")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=GENERATED / "meshes")
    parser.add_argument("--pose", default="all", help="all, or one of the template pose names")
    parser.add_argument("--preview", action="store_true", help="Preview reference markers only; do not export files")
    args = parser.parse_args()
    try:
        hand = HandGeometry(args.template or template_path_for(args.grasp_type), args.model)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    names = list(hand.template["poses"]) if args.pose == "all" else [args.pose]
    if any(name not in hand.template["poses"] for name in names):
        parser.error("Unknown pose: %s; available: %s" % (args.pose, ", ".join(hand.template["poses"])))
    if args.preview:
        preview(hand, names)
    else:
        export_samples(hand, names, args.output)


if __name__ == "__main__":
    main()
