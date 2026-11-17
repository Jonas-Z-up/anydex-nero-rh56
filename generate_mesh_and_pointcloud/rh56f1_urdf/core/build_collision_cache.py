"""Generate only the full-hand collision samples needed by selected candidates.

Each grasp type owns its own cache directory, and the template actually used is
part of the cache fingerprint, so editing a template invalidates its own cache
and nothing else.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .collision_cache import control_key, file_digest, fingerprint
from .convert_candidate import RH56F1Converter
from .generate_geometry import DEFAULT_MODEL, HandGeometry, surface_samples, voxel_centres, write_ply
from .templates import load_template, transition_path
from .paths import (HERE, CONFIG, DEFAULT_CACHE, DEFAULT_TABLE, GRASP_TYPES, check_grasp_type,
                    cache_path, table_path, template_path)


def geometry_sources(hand, table_path, template_file):
    paths = {
        Path(table_path).resolve(), hand.mapper.urdf_path.resolve(),
        CONFIG / "control_mapping.json", Path(template_file).resolve(),
        HERE / "core/rh56f1_kinematics.py", HERE / "core/generate_geometry.py",
        HERE / "core/templates.py",
        HERE / "core/build_collision_cache.py", HERE / "core/paths.py",
    }
    # The imported MJCF and the raw STL vertices are both used by HandGeometry.
    paths.add(DEFAULT_MODEL.resolve())
    paths.update((hand.mapper.urdf_path.parent.parent / "meshes").glob("*.STL"))
    return [{"path": str(path.resolve()), "sha256": file_digest(path)} for path in sorted(paths)]


def control_keys(controls_list):
    return [control_key(list(controls)) for controls in controls_list]


def required_controls(template):
    """Every pose the runtime may ask for: transition samples and the close pose.

    plan.check_plan samples the observe->pregrasp transition and checks the closed
    pose too, and the cache lookup is exact, so each distinct sample needs an entry.
    """
    poses = list(transition_path(template))
    poses.append(list(template["poses"]["close"]["controls"]))
    unique = []
    for controls in poses:
        if controls not in unique:
            unique.append(controls)
    return unique


def prepare_cache(keys, directory=DEFAULT_CACHE, table_path=DEFAULT_TABLE, extra_controls=(),
                  template_path=None):
    converter = RH56F1Converter(table_path)
    entries = {entry["key"]: entry for entry in converter.entries}
    extra_keys = []
    if template_path is None:
        template_file = CONFIG / ("grasp_template_%s.json" % converter.table["grasp_type"])
    else:
        template_file = Path(template_path)
    template = load_template(template_file)
    for controls in list(extra_controls) + required_controls(template):
        key = control_key(list(controls))
        entries[key] = dict(key=key, controls=list(controls))
        extra_keys.append(key)
    keys = sorted(set(keys)|set(extra_keys))
    if not keys or any(key not in entries for key in keys):
        raise ValueError("Specify at least one valid lookup key")
    directory = Path(directory)
    hand = HandGeometry(template_path=template_file)
    config = hand.template
    sources = geometry_sources(hand, table_path, template_file)
    signature = fingerprint(sources)
    version_dir = directory / signature[:16]
    version_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest = {
        "schema_version": 2, "fingerprint": signature, "sources": sources,
        "grasp_type": config["grasp_type"], "template": str(template_file.resolve()),
        "width_lookup_sha256": file_digest(table_path),
        "geometry_frame": config["hand_frame"], "length_unit": "metre",
        "voxel_size_m": config["collision_voxel_size_m"],
        "method": "Area-weighted surface samples, inward normal offsets, occupied 3D grid cells. Approximate occupancy, not a complete solid model.",
        "entries": {},
    }
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["fingerprint"] == signature:
            manifest["entries"] = previous["entries"]
    for key in keys:
        info = manifest["entries"].get(key)
        if info and (directory / info["npz"]).is_file() and (directory / info["ply"]).is_file():
            if file_digest(directory / info["npz"]) == info["sha256"]:
                print("Reused:", key, file=sys.stderr)
                continue
        entry = entries[key]
        frame = hand.frame_from_controls(entry["controls"])
        if 'T_hand_grasp' in entry and not np.allclose(frame["T_hand_grasp"], entry["T_hand_grasp"], atol=1e-10, rtol=0):
            raise ValueError("Lookup geometry is stale for %s; run 2_build_width_table.py first" % key)
        triangles = hand.mesh_in_hand_frame()
        points, normals = surface_samples(triangles, config["surface_samples"], config["random_seed"])
        thickened = np.concatenate([points - normals * offset for offset in config["inward_offsets_m"]])
        size = config["collision_voxel_size_m"]
        voxels = np.unique(np.floor(thickened / size).astype(np.int64), axis=0)
        centres = voxel_centres(thickened, size)
        path = version_dir / (key + ".npz")
        metadata = {"fingerprint": signature, "key": key, "controls": entry["controls"]}
        np.savez_compressed(path, points_hand_m=centres, voxel_indices=voxels,
                            voxel_size_m=np.array(size), metadata_json=np.array(json.dumps(metadata)))
        ply_path = path.with_suffix(".ply")
        write_ply(ply_path, centres)
        manifest["entries"][key] = {
            "npz": str(path.relative_to(directory)), "ply": str(ply_path.relative_to(directory)),
            "sha256": file_digest(path), "points": len(centres), "controls": entry["controls"],
        }
        print("Generated %s: %d occupied cells" % (key, len(voxels)), file=sys.stderr)
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    print("Cache manifest:", manifest_path, file=sys.stderr)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp-type", default="thumb_index", choices=list(GRASP_TYPES))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--width-mm", nargs="+", type=float)
    source.add_argument("--input-grasps", type=Path, help="Nx17 GraspNet candidates, metres")
    source.add_argument("--index-controls", nargs="+", type=int, help="Specific sweep controls, 1300..1740")
    source.add_argument("--all-entries", action="store_true", help="Cache every width-table entry plus the transition poses")
    parser.add_argument("--opening-margin-mm", type=float, default=0)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument('--controls-json', type=Path, help='Additional full six-channel poses (JSON list); not width-table entries')
    args = parser.parse_args()
    try:
        grasp_type = check_grasp_type(args.grasp_type)
        table = args.table or table_path(grasp_type)
        cache = args.cache or cache_path(grasp_type)
        template_file = template_path(grasp_type)
        converter = RH56F1Converter(table)
        if converter.table["grasp_type"] != grasp_type:
            raise ValueError("Table %s belongs to %s, not %s" % (table, converter.table["grasp_type"], grasp_type))
        margin = args.opening_margin_mm / 1000
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("Opening margin must be finite and nonnegative")
        if args.input_grasps is not None:
            batch = converter.from_numpy(np.load(args.input_grasps, allow_pickle=False), opening_margin_m=margin)
            keys = [item["lookup_key"] for item in batch["converted"]]
            print("Conversion rejected %d candidates" % len(batch["rejected"]), file=sys.stderr)
            if not keys:
                raise ValueError("No convertible candidates; no cache files generated")
        elif args.index_controls is not None:
            entries = {entry["sweep_control"]: entry for entry in converter.entries}
            missing = sorted(set(args.index_controls) - set(entries))
            if missing:
                raise ValueError("Sweep controls with no lookup entry: %s" % missing)
            keys = [entries[value]["key"] for value in args.index_controls]
        elif args.all_entries:
            keys = [entry["key"] for entry in converter.entries]
        elif args.width_mm is not None:
            keys = [converter.convert(value / 1000, [0, 0, 0], np.eye(3), opening_margin_m=margin)["lookup_key"]
                    for value in args.width_mm]
        else:
            keys = []
        controls = json.loads(args.controls_json.read_text(encoding='utf-8')) if args.controls_json else []
        if not keys and not controls:
            raise ValueError('Specify width-table candidates, --all-entries or --controls-json')
        prepare_cache(keys, cache, table, extra_controls=controls, template_path=template_file)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
