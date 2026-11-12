"""Generate only the full-hand collision samples needed by selected candidates."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    from .collision_cache import DEFAULT_CACHE, HERE, file_digest, fingerprint
    from .convert_candidate import RH56F1Converter
    from .generate_geometry import HandGeometry, surface_samples, voxel_centres, write_ply
except ImportError:
    from collision_cache import DEFAULT_CACHE, HERE, file_digest, fingerprint
    from convert_candidate import RH56F1Converter
    from generate_geometry import HandGeometry, surface_samples, voxel_centres, write_ply


def geometry_sources(hand, table_path):
    paths = {
        Path(table_path).resolve(), hand.mapper.urdf_path.resolve(),
        HERE / "control_mapping.json", HERE / "grasp_template.json",
        HERE / "rh56f1_kinematics.py", HERE / "generate_geometry.py",
        HERE / "build_collision_cache.py",
    }
    # The imported MJCF and the raw STL vertices are both used by HandGeometry.
    try:
        from .generate_geometry import DEFAULT_MODEL
    except ImportError:
        from generate_geometry import DEFAULT_MODEL
    paths.add(DEFAULT_MODEL.resolve())
    paths.update((hand.mapper.urdf_path.parent.parent / "meshes").glob("*.STL"))
    return [{"path": str(path.resolve()), "sha256": file_digest(path)} for path in sorted(paths)]


def prepare_cache(keys, directory=DEFAULT_CACHE, table_path=HERE / "width_lookup.json"):
    converter = RH56F1Converter(table_path)
    entries = {entry["key"]: entry for entry in converter.entries}
    keys = sorted(set(keys))
    if not keys or any(key not in entries for key in keys):
        raise ValueError("Specify at least one valid lookup key")
    directory = Path(directory)
    hand = HandGeometry()
    config = hand.template
    sources = geometry_sources(hand, table_path)
    signature = fingerprint(sources)
    version_dir = directory / signature[:16]
    version_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest = {
        "schema_version": 1, "fingerprint": signature, "sources": sources,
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
        if not np.allclose(frame["T_hand_grasp"], entry["T_hand_grasp"], atol=1e-10, rtol=0):
            raise ValueError("Lookup geometry is stale for %s; rebuild_width_table.py first" % key)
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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--width-mm", nargs="+", type=float)
    source.add_argument("--input-grasps", type=Path, help="Nx17 GraspNet candidates, metres")
    source.add_argument("--index-controls", nargs="+", type=int, help="Specific table controls, 1300..1740")
    parser.add_argument("--opening-margin-mm", type=float, default=0)
    parser.add_argument("--table", type=Path, default=HERE / "width_lookup.json")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    try:
        converter = RH56F1Converter(args.table)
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
            keys = ["index_%d" % value for value in args.index_controls]
        else:
            keys = [converter.convert(value / 1000, [0, 0, 0], np.eye(3), opening_margin_m=margin)["lookup_key"]
                    for value in args.width_mm]
        prepare_cache(keys, args.cache, args.table)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
