"""Read fingerprinted RH56F1 collision samples; numpy and stdlib only."""

import hashlib
import json
from pathlib import Path

import numpy as np


from .paths import HERE, DEFAULT_CACHE, DEFAULT_TABLE


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(sources):
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode("utf-8")).hexdigest()


def control_key(controls):
    """Stable key for full hand poses outside the Thumb_Index width table."""
    if len(controls)!=6 or any(type(v) is not int for v in controls):
        raise ValueError('Expected six integer hand controls')
    return 'controls_'+'_'.join(str(v) for v in controls)


class CollisionCache:
    def __init__(self, directory=DEFAULT_CACHE, table_path=DEFAULT_TABLE):
        self.directory = Path(directory)
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("Collision cache missing; run 4_build_collision_cache.py for these candidates first")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if file_digest(table_path) != self.manifest["width_lookup_sha256"]:
            raise ValueError("Width table changed; rebuild the collision cache")
        table_type = json.loads(Path(table_path).read_text(encoding="utf-8")).get("grasp_type")
        if self.manifest.get("grasp_type") != table_type:
            raise ValueError("Collision cache belongs to %s but the table is %s" % (
                self.manifest.get("grasp_type"), table_type))
        for source in self.manifest["sources"]:
            path = Path(source["path"])
            if not path.is_file() or file_digest(path) != source["sha256"]:
                raise ValueError("Collision cache source changed; rebuild cache: %s" % path)
        if fingerprint(self.manifest["sources"]) != self.manifest["fingerprint"]:
            raise ValueError("Invalid collision cache fingerprint; rebuild cache")
        self.loaded = {}

    def get(self, key):
        if key in self.loaded:
            return self.loaded[key]
        if key not in self.manifest["entries"]:
            raise ValueError("Collision geometry missing for %s; prepare it with 4_build_collision_cache.py" % key)
        info = self.manifest["entries"][key]
        path = self.directory / info["npz"]
        if file_digest(path) != info["sha256"]:
            raise ValueError("Collision cache file changed: %s; rebuild cache" % path)
        with np.load(path, allow_pickle=False) as saved:
            data = {name: saved[name].copy() for name in saved.files}
        metadata = json.loads(str(data.pop("metadata_json").item()))
        if metadata["fingerprint"] != self.manifest["fingerprint"] or metadata["key"] != key:
            raise ValueError("Collision entry fingerprint/key mismatch: %s" % key)
        data["voxel_size_m"] = float(data["voxel_size_m"].item())
        data["controls"] = metadata["controls"]
        self.loaded[key] = data
        return data
