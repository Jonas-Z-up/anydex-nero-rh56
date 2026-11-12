"""Shared paths, independent of the current working directory."""

from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PROJECT_ROOT = HERE.parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
CONFIG = HERE / "config"
GENERATED = HERE / "generated"
RESULTS = HERE / "results"
DEFAULT_TABLE = GENERATED / "width_lookup.json"
DEFAULT_CACHE = GENERATED / "collision_cache"
