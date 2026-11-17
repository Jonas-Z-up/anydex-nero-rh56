"""Shared paths, independent of the current working directory.

One grasp type owns three files derived from its name: the template in config/,
the integer-width lookup in generated/, and the collision cache below that
lookup. Nothing is shared between types except the control mapping and the hand
model, so a cache can never be silently reused by the wrong template.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PROJECT_ROOT = HERE.parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
CONFIG = HERE / "config"
GENERATED = HERE / "generated"
RESULTS = HERE / "results"
CACHE_ROOT = GENERATED / "collision_cache"

GRASP_TYPES = ("thumb_index", "tripod", "envelope")
DEFAULT_GRASP_TYPE = "thumb_index"


def check_grasp_type(grasp_type):
    if grasp_type not in GRASP_TYPES:
        raise ValueError("Unknown grasp type %r; expected one of %s" % (grasp_type, ", ".join(GRASP_TYPES)))
    return grasp_type


def template_path(grasp_type=DEFAULT_GRASP_TYPE):
    return CONFIG / ("grasp_template_%s.json" % check_grasp_type(grasp_type))


def table_path(grasp_type=DEFAULT_GRASP_TYPE):
    return GENERATED / ("width_lookup_%s.json" % check_grasp_type(grasp_type))


def cache_path(grasp_type=DEFAULT_GRASP_TYPE):
    return CACHE_ROOT / check_grasp_type(grasp_type)


# Defaults keep the single-type entry points working unchanged.
DEFAULT_TEMPLATE = template_path()
DEFAULT_TABLE = table_path()
DEFAULT_CACHE = cache_path()
