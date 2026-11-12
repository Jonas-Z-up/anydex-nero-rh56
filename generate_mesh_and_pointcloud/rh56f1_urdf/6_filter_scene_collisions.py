"""Filter scene candidates and preview full-hand collisions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions import main


if __name__ == "__main__":
    main()
