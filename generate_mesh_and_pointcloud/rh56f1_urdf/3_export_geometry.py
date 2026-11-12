"""Export or preview full-hand geometry."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generate_mesh_and_pointcloud.rh56f1_urdf.core.generate_geometry import main


if __name__ == "__main__":
    main()
