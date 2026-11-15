"""Capture one aligned D435 RGB-D scene, without importing robot drivers."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


def intrinsics_dict(intrinsics):
    return {"width": intrinsics.width, "height": intrinsics.height,
            "fx": intrinsics.fx, "fy": intrinsics.fy,
            "ppx": intrinsics.ppx, "ppy": intrinsics.ppy,
            "model": str(intrinsics.model), "coeffs": list(intrinsics.coeffs)}


def mask_top(depth, color_bgr, fraction):
    """Remove top pixels without shifting image coordinates or camera intrinsics."""
    if not np.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError('crop_top_fraction must be in [0, 1)')
    depth, color_bgr = np.array(depth, copy=True), np.array(color_bgr, copy=True)
    if depth.ndim != 2 or color_bgr.shape != depth.shape + (3,):
        raise ValueError('Expected aligned HxW depth and HxWx3 colour')
    rows = int(depth.shape[0] * fraction)
    depth[:rows] = 0
    color_bgr[:rows] = 0
    return depth, color_bgr, rows


def valid_scene(vertices, depth, color_bgr):
    """Keep all observed finite positive-depth points, with matching RGB rows."""
    points = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    if depth.shape != color_bgr.shape[:2] or len(points) != depth.size:
        raise ValueError("Aligned depth, colour and vertices must have matching dimensions")
    mask = (depth.reshape(-1) > 0) & np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    if not mask.any():
        raise ValueError("No valid depth points; aim the D435 at the scene and capture again")
    colors = color_bgr[:, :, ::-1].reshape(-1, 3)[mask].astype(np.float32) / 255
    return points[mask].copy(), colors


def preview_cloud(points, colors):
    import open3d as o3d
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    o3d.visualization.draw_geometries([cloud, axes], window_name="D435 scene / metres / camera frame")


def capture(args):
    import cv2
    import pyrealsense2 as rs

    if args.output.exists():
        raise ValueError("Output already exists; choose a new --output directory: %s" % args.output)
    devices = list(rs.context().query_devices())
    if not devices:
        raise RuntimeError("No RealSense detected; check USB connection and device permissions")
    if args.serial:
        selected = [d for d in devices if d.get_info(rs.camera_info.serial_number) == args.serial]
        if not selected:
            raise ValueError("Requested RealSense serial not found: %s" % args.serial)
        device = selected[0]
    else:
        selected = [d for d in devices if "D435" in d.get_info(rs.camera_info.name)]
        if len(selected) != 1:
            raise ValueError("Expected one D435/D435i; select a camera using --serial")
        device = selected[0]
    serial = device.get_info(rs.camera_info.serial_number)
    name = device.get_info(rs.camera_info.name)
    print("Camera:", name, "serial:", serial, flush=True)
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    align = rs.align(rs.stream.color)
    profile = pipeline.start(config)
    window = "D435: S/Space save, Q/Esc cancel"
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        for _ in range(args.warmup):
            pipeline.wait_for_frames(5000)
        if args.preview:
            print("Preview: press S or Space to save; Q or Esc to cancel.", flush=True)
        while True:
            frames = align.process(pipeline.wait_for_frames(5000))
            depth_frame, color_frame = frames.get_depth_frame(), frames.get_color_frame()
            if not depth_frame or not color_frame:
                raise RuntimeError("Missing aligned depth or colour frame")
            depth, color, crop_rows = mask_top(depth_frame.get_data(), color_frame.get_data(), args.crop_top_fraction)
            if args.preview:
                depth_view = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth.astype(np.float32) * scale, alpha=255 / 1.5), cv2.COLORMAP_JET)
                depth_view[depth == 0] = 0
                cv2.imshow(window, np.hstack([color, depth_view]))
                key = cv2.waitKey(10) & 0xff
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    print("Cancelled; no scene saved.")
                    return
                if key not in (32, ord("s"), ord("S")):
                    continue
            # librealsense deprojection uses the aligned frame's own intrinsics
            # and distortion model. No pinhole constants or assumed depth scale.
            pointcloud = rs.pointcloud()
            rs_points = pointcloud.calculate(depth_frame)
            vertices = np.asanyarray(rs_points.get_vertices()).view(np.float32).reshape(-1, 3)
            points, colors = valid_scene(vertices, depth, color)
            metadata = {
                "schema_version": 1, "captured_utc": datetime.now(timezone.utc).isoformat(),
                "camera": name, "serial": serial, "depth_scale_m_per_unit": scale,
                "coordinate_frame": "aligned_color_optical", "units": "metres",
                "axes": {"x": "image right", "y": "image down", "z": "forward from camera"},
                "aligned_depth_intrinsics": intrinsics_dict(depth_frame.profile.as_video_stream_profile().intrinsics),
                "color_intrinsics": intrinsics_dict(color_frame.profile.as_video_stream_profile().intrinsics),
                "depth_frame_number": depth_frame.get_frame_number(),
                "color_frame_number": color_frame.get_frame_number(),
                "depth_timestamp_ms": depth_frame.get_timestamp(),
                "color_timestamp_ms": color_frame.get_timestamp(),
                "point_count": len(points), "scene_cropped": bool(crop_rows), "masked_top_rows": crop_rows,
                "pointcloud_method": "librealsense pointcloud.calculate(aligned_depth_frame)",
                "scene_depth_range_m": [float(points[:, 2].min()), float(points[:, 2].max())],
            }
            break
    finally:
        pipeline.stop()
        if args.preview:
            cv2.destroyAllWindows()

    args.output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(args.output / "color.png"), color):
        raise OSError("Failed to save color.png")
    np.save(args.output / "depth.npy", depth)
    np.save(args.output / "scene.npy", points)
    np.save(args.output / "colors.npy", colors)
    (args.output / "camera.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Saved %d points: %s" % (len(points), args.output.resolve()))
    print("Observed depth: %.3f..%.3f m" % tuple(metadata["scene_depth_range_m"]))
    if args.preview:
        preview_cloud(points, colors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New scene directory; existing directories are refused")
    parser.add_argument("--serial", help="Auto-select a sole D435/D435i if omitted")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--crop-top-fraction", type=float, default=1/3, help="Mask this top fraction of RGB/depth/scene; keep original intrinsics (default: 1/3)")
    parser.add_argument("--preview", action="store_true", help="Live RGB/depth; S saves, then show scene point cloud")
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) <= 0 or args.warmup < 0:
        parser.error("Dimensions/fps must be positive and warmup nonnegative")
    try:
        capture(args)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(1, "Capture failed: %s\n" % exc)


if __name__ == "__main__":
    main()
