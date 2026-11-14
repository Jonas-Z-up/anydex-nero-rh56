"""Continuous D435 stream; save a fresh aligned RGB-D pair on local RPC request."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import select
import socket
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nero.config import DEFAULT_CONFIG, load_config, resolve_path
from nero.rpc import receive_line
from capture_scene import intrinsics_dict, valid_scene


def save_snapshot(output, frames, rs, cv2, profile, config, request_time):
    depth_frame, color_frame = frames.get_depth_frame(), frames.get_color_frame()
    if not depth_frame or not color_frame:
        raise RuntimeError("Missing aligned RGB-D frame")
    if abs(depth_frame.get_timestamp()-color_frame.get_timestamp()) > 2000/config['fps']:
        raise RuntimeError("RGB/depth timestamps are too far apart")
    received = time.time()
    depth = np.asanyarray(depth_frame.get_data()).copy()
    color = np.asanyarray(color_frame.get_data()).copy()
    pc = rs.pointcloud()
    rs_points = pc.calculate(depth_frame)
    vertices = np.asanyarray(rs_points.get_vertices()).view(np.float32).reshape(-1,3)
    points, colors = valid_scene(vertices, depth, color)
    device = profile.get_device()
    metadata = dict(schema_version=1, captured_utc=datetime.now(timezone.utc).isoformat(),
                    camera=device.get_info(rs.camera_info.name), serial=device.get_info(rs.camera_info.serial_number),
                    depth_scale_m_per_unit=device.first_depth_sensor().get_depth_scale(),
                    coordinate_frame='aligned_color_optical', units='metres',
                    aligned_depth_intrinsics=intrinsics_dict(depth_frame.profile.as_video_stream_profile().intrinsics),
                    color_intrinsics=intrinsics_dict(color_frame.profile.as_video_stream_profile().intrinsics),
                    depth_frame_number=depth_frame.get_frame_number(), color_frame_number=color_frame.get_frame_number(),
                    depth_timestamp_ms=depth_frame.get_timestamp(), color_timestamp_ms=color_frame.get_timestamp(),
                    requested_wall_time=request_time, received_wall_time=received,
                    point_count=len(points), scene_cropped=False,
                    pointcloud_method='librealsense pointcloud.calculate(aligned_depth_frame)')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(output/'color.png'), color):
        raise OSError('Cannot save RGB image')
    for name, value in [('depth',depth),('scene',points),('colors',colors)]:
        np.save(output/(name+'.npy'), value)
    (output/'camera.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    return dict(output=str(output.resolve()), **metadata)


def serve(config, preview=False):
    import cv2
    import pyrealsense2 as rs
    camera = config['camera']
    path = resolve_path(camera['socket'])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError('Socket already exists (running server or stale socket): '+str(path))
    pipe, settings = rs.pipeline(), rs.config()
    if camera['serial']:
        settings.enable_device(camera['serial'])
    settings.enable_stream(rs.stream.depth,camera['width'],camera['height'],rs.format.z16,camera['fps'])
    settings.enable_stream(rs.stream.color,camera['width'],camera['height'],rs.format.bgr8,camera['fps'])
    profile = pipe.start(settings)
    align = rs.align(rs.stream.color)
    server = socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    bound = False
    try:
        for _ in range(camera['warmup']):
            pipe.wait_for_frames(5000)
        server.bind(str(path)); bound = True
        os.chmod(path,0o600); server.listen(1)
        print('D435 ready: '+str(path), flush=True)
        while True:
            frames = align.process(pipe.wait_for_frames(5000))
            if preview:
                cv2.imshow('D435 streaming (Q closes)',np.asanyarray(frames.get_color_frame().get_data()))
                if cv2.waitKey(1)&255 in (27,ord('q')):
                    break
            if not select.select([server],[],[],0)[0]:
                continue
            client,_ = server.accept()
            with client:
                client.settimeout(15)
                request = {}
                try:
                    request = receive_line(client.makefile('rb'))
                    if request['operation'] != 'snapshot':
                        raise ValueError('Only snapshot operation is supported')
                    requested = time.time()
                    # Discard two frames after the request; never reuse the last trial's frame.
                    pipe.wait_for_frames(5000)
                    frames = align.process(pipe.wait_for_frames(5000))
                    result = save_snapshot(request['parameters']['output'],frames,rs,cv2,profile,camera,requested)
                    response = dict(id=request['id'],ok=True,result=result)
                    print('Saved '+result['output'],flush=True)
                except Exception as exc:
                    response = dict(id=request.get('id'),ok=False,error=str(exc))
                client.sendall((json.dumps(response,allow_nan=False)+'\n').encode())
    finally:
        server.close(); pipe.stop()
        if bound:
            path.unlink(missing_ok=True)
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--preview',action='store_true')
    args = parser.parse_args()
    try:
        serve(load_config(args.config),args.preview)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        parser.exit(1,'Camera failed: '+str(exc)+'\n')


if __name__ == '__main__':
    main()
