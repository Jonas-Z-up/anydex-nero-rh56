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
from capture_scene import intrinsics_dict, mask_top, valid_scene


WINDOW = 'D435: RGB (left) / aligned depth (right) - Q or Esc exits'


def check_preview_display():
    if sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise RuntimeError('未检测到图形桌面（DISPLAY/WAYLAND_DISPLAY）。请在本机桌面终端运行以显示图像；'
                           '无窗口服务请加 --no-preview。')


def preview_image(color_bgr,depth,scale,cv2,max_depth_m=1.5,crop_top_fraction=0):
    """Compose RGB/depth without drawing on the source camera buffers."""
    color_bgr,depth=np.asarray(color_bgr),np.asarray(depth)
    if color_bgr.ndim!=3 or color_bgr.shape[2]!=3 or depth.shape!=color_bgr.shape[:2]:
        raise ValueError('Preview requires aligned HxWx3 colour and HxW depth')
    if not np.isfinite([scale,max_depth_m]).all() or min(scale,max_depth_m)<=0:
        raise ValueError('Preview depth scale/range must be positive and finite')
    depth,color_bgr,_=mask_top(depth,color_bgr,crop_top_fraction)
    # Clip instead of convertScaleAbs, so invalid negative values cannot turn
    # positive and distant depths saturate at the specified display range.
    intensity=np.rint(np.clip(depth.astype(np.float32)*scale/max_depth_m,0,1)*255).astype(np.uint8)
    depth_view=cv2.applyColorMap(intensity,cv2.COLORMAP_JET)
    depth_view[depth==0]=0
    frame=np.hstack([color_bgr,depth_view])
    for label,x in [('RGB',10),('Aligned depth: 0-%g m (black = invalid)'%max_depth_m,color_bgr.shape[1]+10)]:
        cv2.putText(frame,label,(x,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(frame,label,(x,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    return frame


def save_snapshot(output, frames, rs, cv2, profile, config, request_time):
    depth_frame, color_frame = frames.get_depth_frame(), frames.get_color_frame()
    if not depth_frame or not color_frame:
        raise RuntimeError("Missing aligned RGB-D frame")
    if abs(depth_frame.get_timestamp()-color_frame.get_timestamp()) > 2000/config['fps']:
        raise RuntimeError("RGB/depth timestamps are too far apart")
    received = time.time()
    depth,color,crop_rows=mask_top(depth_frame.get_data(),color_frame.get_data(),config.get('crop_top_fraction',1/3))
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
                    point_count=len(points), scene_cropped=bool(crop_rows), masked_top_rows=crop_rows,
                    pointcloud_method='librealsense pointcloud.calculate(aligned_depth_frame)')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(output/'color.png'), color):
        raise OSError('Cannot save RGB image')
    for name, value in [('depth',depth),('scene',points),('colors',colors)]:
        np.save(output/(name+'.npy'), value)
    (output/'camera.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    return dict(output=str(output.resolve()), **metadata)


def clear_stale_socket(path):
    """Remove a leftover socket, but never steal the path from a live server."""
    if not path.exists():
        return
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(1.0)
    try:
        probe.connect(str(path))
    except (ConnectionRefusedError, FileNotFoundError):
        # Nobody listening: the file is left over from an unclean exit.
        path.unlink(missing_ok=True)
        print('已清除上次退出残留的 socket：'+str(path), flush=True)
    except OSError as exc:
        raise RuntimeError('Socket 存在但无法确认状态（%s）：%s。若确认无相机进程，请手动删除该文件'
                           % (exc, path))
    else:
        raise RuntimeError('已有相机服务在运行（%s）；请先关闭它，或改用其他 socket' % path)
    finally:
        probe.close()


def serve(config, preview=True):
    if preview:
        check_preview_display()
    import cv2
    import pyrealsense2 as rs
    camera = config['camera']
    path = resolve_path(camera['socket'])
    path.parent.mkdir(parents=True, exist_ok=True)
    clear_stale_socket(path)
    pipe, settings = rs.pipeline(), rs.config()
    if camera['serial']:
        settings.enable_device(camera['serial'])
    settings.enable_stream(rs.stream.depth,camera['width'],camera['height'],rs.format.z16,camera['fps'])
    settings.enable_stream(rs.stream.color,camera['width'],camera['height'],rs.format.bgr8,camera['fps'])
    profile = pipe.start(settings)
    align = rs.align(rs.stream.color)
    server = socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    bound = False
    window_open = False
    try:
        scale=profile.get_device().first_depth_sensor().get_depth_scale()
        if preview:
            cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
            window_open=True
            cv2.resizeWindow(WINDOW,camera['width']*2,camera['height'])
        for _ in range(camera['warmup']):
            pipe.wait_for_frames(5000)
        server.bind(str(path)); bound = True
        os.chmod(path,0o600); server.listen(1)
        print('D435 ready: '+str(path), flush=True)
        print('预览已开启：左侧 RGB，右侧对齐深度；Q/Esc 或关闭窗口退出。' if preview else
              '无窗口模式（--no-preview）；相机快照服务保持运行。',flush=True)
        while True:
            frames = align.process(pipe.wait_for_frames(5000))
            if not frames.get_depth_frame() or not frames.get_color_frame():
                continue
            if preview:
                frame=preview_image(np.asanyarray(frames.get_color_frame().get_data()),
                                    np.asanyarray(frames.get_depth_frame().get_data()),scale,cv2,
                                    crop_top_fraction=camera.get('crop_top_fraction',1/3))
                cv2.imshow(WINDOW,frame)
                if cv2.waitKey(1)&255 in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:
                    break
            if not select.select([server],[],[],0)[0]:
                continue
            client,_ = server.accept()
            with client:
                client.settimeout(15)
                request = {}
                try:
                    request = receive_line(client.makefile('rb'))
                    if request['operation']=='status':
                        result=dict(ready=True,serial=profile.get_device().get_info(rs.camera_info.serial_number),
                                    received_wall_time=time.time())
                    elif request['operation']=='snapshot':
                        requested = time.time()
                        # Discard two frames after the request; never reuse the last trial's frame.
                        pipe.wait_for_frames(5000)
                        frames = align.process(pipe.wait_for_frames(5000))
                        result = save_snapshot(request['parameters']['output'],frames,rs,cv2,profile,camera,requested)
                        print('Saved '+result['output'],flush=True)
                    else:
                        raise ValueError('Only status/snapshot operations are supported')
                    response = dict(id=request['id'],ok=True,result=result)
                except Exception as exc:
                    response = dict(id=request.get('id'),ok=False,error=str(exc))
                client.sendall((json.dumps(response,allow_nan=False)+'\n').encode())
    finally:
        server.close(); pipe.stop()
        if bound:
            path.unlink(missing_ok=True)
        if window_open:
            cv2.destroyAllWindows()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    display=parser.add_mutually_exclusive_group()
    display.add_argument('--preview',dest='preview',action='store_true',help='Show live RGB + aligned depth (default)')
    display.add_argument('--no-preview',dest='preview',action='store_false',help='Run camera snapshot service without a GUI window')
    parser.set_defaults(preview=True)
    return parser,parser.parse_args(argv)


def main():
    parser,args = parse_args()
    try:
        serve(load_config(args.config),args.preview)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        parser.exit(1,'Camera failed: '+str(exc)+'\n')


if __name__ == '__main__':
    main()
