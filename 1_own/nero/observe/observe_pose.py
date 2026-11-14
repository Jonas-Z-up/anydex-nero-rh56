"""NERO + RH56F1：从七轴零位平滑移动到真机观测角度的运动学预览。"""

import argparse
from pathlib import Path
import sys
import time

import mujoco
import numpy as np


ANYDEX = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ANYDEX))
from generate_mesh_and_pointcloud.rh56f1_urdf.core.rh56f1_kinematics import RH56F1Kinematics
sys.path.insert(0, str(ANYDEX / '1_own'))
from nero.config import load_config, resolve_path
from nero.transforms import mount_from_model


CONFIG = load_config()
MODEL = resolve_path(CONFIG['assembly_model'])
TARGET_DEG = np.array(CONFIG['arm']['observe_joints_deg'], dtype=float)
HAND_YAW_DEG = CONFIG['mount']['hand_yaw_deg']
HAND_CONTROLS = CONFIG['hand']['observe_controls']
HOLD_SECONDS = 1.5
MOVE_SECONDS = 4.0


def load_preview():
    mount_from_model(MODEL, CONFIG['mount'])
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    addresses = np.array([model.jnt_qposadr[model.joint(f"joint{i}").id] for i in range(1, 8)])
    # 固定为拍摄用观测手型（拇指旋转1800），并显式设置全部 mimic 关节。
    angles = RH56F1Kinematics().control_to_joint_angles(HAND_CONTROLS).joint_angles_rad
    for name, angle in angles.items():
        data.qpos[model.jnt_qposadr[model.joint("rh_" + name).id]] = angle
    return model, data, addresses


def save_images(model, data, output):
    """Headless MuJoCo renders; stdlib PNG writer avoids extra dependencies."""
    import struct
    import zlib
    output.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth = 1200
    model.vis.global_.offheight = 900
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    with mujoco.Renderer(model, height=900, width=1200) as renderer:
        for name, azimuth in [('front',135),('back',-45),('side',45)]:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [0,0,0.38]
            camera.distance = 1.25
            camera.azimuth = azimuth
            camera.elevation = -15
            renderer.update_scene(data, camera=camera, scene_option=option)
            pixels = renderer.render().copy()
            h,w,_ = pixels.shape
            def chunk(kind, payload):
                return struct.pack('!I',len(payload))+kind+payload+struct.pack('!I',zlib.crc32(kind+payload)&0xffffffff)
            png = b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))
            png += chunk(b'IDAT',zlib.compress(b''.join(b'\0'+row.tobytes() for row in pixels)))+chunk(b'IEND',b'')
            path = output / ('observe_yaw%g_j7_%g_%s.png' % (HAND_YAW_DEG,TARGET_DEG[-1],name))
            path.write_bytes(png)
            print('图片：',path)


def set_pose(model, data, addresses, fraction):
    data.qpos[addresses] = np.deg2rad(TARGET_DEG) * fraction
    data.qvel[:] = 0
    for i in range(model.nu):
        joint = int(model.actuator_trnid[i, 0])
        data.ctrl[i] = data.qpos[model.jnt_qposadr[joint]]
    # 直接计算 FK；不做动力学积分，使显示角度精确等于指定角度。
    mujoco.mj_forward(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只校验模型及目标角度，不打开窗口")
    parser.add_argument('--render', type=Path, help='导出三视角 PNG，不打开窗口')
    args = parser.parse_args()
    model, data, addresses = load_preview()
    print("目标关节角（度）：", TARGET_DEG.tolist())
    print('采图观测手型：',HAND_CONTROLS)
    print(f"手部固定张开；绕安装轴旋转 {HAND_YAW_DEG:g}° 修正掌背朝向。")
    print('手部旋转已写入公共模型；这里不再额外旋转。J7=85°。')
    print("本程序只显示运动学姿态，不验证接触阻挡或动力学。", flush=True)
    if args.check or args.render:
        for fraction in (0.0, 0.5, 1.0):
            set_pose(model, data, addresses, fraction)
            np.testing.assert_allclose(np.rad2deg(data.qpos[addresses]), TARGET_DEG * fraction, atol=1e-10)
            if not np.isfinite(data.xpos).all():
                raise RuntimeError("模型正运动学出现非有限值")
        print("模型加载及零位/中间位/目标位检查通过。")
        print("目标位手基座位置（米）：", data.body("rh_base_link").xpos.tolist())
        if args.render:
            save_images(model,data,args.render)
        return

    import mujoco.viewer

    set_pose(model, data, addresses, 0.0)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0.45]
            viewer.cam.distance = 1.8
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20
            viewer.opt.geomgroup[3] = 0  # 隐藏碰撞替代几何，保留真实外观。
        started = time.monotonic()
        reached = False
        while viewer.is_running():
            elapsed = time.monotonic() - started
            u = float(np.clip((elapsed - HOLD_SECONDS) / MOVE_SECONDS, 0, 1))
            fraction = u * u * (3 - 2 * u)
            with viewer.lock():
                set_pose(model, data, addresses, fraction)
            viewer.sync()
            if u == 1 and not reached:
                print("已到达观测位姿，保持显示；关闭窗口结束。", flush=True)
                reached = True
            time.sleep(0.02)


if __name__ == "__main__":
    main()
