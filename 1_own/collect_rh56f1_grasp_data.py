"""NERO + RH56F1 grasp data collection.

Per trial: observation pose -> capture -> inference -> Open3D preview -> confirm
-> hand to grasp orientation -> transit -> straight approach -> close -> retreat
-> drop pose -> release -> back to observation.

Collision screening follows collect_inspire_grasp_data.py: only the hand mesh is
checked against the observed scene, swept along the approach. Arm links and
joint paths are not modelled.

Run with the anydex interpreter (needs torch/MinkowskiEngine for inference):
cd /home/jonas/Project/AnyDexGrasp/1_own
conda activate anydex
python3 D435/camera_stream.py

ip -details link show can0
sudo ip link set can0 up type can bitrate 1000000
cd /home/jonas/Project/AnyDexGrasp/1_own
/home/jonas/miniconda3/envs/anydex/bin/python collect_rh56f1_grasp_data.py --once --grasp-type tripod

--grasp-type thumb_index
--grasp-type tripod
--grasp-type envelope
"""
import argparse
from collections import Counter
import copy
import json
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

OWN = Path(__file__).resolve().parent
ROOT = OWN.parent
sys.path[:0] = [str(ROOT), str(OWN), str(OWN / 'script')]

from nero.config import DEFAULT_CONFIG, load_config_from, resolve_path
from nero.kinematics import ik
from nero.nero_worker import Arm, Hand, NoSolution
from nero.rpc import socket_call
from nero.planning import apply_points
from nero.transforms import (load_handeye, matrix_pose, mount_from_model,
                             transform)
from generate_mesh_and_pointcloud.rh56f1_urdf.core.collision_cache import CollisionCache
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions import RH56F1CollisionFilter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.paths import cache_path, table_path


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def backoff_candidate(candidate, offset_mm):
    """Shift the grasp and hand backwards along the grasp axis; keep orientation.

    A deep prediction puts the finger mesh inside the object, which trips the
    scene collision check. Pulling the whole hand back keeps the approach
    direction and only shortens how far it reaches in.
    """
    if not offset_mm:
        return candidate
    variant = copy.deepcopy(candidate)
    shift = -offset_mm / 1000 * np.asarray(candidate['T_scene_grasp'])[:3, 0]
    for name in ('T_scene_grasp', 'T_scene_hand'):
        pose = np.asarray(variant[name], dtype=float).copy()
        pose[:3, 3] += shift
        variant[name] = pose.tolist()
    return variant


def plan_poses(candidate, state, handeye, mount, config, start_joints):
    """Candidate (camera frame) -> flange pre/final poses in the base frame.

    Also solves IK for both poses: the network scores grasp quality from
    geometry alone and knows nothing about this arm's joint limits, so an
    unreachable pose has to be rejected here rather than at motion time.
    """
    base_camera = transform(state['T_base_flange']) @ handeye
    hand = base_camera @ transform(candidate['T_scene_hand'])
    final = hand @ np.linalg.inv(transform(mount))
    axis = base_camera[:3, :3] @ np.asarray(candidate['T_scene_grasp'])[:3, 0]
    pre = final.copy()
    pre[:3, 3] -= axis * config['collision']['approach_mm'] / 1000
    if np.linalg.norm(hand[:3, 3]) > config['arm']['max_reach_m']:
        raise ValueError('超出可达范围 %.2f m' % config['arm']['max_reach_m'])
    limits = config['arm']['joint_limits_deg']
    try:
        q_pre = ik(transform(pre), start_joints, limits)
    except ValueError as exc:
        raise ValueError('接近位姿超出关节限位') from exc
    try:
        ik(transform(final), q_pre, limits)
    except ValueError as exc:
        raise ValueError('抓取位姿超出关节限位') from exc
    return pre, final, axis, base_camera, q_pre


def approach_continuous(pre, final, q_pre, config, samples=21):
    """Walk IK along the straight approach so move_l cannot jump branches.

    Returns the largest single-sample joint change in degrees.
    """
    limits = config['arm']['joint_limits_deg']
    max_step = 0.0
    previous = np.asarray(q_pre)
    for fraction in np.linspace(0, 1, samples)[1:]:
        pose = pre.copy()
        pose[:3, 3] = (1 - fraction) * pre[:3, 3] + fraction * final[:3, 3]
        current = ik(transform(pose), previous, limits)
        max_step = max(max_step, np.rad2deg(np.abs(current - previous).max()))
        previous = current
    return max_step


def joint_margin(q_pre, pre, final, config):
    """Smallest distance (degrees) to any joint limit along the whole approach.

    A pose solved at the very edge of a limit is accepted by our own IK but the
    controller can still answer NO_SOLUTION (0x02) once quantisation moves it a
    fraction of a degree past the boundary, so margin is required.
    """
    limits = np.asarray(config['arm']['joint_limits_deg'], dtype=float)
    poses = [np.asarray(q_pre)]
    previous = np.asarray(q_pre)
    for fraction in np.linspace(0, 1, 21)[1:]:
        pose = pre.copy()
        pose[:3, 3] = (1 - fraction) * pre[:3, 3] + fraction * final[:3, 3]
        previous = ik(transform(pose), previous, limits)
        poses.append(previous)
    q = np.rad2deg(np.asarray(poses))
    return float(min((q - limits[:, 0]).min(), (limits[:, 1] - q).min()))


def choose_candidate(scene, grasps, state, handeye, mount, config, converter, cache, detector):
    """Best candidate over the configured depth backoffs.

    Per candidate the backoffs are tried in the configured order (0, 10, 20 mm)
    and the first one that is reachable, collision-free and has a continuous
    approach wins, so the network's original prediction is preferred.
    """
    c = config['collision']
    backoffs = list(c.get('depth_backoffs_mm') or [0])
    min_margin = c.get('min_joint_margin_deg', 0)
    batch = converter.from_numpy(grasps, opening_margin_m=c['opening_margin_mm'] / 1000)
    checked = []
    for candidate in sorted(batch['converted'], key=lambda item: item['score'], reverse=True):
        for backoff in backoffs:
            variant = backoff_candidate(candidate, backoff)
            report = dict(input_index=candidate['input_index'], score=candidate['score'],
                          depth_backoff_mm=backoff)
            try:
                pre, final, axis, base_camera, q_pre = plan_poses(
                    variant, state, handeye, mount, config, state['joints'])
                # Reachability is the cheap test and fails most often, so it
                # runs before the expensive scene sweep.
                report['joint_margin_deg'] = joint_margin(q_pre, pre, final, config)
                if report['joint_margin_deg'] < min_margin:
                    raise ValueError('关节余量 %.1f° 不足 %.1f°（贴近限位，控制器可能无解）'
                                     % (report['joint_margin_deg'], min_margin))
                collision = detector.check(scene, variant)
                report['collision'] = collision
                if collision['collision']:
                    raise ValueError('手部接近路径/最终位姿与场景碰撞')
                report['max_joint_step_deg'] = approach_continuous(
                    pre, final, q_pre, config)
                limit = config['arm']['max_joint_step_deg']
                if report['max_joint_step_deg'] > limit:
                    raise ValueError('接近路径 IK 步长 %.1f° 超过上限 %.0f°'
                                     % (report['max_joint_step_deg'], limit))
                report['accepted'] = True
                checked.append(report)
                return variant, pre, final, axis, base_camera, q_pre, checked
            except ValueError as exc:
                report.update(accepted=False, reason=str(exc))
                checked.append(report)
    return None, None, None, None, None, None, checked


def preview(scene, candidate, cache, pre, final, mount, base_camera):
    """Draw hand poses in the camera frame, which is what scene.npy uses."""
    import open3d as o3d
    points = cache.get(candidate['lookup_key'])['points_hand_m']
    camera_from_base = np.linalg.inv(transform(base_camera))
    scene_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene))
    scene_cloud.paint_uniform_color([.55, .55, .55])
    geometries = [scene_cloud, o3d.geometry.TriangleMesh.create_coordinate_frame(size=.08)]
    for pose, color in ((final, [.1, .8, .2]), (pre, [.15, .4, 1])):
        hand = camera_from_base @ pose @ mount
        cloud = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(apply_points(hand, points)))
        cloud.paint_uniform_color(color)
        geometries.append(cloud)
    print('预览：灰=场景，绿=抓取终点，蓝=接近起点。关闭窗口后确认是否执行。', flush=True)
    o3d.visualization.draw_geometries(
        geometries, window_name='RH56F1: green=final / blue=pre')


def capture_scene(config, trial, tag=''):
    # Both the camera service and infer() refuse an existing directory, so each
    # retry needs its own path instead of reusing trial/capture.
    capture = trial / ('capture' + tag)
    socket_call(resolve_path(config['camera']['socket']), 'snapshot', output=str(capture.resolve()))
    camera = json.loads((capture / 'camera.json').read_text(encoding='utf-8'))
    if camera['coordinate_frame'] != 'aligned_color_optical' or camera['units'] != 'metres':
        raise ValueError('点云必须是 aligned_color_optical 坐标系、单位米')
    scene = np.load(capture / 'scene.npy', allow_pickle=False)
    if scene.ndim != 2 or scene.shape[1] != 3 or not len(scene):
        raise ValueError('点云无效')
    return capture, scene


def estimate_table(scene_base):
    """Dominant horizontal surface height in the base frame."""
    from nero.planning import estimate_table as _estimate
    return _estimate(scene_base)


def infer_grasps(config, capture, inference, state, handeye, table_filter):
    from types import SimpleNamespace
    from infer_grasps import infer
    i = config['inference']
    infer(SimpleNamespace(
        capture=capture, output=inference, checkpoint=resolve_path(i['checkpoint']),
        z_min=i['z_min'], z_max=i['z_max'], roi=i['roi'], voxel_size=.005,
        max_points=i['max_points'], num_seed=i['num_seed'], top_k=i['top_k'],
        min_score=0, min_approach_z=i.get('min_approach_z'),
        opening_margin_mm=config['collision']['opening_margin_mm'],
        grasp_type=config['hand']['grasp_type'],
        seed=0, preview=False, preview_count=5, table_filter=table_filter))
    return np.load(inference / 'grasps.npy', allow_pickle=False)


def run_trial(arm, hand, config, handeye, mount, trial, converter, cache, detector,
              preview_enabled=True):
    h, a = config['hand'], config['arm']
    record = dict(schema_version=1, status='started', config_file=config['path'])

    # 1. Observation pose with the hand clear of the camera.
    arm.set_speed_percent(a['speed_percent'])
    arm.move_j(np.deg2rad(a['observe_joints_deg']).tolist())
    hand.set(h['observe_controls'])
    state = arm.state()
    write_json(trial / 'trial.json', record)

    # 2. Capture and inference, repeated while the operator asks to retry.
    attempt = 0
    while True:
        attempt += 1
        tag = '' if attempt == 1 else '_%d' % attempt
        before = arm.state()
        capture, scene = capture_scene(config, trial, tag)
        after = arm.state()
        drift = np.rad2deg(np.max(np.abs(np.asarray(before['joints']) - np.asarray(after['joints']))))
        if drift > .3:
            raise ValueError('采图期间机械臂移动 %.2f°，请重新采图' % drift)

        # The network sees the tabletop as ordinary geometry, so its raw
        # proposals include grasps on or under the table. Estimate the plane
        # first and reject seeds that sit below it.
        base_camera = transform(before['T_base_flange']) @ handeye
        scene_base = apply_points(base_camera, scene)
        if config['collision']['table_height_m'] is None:
            table_height, table_info = estimate_table(scene_base)
        else:
            table_height, table_info = float(config['collision']['table_height_m']), {}
        min_height = config['inference'].get('min_seed_height_mm')
        table_filter = None
        if min_height is not None:
            table_filter = dict(T_base_camera=base_camera.tolist(),
                                table_height_m=table_height,
                                min_seed_height_m=min_height / 1000)
        print('桌面高度（基座系）%.4f m，来源：%s' %
              (table_height, table_info.get('method', '配置')), flush=True)

        grasps = infer_grasps(config, capture, trial / ('inference' + tag), state, handeye, table_filter)
        candidate, pre, final, axis, base_camera, q_pre, checked = choose_candidate(
            scene, grasps, state, handeye, mount, config, converter, cache, detector)
        write_json(trial / ('screening%s.json' % tag), dict(checked=checked))
        write_json(trial / ('capture_state%s.json' % tag), dict(
            before=dict(joints=before['joints'], T_base_flange=before['T_base_flange']),
            after=dict(joints=after['joints'], T_base_flange=after['T_base_flange']),
            table_height_m=table_height, table_info=table_info))
        record['attempt'] = attempt
        if candidate is None:
            record['status'] = 'no_feasible_candidate'
            write_json(trial / 'trial.json', record)
            reasons = Counter(item.get('reason') for item in checked if not item.get('accepted'))
            print('%d 个候选 × %d 个深度回退 = %d 次尝试，全部不可行：'
                  % (len(grasps), len(config['collision']['depth_backoffs_mm']), len(checked)), flush=True)
            for reason, count in reasons.most_common():
                print('  %d 次：%s' % (count, reason), flush=True)
            if input('r 重新采图重推理 / q 退出：').strip().lower() != 'r':
                return record
            continue

        record.update(selected=candidate, status='previewed')
        write_json(trial / ('plan%s.json' % tag), dict(pre=pre.tolist(), final=final.tolist()))
        write_json(trial / 'trial.json', record)
        accepted = next(item for item in checked if item.get('accepted'))
        print('选中 score=%.4f，深度回退 %.0f mm，接近步长 %.1f°，末端 z=%.3f m（桌面 %.3f m）'
              % (candidate['score'], accepted['depth_backoff_mm'],
                 accepted['max_joint_step_deg'], final[2, 3], table_height), flush=True)
        if preview_enabled:
            preview(scene, candidate, cache, pre, final, mount, base_camera)
        # Nothing has moved yet: the arm is still in the observation pose.
        answer = input('执行此方案 y / 重新采图推理 r / 退出 q：').strip().lower()
        if answer == 'y':
            # Canonical plan for the attempt actually executed.
            write_json(trial / 'plan.json', dict(pre=pre.tolist(), final=final.tolist()))
            break
        if answer == 'q':
            record['status'] = 'user_exit'
            write_json(trial / 'trial.json', record)
            return record
        print('已放弃该候选，重新采图。', flush=True)

    # 5. Hand to the grasp orientation while still at the observation pose.
    hand.set(candidate['controls'])

    # 6. Joint transit to the approach start, then a straight approach.
    speed = a.get('approach_speed_percent', a['speed_percent'])
    arm.set_speed_percent(speed)
    try:
        arm.move_j(np.asarray(q_pre).tolist())
        arm.move_l(matrix_pose(pre))
    except NoSolution:
        # The controller cannot solve this pose; it holds position and waits.
        arm.reset()
        arm.move_j(np.deg2rad(a['observe_joints_deg']).tolist())
        raise

    # 7. Close at the final pose, then retreat before lifting (as the official
    #    grasp sequence does) so the object is not dragged sideways.
    try:
        arm.move_l(matrix_pose(final))
    except NoSolution:
        arm.reset()
        arm.move_l(matrix_pose(pre))
        arm.move_j(np.deg2rad(a['observe_joints_deg']).tolist())
        raise
    hand.set(h['close_controls'])
    retreat = final.copy()
    retreat[:3, 3] -= axis * 0.004
    arm.move_l(matrix_pose(retreat), timeout=15)
    arm.move_l(matrix_pose(pre))
    record['status'] = 'grasped'
    write_json(trial / 'trial.json', record)

    # 8. Carry to the drop pose and release.
    arm.set_speed_percent(a['speed_percent'])
    arm.move_j(np.deg2rad(a['drop_joints_deg']).tolist())
    hand.set(h['observe_controls'])

    # 9. Back to observation for the next trial.
    arm.move_j(np.deg2rad(a['observe_joints_deg']).tolist())
    record['status'] = 'completed'
    write_json(trial / 'trial.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--once', action='store_true', help='Single trial, then hold the observation pose')
    parser.add_argument('--no-preview', action='store_true', help='Skip the Open3D window')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--grasp-type', choices=['thumb_index', 'tripod', 'envelope'],
                        help='Override config grasp_type for this session')
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if args.grasp_type:
        config['grasp_type'] = args.grasp_type
    config = load_config_from(config)
    config['path'] = str(config_path)
    handeye = load_handeye(resolve_path(config['calibration_file']))
    mount = mount_from_model(resolve_path(config['assembly_model']), config['mount'])
    c = config['collision']
    grasp_type = config['hand']['grasp_type']
    converter = RH56F1Converter(grasp_type=grasp_type)
    cache = CollisionCache(cache_path(grasp_type), table_path(grasp_type))
    detector = RH56F1CollisionFilter(cache, c['approach_mm'] / 1000,
                                     c['path_step_mm'] / 1000, c['max_hit_voxels'])

    arm, hand = Arm(config), Hand(config)
    try:
        print('RH56F1 串口：%s' % hand.connect(), flush=True)
        print('NERO 固件：%s' % arm.connect(), flush=True)
        arm.enable()
        root = args.output_root or resolve_path(config['output_root'])
        while True:
            trial = root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            trial.mkdir(parents=True, exist_ok=False)
            try:
                record = run_trial(arm, hand, config, handeye, mount, trial,
                                   converter, cache, detector,
                                   preview_enabled=not args.no_preview)
            except Exception as exc:
                write_json(trial / 'trial.json', dict(
                    schema_version=1, status='error', config_file=config['path'],
                    error=type(exc).__name__ + ': ' + str(exc)))
                raise
            print('记录：%s' % trial, flush=True)
            answer = input('结果：1 成功 / 2 失败 / 3 丢弃：').strip()
            if answer in ('1', '2', '3'):
                record['human_result'] = answer
                record['training_label'] = {'1': True, '2': False}.get(answer)
                write_json(trial / 'trial.json', record)
            if args.once or input('回车开始下一轮 / q 退出：').strip().lower() == 'q':
                break
        print('保持观测位姿与使能；输入 q 回车退出（不会失能）。', flush=True)
        while input().strip().lower() != 'q':
            pass
    except KeyboardInterrupt:
        # The controller keeps executing the last target after we exit, so a
        # motion in progress needs an explicit damped stop.
        print('\n中断：请求机械臂电子急停（阻尼减速后保持）。'
              '如需恢复，用 nero_gui.py 复位。', file=sys.stderr)
        try:
            arm.emergency_stop()
        except Exception as exc:
            print('电子急停发送失败：%s；请立即手动处理' % exc, file=sys.stderr)
        return 130
    finally:
        hand.close()
        arm.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
