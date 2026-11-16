"""Live --once prepares observation and waits for q; --execute also permits grasping."""
import argparse
import copy
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import select
import subprocess
import sys
import time
import tempfile
from types import SimpleNamespace
import uuid

import numpy as np

OWN = Path(__file__).resolve().parent
ROOT = OWN.parent
sys.path[:0] = [str(ROOT),str(OWN),str(OWN/'script')]
from nero.config import DEFAULT_CONFIG, digest, load_config, resolve_path
from nero.kinematics import chain, fk
from nero.planning import apply_points, capture_stationary, check_plan, estimate_table, observation_hand_path, paths_for_candidate, require_observation_start, require_observation_state
from nero.rpc import WorkerClient, socket_call
from nero.transforms import load_handeye, mount_from_model, pose_distance, transform
from generate_mesh_and_pointcloud.rh56f1_urdf.core.collision_cache import CollisionCache, control_key
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions import RH56F1CollisionFilter
from infer_grasps import table_seed_mask


def write_json(path,value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def ensure_cache(converter,candidates,config):
    keys = {c['lookup_key'] for c in candidates}
    matches = [entry for entry in converter.entries if entry['controls']==config['hand']['pregrasp_controls']]
    if len(matches)!=1:
        raise ValueError('Configured pregrasp hand is not an exact width-table entry')
    keys.add(matches[0]['key'])
    extra_controls=observation_hand_path(config)
    all_keys=keys|{control_key(controls) for controls in extra_controls}
    try:
        cache = CollisionCache()
        for key in all_keys:
            cache.get(key)
        return cache
    except (ValueError,OSError) as exc:
        print('补建/更新手部碰撞缓存：'+str(exc),flush=True)
    # Geometry dependencies live in a separate MuJoCo environment.
    command = [config['geometry_python'],'-B','-m',
               'generate_mesh_and_pointcloud.rh56f1_urdf.core.build_collision_cache',
               '--index-controls']+[str(int(key.split('_')[-1])) for key in sorted(keys)]
    with tempfile.TemporaryDirectory(prefix='rh56f1_hand_sweep_') as temporary:
        path=Path(temporary)/'controls.json'
        path.write_text(json.dumps(extra_controls),encoding='utf-8')
        subprocess.run(command+['--controls-json',str(path)],cwd=str(ROOT),check=True)
    cache = CollisionCache()
    for key in all_keys:
        cache.get(key)
    return cache


def aligned_features(inference,index,count,output,approach_offset_m=0):
    path = inference/'cgr_features.npz'
    if not path.exists():
        return dict(available=False,reason='Legacy inference has no CGR feature archive')
    with np.load(path,allow_pickle=False) as saved:
        if saved['grasp_preds_features'].shape!=(count,480) or saved['output_seed_rows'].shape!=(count,):
            raise ValueError('CGR features/candidate rows do not match')
        seed = int(saved['output_seed_rows'][index])
        feature = saved['grasp_preds_features'][index]
        raw = saved['raw_logits'][seed]
        source_depth = (float(saved['depth_m'][seed]) if 'depth_m' in saved else
                        float(np.array([.005,.01,.02,.03,.04])[saved['depth_classes'][seed]]))
        if not np.isfinite(feature).all() or not np.isfinite(raw).all():
            raise ValueError('Selected feature contains NaN/Inf')
        np.savez_compressed(output,grasp_preds_features=feature,raw_logits=raw,
                            source_seed_row=np.array(seed),input_index=np.array(index),
                            angle_class=saved['angle_classes'][seed],depth_class=saved['depth_classes'][seed],
                            if_flip=saved['output_if_flip'][index],
                            source_depth_m=np.array(source_depth),
                            approach_offset_m=np.array(approach_offset_m),
                            effective_depth_m=np.array(source_depth+approach_offset_m),
                            feature_convention=saved['feature_convention'])
        return dict(available=True,source_seed_row=seed,angle_class=int(saved['angle_classes'][seed]),
                    depth_class=int(saved['depth_classes'][seed]),
                    if_flip=bool(saved['output_if_flip'][index]),normalized=True,
                    source_depth_m=source_depth,approach_offset_m=approach_offset_m,
                    effective_depth_m=source_depth+approach_offset_m,
                    note='Already normalized; do not normalize/rotate these 480 features again')


def preview_plan(scene,candidate,cache,plan,mount):
    import open3d as o3d
    bc = transform(plan['T_base_camera']); inverse = np.linalg.inv(bc)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene))
    cloud.paint_uniform_color([.55,.55,.55])
    points = cache.get(candidate['lookup_key'])['points_hand_m']
    hand = transform(candidate['T_scene_hand'])
    final = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(apply_points(hand,points)))
    final.paint_uniform_color([.1,.8,.2])
    pre_hand = inverse@fk(plan['approach'][0])@mount
    pre = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(apply_points(pre_hand,points)))
    pre.paint_uniform_color([.15,.4,1])
    geometries = [cloud,final,pre,o3d.geometry.TriangleMesh.create_coordinate_frame(size=.08)]
    for point in candidate['reference_points_hand_m'].values():
        marker=o3d.geometry.TriangleMesh.create_sphere(radius=.004)
        marker.translate(apply_points(hand,np.asarray(point)[None])[0]);marker.paint_uniform_color([1,.2,1])
        geometries.append(marker)
    if candidate.get('depth_backoff_mm',0):
        original=hand.copy()
        original[:3,3]+=np.asarray(candidate['T_scene_grasp'])[:3,0]*candidate['depth_backoff_mm']/1000
        nominal=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(apply_points(original,points)))
        nominal.paint_uniform_color([.7,.35,.35]);geometries.append(nominal)
    print('预览：绿色=选中张手终点；蓝色=接近起点；紫色球=拇指/食指参考点；暗红色=回退前终点。回退 %.1f mm。'%
          candidate.get('depth_backoff_mm',0),flush=True)
    for controls,color in [(plan['observe_controls'],[1,.5,0]),(plan['pregrasp_controls'],[0,.9,.9])]:
        key=next(key for key,value in cache.manifest['entries'].items() if value['controls']==controls)
        hand_at_start=inverse@fk(plan['start_joints'])@mount
        pose=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(apply_points(hand_at_start,cache.get(key)['points_hand_m'])))
        pose.paint_uniform_color(color);geometries.append(pose)
    for name,color in [('transit',[1,.7,0]),('approach',[0,1,1]),('drop',[1,0,1]),('return',[.4,.4,1])]:
        path = apply_points(inverse,np.asarray([fk(q)[:3,3] for q in plan[name]]))
        lines = o3d.geometry.LineSet(o3d.utility.Vector3dVector(path),
                                    o3d.utility.Vector2iVector([[i,i+1] for i in range(len(path)-1)]))
        lines.paint_uniform_color(color); geometries.append(lines)
    for q,color in [(plan['start_joints'],[.3,.5,1]),(plan['approach'][-1],[.9,.3,.1])]:
        points = apply_points(inverse,np.asarray([t[:3,3] for t in chain(q)]))
        lines = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points),
                                    o3d.utility.Vector2iVector([[i,i+1] for i in range(7)]))
        lines.paint_uniform_color(color); geometries.append(lines)
    table_z = plan['screening']['table_height_m']
    table = np.array([[-.6,-.6,table_z],[.6,-.6,table_z],[.6,.6,table_z],[-.6,.6,table_z]])
    outline = o3d.geometry.LineSet(o3d.utility.Vector3dVector(apply_points(inverse,table)),
                                  o3d.utility.Vector2iVector([[0,1],[1,2],[2,3],[3,0]]))
    outline.paint_uniform_color([1,1,0]); geometries.append(outline)
    o3d.visualization.draw_geometries(geometries,
        window_name='RH56F1: orange observe1800 / cyan ready900 / green grasp / blue pre / yellow tabletop')


def preview_rejected(scene,grasps,state,config,screening,cache=None):
    """Diagnostic display only: rejected poses never become execution candidates."""
    import open3d as o3d
    converter=RH56F1Converter()
    batch=converter.from_numpy(grasps,opening_margin_m=config['collision']['opening_margin_mm']/1000,
                               approach_offset_m=config['collision']['extra_depth_mm']/1000)
    rejected={item['input_index']:item for item in screening.get('checked',[]) if not item.get('accepted')}
    candidates=sorted((item for item in batch['converted'] if item['input_index'] in rejected),
                      key=lambda item:item['score'],reverse=True)[:5]
    cache=cache or CollisionCache()
    def cloud(points,color):
        geometry=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        geometry.paint_uniform_color(color)
        return geometry
    geometries=[cloud(scene,[.55,.55,.55]),o3d.geometry.TriangleMesh.create_coordinate_frame(size=.08)]
    print('Open3D 诊断预览：灰色场景；红色为被拒绝的前5个候选（不能执行）；橙色观测手型1800，青色准备手型900。',flush=True)
    for candidate in candidates:
        report=rejected[candidate['input_index']]
        candidate=depth_variant(candidate,report.get('depth_backoff_mm',0))
        points=cache.get(candidate['lookup_key'])['points_hand_m']
        geometries.append(cloud(apply_points(transform(candidate['T_scene_hand']),points),[1,.15,.15]))
        if report.get('collision_samples_scene_m'):
            geometries.append(cloud(report['collision_samples_scene_m'],[1,1,0]))
        print('  input_index=%d，score=%.4f，回退 %.1f mm：%s'%(candidate['input_index'],candidate['score'],
              candidate['depth_backoff_mm'],report.get('reason','未通过筛选')),flush=True)
    handeye=load_handeye(resolve_path(config['calibration_file']))
    mount=mount_from_model(resolve_path(config['assembly_model']),config['mount'])
    bc=transform(state['T_base_flange'])@handeye
    inverse=np.linalg.inv(bc)
    hand_at_start=inverse@transform(state['T_base_flange'])@mount
    for name,color in [('observe_controls',[1,.5,0]),('pregrasp_controls',[0,.9,.9])]:
        keys=[key for key,value in cache.manifest['entries'].items() if value['controls']==config['hand'][name]]
        if keys:
            geometries.append(cloud(apply_points(hand_at_start,cache.get(keys[0])['points_hand_m']),color))
    if screening.get('table_height_m') is not None:
        z=screening['table_height_m']
        points=apply_points(inverse,[[-.6,-.6,z],[.6,-.6,z],[.6,.6,z],[-.6,.6,z]])
        outline=o3d.geometry.LineSet(o3d.utility.Vector3dVector(points),
                                   o3d.utility.Vector2iVector([[0,1],[1,2],[2,3],[3,0]]))
        outline.paint_uniform_color([1,1,0]);geometries.append(outline)
    o3d.visualization.draw_geometries(geometries,
        window_name='DIAGNOSTIC ONLY: red REJECTED / orange observe1800 / cyan ready900 / yellow table')


def print_screening_summary(screening):
    counts=Counter(item.get('reason','Unknown') for item in screening.get('checked',[]) if not item.get('accepted'))
    for reason,count in counts.items():
        print('  %d 次尝试：%s'%(count,reason),flush=True)


def view_trial(path):
    """Read a saved rejected trial; no camera, worker, GPU or inference calls."""
    path=path.resolve()
    record=json.loads((path/'trial.json').read_text(encoding='utf-8'))
    if record['status']!='no_feasible_candidate':
        raise ValueError('--view-trial currently expects a no_feasible_candidate record')
    config=load_config(path/'config_used.json')
    screening=json.loads((path/'screening.json').read_text(encoding='utf-8'))
    capture=json.loads((path/'capture_state.json').read_text(encoding='utf-8'))
    print('只读查看已保存记录，不连接或移动真机：'+str(path),flush=True)
    print_screening_summary(screening)
    preview_rejected(np.load(path/'capture/scene.npy',allow_pickle=False),
                     np.load(path/'inference/grasps.npy',allow_pickle=False),
                     capture['before'],config,screening)


def start_worker(config,config_path,mock=False,motion=False,observation=False):
    command = [config['hardware_python'],'-B',str(OWN/'nero/robot_worker.py'),
               '--config',str(config_path),'--stdio']
    if mock:
        command.append('--mock')
    if motion:
        command.append('--allow-motion')
    if observation:
        command.append('--allow-observation')
    return WorkerClient(command,timeout=900)


def wait_for_observation_quit(worker,config):
    """Keep connection and feedback checks alive; only q is a normal exit."""
    print('已完成本轮，保持观测位及硬件连接。请输入 q 并回车正常退出；Ctrl+C 为异常停止。',flush=True)
    while True:
        state=worker.call('status')
        require_observation_state(state,config)
        if len(state['enabled'])!=7 or not all(state['enabled']):
            raise RuntimeError('等待退出期间机械臂失能；不自动重新使能')
        if not select.select([sys.stdin],[],[],.5)[0]:
            continue
        line=sys.stdin.readline()
        if not line:
            raise EOFError('终端输入已关闭，未收到 q；按异常停止处理')
        if line.strip().lower()=='q':
            print('收到 q：正常断开通信，不发送失能、急停或回零指令。断连后的保持效果需实机确认。',flush=True)
            return state
        print('输入 q 并回车才能正常退出。',flush=True)


def check_camera_ready(config):
    try:
        state=socket_call(resolve_path(config['camera']['socket']),'status')
    except Exception as exc:
        raise RuntimeError('相机服务未就绪；请先启动更新后的 1_own/D435/camera_stream.py：'+str(exc)) from exc
    if (not state.get('ready') or state.get('serial')!=config['camera']['serial'] or
        not 0<=time.time()-state['received_wall_time']<=config['camera']['max_age_s']):
        raise ValueError('Camera readiness/serial/freshness check failed; no automatic positioning')


def inference_args(config,capture,output,capture_state=None,handeye=None):
    i = config['inference']
    table_filter=None
    if i.get('min_seed_height_mm') is not None:
        table_filter=dict(T_base_camera=(transform(capture_state['T_base_flange'])@handeye).tolist(),
                          table_height_m=config['collision']['table_height_m'],
                          min_seed_height_m=i['min_seed_height_mm']/1000)
    return SimpleNamespace(capture=capture,output=output,checkpoint=resolve_path(i['checkpoint']),
                           z_min=i['z_min'],z_max=i['z_max'],roi=i['roi'],voxel_size=.005,
                           max_points=i['max_points'],num_seed=i['num_seed'],top_k=i['top_k'],
                           min_score=0,min_approach_z=None,opening_margin_mm=config['collision']['opening_margin_mm'],
                           seed=0,preview=False,preview_count=5,table_filter=table_filter)


def depth_variant(candidate,backoff_mm):
    """Move both grasp and hand along -grasp X; preserve opening and row identity."""
    variant=copy.deepcopy(candidate)
    shift=-backoff_mm/1000*np.asarray(candidate['T_scene_grasp'])[:3,0]
    for name in ('T_scene_grasp','T_scene_hand'):
        pose=np.asarray(candidate[name],dtype=float).copy();pose[:3,3]+=shift
        variant[name]=pose.tolist()
    variant.update(depth_backoff_mm=backoff_mm,
                   approach_offset_m=candidate['approach_offset_m']-backoff_mm/1000,
                   translation=np.asarray(variant['T_scene_hand'])[:3,3].tolist())
    if 'native_depth_m' in variant:
        variant['effective_depth_m']=variant['native_depth_m']+variant['approach_offset_m']
    return variant


def choose_plan(scene,grasps,capture_state,handeye,mount,config,trial,raw_grasps=None):
    if grasps.ndim!=2 or grasps.shape[1]!=17 or not np.isfinite(grasps).all() or np.any(grasps[:,3]!=0):
        raise ValueError('Use contact-centred grasps.npy (native depth must already be zeroed)')
    converter = RH56F1Converter()
    c = config['collision']
    batch = converter.from_numpy(grasps,opening_margin_m=c['opening_margin_mm']/1000,
                                 approach_offset_m=c['extra_depth_mm']/1000)
    if not batch['converted']:
        write_json(trial/'screening.json',batch)
        return None,None,None
    cache = ensure_cache(converter,batch['converted'],config)
    detector = RH56F1CollisionFilter(cache,c['approach_mm']/1000,c['path_step_mm']/1000,c['max_hit_voxels'])
    bc = transform(capture_state['T_base_flange'])@handeye
    scene_base = apply_points(bc,scene)
    if c['table_height_m'] is None:
        table,table_info = estimate_table(scene_base)
    else:
        table,table_info = float(c['table_height_m']),dict(method='configured measured tabletop')
    if raw_grasps is not None:
        raw_grasps=np.asarray(raw_grasps)
        if (raw_grasps.shape!=grasps.shape or not np.isfinite(raw_grasps).all() or
            np.any(raw_grasps[:,3]<0) or not np.allclose(raw_grasps[:,4:13],grasps[:,4:13]) or
            not np.allclose(raw_grasps[:,13:16]+raw_grasps[:,4:13].reshape(-1,3,3)[:,:,0]*raw_grasps[:,3:4],grasps[:,13:16])):
            raise ValueError('Native grasp rows do not match contact-centred candidates')
    minimum=config['inference'].get('min_seed_height_mm')
    seed_keep=np.ones(len(grasps),dtype=bool)
    if minimum is not None and raw_grasps is not None:
        seed_keep=table_seed_mask(raw_grasps[:,13:16],bc,table,minimum/1000)
    elif raw_grasps is None:
        print('缺少原始种子/深度：本次不做桌面种子过滤或深度回退。',flush=True)
    print('桌面高度（基座系）：%.4f m；候选 %d 个，桌面种子排除 %d 个…'%
          (table,len(batch['converted']),int((~seed_keep).sum())),flush=True)
    result = dict(table_height_m=table,table=table_info,conversion_rejected=batch['rejected'],
                  table_seed_filter=dict(enabled=minimum is not None and raw_grasps is not None,
                                         min_seed_height_mm=minimum,rejected_input_indices=np.flatnonzero(~seed_keep).tolist()),
                  depth_backoffs_mm=c.get('depth_backoffs_mm',[0]),checked=[])
    selected = plan = None
    for original in sorted(batch['converted'],key=lambda item:item['score'],reverse=True):
        index=original['input_index']
        if not seed_keep[index]:
            continue
        backoffs=[0]
        if raw_grasps is not None:
            original['native_depth_m']=float(raw_grasps[index,3])
            backoffs=[b for b in c.get('depth_backoffs_mm',[0]) if b/1000<=original['native_depth_m']+1e-9]
        for backoff in backoffs:
            candidate=depth_variant(original,backoff)
            report = dict(input_index=index,score=candidate['score'],lookup_key=candidate['lookup_key'],
                          depth_backoff_mm=backoff,approach_offset_m=candidate['approach_offset_m'],
                          native_depth_m=candidate.get('native_depth_m'),effective_depth_m=candidate.get('effective_depth_m'))
            try:
                collision = detector.check(scene,candidate)
                candidate['collision_check']=collision
                report['hand_approach']=collision
                if collision['collision']:
                    pose=0 if collision['final_collision'] else collision['first_collision_backoff_m']
                    report['collision_sample_backoff_m']=pose
                    report['collision_samples_scene_m']=detector.hit_points(scene,candidate,pose).tolist()
                    raise ValueError('Observed scene intersects hand approach/final occupancy')
                plan = paths_for_candidate(candidate,capture_state['T_base_flange'],handeye,mount,
                                           capture_state['joints'],config)
                plan['screening']=check_plan(plan,scene,table,mount,cache,candidate,config)
                plan['depth_backoff_mm']=backoff
                report['accepted']=True
                selected=candidate
            except ValueError as exc:
                report.update(accepted=False,reason=str(exc))
                plan=None
            result['checked'].append(report)
            if selected is not None:
                break
        if selected is not None:
            break
    write_json(trial/'screening.json',result)
    return selected,plan,cache


def replay_state(args,config):
    if args.capture_state:
        value = json.loads(args.capture_state.read_text(encoding='utf-8'))
        if 'before' in value:
            value=value['before']
        transform(value['T_base_flange'])
        return value,False
    q = np.deg2rad(config['arm']['observe_joints_deg'])
    return dict(joints=q.tolist(),T_base_flange=fk(q).tolist(),timestamp=time.time(),mock=True),True


def training_label(answer,completed,simulated,features_available):
    return (answer=='1') if completed and not simulated and features_available and answer in ('1','2') else None


def run(args):
    if getattr(args,'view_trial',None):
        view_trial(args.view_trial)
        return
    config_path = args.config.resolve()
    config = load_config(config_path)
    if getattr(args,'diagnose',False):
        # Use the hardware interpreter, bypassing camera/calibration/network and
        # Robot.state(), which intentionally rejects out-of-config joint feedback.
        result=subprocess.run([config['hardware_python'],'-B',str(OWN/'nero/diagnose.py'),
                               '--config',str(config_path)])
        if result.returncode:
            raise RuntimeError('只读诊断失败，请查看上方诊断输出')
        return
    handeye = load_handeye(resolve_path(config['calibration_file']))
    mount = mount_from_model(resolve_path(config['assembly_model']),config['mount'])
    if args.check_config:
        print(json.dumps(dict(hand_yaw_deg=config['mount']['hand_yaw_deg'],
              speed_percent=config['arm']['speed_percent'],approach_speed_percent=config['arm'].get('approach_speed_percent',5),
              observe_joints_deg=config['arm']['observe_joints_deg'],
              observation_max_delta_deg=config['arm'].get('observation_max_delta_deg',30),
              observation_j7_recovery_margin_deg=config['arm'].get('observation_j7_recovery_margin_deg',0),
              observe_controls=config['hand']['observe_controls'],pregrasp_controls=config['hand']['pregrasp_controls'],
              calibration=str(resolve_path(config['calibration_file'])),T_flange_camera=handeye.tolist(),
              T_flange_hand=mount.tolist(),drop_joints_deg=config['arm']['drop_joints_deg']),indent=2))
        return
    auto_observe=bool(args.once and not args.replay)
    if auto_observe:
        print('模式：单轮自动观测；将自动使能，以%d%%速度连续归观测位并设置1800观测手型。各轴起始偏差最多%g°，请确认路径畅通。'%
              (config['arm']['speed_percent'],config['arm'].get('observation_max_delta_deg',30)),flush=True)
        print('采图、推理后仍需输入 e 才执行抓取/放置。' if args.execute else
              '本轮不执行预抓取、合拢、抬升或放置；关闭三维预览后需输入 q 才正常退出。',flush=True)
        print('J7 若仅起点超出±90°且不超过额外%g°，先以1%%速度向内回退，再归观测位；目标命令仍遵守常规限位。'%
              config['arm'].get('observation_j7_recovery_margin_deg',0),flush=True)
    else:
        print('模式：实机执行；采图后预览，输入 e 才开始抓取及放置。' if args.execute else
              '模式：只读预览；不自动使能、移动机械臂或切换手型。',flush=True)
    if args.replay and args.execute and not args.mock:
        raise ValueError('Replay data cannot drive hardware; use a fresh live capture')
    if args.execute and config['arm']['drop_joints_deg'] is None:
        raise ValueError('Teach a drop pose first: robot_worker.py --teach-drop-current')
    assumed_drop = config['arm']['drop_joints_deg'] is None
    if assumed_drop:
        config=copy.deepcopy(config)
        config['arm']['drop_joints_deg']=config['arm']['observe_joints_deg']
        print('仅预览：投放位未设置，暂用观测位绘图；此假设不能用于真机执行。',flush=True)
    worker=None; model=None; current_trial=None; record=None
    observation_started=False; quit_confirmed=False
    try:
        if auto_observe:
            check_camera_ready(config)
        if not args.replay or (args.mock and args.execute):
            worker=start_worker(config,config_path,args.mock,args.execute,observation=auto_observe)
            # Report setup errors before allocating/loading the GPU network.
            startup_state=worker.call('status')
            if auto_observe:
                require_observation_start(startup_state,config,allow_j7_recovery=True)
            else:
                require_observation_state(startup_state,config)
            if auto_observe and startup_state.get('enable_pending'):
                print('启动反馈：抱闸尚未释放（0x06）；起始角度检查已通过，将在网络加载后自动使能并等待抱闸释放。',flush=True)
        if not args.inference:
            from infer_grasps import load_model
            model=load_model(resolve_path(config['inference']['checkpoint']),config['inference']['num_seed'])
        while True:
            root = args.output_root or resolve_path(config['output_root'])
            current_trial=root/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
            current_trial.mkdir(parents=True,exist_ok=False)
            record=dict(schema_version=1,status='started',training_label=None,simulated=bool(args.mock or args.replay),
                        replay=bool(args.replay),assumed_drop_for_preview=assumed_drop,
                        config_file=str(config_path),config_sha256=digest(config_path),
                        calibration_file=str(resolve_path(config['calibration_file'])),
                        calibration_sha256=digest(resolve_path(config['calibration_file'])),
                        assembly_sha256=digest(resolve_path(config['assembly_model'])),
                        hand_yaw_deg=config['mount']['hand_yaw_deg'],extra_depth_m=config['collision']['extra_depth_mm']/1000,
                        observe_controls=config['hand']['observe_controls'],pregrasp_controls=config['hand']['pregrasp_controls'],
                        automatic_observation=auto_observe,
                        drop_joints_deg=config['arm']['drop_joints_deg'])
            write_json(current_trial/'trial.json',record)
            write_json(current_trial/'config_used.json',config)
            if args.replay:
                capture=args.replay.resolve()
                state,assumed=replay_state(args,config)
                record['assumed_observe_pose_for_replay']=assumed
                print('回放：'+str(capture)+'；假定观测位：'+str(assumed),flush=True)
            else:
                if auto_observe:
                    observation_started=True
                    print('网络已加载，开始自动使能及归观测位。',flush=True)
                    record['observation']=worker.call('observe',journal=str(current_trial/'observation.jsonl'))
                    write_json(current_trial/'trial.json',record)
                    print('臂手已到观测状态，等待稳定后采图。',flush=True)
                before=worker.call('status')
                require_observation_state(before,config)
                time.sleep(config['arm']['settle_s'])
                before=worker.call('status')
                require_observation_state(before,config)
                capture=current_trial/'capture'
                camera=socket_call(resolve_path(config['camera']['socket']),'snapshot',output=str(capture.resolve()))
                after=worker.call('status')
                flange=capture_stationary(before,after,camera,config,time.time())
                state=before
                write_json(current_trial/'capture_state.json',dict(before=before,after=after,T_base_flange_capture=flange.tolist()))
            camera=json.loads((capture/'camera.json').read_text(encoding='utf-8'))
            if camera['coordinate_frame']!='aligned_color_optical' or camera['units']!='metres':
                raise ValueError('Scene must be in the aligned colour optical frame, metres')
            scene=np.load(capture/'scene.npy',allow_pickle=False)
            if scene.ndim!=2 or scene.shape[1]!=3 or not len(scene) or not np.isfinite(scene).all():
                raise ValueError('Invalid full scene point cloud')
            inference=args.inference.resolve() if args.inference else current_trial/'inference'
            if not args.inference:
                from infer_grasps import infer
                infer(inference_args(config,capture,inference,state,handeye),model=model)
            metadata=json.loads((inference/'inference.json').read_text(encoding='utf-8'))
            if not metadata.get('depth_offset_consumed'):
                raise ValueError('Inference must consume native grasp depth once')
            if args.inference and Path(metadata['capture']).resolve()!=capture.resolve():
                raise ValueError('Inference belongs to a different capture')
            grasps=np.load(inference/'grasps.npy',allow_pickle=False)
            raw_path=inference/'raw_grasps.npy'
            native_options=dict(raw_grasps=np.load(raw_path,allow_pickle=False)) if raw_path.exists() else {}
            record.update(capture=str(capture),inference=str(inference),
                          T_base_flange_capture=state['T_base_flange'],capture_joints=state['joints'],
                          checkpoint_sha256=metadata.get('checkpoint_sha256'))
            candidate,plan,cache=choose_plan(scene,grasps,state,handeye,mount,config,current_trial,**native_options)
            if candidate is None:
                record['status']='no_feasible_candidate'
                write_json(current_trial/'trial.json',record)
                print('没有通过筛选的候选；原因见 screening.json。',flush=True)
                screening=json.loads((current_trial/'screening.json').read_text(encoding='utf-8'))
                print_screening_summary(screening)
                if not args.no_preview:
                    preview_rejected(scene,grasps,state,config,screening,cache)
            else:
                features=aligned_features(inference,candidate['input_index'],len(grasps),current_trial/'selected_features.npz',
                                          candidate['approach_offset_m'])
                record.update(selected=candidate,features=features,cache_fingerprint=cache.manifest['fingerprint'],
                              extra_depth_m=candidate['approach_offset_m'],
                              depth_backoff_mm=candidate.get('depth_backoff_mm',0))
                write_json(current_trial/'plan.json',plan)
                record['status']='previewed'
                write_json(current_trial/'trial.json',record)
                print('自动选中 input_index=%d，分数=%.4f；回退 %.1f mm；桌面=%.4f m'%
                      (candidate['input_index'],candidate['score'],candidate.get('depth_backoff_mm',0),plan['screening']['table_height_m']),flush=True)
                if not args.no_preview:
                    preview_plan(scene,candidate,cache,plan,mount)
                if args.execute:
                    if not features['available'] and not args.mock:
                        raise ValueError('Live training collection requires aligned CGR features')
                    answer=input('执行此方案 e / 跳过 s / 退出 q：').strip().lower()
                    if answer=='q':
                        quit_confirmed=True
                        record['status']='user_exit'; write_json(current_trial/'trial.json',record); break
                    if answer=='e':
                        record['status']='executing'; write_json(current_trial/'trial.json',record)
                        execution=worker.call('execute',plan=plan,journal=str(current_trial/'execution.jsonl'),
                                              validation=dict(scene_path=str(current_trial/'capture/scene.npy'),candidate=candidate))
                        record['execution']=execution
                        record['status']='completed'
                        answer=''
                        while answer not in ('1','2','3','4'):
                            answer=input('结果：1 成功 / 2 失败 / 3 丢弃记录 / 4 退出：').strip()
                        record['human_result']=answer
                        record['training_label']=training_label(answer,execution['completed'],record['simulated'],features['available'])
                        if answer=='4':
                            write_json(current_trial/'trial.json',record); break
                    else:
                        record['status']='skipped'
            write_json(current_trial/'trial.json',record)
            print('记录：'+str(current_trial),flush=True)
            if args.once or args.replay:
                break
            if input('回车开始下一轮 / q 退出：').strip().lower()=='q':
                quit_confirmed=True
                break
        if auto_observe:
            if not quit_confirmed:
                final=wait_for_observation_quit(worker,config)
            else:
                final=worker.call('status')
                require_observation_state(final,config)
                if len(final['enabled'])!=7 or not all(final['enabled']):
                    raise RuntimeError('正常退出前机械臂失能')
            record.update(normal_exit_confirmed=True,final_observation_state=final)
            write_json(current_trial/'trial.json',record)
    except BaseException as exc:
        if worker and (args.execute or observation_started):
            try:
                worker.call('abort')
            except Exception:
                pass
        if record is not None and current_trial is not None:
            record.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'error',
                          error=type(exc).__name__+': '+str(exc),training_label=None)
            write_json(current_trial/'trial.json',record)
        raise
    finally:
        if worker:
            worker.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--check-config',action='store_true',help='No hardware, camera or network imports')
    parser.add_argument('--diagnose',action='store_true',help='Read arm firmware, raw joints and limits; no enable, motion, hand or camera connection')
    parser.add_argument('--view-trial',type=Path,help='Read-only diagnostic preview of a saved no-feasible-candidate trial; no hardware or inference')
    parser.add_argument('--execute',action='store_true',help='Also permit grasp/place after preview and terminal e confirmation')
    parser.add_argument('--mock',action='store_true',help='Fake arm/hand feedback; never emits training labels')
    parser.add_argument('--replay',type=Path,help='Saved capture; prevents real hardware execution')
    parser.add_argument('--inference',type=Path,help='Existing inference belonging to --replay')
    parser.add_argument('--capture-state',type=Path,help='Saved capture_state.json; replay only')
    parser.add_argument('--no-preview',action='store_true',help='Headless checks; text execute confirmation remains')
    parser.add_argument('--once',action='store_true',help='Live: enable and position for observation, infer/preview, wait for q; grasp/place requires --execute. Replay never moves hardware')
    parser.add_argument('--output-root',type=Path)
    args=parser.parse_args()
    if args.view_trial and any((args.once,args.execute,args.mock,args.replay,args.check_config,args.diagnose,
                               args.inference,args.capture_state,args.output_root,args.no_preview)):
        parser.error('--view-trial must be used alone')
    if args.diagnose and any((args.once,args.execute,args.mock,args.replay,args.check_config,args.view_trial,
                             args.inference,args.capture_state,args.output_root)):
        parser.error('--diagnose must be used alone (optionally with --config)')
    if args.inference and not args.replay:
        parser.error('--inference requires --replay; live execution always infers the fresh image')
    if args.capture_state and not args.replay:
        parser.error('--capture-state requires --replay')
    try:
        run(args)
    except KeyboardInterrupt:
        parser.exit(130,'采集已中断；如发生运动，worker 已请求急停。\n')
    except Exception as exc:
        parser.exit(1,'采集停止：'+str(exc)+'\n')


if __name__=='__main__':
    main()
