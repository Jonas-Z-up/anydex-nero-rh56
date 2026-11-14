"""NERO + D435 + RH56F1 collection: preview by default, explicit --execute for hardware."""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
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
from nero.planning import apply_points, capture_stationary, check_plan, estimate_table, observation_hand_path, paths_for_candidate
from nero.rpc import WorkerClient, socket_call
from nero.transforms import load_handeye, mount_from_model, pose_distance, transform
from generate_mesh_and_pointcloud.rh56f1_urdf.core.collision_cache import CollisionCache, control_key
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions import RH56F1CollisionFilter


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


def aligned_features(inference,index,count,output):
    path = inference/'cgr_features.npz'
    if not path.exists():
        return dict(available=False,reason='Legacy inference has no CGR feature archive')
    with np.load(path,allow_pickle=False) as saved:
        if saved['grasp_preds_features'].shape!=(count,480) or saved['output_seed_rows'].shape!=(count,):
            raise ValueError('CGR features/candidate rows do not match')
        seed = int(saved['output_seed_rows'][index])
        feature = saved['grasp_preds_features'][index]
        raw = saved['raw_logits'][seed]
        if not np.isfinite(feature).all() or not np.isfinite(raw).all():
            raise ValueError('Selected feature contains NaN/Inf')
        np.savez_compressed(output,grasp_preds_features=feature,raw_logits=raw,
                            source_seed_row=np.array(seed),input_index=np.array(index),
                            angle_class=saved['angle_classes'][seed],depth_class=saved['depth_classes'][seed],
                            if_flip=saved['output_if_flip'][index],
                            feature_convention=saved['feature_convention'])
        return dict(available=True,source_seed_row=seed,angle_class=int(saved['angle_classes'][seed]),
                    depth_class=int(saved['depth_classes'][seed]),
                    if_flip=bool(saved['output_if_flip'][index]),normalized=True,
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


def start_worker(config,config_path,mock=False,motion=False):
    command = [config['hardware_python'],'-B',str(OWN/'nero/robot_worker.py'),
               '--config',str(config_path),'--stdio']
    if mock:
        command.append('--mock')
    if motion:
        command.append('--allow-motion')
    return WorkerClient(command,timeout=900)


def inference_args(config,capture,output):
    i = config['inference']
    return SimpleNamespace(capture=capture,output=output,checkpoint=resolve_path(i['checkpoint']),
                           z_min=i['z_min'],z_max=i['z_max'],roi=i['roi'],voxel_size=.005,
                           max_points=i['max_points'],num_seed=i['num_seed'],top_k=i['top_k'],
                           min_score=0,min_approach_z=None,opening_margin_mm=config['collision']['opening_margin_mm'],
                           seed=0,preview=False,preview_count=5)


def choose_plan(scene,grasps,capture_state,handeye,mount,config,trial):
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
    print('桌面高度（基座系）：%.4f m；筛选 %d 个候选…'%(table,len(batch['converted'])),flush=True)
    result = dict(table_height_m=table,table=table_info,conversion_rejected=batch['rejected'],checked=[])
    selected = plan = None
    for candidate in sorted(batch['converted'],key=lambda item:item['score'],reverse=True):
        report = dict(input_index=candidate['input_index'],score=candidate['score'])
        try:
            collision = detector.check(scene,candidate)
            candidate['collision_check']=collision
            report['hand_approach']=collision
            if collision['collision']:
                raise ValueError('Observed scene intersects hand approach/final occupancy')
            plan = paths_for_candidate(candidate,capture_state['T_base_flange'],handeye,mount,
                                       capture_state['joints'],config)
            plan['screening']=check_plan(plan,scene,table,mount,cache,candidate,config)
            report['accepted']=True
            selected=candidate
        except ValueError as exc:
            report.update(accepted=False,reason=str(exc))
            plan=None
        result['checked'].append(report)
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
    config_path = args.config.resolve()
    config = load_config(config_path)
    handeye = load_handeye(resolve_path(config['calibration_file']))
    mount = mount_from_model(resolve_path(config['assembly_model']),config['mount'])
    if args.check_config:
        print(json.dumps(dict(hand_yaw_deg=config['mount']['hand_yaw_deg'],
              observe_joints_deg=config['arm']['observe_joints_deg'],
              observe_controls=config['hand']['observe_controls'],pregrasp_controls=config['hand']['pregrasp_controls'],
              calibration=str(resolve_path(config['calibration_file'])),T_flange_camera=handeye.tolist(),
              T_flange_hand=mount.tolist(),drop_joints_deg=config['arm']['drop_joints_deg']),indent=2))
        return
    print('模式：实机执行；采图后预览，输入 e 才开始切换手型及机械臂运动。' if args.execute else
          '模式：只读预览；不会使能/移动机械臂，也不会切换手电机。--once 仅限制为一轮。',flush=True)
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
    try:
        if not args.replay or (args.mock and args.execute):
            worker=start_worker(config,config_path,args.mock,args.execute)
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
                        drop_joints_deg=config['arm']['drop_joints_deg'])
            write_json(current_trial/'trial.json',record)
            write_json(current_trial/'config_used.json',config)
            if args.replay:
                capture=args.replay.resolve()
                state,assumed=replay_state(args,config)
                record['assumed_observe_pose_for_replay']=assumed
                print('回放：'+str(capture)+'；假定观测位：'+str(assumed),flush=True)
            else:
                before=worker.call('status')
                q=np.asarray(before['joints'])
                if np.rad2deg(np.max(np.abs(q-np.deg2rad(config['arm']['observe_joints_deg']))))>config['arm']['joint_tolerance_deg']:
                    raise ValueError('先用已有 GUI 将机械臂移到观测位 [0,0,0,60,0,0,85]°，再关闭 GUI 启动采集')
                if np.max(np.abs(np.asarray(before['hand']['angles'])-config['hand']['observe_controls']))>config['hand']['angle_tolerance']:
                    raise ValueError('先将手设置为配置的 observe_controls，再关闭 GUI 启动采集')
                time.sleep(config['arm']['settle_s'])
                before=worker.call('status')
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
                infer(inference_args(config,capture,inference),model=model)
            metadata=json.loads((inference/'inference.json').read_text(encoding='utf-8'))
            if not metadata.get('depth_offset_consumed'):
                raise ValueError('Inference must consume native grasp depth once')
            if args.inference and Path(metadata['capture']).resolve()!=capture.resolve():
                raise ValueError('Inference belongs to a different capture')
            grasps=np.load(inference/'grasps.npy',allow_pickle=False)
            record.update(capture=str(capture),inference=str(inference),
                          T_base_flange_capture=state['T_base_flange'],capture_joints=state['joints'],
                          checkpoint_sha256=metadata.get('checkpoint_sha256'))
            candidate,plan,cache=choose_plan(scene,grasps,state,handeye,mount,config,current_trial)
            if candidate is None:
                record['status']='no_feasible_candidate'
                print('没有通过筛选的候选；原因见 screening.json。',flush=True)
            else:
                features=aligned_features(inference,candidate['input_index'],len(grasps),current_trial/'selected_features.npz')
                record.update(selected=candidate,features=features,cache_fingerprint=cache.manifest['fingerprint'])
                write_json(current_trial/'plan.json',plan)
                record['status']='previewed'
                write_json(current_trial/'trial.json',record)
                print('自动选中 input_index=%d，分数=%.4f；桌面=%.4f m'%(candidate['input_index'],candidate['score'],plan['screening']['table_height_m']),flush=True)
                if not args.no_preview:
                    preview_plan(scene,candidate,cache,plan,mount)
                if args.execute:
                    if not features['available'] and not args.mock:
                        raise ValueError('Live training collection requires aligned CGR features')
                    answer=input('执行此方案 e / 跳过 s / 退出 q：').strip().lower()
                    if answer=='q':
                        record['status']='user_exit'; write_json(current_trial/'trial.json',record); break
                    if answer=='e':
                        record['status']='executing'; write_json(current_trial/'trial.json',record)
                        execution=worker.call('execute',plan=plan,journal=str(current_trial/'execution.jsonl'))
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
                break
    except BaseException as exc:
        if worker and args.execute:
            try:
                worker.call('stop')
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
    parser.add_argument('--execute',action='store_true',help='Permit hand/arm motion only after preview and terminal e confirmation')
    parser.add_argument('--mock',action='store_true',help='Fake arm/hand feedback; never emits training labels')
    parser.add_argument('--replay',type=Path,help='Saved capture; prevents real hardware execution')
    parser.add_argument('--inference',type=Path,help='Existing inference belonging to --replay')
    parser.add_argument('--capture-state',type=Path,help='Saved capture_state.json; replay only')
    parser.add_argument('--no-preview',action='store_true',help='Headless checks; text execute confirmation remains')
    parser.add_argument('--once',action='store_true',help='Process one round and exit; does not enable motion (requires --execute)')
    parser.add_argument('--output-root',type=Path)
    args=parser.parse_args()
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
