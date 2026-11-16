"""Hardware-free regression checks for frame transforms and motion gating."""
import copy
import io
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'1_own')]
from nero.config import DEFAULT_CONFIG, load_config, resolve_path
from nero.kinematics import fk, ik, segment_distance
from nero.planning import ExecutionPathChecker, PathCheckError, apply_points, capture_stationary, check_plan, estimate_table, observation_hand_path, paths_for_candidate, require_observation_start, require_observation_state, validate_plan
from nero.robot_worker import EnableNotReady, PreMotionCheckFailed, Robot, validate_joints
import nero.robot_worker as worker_module
from nero.rpc import WorkerClient
from nero.transforms import (candidate_to_flange,load_handeye,matrix_pose,mount_from_model,
                             pose_distance,pose_matrix,quaternion_matrix)
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.collision_cache import control_key
from generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions import RH56F1CollisionFilter

spec=importlib.util.spec_from_file_location('collector',ROOT/'1_own/collect_rh56f1_grasp_data.py')
collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)


def fixture():
    config=load_config();config['arm']['drop_joints_deg']=config['arm']['observe_joints_deg']
    q=np.deg2rad(config['arm']['observe_joints_deg'])
    target=q.copy();target[3]+=.07;target[6]-=.08
    mount=mount_from_model(resolve_path(config['assembly_model']),config['mount'])
    handeye=load_handeye(resolve_path(config['calibration_file']))
    entry=RH56F1Converter().entries[-1]
    ch=np.linalg.inv(fk(q)@handeye)@fk(target)@mount
    grasp=ch@np.asarray(entry['T_hand_grasp'])
    row=np.r_[.9,entry['model_reference_width_m']-.005,.02,0,grasp[:3,:3].ravel(),grasp[:3,3],-1]
    candidate=RH56F1Converter().from_numpy(row[None],opening_margin_m=.005)['converted'][0]
    plan=paths_for_candidate(candidate,fk(q),handeye,mount,q,config)
    return config,q,mount,handeye,candidate,plan,row


class MotionConfigChecks(unittest.TestCase):
    def test_speed_validation(self):
        config=load_config()
        self.assertEqual(config['arm']['speed_percent'],10)
        self.assertEqual(config['arm']['approach_speed_percent'],5)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.json'
            for key,value in [('speed_percent',0),('speed_percent',21),('speed_percent',True),
                              ('approach_speed_percent',10),('approach_speed_percent',2.5)]:
                modified=copy.deepcopy(config);modified['arm'][key]=value
                path.write_text(json.dumps(modified))
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):load_config(path)


class Transforms(unittest.TestCase):
    def test_mount_and_target_closure(self):
        c,q,m,h,candidate,plan,_=fixture()
        self.assertEqual(c['mount']['hand_yaw_deg'],180)
        self.assertEqual(c['arm']['observe_joints_deg'][-1],85)
        bc,bh,flange=candidate_to_flange(fk(q),h,candidate['T_scene_hand'],m)
        np.testing.assert_allclose(flange@m,bh,atol=1e-12)
        np.testing.assert_allclose(bc,fk(q)@h)
        np.testing.assert_allclose(flange,plan['T_base_flange_final'])

    def test_rpy_and_quaternion(self):
        for pitch in (0,.8,np.pi/2,-np.pi/2):
            t=pose_matrix([.1,-.2,.3,.6,pitch,-1.3])
            np.testing.assert_allclose(pose_matrix(matrix_pose(t)),t,atol=1e-8)
        np.testing.assert_allclose(quaternion_matrix([0,0,1,0]),np.diag([-1,-1,1]))
        with self.assertRaises(ValueError):
            quaternion_matrix([0,0,0,0])

    def test_mujoco_sdk_fk(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest('Run also in mujoco environment to compare native FK')
        config=load_config();model=mujoco.MjModel.from_xml_path(str(resolve_path(config['assembly_model'])))
        data=mujoco.MjData(model)
        body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'link7')
        for degrees in ([0]*7,config['arm']['observe_joints_deg'],[20,30,-10,65,15,10,40]):
            q=np.deg2rad(degrees)
            for i,value in enumerate(q):
                joint=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'joint'+str(i+1))
                data.qpos[model.jnt_qposadr[joint]]=value
            mujoco.mj_forward(model,data)
            native=np.eye(4);native[:3,3]=data.xpos[body];native[:3,:3]=data.xmat[body].reshape(3,3)
            np.testing.assert_allclose(fk(q),native,atol=2e-6)


class CaptureChecks(unittest.TestCase):
    def setUp(self):
        self.c=load_config();q=np.deg2rad(self.c['arm']['observe_joints_deg'])
        self.before=dict(joints=q.tolist(),T_base_flange=fk(q).tolist(),timestamp=10,
                         hand=dict(angles=self.c['hand']['observe_controls']))
        self.after=dict(self.before,timestamp=10.2)
        self.camera=dict(requested_wall_time=10.05,received_wall_time=10.1,serial=self.c['camera']['serial'])

    def test_observation_feedback_required(self):
        original=copy.deepcopy(self.before)
        require_observation_state(self.before,self.c)
        near=copy.deepcopy(self.before);near['joints'][0]+=np.deg2rad(.5)
        require_observation_state(near,self.c)
        pictured=copy.deepcopy(self.before)
        pictured['joints']=np.deg2rad([-3.40,4.64,3.60,57.80,3.98,-.39,97.17]).tolist()
        with self.assertRaisesRegex(ValueError,'J7 当前97.17° / 目标85.00°'):
            require_observation_state(pictured,self.c)
        with self.assertRaisesRegex(ValueError,'J7=97.17°'):
            validate_joints(pictured['joints'],self.c)
        wrong_hand=copy.deepcopy(self.before)
        wrong_hand['hand']['angles']=self.c['hand']['pregrasp_controls']
        with self.assertRaisesRegex(ValueError,'观测手型'):
            require_observation_state(wrong_hand,self.c)
        self.assertEqual(self.before,original)

    def test_capture_bracketing(self):
        capture_stationary(self.before,self.after,self.camera,self.c,10.3)
        for key,value in [('requested_wall_time',9),('received_wall_time',20),('serial','wrong')]:
            camera=dict(self.camera,**{key:value})
            with self.assertRaises(ValueError):
                capture_stationary(self.before,self.after,camera,self.c,10.3)
        with self.assertRaises(ValueError):
            capture_stationary(self.before,self.after,self.camera,self.c,15)

    def test_capture_motion_rejected(self):
        moved=copy.deepcopy(self.after);moved['T_base_flange'][0][3]+=.01
        with self.assertRaises(ValueError):
            capture_stationary(self.before,moved,self.camera,self.c,10.3)
        moved=copy.deepcopy(self.after);moved['hand']['angles']=self.c['hand']['pregrasp_controls']
        with self.assertRaises(ValueError):
            capture_stationary(self.before,moved,self.camera,self.c,10.3)
        moved=copy.deepcopy(self.after);moved['joints'][6]+=.02
        with self.assertRaises(ValueError):
            capture_stationary(self.before,moved,self.camera,self.c,10.3)

    def test_table_requires_plane_support(self):
        rng=np.random.default_rng(4)
        plane=np.c_[rng.uniform(-.5,.5,(4000,2)),rng.normal(.012,.001,4000)]
        height,_=estimate_table(plane)
        self.assertLess(abs(height-.012),.001)
        with self.assertRaises(ValueError):
            estimate_table(np.zeros((30,3)))


class EnableFeedbackChecks(unittest.TestCase):
    """Exercise real state validation with SDK feedback, not the mock fast path."""
    def setUp(self):
        self.c=load_config();self.robot=Robot(self.c,mock=True);self.robot.mock=False
        q=np.deg2rad(self.c['arm']['observe_joints_deg'])
        self.status=SimpleNamespace(arm_status=6,err_code=0,motion_status=0)
        self.sdk=MagicMock()
        self.sdk.get_joint_angles.side_effect=lambda:SimpleNamespace(timestamp=time.time(),msg=q.tolist())
        self.sdk.get_flange_pose.side_effect=lambda:SimpleNamespace(timestamp=time.time(),msg=matrix_pose(fk(q)))
        self.sdk.get_arm_status.side_effect=lambda:SimpleNamespace(timestamp=time.time(),msg=self.status)
        self.sdk.get_joints_enable_status_list.return_value=[False]*7
        self.robot.arm=SimpleNamespace(robot=self.sdk,callback_error=None,firmware='test')

    def test_braked_disabled_start_is_readable_but_not_ready_for_motion(self):
        state=self.robot.state()
        self.assertTrue(state['enable_pending'])
        require_observation_start(state,self.c)
        with self.assertRaises(EnableNotReady):
            self.robot.state(require_enabled=True)
        self.robot.motion_started=True
        with self.assertRaises(EnableNotReady):
            self.robot.state()

    def test_brake_does_not_hide_error_bits_or_other_faults(self):
        for attribute,value in [('err_code',1),('motion_status',1),('arm_status',1)]:
            with self.subTest(attribute=attribute):
                original=getattr(self.status,attribute);setattr(self.status,attribute,value)
                with self.assertRaises(RuntimeError) as caught:
                    self.robot.state()
                self.assertNotIsInstance(caught.exception,EnableNotReady)
                setattr(self.status,attribute,original)
        self.sdk.get_joints_enable_status_list.return_value=[True]*7
        with self.assertRaises(EnableNotReady):
            self.robot.state()

    def test_enable_waits_for_normal_status_even_when_motor_bits_ready(self):
        self.robot.motion_started=True
        def enable():
            self.sdk.get_joints_enable_status_list.return_value=[True]*7
            return False  # Older SDK may return False before feedback updates.
        self.sdk.enable.side_effect=enable
        with patch.object(worker_module.time,'sleep',side_effect=lambda _:setattr(self.status,'arm_status',0)) as wait:
            state=self.robot.enable_and_wait()
        self.assertEqual(state['arm_status'],0);self.assertTrue(all(state['enabled']))
        self.sdk.enable.assert_called_once();wait.assert_called_once()
        self.sdk.move_j.assert_not_called()

    def test_brake_timeout_and_other_faults_prevent_motion(self):
        self.robot.motion_started=True
        with patch.object(worker_module.time,'monotonic',side_effect=[0,4]):
            with self.assertRaisesRegex(TimeoutError,'抱闸释放未就绪'):
                self.robot.enable_and_wait()
        self.status.err_code=1
        with patch.object(worker_module.time,'sleep') as wait:
            with self.assertRaises(RuntimeError):
                self.robot.enable_and_wait()
            wait.assert_not_called()
        self.sdk.move_j.assert_not_called()

    def test_braked_start_outside_near_range_never_enables(self):
        self.sdk.get_joint_angles.side_effect=lambda:SimpleNamespace(timestamp=time.time(),msg=[0]*7)
        self.sdk.get_flange_pose.side_effect=lambda:SimpleNamespace(timestamp=time.time(),msg=matrix_pose(fk(np.zeros(7))))
        with self.assertRaisesRegex(ValueError,'超出自动归观测位范围'):
            self.robot.prepare_observation(Path('/unused_observation.jsonl'))
        self.sdk.enable.assert_not_called();self.sdk.move_j.assert_not_called()
        self.assertFalse(self.robot.motion_started)


class MotionChecks(unittest.TestCase):
    def test_saved_view_dispatch_bypasses_worker_camera_and_config_startup(self):
        args=SimpleNamespace(view_trial=Path('/saved/trial'))
        with patch.object(collector,'view_trial') as view,\
             patch.object(collector,'load_config') as config,\
             patch.object(collector,'start_worker') as worker,\
             patch.object(collector,'socket_call') as camera:
            collector.run(args)
            view.assert_called_once_with(args.view_trial)
            config.assert_not_called();worker.assert_not_called();camera.assert_not_called()

    def test_no_feasible_candidate_gets_diagnostic_preview_without_execution(self):
        c=load_config()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);capture=root/'capture';capture.mkdir()
            inference=root/'inference';inference.mkdir()
            config_path=root/'config.json';config_path.write_text(json.dumps(c))
            np.save(capture/'scene.npy',[[0,0,.5]])
            (capture/'camera.json').write_text(json.dumps(dict(units='metres',coordinate_frame='aligned_color_optical')))
            np.save(inference/'grasps.npy',np.zeros((1,17)))
            (inference/'inference.json').write_text(json.dumps(dict(capture=str(capture),depth_offset_consumed=True)))
            screening=dict(checked=[dict(input_index=0,score=.5,accepted=False,reason='test collision')])
            def reject(*args):
                collector.write_json(args[-1]/'screening.json',screening)
                return None,None,None
            for no_preview in (False,True):
                args=SimpleNamespace(config=config_path,check_config=False,execute=False,once=True,mock=True,
                    replay=capture,inference=inference,capture_state=None,no_preview=no_preview,
                    output_root=root/str(no_preview))
                with patch.object(collector,'choose_plan',side_effect=reject),\
                     patch.object(collector,'preview_rejected') as preview,\
                     patch.object(collector,'preview_plan') as plan,\
                     patch.object(collector,'start_worker') as worker,\
                     patch('builtins.input',side_effect=AssertionError('Unexpected execute prompt')):
                    collector.run(args)
                    self.assertEqual(preview.call_count,int(not no_preview))
                    plan.assert_not_called();worker.assert_not_called()
                trial=next(args.output_root.glob('*/trial.json'))
                record=json.loads(trial.read_text())
                self.assertEqual(record['status'],'no_feasible_candidate')
                self.assertIsNone(record['training_label']);self.assertNotIn('selected',record)
                # Saved preview uses the record's capture and inference without re-screening.
                state=dict(joints=np.deg2rad(c['arm']['observe_joints_deg']).tolist(),T_base_flange=fk(np.deg2rad(c['arm']['observe_joints_deg'])).tolist())
                (trial.parent/'capture_state.json').write_text(json.dumps(dict(before=state)))
                # Live trials have local capture/inference folders; build those for this check.
                for name in ('capture','inference'):
                    (trial.parent/name).mkdir()
                np.save(trial.parent/'capture/scene.npy',[[0,0,.5]])
                np.save(trial.parent/'inference/grasps.npy',np.zeros((1,17)))
                with patch.object(collector,'preview_rejected') as saved_preview:
                    collector.view_trial(trial.parent)
                    saved_preview.assert_called_once()

    def test_diagnose_entry_bypasses_calibration_camera_worker_and_inference(self):
        args=SimpleNamespace(config=DEFAULT_CONFIG,diagnose=True)
        with patch.object(collector.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as process,\
             patch.object(collector,'load_handeye') as calibration,\
             patch.object(collector,'start_worker') as worker,\
             patch.object(collector,'socket_call') as camera:
            collector.run(args)
            process.assert_called_once_with([load_config()['hardware_python'],'-B',
                str(ROOT/'1_own/nero/diagnose.py'),'--config',str(DEFAULT_CONFIG)])
            calibration.assert_not_called();worker.assert_not_called();camera.assert_not_called()
            process.return_value.returncode=1
            with self.assertRaisesRegex(RuntimeError,'只读诊断失败'):
                collector.run(args)

    def test_observation_preparation_and_near_start_gate(self):
        c=load_config()
        robot=Robot(c,mock=True)
        robot.q+=np.deg2rad([5,-5,3,-4,2,1,-7])
        robot.angles=c['hand']['pregrasp_controls'].copy()
        robot.angles[0]+=3  # Normal feedback error at a hand endpoint.
        moves=[]
        original_move=robot.move
        def checked_move(target,linear_path=None,joint_path=None):
            self.assertLessEqual(np.rad2deg(np.max(np.abs(np.diff(joint_path,axis=0)))),2+1e-8)
            moves.append(list(target))
            return original_move(target,linear_path,joint_path)
        robot.move=checked_move
        with tempfile.TemporaryDirectory() as folder:
            journal=Path(folder)/'observation.jsonl'
            result=robot.prepare_observation(journal)
            self.assertTrue(result['completed']);self.assertEqual(len(moves),1)
            require_observation_state(result['final_state'],c)
            events=[json.loads(line) for line in journal.read_text().splitlines()]
            self.assertEqual([e['stage'] for e in events if e['phase']=='done'],
                             ['enable','observe_arm','observe_hand','observation'])
            for degrees in ([0]*7,[31,0,0,60,0,0,85],[0,0,0,60,0,0,97.17],
                            [0,-100,0,60,0,0,85]):
                refused=Robot(c,mock=True);refused.q=np.deg2rad(degrees)
                with self.assertRaises(ValueError):
                    refused.prepare_observation(Path(folder)/'refused.jsonl')
                self.assertFalse(refused.motion_started)
            self.assertFalse((Path(folder)/'refused.jsonl').exists())
        # The new 30-degree boundary and the user's J4=82.24 case are accepted.
        for degrees in ([30,0,0,60,0,0,85],[0,0,0,82.24,0,0,85]):
            require_observation_start(dict(joints=np.deg2rad(degrees).tolist()),c)

    def test_observation_enables_sdk_and_normal_close_does_not_stop(self):
        c=load_config();events=[]
        class StubRobot(Robot):
            def __init__(self):
                super().__init__(c,mock=True)
                self.mock=False;self.enabled=False
                self.q[0]=np.deg2rad(5)
                self.arm=SimpleNamespace(robot=SimpleNamespace(enable=self.enable,set_speed_percent=self.speed),
                                         close=lambda:events.append('disconnect'))
            def enable(self):
                events.append('enable');self.enabled=True;return True
            def speed(self,value):
                events.append(('speed',value))
            def state(self,require_enabled=False):
                if require_enabled and not self.enabled:
                    raise EnableNotReady('Not enabled')
                stamp=time.time()
                return dict(joints=self.q.tolist(),T_base_flange=fk(self.q).tolist(),
                            enabled=[self.enabled]*7,timestamp=stamp,mock=False,
                            joint_timestamp=stamp,pose_timestamp=stamp,status_timestamp=stamp)
            def hand_state(self):
                return dict(angles=self.angles.copy())
            def set_hand(self,controls,closing=False):
                self.assert_enabled();events.append('observe_hand');self.angles=list(controls)
                return self.hand_state()
            def move(self,target,linear_path=None,joint_path=None):
                self.assert_enabled();events.append('move');self.q=np.asarray(target)
                return self.state(require_enabled=True)
            def assert_enabled(self):
                if not self.enabled: raise AssertionError('Move before enable')
            def stop(self):
                events.append('stop');self.stopped=True
        with tempfile.TemporaryDirectory() as folder:
            robot=StubRobot()
            robot.prepare_observation(Path(folder)/'observation.jsonl')
            robot.close()
            self.assertEqual(events[:2],['enable',('speed',10)])
            self.assertIn('move',events);self.assertEqual(events[-1],'disconnect')
            self.assertNotIn('stop',events);self.assertTrue(robot.enabled)
            events.clear();robot=StubRobot();robot.q=np.zeros(7)
            with self.assertRaises(ValueError):
                robot.prepare_observation(Path(folder)/'refused.jsonl')
            self.assertEqual(events,[])

    def test_wait_for_q_keeps_polling_and_rejects_eof_or_loss_of_enable(self):
        c=load_config();robot=Robot(c,mock=True)
        state=dict(robot.state(),hand=robot.hand_state())
        worker=SimpleNamespace(call=lambda operation:copy.deepcopy(state))
        with patch.object(collector.sys,'stdin',io.StringIO('wrong\nq\n')),\
             patch.object(collector.select,'select',return_value=([True],[],[])):
            final=collector.wait_for_observation_quit(worker,c)
            require_observation_state(final,c)
        with patch.object(collector.sys,'stdin',io.StringIO('')),\
             patch.object(collector.select,'select',return_value=([True],[],[])):
            with self.assertRaises(EOFError):
                collector.wait_for_observation_quit(worker,c)
        state['enabled'][0]=False
        with self.assertRaisesRegex(RuntimeError,'失能'):
            collector.wait_for_observation_quit(worker,c)

    def test_startup_hand_fault_with_execute_permission_does_not_send_estop(self):
        robot=Robot(load_config(),mock=True)
        robot.hand_state=MagicMock(side_effect=RuntimeError('RH56F1 emergency stop active'))
        robot.stop=MagicMock()
        with patch.object(worker_module,'Robot',return_value=robot),\
             patch.object(sys,'argv',['robot_worker.py','--mock','--stdio','--allow-motion']),\
             patch.object(sys,'stdin',io.StringIO('{"id":"startup","operation":"status"}\n')),\
             patch.object(sys,'stdout',io.StringIO()) as output,\
             patch.object(sys,'stderr',io.StringIO()),patch.object(worker_module.signal,'signal'):
            worker_module.main()
        response=json.loads(output.getvalue())
        self.assertFalse(response['ok'])
        self.assertIn('RH56F1 emergency stop active',response['error'])
        robot.stop.assert_not_called()
        self.assertFalse(robot.motion_started)

    def test_parent_abort_only_stops_after_hardware_control_started(self):
        for started in (False,True):
            robot=Robot(load_config(),mock=True);robot.motion_started=started
            with patch.object(robot,'stop',wraps=robot.stop) as stop:
                robot.abort()
                self.assertEqual(stop.call_count,int(started))
                self.assertTrue(robot.stopped)

    def test_worker_unexpected_parent_eof_stops_but_explicit_close_does_not(self):
        c=load_config()
        with tempfile.TemporaryDirectory() as folder:
            for close_normally in (False,True):
                robot=Robot(c,mock=True)
                requests=[dict(id='observe',operation='observe',parameters=dict(journal=str(Path(folder)/'observe.jsonl')))]
                if close_normally:
                    requests.append(dict(id='close',operation='close'))
                stream=''.join(json.dumps(request)+'\n' for request in requests)
                with patch.object(worker_module,'Robot',return_value=robot),\
                     patch.object(sys,'argv',['robot_worker.py','--mock','--stdio','--allow-observation']),\
                     patch.object(sys,'stdin',io.StringIO(stream)),\
                     patch.object(sys,'stdout',io.StringIO()),patch.object(sys,'stderr',io.StringIO()),\
                     patch.object(worker_module.signal,'signal'):
                    worker_module.main()
                self.assertEqual(robot.stopped,not close_normally)

    def test_live_once_prepares_captures_previews_and_waits_without_grasp(self):
        c,q,mount,he,candidate,plan,row=fixture();trace=[]
        plan['screening']=dict(table_height_m=0)
        robot=Robot(c,mock=True);robot.q[0]=np.deg2rad(5)
        robot.angles=c['hand']['pregrasp_controls'].copy()
        class FakeWorker:
            def call(self,operation,**parameters):
                trace.append(operation)
                if operation=='status': return dict(robot.state(),hand=robot.hand_state())
                if operation=='observe': return robot.prepare_observation(parameters['journal'])
                raise AssertionError('Unexpected operation: '+operation)
            def close(self): trace.append('disconnect')
        def fake_camera(path,operation,**parameters):
            trace.append('camera_'+operation)
            if operation=='status':
                return dict(ready=True,serial=c['camera']['serial'],received_wall_time=time.time())
            output=Path(parameters['output']);output.mkdir()
            meta=dict(units='metres',coordinate_frame='aligned_color_optical',
                      serial=c['camera']['serial'],requested_wall_time=time.time(),received_wall_time=time.time())
            (output/'camera.json').write_text(json.dumps(meta));np.save(output/'scene.npy',[[0,0,.5]])
            return meta
        def load_model(*args): trace.append('load_model');return object()
        def infer(args,model):
            trace.append('infer');args.output.mkdir()
            np.save(args.output/'grasps.npy',row[None])
            (args.output/'inference.json').write_text(json.dumps(dict(depth_offset_consumed=True)))
        def preview(*args): trace.append('preview')
        def ready_to_quit(*args):
            trace.append('wait_for_q');return ([True],[],[])
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config_path=root/'config.json';config_path.write_text(json.dumps(c))
            args=SimpleNamespace(config=config_path,check_config=False,execute=False,once=True,mock=True,
                                 replay=None,inference=None,capture_state=None,no_preview=False,output_root=root/'results')
            cache=SimpleNamespace(manifest=dict(fingerprint='test'))
            with patch.object(collector,'start_worker',return_value=FakeWorker()) as start,\
                 patch.object(collector,'socket_call',side_effect=fake_camera),\
                 patch.object(collector,'choose_plan',return_value=(candidate,plan,cache)),\
                 patch.object(collector,'preview_plan',side_effect=preview),\
                 patch.dict(sys.modules,{'infer_grasps':SimpleNamespace(load_model=load_model,infer=infer)}),\
                 patch.object(collector.sys,'stdin',io.StringIO('q\n')),\
                 patch.object(collector.select,'select',side_effect=ready_to_quit):
                collector.run(args)
            self.assertEqual(start.call_args.kwargs,dict(observation=True))
            self.assertEqual(start.call_args.args[2:],(True,False))
            for before,after in [('camera_status','observe'),('load_model','observe'),('observe','camera_snapshot'),
                                 ('camera_snapshot','infer'),('infer','preview'),('preview','wait_for_q'),('wait_for_q','disconnect')]:
                self.assertLess(trace.index(before),trace.index(after),trace)
            record_path=next((root/'results').glob('*/trial.json'))
            record=json.loads(record_path.read_text())
            self.assertEqual(record['status'],'previewed')
            self.assertTrue(record['normal_exit_confirmed'])
            self.assertTrue(record['observation']['completed'])
            self.assertTrue(record_path.with_name('observation.jsonl').exists())
            self.assertFalse(record_path.with_name('execution.jsonl').exists())
            self.assertFalse(robot.stopped)
            require_observation_state(record['final_observation_state'],c)

    def test_replay_collection_mock_full_cycle(self):
        c,q,mount,he,candidate,plan,row=fixture()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);capture=root/'capture';capture.mkdir()
            inference=root/'inference';inference.mkdir()
            rng=np.random.default_rng(5)
            scene_base=np.c_[rng.uniform(-.6,.6,(1200,2)),np.zeros(1200)]
            bc=fk(q)@he
            scene=(scene_base-bc[:3,3])@bc[:3,:3]
            scene=scene[scene[:,2]>0]
            np.save(capture/'scene.npy',scene)
            (capture/'camera.json').write_text(json.dumps(dict(units='metres',coordinate_frame='aligned_color_optical')))
            np.save(inference/'grasps.npy',row[None])
            np.savez(inference/'cgr_features.npz',grasp_preds_features=np.zeros((1,480)),
                     raw_logits=np.zeros((1,480)),output_seed_rows=[0],angle_classes=[0],depth_classes=[0],
                     output_if_flip=[False],feature_convention=np.array('synthetic test fixture'))
            (inference/'inference.json').write_text(json.dumps(dict(capture=str(capture),depth_offset_consumed=True)))
            config_path=root/'config.json';config_path.write_text(json.dumps(c))
            command=[sys.executable,'-B',str(ROOT/'1_own/collect_rh56f1_grasp_data.py'),
                     '--config',str(config_path),'--replay',str(capture),'--inference',str(inference),
                     '--mock','--execute','--no-preview','--once','--output-root',str(root/'results')]
            completed=subprocess.run(command,input='e\n1\n',capture_output=True,text=True,timeout=90)
            self.assertEqual(completed.returncode,0,completed.stdout+'\n'+completed.stderr)
            trials=list((root/'results').glob('*/trial.json'))
            self.assertEqual(len(trials),1)
            record=json.loads(trials[0].read_text())
            self.assertEqual(record['status'],'completed',completed.stdout)
            self.assertEqual(record['human_result'],'1')
            self.assertTrue(record['simulated'])
            self.assertIsNone(record['training_label'])
            self.assertTrue(trials[0].with_name('execution.jsonl').exists())
            self.assertEqual(record['execution']['final_hand']['angles'],c['hand']['observe_controls'])
            # --once on its own must stop at preview, without execution logs.
            preview_command=[value for value in command if value!='--execute']
            previewed=subprocess.run(preview_command,capture_output=True,text=True,timeout=90)
            self.assertEqual(previewed.returncode,0,previewed.stdout+'\n'+previewed.stderr)
            records=[(path,json.loads(path.read_text())) for path in (root/'results').glob('*/trial.json')]
            previews=[(path,record) for path,record in records if record['status']=='previewed']
            self.assertEqual(len(previews),1,previewed.stdout)
            self.assertFalse(previews[0][0].with_name('execution.jsonl').exists())
            self.assertIsNone(previews[0][1]['training_label'])

    def test_observation_to_pregrasp_and_supplied_drop(self):
        c=load_config()
        self.assertEqual(c['arm']['drop_joints_deg'],[-3.88,-4.8,73.87,90.78,2.85,6.03,-12.46])
        self.assertEqual(c['hand']['observe_controls'],[1740,1740,1740,1740,1350,1800])
        self.assertEqual(c['hand']['pregrasp_controls'],[1740,1740,1740,1740,1350,900])
        path=np.asarray(observation_hand_path(c))
        np.testing.assert_array_equal(path[0],c['hand']['observe_controls'])
        np.testing.assert_array_equal(path[-1],c['hand']['pregrasp_controls'])
        self.assertLessEqual(np.max(np.abs(np.diff(path,axis=0))),c['hand']['transition_step_units'])
        _,q,m,h,candidate,_,_=fixture()
        plan=paths_for_candidate(candidate,fk(q),h,m,q,c)
        np.testing.assert_allclose(np.rad2deg(plan['drop'][-1]),c['arm']['drop_joints_deg'])
        np.testing.assert_allclose(plan['return'][0],plan['drop'][-1])

    def test_mid_thumb_rotation_collision_is_rejected(self):
        c,q,mount,he,candidate,plan,_=fixture()
        c['collision']['max_hit_voxels']=0  # This one-cell fixture tests strict sweep coverage.
        class RotationCache:
            def __init__(self):
                self.manifest=dict(entries={control_key(controls):dict(controls=controls)
                                           for controls in observation_hand_path(c)})
            def get(self,key):
                controls=self.manifest['entries'][key]['controls']
                cell=np.array([[20,0,10] if controls[5]==1300 else [30,0,10]])
                return dict(controls=controls,voxel_indices=cell,voxel_size_m=.01,points_hand_m=(cell+.5)*.01)
        cache=RotationCache();hand=fk(q)@mount
        scene_base=apply_points(hand,[[.205,.005,.105]])
        detector=RH56F1CollisionFilter(cache,0)
        for controls in (c['hand']['observe_controls'],c['hand']['pregrasp_controls']):
            proxy=dict(candidate,lookup_key=control_key(controls),controls=controls,
                       T_scene_hand=hand.tolist(),T_scene_grasp=hand.tolist())
            self.assertFalse(detector.check(scene_base,proxy)['collision'])
        scene_camera=apply_points(np.linalg.inv(np.asarray(plan['T_base_camera'])),scene_base)
        with self.assertRaisesRegex(ValueError,'hand_prepare'):
            check_plan(plan,scene_camera,-1,mount,cache,candidate,c)

    def test_ik_limits_and_disconnected_plan(self):
        c,q,_,_,_,plan,_=fixture()
        validate_plan(plan,c)
        with self.assertRaises(ValueError):
            validate_joints([0,0,0,0,0,0,np.deg2rad(95)],c)
        broken=copy.deepcopy(plan);broken['drop'][0][0]+=.1
        with self.assertRaises(ValueError):
            validate_plan(broken,c)
        target=fk(q);target[0,3]=4
        with self.assertRaises(ValueError):
            ik(target,q,c['arm']['joint_limits_deg'],attempts=1)
        broken=copy.deepcopy(plan);broken['transit'][len(broken['transit'])//2][0]+=.002
        with self.assertRaisesRegex(ValueError,'affine'):
            validate_plan(broken,c)

    def test_measured_path_checker_rejects_hand_collision_and_table(self):
        c,q,mount,_,candidate,plan,_=fixture();c['collision']['max_hit_voxels']=0
        pre=c['hand']['pregrasp_controls'];key=candidate['lookup_key']
        class Cache:
            manifest=dict(entries={key:dict(controls=candidate['controls']),control_key(pre):dict(controls=pre)})
            def get(self,name):
                cell=np.array([[20,0,10]])
                return dict(controls=self.manifest['entries'][name]['controls'],voxel_indices=cell,
                            voxel_size_m=.01,points_hand_m=(cell+.5)*.01)
        scene_base=apply_points(fk(q)@mount,[[.205,.005,.105]])
        scene=apply_points(np.linalg.inv(np.asarray(plan['T_base_camera'])),scene_base)
        checker=ExecutionPathChecker(plan,scene,-1,mount,Cache(),candidate,c)
        with patch('nero.planning.coarse_arm_check'),self.assertRaisesRegex(PathCheckError,'intersects') as caught:
            checker('approach',[q])
        details=caught.exception.details
        self.assertEqual(details['collision']['final_hit_voxels'],1)
        np.testing.assert_allclose(details['joints'],q)
        np.testing.assert_allclose(details['T_base_hand'],fk(q)@mount)
        checker.table=1
        with patch('nero.planning.coarse_arm_check'),self.assertRaisesRegex(ValueError,'clearance'):
            checker('retract',[q])

    def test_segments(self):
        self.assertAlmostEqual(segment_distance([0,0,0],[1,0,0],[.5,-1,0],[.5,1,0]),0)
        self.assertAlmostEqual(segment_distance([0,0,0],[0,0,0],[1,0,0],[2,0,0]),1)

    def test_transit_rejection_happens_before_hand_preparation(self):
        c,_,_,_,_,plan,_=fixture()
        robot=Robot(c,mock=True)
        robot.execution_check=MagicMock(side_effect=ValueError('Hand intersects observed scene during transit'))
        robot.set_hand=MagicMock()
        with tempfile.TemporaryDirectory() as folder:
            journal=Path(folder)/'execution.jsonl'
            with self.assertRaises(PreMotionCheckFailed):robot.execute(plan,journal)
            events=[json.loads(line) for line in journal.read_text().splitlines()]
        robot.set_hand.assert_not_called()
        self.assertEqual([(e['stage'],e['phase']) for e in events],[('transit','path_rejected')])
        self.assertEqual(events[0]['feedback']['context'],'before_command')

    def test_mock_stage_order_and_failure(self):
        c,_,_,_,_,plan,_=fixture()
        class CheckedRobot(Robot):
            def move(self,target,linear_path=None,joint_path=None):
                self_test.assertEqual(self.angles[5],900,'Thumb must remain at900 during arm motion')
                return super().move(target,linear_path,joint_path)
        self_test=self
        robot=CheckedRobot(c,mock=True)
        with tempfile.TemporaryDirectory() as folder:
            log=Path(folder)/'events.jsonl'
            result=robot.execute(plan,log)
            self.assertTrue(result['completed']);self.assertTrue(result['mock'])
            events=[json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([(e['stage'],e['feedback']['speed_percent']) for e in events if e['phase']=='command'],
                             [('transit',10),('approach',5),('retract',5),('drop',10),('return',10)])
            self.assertLess(next(i for i,e in enumerate(events) if e['phase']=='checked_before_close'),
                            next(i for i,e in enumerate(events) if e['stage']=='close'))
            self.assertEqual([e['stage'] for e in events if e['phase']=='done'],
                             ['hand_prepare','preopen','transit','approach','close','retract','drop','release','return','hand_restore'])
            done={e['stage']:e['feedback'] for e in events if e['phase']=='done'}
            self.assertEqual(done['hand_prepare']['angles'],c['hand']['pregrasp_controls'])
            self.assertEqual(done['release']['angles'],c['hand']['pregrasp_controls'])
            self.assertEqual(done['hand_restore']['angles'],c['hand']['observe_controls'])
            robot.angles=c['hand']['pregrasp_controls'].copy()
            with self.assertRaises(RuntimeError):
                robot.execute(plan,log)
            robot.angles=c['hand']['observe_controls'].copy()
            robot.q[0]+=.2
            with self.assertRaises(RuntimeError):
                robot.execute(plan,log)
        robot.stop()
        with self.assertRaises(RuntimeError):
            robot.state()

    def test_worker_rpc_and_motion_gate(self):
        c,_,_,_,_,plan,_=fixture()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.json';path.write_text(json.dumps(c))
            command=[sys.executable,'-B',str(ROOT/'1_own/nero/robot_worker.py'),'--config',str(path),'--mock','--stdio']
            worker=WorkerClient(command,timeout=15)
            try:
                self.assertTrue(worker.call('status')['mock'])
                with self.assertRaises(RuntimeError):
                    worker.call('execute',plan=plan,journal=str(Path(folder)/'events.jsonl'))
            finally:
                worker.close()
            worker=WorkerClient(command+['--allow-motion'],timeout=15)
            try:
                self.assertTrue(worker.call('execute',plan=plan,journal=str(Path(folder)/'events.jsonl'))['completed'])
            finally:
                worker.close()
            worker=WorkerClient(command+['--allow-observation'],timeout=15)
            try:
                observed=worker.call('observe',journal=str(Path(folder)/'observation.jsonl'))
                self.assertTrue(observed['completed'])
                require_observation_state(observed['final_state'],c)
                with self.assertRaisesRegex(RuntimeError,'unauthorized'):
                    worker.call('execute',plan=plan,journal=str(Path(folder)/'unauthorized.jsonl'))
                self.assertFalse((Path(folder)/'unauthorized.jsonl').exists())
            finally:
                worker.close()

    def test_features_and_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            raw=np.arange(4*480).reshape(4,480).astype(float)
            prepared=raw[[3,1]]*.01
            np.savez(path/'cgr_features.npz',raw_logits=raw,grasp_preds_features=prepared,
                     output_seed_rows=[3,1],angle_classes=[0,1,2,3],depth_classes=[1,2,3,4],
                     depth_m=[.01,.02,.03,.04],
                     output_if_flip=[False,False],feature_convention=np.array('test'))
            info=collector.aligned_features(path,1,2,path/'selected.npz',approach_offset_m=-.01)
            self.assertEqual(info['source_seed_row'],1)
            self.assertAlmostEqual(info['source_depth_m'],.02)
            self.assertAlmostEqual(info['effective_depth_m'],.01)
            with np.load(path/'selected.npz') as data:
                np.testing.assert_array_equal(data['grasp_preds_features'],prepared[1])
                np.testing.assert_array_equal(data['raw_logits'],raw[1])
                self.assertAlmostEqual(float(data['approach_offset_m']),-.01)
                self.assertAlmostEqual(float(data['effective_depth_m']),.01)
        self.assertIs(collector.training_label('1',True,False,True),True)
        self.assertIs(collector.training_label('2',True,False,True),False)
        for args in [('1',True,True,True),('1',False,False,True),('1',True,False,False),('3',True,False,True)]:
            self.assertIsNone(collector.training_label(*args))


if __name__=='__main__':
    unittest.main()
