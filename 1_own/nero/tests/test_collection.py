"""Hardware-free regression checks for frame transforms and motion gating."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'1_own')]
from nero.config import DEFAULT_CONFIG, load_config, resolve_path
from nero.kinematics import fk, ik, segment_distance
from nero.planning import apply_points, capture_stationary, check_plan, estimate_table, observation_hand_path, paths_for_candidate, require_observation_state, validate_plan
from nero.robot_worker import Robot, validate_joints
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


class MotionChecks(unittest.TestCase):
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

    def test_segments(self):
        self.assertAlmostEqual(segment_distance([0,0,0],[1,0,0],[.5,-1,0],[.5,1,0]),0)
        self.assertAlmostEqual(segment_distance([0,0,0],[0,0,0],[1,0,0],[2,0,0]),1)

    def test_mock_stage_order_and_failure(self):
        c,_,_,_,_,plan,_=fixture()
        class CheckedRobot(Robot):
            def move(self,target,linear_path=None):
                self_test.assertEqual(self.angles[5],900,'Thumb must remain at900 during arm motion')
                return super().move(target,linear_path)
        self_test=self
        robot=CheckedRobot(c,mock=True)
        with tempfile.TemporaryDirectory() as folder:
            log=Path(folder)/'events.jsonl'
            result=robot.execute(plan,log)
            self.assertTrue(result['completed']);self.assertTrue(result['mock'])
            events=[json.loads(line) for line in log.read_text().splitlines()]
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

    def test_features_and_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            raw=np.arange(4*480).reshape(4,480).astype(float)
            prepared=raw[[3,1]]*.01
            np.savez(path/'cgr_features.npz',raw_logits=raw,grasp_preds_features=prepared,
                     output_seed_rows=[3,1],angle_classes=[0,1,2,3],depth_classes=[1,2,3,4],
                     output_if_flip=[False,False],feature_convention=np.array('test'))
            info=collector.aligned_features(path,1,2,path/'selected.npz')
            self.assertEqual(info['source_seed_row'],1)
            with np.load(path/'selected.npz') as data:
                np.testing.assert_array_equal(data['grasp_preds_features'],prepared[1])
                np.testing.assert_array_equal(data['raw_logits'],raw[1])
        self.assertIs(collector.training_label('1',True,False,True),True)
        self.assertIs(collector.training_label('2',True,False,True),False)
        for args in [('1',True,True,True),('1',False,False,True),('1',True,False,False),('3',True,False,True)]:
            self.assertIsNone(collector.training_label(*args))


if __name__=='__main__':
    unittest.main()
