"""Hardware-free regression for restart and delayed motion status feedback."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from nero.config import load_config
from nero.kinematics import cartesian_joint_path, fk, interpolate_joints
from nero.robot_worker import MotionNotReady, MotionTimeout, Robot
from nero.transforms import matrix_pose, pose_distance, rotation_error


class ReadinessChecks(unittest.TestCase):
    def setUp(self):
        self.c=load_config();self.elapsed=0
        self.q=np.deg2rad(self.c['arm']['observe_joints_deg'])
        self.sdk=MagicMock();self.status=SimpleNamespace(arm_status=0,err_code=0,motion_status=0)
        self.sdk.get_joints_enable_status_list.return_value=[True]*7
        self.sdk.get_joint_angles.side_effect=lambda:self.sample(self.q.tolist())
        self.sdk.get_flange_pose.side_effect=lambda:self.sample(matrix_pose(fk(self.q)))
        self.sdk.get_arm_status.side_effect=lambda:self.sample(self.status)
        self.robot=Robot(self.c,mock=True,observation=True);self.robot.mock=False
        self.robot.arm=SimpleNamespace(robot=self.sdk,callback_error=None,firmware='1.21',close=MagicMock())
        self.hand=MagicMock()
        registers={1131:[0],1064:[1742,1742,1742,1744,1350,1800],1070:[0]*6,1082:[0]*6}
        self.hand.read_registers.side_effect=lambda address,count:registers[address]
        self.robot.hand=self.hand
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch('nero.robot_worker.time.time',side_effect=lambda:1000+self.elapsed))
        self.stack.enter_context(patch('nero.robot_worker.time.monotonic',side_effect=lambda:self.elapsed))
        self.stack.enter_context(patch('nero.robot_worker.time.sleep',side_effect=self.sleep))

    def sleep(self,seconds):
        self.elapsed+=seconds

    def sample(self,msg):
        return SimpleNamespace(timestamp=1000+self.elapsed,msg=msg)

    def test_repeated_observation_already_enabled_and_positioned_sends_no_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            for i in range(2):
                self.robot.prepare_observation(Path(folder)/('%d.jsonl'%i))
            journal=(Path(folder)/'1.jsonl').read_text()
            self.assertIn('"phase": "skipped"',journal)
        self.sdk.enable.assert_not_called();self.sdk.move_j.assert_not_called()
        self.sdk.set_speed_percent.assert_not_called();self.hand.write_registers.assert_not_called()
        self.sdk.electronic_emergency_stop.assert_not_called()
        self.assertGreaterEqual(self.elapsed,1.2)

    def test_old_arrival_then_delayed_moving_feedback_cannot_finish_motion_early(self):
        # Tiny correction: even the starting position is within the arrival
        # tolerance, so the feedback timestamps and late status=1 matter.
        target=self.q.copy();target[0]+=np.deg2rad(.1)
        original=self.q.copy()
        def angles():
            self.q=target.copy() if self.elapsed>=.5 else original.copy()
            stamp=999.9 if self.elapsed<.2 else 1000+self.elapsed
            return SimpleNamespace(msg=self.q.tolist(),timestamp=stamp)
        def status():
            self.status.motion_status=int(.2<=self.elapsed<.5)
            stamp=999.9 if self.elapsed<.2 else 1000+self.elapsed
            return SimpleNamespace(msg=self.status,timestamp=stamp)
        self.sdk.get_joint_angles.side_effect=angles
        self.sdk.get_arm_status.side_effect=status
        state=self.robot.move(target)
        self.assertGreaterEqual(self.elapsed,1.1)
        self.assertGreater(state['joint_timestamp'],1000)
        self.assertEqual(state['motion_status'],0)
        self.assertFalse(self.robot.command_in_progress)
        self.sdk.move_j.assert_called_once()

    def test_wait_for_idle_handles_late_unreached_before_any_hand_write(self):
        def status():
            self.status.motion_status=int(.1<=self.elapsed<.4)
            return self.sample(self.status)
        self.sdk.get_arm_status.side_effect=status
        with tempfile.TemporaryDirectory() as folder:
            self.robot.prepare_observation(Path(folder)/'observe.jsonl')
        self.assertGreaterEqual(self.elapsed,1)
        self.sdk.move_j.assert_not_called();self.sdk.enable.assert_not_called()
        self.hand.write_registers.assert_not_called()

    def test_unreached_wait_times_out_and_real_faults_are_never_hidden(self):
        self.c['arm']['motion_timeout_s']=.2
        self.status.motion_status=1
        with self.assertRaises(MotionNotReady): self.robot.state(require_enabled=True)
        with self.assertRaises(TimeoutError): self.robot.wait_for_idle()
        for attribute,value in [('err_code',1),('arm_status',4),('motion_status',2)]:
            with self.subTest(attribute=attribute):
                old=getattr(self.status,attribute);setattr(self.status,attribute,value)
                with self.assertRaises(RuntimeError) as caught: self.robot.wait_for_idle()
                self.assertNotIsInstance(caught.exception,MotionNotReady)
                self.assertNotIsInstance(caught.exception,TimeoutError)
                setattr(self.status,attribute,old)
        self.sdk.move_j.assert_not_called();self.hand.write_registers.assert_not_called()

    def test_no_new_arrival_feedback_or_loss_of_enable_never_completes(self):
        self.c['arm']['motion_timeout_s']=.2
        self.sdk.get_arm_status.side_effect=lambda:SimpleNamespace(msg=self.status,timestamp=1000)
        with self.assertRaises(TimeoutError): self.robot.move(self.q.copy())
        self.assertFalse(self.robot.command_in_progress)
        self.sdk.get_joints_enable_status_list.return_value=[False]*7
        with self.assertRaises(RuntimeError): self.robot.wait_for_idle()
        self.hand.write_registers.assert_not_called()

    def redundant_state(self):
        original=self.q.copy();base=fk(original);jacobian=np.empty((6,7))
        for i in range(7):
            shifted=original.copy();shifted[i]+=1e-5
            pose=fk(shifted)
            jacobian[:,i]=np.r_[(pose[:3,3]-base[:3,3])/1e-5,
                               rotation_error(pose[:3,:3],base[:3,:3])/1e-5]
        direction=np.linalg.svd(jacobian,full_matrices=True)[2][-1]
        return original+direction/np.max(np.abs(direction))*np.deg2rad(1)

    def test_move_l_accepts_same_pose_with_redundant_joint_difference(self):
        target=self.q.copy();self.q=self.redundant_state()
        self.assertGreater(np.rad2deg(np.max(np.abs(self.q-target))),.3)
        self.assertLess(pose_distance(fk(self.q),fk(target))[0],.003)
        state=self.robot.move(target,linear_path=[target,target])
        self.assertEqual(state['motion_status'],0)
        self.sdk.move_l.assert_called_once();self.sdk.move_j.assert_not_called()

    def test_move_j_still_requires_joint_arrival_and_logs_timeout(self):
        target=self.q.copy();self.q=self.redundant_state()
        self.c['arm']['motion_timeout_s']=1
        progress=[];self.robot.motion_event=lambda phase,data:progress.append((phase,data))
        with self.assertRaises(MotionTimeout) as caught:
            self.robot.move(target)
        self.assertTrue(caught.exception.idle_confirmed)
        self.assertIn('joint_errors_deg',caught.exception.diagnostics)
        self.assertEqual(progress[-1][0],'motion_timeout')

    def test_moving_or_stale_timeout_cannot_preserve_hold(self):
        self.c['arm']['motion_timeout_s']=1
        def status():
            self.status.motion_status=int(self.sdk.move_j.called)
            return self.sample(self.status)
        self.sdk.get_arm_status.side_effect=status
        with self.assertRaises(MotionTimeout) as caught:
            self.robot.move(self.q.copy())
        self.assertFalse(caught.exception.idle_confirmed)
        self.status.motion_status=0
        stamp=1000+self.elapsed
        self.sdk.get_arm_status.side_effect=lambda:SimpleNamespace(msg=self.status,timestamp=stamp)
        # state() itself rejects stale feedback before the end of this timeout.
        self.c['arm']['motion_timeout_s']=.2
        with self.assertRaises(MotionTimeout) as caught:
            self.robot.move(self.q.copy())
        self.assertFalse(caught.exception.idle_confirmed)

    def test_continuous_joint_move_sends_one_target_and_checks_intermediate_feedback(self):
        start=self.q.copy();target=start.copy();target[0]+=np.deg2rad(20)
        def joints():
            if self.sdk.move_j.called:
                self.q=start+(target-start)*min(1,self.elapsed/.3)
            return self.sample(self.q.tolist())
        self.sdk.get_joint_angles.side_effect=joints
        self.robot.move(target,joint_path=interpolate_joints(start,target))
        self.sdk.move_j.assert_called_once_with(target.tolist())
        self.assertLess(self.elapsed,1.1)  # one settle, not ten per-sample settles

    def test_continuous_joint_move_rejects_corner_and_sampling_gap(self):
        start=self.q.copy();target=start.copy();target[0]+=np.deg2rad(20)
        corner=interpolate_joints(start,target);corner[5,1]+=.02
        for path in (corner,np.array([start,target])):
            with self.subTest(path_length=len(path)):
                with self.assertRaises(ValueError):self.robot.move(target,joint_path=path)
        self.sdk.move_j.assert_not_called()

    def test_continuous_joint_move_rejects_actual_path_departure(self):
        start=self.q.copy();target=start.copy();target[0]+=np.deg2rad(20)
        def joints():
            if self.sdk.move_j.called:
                self.q=start.copy();self.q[1]+=np.deg2rad(2)
            return self.sample(self.q.tolist())
        self.sdk.get_joint_angles.side_effect=joints
        with self.assertRaisesRegex(RuntimeError,'corridor'):
            self.robot.move(target,joint_path=interpolate_joints(start,target))

    def test_idle_timeout_keeps_power_only_after_fresh_stationary_confirmation(self):
        self.robot.stop(allow_idle_hold=True)
        self.assertTrue(self.robot.stopped)
        self.hand.write_registers.assert_called_once_with(1130,[1])
        self.sdk.electronic_emergency_stop.assert_not_called()
        self.sdk.disable.assert_not_called();self.sdk.move_j.assert_not_called()

    def test_moving_or_faulty_arm_falls_back_to_emergency_stop(self):
        for kind in ('moving','fault'):
            with self.subTest(kind=kind):
                self.robot.stopped=False
                self.status.motion_status=int(kind=='moving');self.status.err_code=int(kind=='fault')
                self.robot.stop(allow_idle_hold=True)
                self.hand.write_registers.assert_called_with(1131,[1])
        self.assertEqual(self.sdk.electronic_emergency_stop.call_count,2)

    def test_explicit_emergency_stop_never_attempts_hold(self):
        self.robot.stop()
        self.sdk.electronic_emergency_stop.assert_called_once()
        self.hand.write_registers.assert_called_once_with(1131,[1])

    def test_stale_feedback_or_failed_hand_pause_falls_back_to_emergency(self):
        self.sdk.get_arm_status.side_effect=lambda:SimpleNamespace(msg=self.status,timestamp=999)
        self.robot.stop(allow_idle_hold=True)
        self.sdk.electronic_emergency_stop.assert_called_once()
        self.robot.stopped=False
        self.sdk.get_arm_status.side_effect=lambda:self.sample(self.status)
        def write(address,values):
            if address==1130:raise RuntimeError('Pause acknowledgement missing')
        self.hand.write_registers.side_effect=write
        self.robot.stop(allow_idle_hold=True)
        self.assertEqual(self.sdk.electronic_emergency_stop.call_count,2)
        self.hand.write_registers.assert_called_with(1131,[1])

    def test_retraction_path_starts_from_actual_redundant_state(self):
        actual=self.redundant_state();target=fk(self.q);target[0,3]+=.015
        path=cartesian_joint_path(actual,target,self.c['arm']['joint_limits_deg'],.002,8)
        np.testing.assert_array_equal(path[0],actual)
        self.assertLess(pose_distance(fk(path[-1]),target)[0],.002)


if __name__=='__main__':
    unittest.main()
