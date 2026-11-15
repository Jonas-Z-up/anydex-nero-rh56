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
from nero.kinematics import fk
from nero.robot_worker import MotionNotReady, Robot
from nero.transforms import matrix_pose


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


if __name__=='__main__':
    unittest.main()
