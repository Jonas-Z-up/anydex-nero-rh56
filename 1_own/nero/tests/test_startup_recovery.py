"""Hardware-free regression for bounded inward recovery and serial discovery."""
import itertools
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from nero.config import load_config
from nero.kinematics import fk
from nero.planning import require_observation_start, require_observation_state
from nero.robot_worker import Robot, validate_joints
from nero.serial_port import resolve_hand_port
from nero.transforms import matrix_pose


class RecoveryChecks(unittest.TestCase):
    def setUp(self):
        self.c=load_config()
        self.start=np.deg2rad([.54,-20.92,1.34,88.68,6.66,-5.35,97])

    def hardware_stub(self,samples):
        robot=Robot(self.c,mock=True,observation=True)
        robot.mock=False;robot.motion_started=True
        sdk=MagicMock();actual=self.start.copy()
        stream=iter(itertools.chain(samples,itertools.repeat(samples[-1])))
        def joints():
            value=next(stream)
            actual[:]=value if np.ndim(value) else np.r_[self.start[:6],np.deg2rad(value)]
            return SimpleNamespace(msg=actual.tolist(),timestamp=time.time())
        sdk.get_joint_angles.side_effect=joints
        sdk.get_flange_pose.side_effect=lambda:SimpleNamespace(msg=matrix_pose(fk(actual)),timestamp=time.time())
        sdk.get_arm_status.side_effect=lambda:SimpleNamespace(timestamp=time.time(),msg=SimpleNamespace(
            arm_status=0,err_code=0,motion_status=int(abs(np.rad2deg(actual[6])-85)>.1)))
        sdk.get_joints_enable_status_list.return_value=[True]*7
        robot.arm=SimpleNamespace(robot=sdk,callback_error=None,firmware='1.21')
        return robot,sdk

    def test_latest_report_start_completes_observation_in_mock(self):
        robot=Robot(self.c,mock=True,observation=True);robot.q=self.start.copy()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'observation.jsonl'
            result=robot.prepare_observation(path)
            self.assertIn('recover_j7',path.read_text())
        require_observation_state(result['final_state'],self.c)
        self.assertFalse(robot.observation_recovery)

    def test_command_targets_stay_legal_while_recovery_feedback_is_allowed(self):
        require_observation_start(dict(joints=self.start.tolist()),self.c,True)
        with self.assertRaises(ValueError): validate_joints(self.start,self.c)
        validate_joints(self.start,self.c,True)
        robot,sdk=self.hardware_stub([96,93,89,85])
        clock=itertools.count(1,.05)
        with patch('nero.robot_worker.time.monotonic',side_effect=lambda:next(clock)),\
             patch('nero.robot_worker.time.sleep'):
            state=robot.recover_observation_j7(dict(joints=self.start.tolist()))
        command=sdk.move_j.call_args.args[0]
        validate_joints(command,self.c)
        np.testing.assert_allclose(command[:6],self.start[:6])
        self.assertAlmostEqual(np.rad2deg(command[6]),85)
        sdk.move_j.assert_called_once();sdk.set_speed_percent.assert_called_once_with(1)
        self.assertFalse(robot.observation_recovery);self.assertFalse(robot.command_in_progress)
        self.assertEqual(state['motion_status'],0)
        with self.assertRaises(ValueError): robot.move(self.start)
        sdk.move_j.assert_called_once()

    def test_outward_motion_drift_stale_and_fault_feedback_abort(self):
        drift=self.start.copy();drift[0]+=np.deg2rad(2)
        for kind,samples in [('outward',[95,96]),('drift',[drift]),('stale',[96]),('fault',[96])]:
            with self.subTest(kind=kind):
                robot,sdk=self.hardware_stub(samples)
                if kind=='stale':
                    sdk.get_joint_angles.side_effect=lambda:SimpleNamespace(msg=self.start,timestamp=time.time()-3)
                if kind=='fault':
                    sdk.get_arm_status.side_effect=lambda:SimpleNamespace(timestamp=time.time(),msg=SimpleNamespace(
                        arm_status=4,err_code=0,motion_status=0))
                clock=itertools.count(1,.05)
                with patch('nero.robot_worker.time.monotonic',side_effect=lambda:next(clock)),\
                     patch('nero.robot_worker.time.sleep'),self.assertRaises(RuntimeError):
                    robot.recover_observation_j7(dict(joints=self.start.tolist()))
                self.assertFalse(robot.command_in_progress)
                sdk.move_j.assert_called_once()
                sdk.set_joint_angle_vel_limits.assert_not_called()

    def test_no_progress_times_out_without_retry(self):
        robot,sdk=self.hardware_stub([97])
        clock=itertools.count(1,1)
        with patch('nero.robot_worker.time.monotonic',side_effect=lambda:next(clock)),\
             patch('nero.robot_worker.time.sleep'),self.assertRaises(TimeoutError):
            robot.recover_observation_j7(dict(joints=self.start.tolist()))
        sdk.move_j.assert_called_once()

    def test_other_axis_limits_excessive_j7_and_distance_still_rejected(self):
        for axis,value in [(6,100.1),(1,-100),(3,91)]:
            robot=Robot(self.c,mock=True,observation=True);robot.q=self.start.copy()
            robot.q[axis]=np.deg2rad(value)
            with tempfile.TemporaryDirectory() as folder,self.assertRaises(ValueError):
                robot.prepare_observation(Path(folder)/'observation.jsonl')
            self.assertFalse(robot.motion_started)


class SerialChecks(unittest.TestCase):
    def setUp(self):
        # MuJoCo test env need not install hardware dependencies.
        ports=SimpleNamespace(comports=MagicMock())
        tools=SimpleNamespace(list_ports=ports)
        modules=patch.dict(sys.modules,{'serial':SimpleNamespace(tools=tools),
                           'serial.tools':tools,'serial.tools.list_ports':ports})
        modules.start();self.addCleanup(modules.stop)

    def port(self,device='/dev/ttyUSB1',vid=0x1a86,pid=0x7523):
        return SimpleNamespace(device=device,vid=vid,pid=pid)

    def test_preferred_path_and_unique_adapter_fallback(self):
        with patch('serial.tools.list_ports.comports',return_value=[self.port()]):
            with patch('nero.serial_port.Path.exists',return_value=True):
                self.assertEqual(resolve_hand_port('/dev/serial/by-id/hand',True),'/dev/serial/by-id/hand')
            with patch('nero.serial_port.Path.exists',side_effect=[False,True]):
                self.assertEqual(resolve_hand_port('/missing',True),'/dev/ttyUSB1')

    def test_waits_for_late_enumeration(self):
        clock=itertools.count(1,.2)
        with patch('serial.tools.list_ports.comports',side_effect=[[],[self.port()]]),\
             patch('nero.serial_port.Path.exists',side_effect=[False,False,True]),\
             patch('nero.serial_port.time.monotonic',side_effect=lambda:next(clock)),\
             patch('nero.serial_port.time.sleep'):
            self.assertEqual(resolve_hand_port('/missing',True,5),'/dev/ttyUSB1')

    def test_multiple_unknown_and_missing_devices_are_not_guessed(self):
        for ports in ([self.port(),self.port('/dev/ttyUSB2')],[self.port(vid=0x8086)],[]):
            with self.subTest(ports=ports),patch('serial.tools.list_ports.comports',return_value=ports),\
                 patch('nero.serial_port.Path.exists',return_value=False):
                with self.assertRaises((RuntimeError,FileNotFoundError)):
                    resolve_hand_port('/missing',True)


if __name__=='__main__':
    unittest.main()
