"""Offline checks: diagnostics must work outside motion limits without commands."""
import io
import json
import math
from pathlib import Path
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from nero.config import load_config
from nero.diagnose import collect_report, diagnose, print_report


class DiagnosticChecks(unittest.TestCase):
    def setUp(self):
        self.config=load_config()
        self.sdk=MagicMock()
        self.sdk.get_joint_angles.side_effect=lambda:SimpleNamespace(
            msg=list(map(math.radians,[0,-24.8,0,82.24,0,0,97])),timestamp=time.time())
        self.sdk.get_arm_status.return_value=SimpleNamespace(msg='JOINT_BRAKE_NOT_RELEASED')
        self.sdk.get_joints_enable_status_list.return_value=[False]*7
        self.sdk.get_joint_limits_enabled.return_value=False
        self.sdk.get_config.return_value=dict(joint_limits={
            'joint%d'%i:list(map(math.radians,[-90,90])) for i in range(1,8)})
        self.sdk.get_joint_angle_vel_limits.side_effect=lambda i,**kw:SimpleNamespace(
            msg=SimpleNamespace(min_angle_limit=math.radians(-97),max_angle_limit=math.radians(97)),
            timestamp=time.time())
        self.arm=SimpleNamespace(robot=self.sdk,firmware='test firmware',callback_error=None)

    def test_raw_outside_limits_is_reported_without_motion_or_limit_writes(self):
        report=collect_report(self.arm,self.config)
        self.assertEqual(report['firmware'],'test firmware')
        self.assertAlmostEqual(report['final_feedback']['joints_deg'][1],-24.8)
        self.assertAlmostEqual(report['final_feedback']['joints_deg'][6],97)
        self.assertTrue(report['final_feedback']['fresh'])
        self.assertEqual(report['configured_limits_deg'][6],[-90,90])
        self.assertAlmostEqual(report['controller_limits'][6]['limits_deg'][1],97)
        self.assertAlmostEqual(report['model_limits_deg'][6][1],90,places=2)
        self.assertFalse(report['sdk_limits_enabled'])
        allowed={'get_joint_angles','get_arm_status','get_joints_enable_status_list',
                 'get_config','get_joint_limits_enabled','get_joint_angle_vel_limits'}
        self.assertLessEqual({entry[0] for entry in self.sdk.mock_calls},allowed)
        self.assertEqual(self.sdk.get_joint_angle_vel_limits.call_args_list,
                         [call(i,timeout=1.0,min_interval=1.0) for i in range(1,8)])
        json.dumps(report,allow_nan=False)
        with patch('sys.stdout',new_callable=io.StringIO) as output:
            print_report(report)
        self.assertIn('超出程序限位',output.getvalue())
        self.assertIn('J2',output.getvalue())

    def test_missing_invalid_and_unsupported_limits_remain_unavailable(self):
        good=self.sdk.get_joint_angle_vel_limits.side_effect
        def query(i,**kw):
            if i==1: return None
            if i==2: raise NotImplementedError('unsupported')
            if i==3: return SimpleNamespace(msg=SimpleNamespace(min_angle_limit=0,max_angle_limit=0))
            return good(i,**kw)
        self.sdk.get_joint_angle_vel_limits.side_effect=query
        report=collect_report(self.arm,self.config)
        self.assertTrue(all(e['limits_deg'] is None and 'error' in e for e in report['controller_limits'][:3]))
        self.assertIsNotNone(report['controller_limits'][6]['limits_deg'])

    def test_stale_feedback_is_labelled_and_does_not_imply_valid_current_pose(self):
        self.sdk.get_joint_angles.side_effect=lambda:SimpleNamespace(msg=[0]*7,timestamp=time.time()-10)
        with patch('nero.diagnose.time.monotonic',side_effect=[0,4]):
            report=collect_report(self.arm,self.config)
        self.assertFalse(report['initial_feedback']['fresh'])
        self.assertFalse(report['final_feedback']['fresh'])

    def test_driver_only_connects_reads_disconnects_and_cleans_up_on_error(self):
        driver=MagicMock(return_value=self.arm)
        self.arm.connect=MagicMock();self.arm.close=MagicMock()
        with patch.dict(sys.modules,{'arm_driver':SimpleNamespace(ArmDriver=driver)}):
            with patch('nero.diagnose.collect_report',return_value={'read_only':True}):
                self.assertEqual(diagnose(self.config),{'read_only':True})
            self.arm.connect.assert_called_once_with();self.arm.close.assert_called_once_with()
            with patch('nero.diagnose.collect_report',side_effect=RuntimeError('read failed')):
                with self.assertRaisesRegex(RuntimeError,'read failed'):
                    diagnose(self.config)
            self.assertEqual(self.arm.close.call_count,2)


if __name__=='__main__':
    unittest.main()
