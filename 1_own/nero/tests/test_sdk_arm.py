"""Connection retries and cleanup without opening CAN or enabling hardware."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from nero.sdk_arm import SDKArm, driver_feedback


class SDKConnectionChecks(unittest.TestCase):
    def setUp(self):
        self.probe=MagicMock();self.arm=MagicMock()
        self.probe.get_comm_error.return_value=None
        self.probe.get_firmware.side_effect=[None,{'software_version':'1.21'}]
        self.factory=MagicMock()
        self.factory.create_arm.side_effect=[self.probe,self.arm]
        self.config=MagicMock(side_effect=lambda **values:values)
        self.profile=MagicMock(return_value='v121')
        module=SimpleNamespace(AgxArmFactory=self.factory,ArmModel=SimpleNamespace(NERO='nero'),
                               create_agx_arm_config=self.config,resolve_firmware_profile=self.profile)
        modules=patch.dict(sys.modules,{'pyAgxArm':module})
        modules.start();self.addCleanup(modules.stop)
        sleep=patch('nero.sdk_arm.time.sleep')
        self.sleep=sleep.start();self.addCleanup(sleep.stop)

    def test_missed_reply_retries_then_uses_official_profile_without_callbacks(self):
        connection=SDKArm('can2',1000000);connection.connect()
        self.assertEqual(connection.firmware,'1.21')
        self.assertIs(connection.robot,self.arm)
        self.assertEqual(self.probe.get_firmware.call_count,2)
        self.probe.disconnect.assert_called_once()
        self.sleep.assert_called_once_with(1.0)
        configs=[c.kwargs for c in self.config.call_args_list]
        self.assertEqual([c['firmeware_version'] for c in configs],['default','v121'])
        self.assertTrue(all(c['channel']=='can2' and c['interface']=='socketcan' for c in configs))
        self.assertEqual([c[0] for c in self.arm.mock_calls],['connect'])
        connection.close();connection.close()
        self.arm.disconnect.assert_called_once()

    def test_missing_firmware_stops_after_three_attempts_and_disconnects(self):
        self.probe.get_firmware.side_effect=None;self.probe.get_firmware.return_value=None
        connection=SDKArm()
        with self.assertRaisesRegex(RuntimeError,'3次'):connection.connect()
        self.assertEqual(self.probe.get_firmware.call_count,3)
        self.assertIsNone(connection.robot)
        self.probe.disconnect.assert_called_once();self.profile.assert_not_called()
        self.assertEqual(self.factory.create_arm.call_count,1)

    def test_profile_connect_failure_disconnects_failed_instance(self):
        self.arm.connect.side_effect=OSError('CAN disconnected')
        connection=SDKArm()
        with self.assertRaisesRegex(OSError,'CAN disconnected'):connection.connect()
        self.probe.disconnect.assert_called_once();self.arm.disconnect.assert_called_once()
        self.assertIsNone(connection.robot)

    def test_communication_fault_does_not_retry_or_enable(self):
        self.probe.get_comm_error.return_value='receive thread failed'
        connection=SDKArm()
        with self.assertRaisesRegex(RuntimeError,'receive thread failed'):connection.connect()
        self.probe.get_firmware.assert_called_once()
        self.probe.disconnect.assert_called_once();self.probe.enable.assert_not_called()


class DriverFaultFeedbackChecks(unittest.TestCase):
    def test_cached_fault_bits_are_recorded_without_sending_commands(self):
        flags=SimpleNamespace(voltage_too_low=True,motor_overheating=False,
                              driver_overcurrent=False,driver_overheating=False,
                              collision_status=False,driver_error_status=False,
                              driver_enable_status=False,stall_status=False)
        sample=SimpleNamespace(timestamp=100,msg=SimpleNamespace(vol=20.5,foc_status=flags))
        robot=MagicMock();robot.get_driver_states.side_effect=[sample]+[None]*6
        with patch('nero.sdk_arm.time.time',return_value=100.1):
            entries=driver_feedback(robot)
        self.assertTrue(entries[0]['flags']['voltage_too_low'])
        self.assertEqual(entries[0]['voltage'],20.5)
        self.assertAlmostEqual(entries[0]['age_s'],.1)
        self.assertTrue(entries[1]['missing'])
        self.assertEqual([c[0] for c in robot.mock_calls],['get_driver_states']*7)

    def test_missing_driver_api_cannot_mask_original_fault(self):
        entries=driver_feedback(SimpleNamespace())
        self.assertEqual(len(entries),7)
        self.assertTrue(all('read_error' in entry for entry in entries))


if __name__=='__main__':
    unittest.main()
