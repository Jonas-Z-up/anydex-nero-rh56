"""Official pyAgxArm connection, without the GUI recorder's CAN callbacks."""
import time


def driver_feedback(robot):
    """Read cached official driver fault bits once; sends no CAN commands."""
    entries=[]
    flags=('voltage_too_low','motor_overheating','driver_overcurrent',
           'driver_overheating','collision_status','driver_error_status',
           'driver_enable_status','stall_status')
    for joint in range(1,8):
        entry=dict(joint=joint)
        try:
            sample=robot.get_driver_states(joint)
            if sample is None:
                entry['missing']=True
            else:
                entry.update(timestamp=sample.timestamp,age_s=time.time()-sample.timestamp,
                             voltage=sample.msg.vol,
                             flags={key:bool(getattr(sample.msg.foc_status,key)) for key in flags})
        except Exception as exc:
            entry['read_error']=str(exc)
        entries.append(entry)
    return entries


class SDKArm:
    def __init__(self, interface='can0', bitrate=1000000):
        self.interface, self.bitrate = interface, bitrate
        self.robot = None
        self.firmware = 'unknown'

    @property
    def callback_error(self):
        return self.robot.get_comm_error() if self.robot is not None else None

    def connect(self):
        from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config, resolve_firmware_profile

        def create(profile):
            config = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=profile,
                                          interface='socketcan', channel=self.interface,
                                          bitrate=self.bitrate)
            self.robot = AgxArmFactory.create_arm(config)
            self.robot.connect()

        try:
            create('default')
            # A missed startup reply should not select an unverified profile.
            info = None
            for attempt in range(3):
                info = self.robot.get_firmware(timeout=1.0, min_interval=1.0)
                if info and info.get('software_version'):
                    break
                if self.callback_error:
                    raise RuntimeError(str(self.callback_error))
                if attempt < 2:
                    time.sleep(1.0)
            if not info or not info.get('software_version'):
                raise RuntimeError('NERO 固件查询超时（已尝试3次）；请检查 CAN 通信')
            self.firmware = info['software_version']
            profile = resolve_firmware_profile(ArmModel.NERO, self.firmware)
            if profile != 'default':
                self.close()
                create(profile)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.robot is not None:
            try:
                self.robot.disconnect()
            finally:
                self.robot = None
