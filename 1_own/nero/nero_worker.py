"""NERO arm and RH56F1 hand: thin wrappers over the official interfaces.

Follows example/move2observe.py:
- startup joint angles are never validated, so an out-of-limit pose can still
  move back to the observation preset;
- commanded targets go through the SDK joint-limit clamp;
- JOINT_BRAKE_NOT_RELEASED (0x06) is an enable transient, not a fault;
- arrival means fresh feedback with the controller reporting the target
  reached, confirmed over several distinct samples.
"""
import math
import sys
import time

import numpy as np

from .config import resolve_path
from .serial_port import resolve_hand_port
from .transforms import pose_distance, pose_matrix


class NoSolution(RuntimeError):
    """The controller rejected a target it could not solve for."""


class Arm:
    def __init__(self, config):
        self.config = config
        self.robot = None
        self.firmware = None

    # ---------------------------------------------------------------- connect
    def connect(self):
        if self.config.get('sdk_path'):
            sys.path.insert(0, str(resolve_path(self.config['sdk_path'])))
        from pyAgxArm import (AgxArmFactory, create_agx_arm_config,
                              resolve_firmware_profile)
        a = self.config['arm']
        base = dict(robot='nero', interface='socketcan',
                    channel=a['interface'], bitrate=a['bitrate'])
        robot = AgxArmFactory.create_arm(create_agx_arm_config(**base))
        robot.connect()
        try:
            # Each call sends one query; retrying beats waiting longer.
            info = None
            for _ in range(3):
                info = robot.get_firmware(timeout=5.0)
                if info:
                    break
                error = robot.get_comm_error()
                if error:
                    raise RuntimeError('CAN 通信异常：%s' % error)
            if not info:
                raise TimeoutError(
                    '三次查询均未收到固件回复；请检查机械臂电源、CAN 接线及 1 Mbps 配置')
            self.firmware = info['software_version']
            profile = resolve_firmware_profile('nero', self.firmware)
            if profile != 'default':
                robot.disconnect()
                robot = AgxArmFactory.create_arm(
                    create_agx_arm_config(**base, firmeware_version=profile))
                robot.connect()
        except BaseException:
            robot.disconnect()
            raise
        self.robot = robot
        # Feedback streams start only after the socket opens; the first frames
        # arrive within about one CAN cycle.
        deadline = time.monotonic() + 5.0
        while robot.get_joint_angles() is None or robot.get_flange_pose() is None:
            if time.monotonic() >= deadline:
                robot.disconnect()
                self.robot = None
                raise TimeoutError('连接后未收到关节/法兰反馈')
            time.sleep(0.05)
        return self.firmware

    # ------------------------------------------------------------------ state
    def state(self):
        """One feedback snapshot; the SDK reuses its cache objects, so copy now."""
        robot = self.robot
        if robot is None:
            raise RuntimeError('机械臂未连接')
        error = robot.get_comm_error()
        if error:
            raise RuntimeError('CAN 通信异常：%s' % error)
        joints = robot.get_joint_angles()
        pose = robot.get_flange_pose()
        status = robot.get_arm_status()
        now = time.time()
        max_age = self.config['arm']['feedback_max_age_s']
        for name, sample in (('关节', joints), ('法兰', pose), ('状态', status)):
            if sample is None:
                raise RuntimeError('缺少%s反馈' % name)
            if not 0 <= now - sample.timestamp <= max_age:
                raise RuntimeError('%s反馈过期 %.3fs' % (name, now - sample.timestamp))
        return dict(joints=[float(v) for v in joints.msg],
                    T_base_flange=pose_matrix([float(v) for v in pose.msg]).tolist(),
                    enabled=list(robot.get_joints_enable_status_list()),
                    arm_status=int(status.msg.arm_status),
                    err_code=int(status.msg.err_code),
                    motion_status=int(status.msg.motion_status),
                    joint_stamp=joints.timestamp,
                    pose_stamp=pose.timestamp,
                    status_stamp=status.timestamp)

    def _fault(self, state):
        """Real faults only; 0x06 is a brake-release transient."""
        if state['err_code']:
            return 'err_code=%d' % state['err_code']
        allowed = (self.robot.ARM_STATUS.ArmStatus.NORMAL.value,
                   self.robot.ARM_STATUS.ArmStatus.JOINT_BRAKE_NOT_RELEASED.value)
        if state['arm_status'] not in allowed:
            return 'arm_status=%s' % self.robot.ARM_STATUS.ArmStatus(state['arm_status'])
        return None

    def _no_solution(self, state):
        """The controller failed to plan the last target (0x02).

        This is a planning failure, not a hardware fault: it usually means the
        commanded pose sits where the controller's own IK gives up, so the arm
        holds position and waits for a new target.
        """
        return state['arm_status'] == self.robot.ARM_STATUS.ArmStatus.NO_SOLUTION.value

    # ----------------------------------------------------------------- enable
    def enable(self):
        """Enable and wait until the brakes have released."""
        normal = self.robot.ARM_STATUS.ArmStatus.NORMAL.value
        deadline = time.monotonic() + 10.0
        while not self.robot.enable():
            if time.monotonic() >= deadline:
                raise TimeoutError('NERO 使能超时，未发送目标')
            time.sleep(0.05)
        # enable() only confirms the motor bits; brake release lags behind.
        deadline = time.monotonic() + 10.0
        while True:
            state = self.state()
            fault = self._fault(state)
            if fault:
                raise RuntimeError('NERO 状态异常：' + fault)
            if state['arm_status'] == normal:
                return state
            if time.monotonic() >= deadline:
                raise TimeoutError('使能后 10 秒内抱闸未释放，未发送目标')
            time.sleep(0.05)

    def disable(self):
        deadline = time.monotonic() + 5.0
        while not self.robot.disable():
            if time.monotonic() >= deadline:
                raise TimeoutError('泄力超时，关节可能仍在使能状态')
            time.sleep(0.05)

    # ----------------------------------------------------------------- motion
    def move_j(self, joints, timeout=None):
        target = [float(v) for v in joints]
        if len(target) != 7 or not np.isfinite(target).all():
            raise ValueError('需要 7 个有限关节角（弧度）')
        self.robot.set_joint_limits_enabled(True)
        self.robot.move_j(target)
        tolerance = math.radians(self.config['arm']['joint_tolerance_deg'])
        deadline = time.monotonic() + self._timeout(timeout)
        stable, seen = 0, None
        while time.monotonic() < deadline:
            state = self.state()
            fault = self._fault(state)
            if fault:
                raise RuntimeError('机械臂异常：' + fault)
            if self._no_solution(state):
                raise NoSolution('控制器无法求解目标关节角（NO_SOLUTION 0x02）；目标关节角可能过于贴近限位')
            if state['joint_stamp'] != seen:
                seen = state['joint_stamp']
                error = max(abs(q - t) for q, t in zip(state['joints'], target))
                settled = error <= tolerance and state['motion_status'] == 0
                stable = stable + 1 if settled else 0
                if stable >= 3:
                    return state
            time.sleep(0.05)
        raise TimeoutError('%.0f 秒内未到达目标关节角' % self._timeout(timeout))

    def move_l(self, pose, timeout=None):
        target = [float(v) for v in pose]
        if len(target) != 6 or not np.isfinite(target).all():
            raise ValueError('需要 [x, y, z, roll, pitch, yaw]')
        # The SDK clamps pitch to +-pi/2 without raising; reject rather than
        # silently commanding a different orientation.
        if abs(target[4]) > math.pi / 2 + 1e-6:
            raise ValueError(
                'move_l 的 pitch=%.2f° 超出 ±90°，SDK 会静默裁剪为目标外姿态；请改用 move_j'
                % math.degrees(target[4]))
        self.robot.set_joint_limits_enabled(True)
        self.robot.move_l(target)
        goal = pose_matrix(target)
        a = self.config['arm']
        deadline = time.monotonic() + self._timeout(timeout)
        stable, seen = 0, None
        while time.monotonic() < deadline:
            state = self.state()
            fault = self._fault(state)
            if fault:
                raise RuntimeError('机械臂异常：' + fault)
            if self._no_solution(state):
                raise NoSolution(
                    '控制器无法求解目标位姿（NO_SOLUTION 0x02）；'
                    '该位姿往往贴近关节限位，改用 move_j 或换抓取点')
            if state['pose_stamp'] != seen:
                seen = state['pose_stamp']
                position, angle = pose_distance(state['T_base_flange'], goal)
                settled = (state['motion_status'] == 0
                           and position < a['position_tolerance_m']
                           and math.degrees(angle) < a['rotation_tolerance_deg'])
                stable = stable + 1 if settled else 0
                if stable >= 3:
                    return state
            time.sleep(0.05)
        raise TimeoutError('%.0f 秒内未到达目标位姿' % self._timeout(timeout))

    def _timeout(self, timeout):
        return self.config['arm']['motion_timeout_s'] if timeout is None else timeout

    def set_speed_percent(self, percent):
        self.robot.set_speed_percent(percent)

    def emergency_stop(self):
        """Damped stop; the arm decelerates instead of dropping, then holds.

        The controller stays in the stopped state until reset() is called.
        """
        self.robot.electronic_emergency_stop()

    def reset(self):
        """Leave the emergency-stop state. Only valid after emergency_stop()."""
        self.robot.reset()

    def close(self):
        if self.robot is not None:
            try:
                self.robot.disconnect()
            finally:
                self.robot = None


class Hand:
    def __init__(self, config):
        self.config = config
        self.driver = None

    def connect(self):
        h = self.config['hand']
        sys.path.insert(0, str(resolve_path(self.config['driver_path'])))
        from hand_driver import HandDriver
        port = resolve_hand_port(h['port'], h.get('auto_detect_port', False),
                                 h.get('port_wait_s', 0))
        self.driver = HandDriver(port, h['baudrate'], h['id'])
        self.driver.connect()
        return port

    def state(self):
        if self.driver.read_registers(1131, 1) != [0]:
            raise RuntimeError('RH56F1 急停生效（寄存器 1131）；请确认现场安全后手动解除')
        angles = self.driver.read_registers(1064, 6)
        faults = self.driver.read_registers(1082, 6)
        if any(faults) or any(v == 65535 for v in angles):
            raise RuntimeError('RH56F1 故障或角度反馈无效：%s' % faults)
        return dict(angles=angles, faults=faults, timestamp=time.time())

    def set(self, controls, timeout=None):
        """Write mode/speed/force/angle, then wait for the pose or a stall."""
        h = self.config['hand']
        target = [int(v) for v in controls]
        if len(target) != 6:
            raise ValueError('需要 6 个手部角度')
        for address, values in ((1100, h['mode']), (1052, h['speeds']),
                                (1046, h['forces']), (1040, target)):
            self.driver.write_registers(address, values)
        deadline = time.monotonic() + (h['move_timeout_s'] if timeout is None else timeout)
        tolerance, previous, stable_since = h['angle_tolerance'], None, None
        while time.monotonic() < deadline:
            angles = self.state()['angles']
            reached = max(abs(a - t) for a, t in zip(angles, target)) <= tolerance
            # Fingers stall on contact instead of reaching the target; that is
            # a normal outcome when closing on an object.
            still = previous is not None and max(
                abs(a - b) for a, b in zip(angles, previous)) <= 3
            stable_since = (stable_since or time.monotonic()) if still else None
            if reached or (stable_since and time.monotonic() - stable_since >= 0.5):
                return self.state()
            previous = angles
            time.sleep(0.05)
        raise TimeoutError('手型未在超时内到位或稳定接触')

    def close(self):
        if self.driver is not None:
            try:
                self.driver.close()
            finally:
                self.driver = None
