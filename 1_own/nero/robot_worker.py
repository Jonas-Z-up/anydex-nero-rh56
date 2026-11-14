"""NERO/RH56F1 worker. Default CLI is read-only; --allow-motion enables RPC motion."""
import argparse
import contextlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from nero.config import DEFAULT_CONFIG, load_config, resolve_path
from nero.kinematics import fk
from nero.transforms import matrix_pose, pose_distance, pose_matrix, transform


def validate_joints(values, config):
    q = np.asarray(values,dtype=float)
    limits = np.deg2rad(config['arm']['joint_limits_deg'])
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError('Expected seven finite joint radians')
    outside=np.flatnonzero((q<limits[:,0])|(q>limits[:,1]))
    if len(outside):
        details='; '.join('J%d=%.2f° (configured %.2f..%.2f°)'%
                         (i+1,np.rad2deg(q[i]),*np.rad2deg(limits[i])) for i in outside)
        raise ValueError('Joint angles outside configured/model limits: '+details)
    return q


class Robot:
    def __init__(self,config,mock=False):
        self.config,self.mock = config,mock
        self.arm = self.hand = None
        self.q = np.deg2rad(config['arm']['observe_joints_deg'])
        self.angles = list(config['hand']['observe_controls'])
        self.stopped = False
        if mock:
            return
        sys.path.insert(0,str(resolve_path(config['sdk_path'])))
        sys.path.insert(0,str(resolve_path(config['driver_path'])))
        from arm_driver import ArmDriver
        from hand_driver import HandDriver
        a,h = config['arm'],config['hand']
        try:
            self.arm = ArmDriver(a['interface'],a['bitrate'])
            # This worker reads SDK feedback directly; keep the driver's callback
            # queue bounded instead of retaining every CAN sample for a long run.
            class Sink:
                def put(self,value):
                    pass
            self.arm._received = Sink()
            self.arm.connect()
            self.hand = HandDriver(h['port'],h['baudrate'],h['id'])
            self.hand.connect()
            deadline = time.monotonic()+3
            while True:
                try:
                    self.state(); break
                except RuntimeError:
                    if time.monotonic()>deadline:
                        raise
                    time.sleep(.05)
        except BaseException:
            self.close(); raise

    def state(self,require_enabled=False):
        if self.stopped:
            raise RuntimeError('Worker is stopped after an error; restart after inspection')
        if self.mock:
            return dict(joints=self.q.tolist(),T_base_flange=fk(self.q).tolist(),
                        timestamp=time.time(),enabled=[True]*7,mock=True)
        robot = self.arm.robot
        if self.arm.callback_error:
            raise RuntimeError(self.arm.callback_error)
        samples = [robot.get_joint_angles(),robot.get_flange_pose(),robot.get_arm_status()]
        now = time.time()
        if any(s is None or not 0<=now-s.timestamp<=self.config['arm']['feedback_max_age_s'] for s in samples):
            raise RuntimeError('Missing/stale NERO joint, flange or status feedback')
        joint,pose,status = samples
        if int(status.msg.arm_status)!=0 or status.msg.err_code!=0 or int(status.msg.motion_status)!=0:
            raise RuntimeError('NERO reports fault: '+str(status.msg))
        enabled = robot.get_joints_enable_status_list()
        if require_enabled and (len(enabled)!=7 or not all(enabled)):
            raise RuntimeError('NERO joints are not all enabled')
        q = validate_joints(list(joint.msg),self.config)
        flange = pose_matrix(list(pose.msg))
        distance,angle = pose_distance(flange,fk(q))
        a = self.config['arm']
        if distance>a['model_feedback_tolerance_m'] or np.rad2deg(angle)>a['model_feedback_tolerance_deg']:
            raise RuntimeError('SDK flange feedback disagrees with configured MDH model')
        return dict(joints=q.tolist(),T_base_flange=flange.tolist(),timestamp=now,
                    joint_timestamp=joint.timestamp,pose_timestamp=pose.timestamp,enabled=enabled,
                    firmware=self.arm.firmware,mock=False)

    def hand_state(self):
        if self.mock:
            return dict(angles=self.angles.copy(),forces=[0]*6,faults=[0]*6,timestamp=time.time())
        if self.hand.read_registers(1131,1)!=[0]:
            raise RuntimeError('RH56F1 emergency stop active')
        angles = self.hand.read_registers(1064,6)
        forces = self.hand.read_registers(1070,6)
        faults = self.hand.read_registers(1082,6)
        if any(faults) or any(v==65535 for v in angles):
            raise RuntimeError('RH56F1 fault/invalid angle feedback: '+str(faults))
        return dict(angles=angles,forces=[v if v<32768 else v-65536 for v in forces],
                    faults=faults,timestamp=time.time())

    def set_hand(self,controls,closing=False):
        h = self.config['hand']
        controls = list(controls)
        bounds = [(900,1740)]*4+[(1100,1350),(600,1800)]
        if len(controls)!=6 or any(not isinstance(v,int) or not lo<=v<=hi for v,(lo,hi) in zip(controls,bounds)):
            raise ValueError('Invalid hand controls (implicit clamping is forbidden)')
        self.hand_state()
        if self.mock:
            self.angles=controls; return self.hand_state()
        from runtime import clamp_command
        for address,values in [(1100,h['mode']),(1052,h['speeds']),(1046,h['forces']),(1040,controls)]:
            if clamp_command(address,values)!=values:
                raise ValueError('Invalid hand mode/speed/force/angle configuration')
            self.hand.write_registers(address,values)
        started = time.monotonic(); stable_since = None; previous = None
        while time.monotonic()-started<h['move_timeout_s']:
            self.state(require_enabled=True)
            feedback = self.hand_state()
            actual = np.asarray(feedback['angles'])
            stable = previous is not None and np.max(np.abs(actual-previous))<=3
            stable_since = (stable_since or time.monotonic()) if stable else None
            reached = np.max(np.abs(actual-np.asarray(controls)))<=h['angle_tolerance']
            # A blocked finger is expected during closing; this is NOT a success label.
            blocked = closing and stable_since is not None and time.monotonic()-stable_since>=.5
            if time.monotonic()-started>=h['close_hold_s'] and (reached or blocked):
                return feedback
            previous = actual; time.sleep(.05)
        raise TimeoutError('Hand did not reach target/stable closing contact')

    def move(self,target,linear_path=None):
        target = validate_joints(target,self.config)
        state = self.state(require_enabled=True)
        current = np.asarray(state['joints'])
        if linear_path is None and np.rad2deg(np.max(np.abs(target-current)))>self.config['arm']['max_joint_step_deg']:
            raise ValueError('Joint command exceeds maximum planned step')
        if self.mock:
            self.q = target.copy(); return self.state()
        if linear_path is None:
            self.arm.robot.move_j(target.tolist())
            path = np.asarray([current,target])
        else:
            path = np.asarray(linear_path,dtype=float)
            self.arm.robot.move_l(matrix_pose(fk(target)))
        deadline = time.monotonic()+self.config['arm']['motion_timeout_s']
        stable_since = None
        while time.monotonic()<deadline:
            state = self.state(require_enabled=True)
            q = np.asarray(state['joints'])
            # Firmware may choose a different redundant IK branch for move_l.
            if np.rad2deg(np.min(np.max(np.abs(path-q),axis=1)))>self.config['arm']['max_joint_step_deg']:
                raise RuntimeError('Actual motion departed from checked joint corridor')
            if linear_path is not None:
                points = np.asarray([fk(x)[:3,3] for x in path])
                actual = np.asarray(state['T_base_flange'])
                if (np.min(np.linalg.norm(points-actual[:3,3],axis=1))>.006 or
                    pose_distance(actual,fk(target))[1]>np.deg2rad(3)):
                    raise RuntimeError('Actual Cartesian approach departed from checked line')
            pos,angle = pose_distance(state['T_base_flange'],fk(target))
            reached = (np.rad2deg(np.max(np.abs(q-target)))<.3 and
                       pos<self.config['arm']['position_tolerance_m'] and
                       np.rad2deg(angle)<self.config['arm']['rotation_tolerance_deg'])
            stable_since = (stable_since or time.monotonic()) if reached else None
            if stable_since and time.monotonic()-stable_since>.12:
                return state
            time.sleep(.025)
        raise TimeoutError('NERO motion timeout')

    def execute(self,plan,journal):
        from nero.planning import validate_plan
        validate_plan(plan,self.config)
        initial = self.state()
        if np.rad2deg(np.max(np.abs(np.asarray(initial['joints'])-plan['start_joints'])))>self.config['arm']['joint_tolerance_deg']:
            raise RuntimeError('Arm moved since capture/planning; acquire a new trial')
        if np.max(np.abs(np.asarray(self.hand_state()['angles'])-plan['observe_controls']))>self.config['hand']['angle_tolerance']:
            raise RuntimeError('Hand changed since capture; restore observation pose and acquire a new trial')
        # Append and flush each stage before/after movement for failure recovery.
        with Path(journal).open('a',encoding='utf-8',buffering=1) as log:
            def event(stage,phase,feedback=None):
                log.write(json.dumps(dict(stage=stage,phase=phase,timestamp=time.time(),feedback=feedback),allow_nan=False)+'\n')
            if not self.mock:
                if not self.arm.robot.enable():
                    raise RuntimeError('NERO enable failed')
                self.arm.robot.set_speed_percent(self.config['arm']['speed_percent'])
            self.state(require_enabled=True)
            event('hand_prepare','start')
            for controls in plan['hand_prepare'][1:]:
                feedback=self.set_hand(controls)
                event('hand_prepare','sample',feedback)
            event('hand_prepare','done',self.hand_state())
            event('preopen','start'); event('preopen','done',self.set_hand(plan['controls']))
            for name,values in [('transit',plan['transit']),('approach',plan['approach']),
                                ('retract',plan['approach'][::-1]),('drop',plan['drop']),('return',plan['return'])]:
                event(name,'start')
                if name in ('approach','retract'):
                    feedback = self.move(values[-1],linear_path=values)
                else:
                    feedback = self.state()
                    for q in values[1:]:
                        feedback = self.move(q)
                event(name,'done',feedback)
                if name=='approach':
                    event('close','start'); event('close','done',self.set_hand(self.config['hand']['close_controls'],closing=True))
                if name=='drop':
                    event('release','start'); event('release','done',self.set_hand(plan['pregrasp_controls']))
            event('hand_restore','start')
            for controls in plan['hand_restore'][1:]:
                feedback=self.set_hand(controls)
                event('hand_restore','sample',feedback)
            event('hand_restore','done',self.hand_state())
            return dict(completed=True,mock=self.mock,final_state=self.state(),final_hand=self.hand_state())

    def stop(self):
        if self.stopped:
            return
        if not self.mock:
            if self.arm and self.arm.robot:
                try:
                    self.arm.robot.electronic_emergency_stop()
                except Exception as exc:
                    print('Arm stop failed: '+str(exc),file=sys.stderr)
            if self.hand:
                try:
                    self.hand.write_registers(1003,[1])
                except Exception as exc:
                    print('Hand pause failed: '+str(exc),file=sys.stderr)
        self.stopped=True

    def close(self):
        if self.hand:
            self.hand.close()
        if self.arm:
            self.arm.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stdio',action='store_true')
    parser.add_argument('--allow-motion',action='store_true')
    parser.add_argument('--mock',action='store_true')
    parser.add_argument('--teach-drop-current',action='store_true',help='Read current joints into config; sends no motion')
    args = parser.parse_args()
    def interrupted(signum,frame):
        raise KeyboardInterrupt('Signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGHUP,interrupted)
    robot = None
    protocol_out = sys.stdout
    try:
        # Some SDK versions print diagnostics to stdout; reserve stdout for JSON RPC.
        with contextlib.redirect_stdout(sys.stderr):
            config = load_config(args.config)
            robot = Robot(config,args.mock)
            if not args.stdio:
                state = robot.state()
                if args.teach_drop_current:
                    if args.mock:
                        raise ValueError('Cannot teach a real drop pose using mock feedback')
                    config['arm']['drop_joints_deg']=np.rad2deg(state['joints']).tolist()
                    args.config.write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
                print(json.dumps(state,indent=2),file=protocol_out)
                return
            for line in sys.stdin:
                request = {}
                try:
                    request = json.loads(line)
                    operation,p = request['operation'],request.get('parameters',{})
                    if operation=='close':
                        result = dict(closed=True)
                    elif operation=='status':
                        result = robot.state()
                        result['hand']=robot.hand_state()
                    elif operation=='execute' and args.allow_motion:
                        result = robot.execute(p['plan'],p['journal'])
                    elif operation=='stop':
                        robot.stop(); result=dict(stopped=True)
                    else:
                        raise ValueError('Unsupported/unauthorized operation: '+operation)
                    response = dict(id=request['id'],ok=True,result=result)
                except BaseException as exc:
                    if args.allow_motion:
                        robot.stop()
                    else:
                        robot.stopped=True
                    response = dict(id=request.get('id'),ok=False,error=type(exc).__name__+': '+str(exc))
                print(json.dumps(response,allow_nan=False),file=protocol_out,flush=True)
                if request.get('operation')=='close' or robot.stopped:
                    break
    except BaseException as exc:
        if robot and args.allow_motion and isinstance(exc,KeyboardInterrupt):
            robot.stop()
        print('Robot worker failed: '+str(exc),file=sys.stderr)
        raise SystemExit(1)
    finally:
        if robot:
            robot.close()


if __name__=='__main__':
    main()
