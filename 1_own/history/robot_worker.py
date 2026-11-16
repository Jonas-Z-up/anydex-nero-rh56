"""NERO/RH56F1 worker with separate observation and grasp motion permissions."""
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
from nero.kinematics import cartesian_joint_path, fk, interpolate_joints
from nero.planning import feedback_limits_deg, hand_control_path, require_observation_start, require_observation_state
from nero.serial_port import resolve_hand_port
from nero.sdk_arm import SDKArm
from nero.transforms import matrix_pose, pose_distance, pose_matrix, transform


class EnableNotReady(RuntimeError):
    """No reported fault, but enable/brake-release feedback is not ready yet."""


class MotionNotReady(RuntimeError):
    """Normal controller status, but the target has not settled yet."""


class FeedbackNotReady(RuntimeError):
    """SDK feedback is missing or expired; never usable for motion."""


class PreMotionCheckFailed(ValueError):
    """A reference path was rejected before sending its arm target."""


class MotionTimeout(TimeoutError):
    def __init__(self,diagnostics,idle_confirmed=False):
        self.diagnostics,self.idle_confirmed=diagnostics,idle_confirmed
        super().__init__('NERO motion timeout: '+json.dumps(diagnostics,allow_nan=False))


def newer_feedback(state,sent_at,previous):
    stamps=tuple(state.get(key,0) for key in ('joint_timestamp','pose_timestamp','status_timestamp'))
    return stamps if all(value>max(sent_at,old) for value,old in zip(stamps,previous)) else None


def validate_joints(values, config,allow_j7_recovery=False):
    q = np.asarray(values,dtype=float)
    limits = np.deg2rad(feedback_limits_deg(config,allow_j7_recovery))
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError('Expected seven finite joint radians')
    outside=np.flatnonzero((q<limits[:,0])|(q>limits[:,1]))
    if len(outside):
        details='; '.join('J%d=%.2f° (configured %.2f..%.2f°)'%
                         (i+1,np.rad2deg(q[i]),*np.rad2deg(limits[i])) for i in outside)
        raise ValueError('Joint angles outside configured/model limits: '+details)
    return q


class Robot:
    def __init__(self,config,mock=False,observation=False):
        self.config,self.mock = config,mock
        self.arm = self.hand = None
        self.q = np.deg2rad(config['arm']['observe_joints_deg'])
        self.angles = list(config['hand']['observe_controls'])
        self.stopped = False
        self.motion_started = False
        self.observation_recovery = observation
        self.command_in_progress = False
        self.execution_check = self.motion_event = None
        self.active_stage = 'observation'
        if mock:
            return
        # null means use the SDK installed in hardware_python, as the GUI does.
        if config.get('sdk_path'):
            sys.path.insert(0,str(resolve_path(config['sdk_path'])))
        sys.path.insert(0,str(resolve_path(config['driver_path'])))
        from hand_driver import HandDriver
        a,h = config['arm'],config['hand']
        try:
            port=resolve_hand_port(h['port'],h.get('auto_detect_port',False),h.get('port_wait_s',0))
            print('RH56F1 串口：%s'%port,file=sys.stderr,flush=True)
            self.arm = SDKArm(a['interface'],a['bitrate'])
            self.arm.connect()
            self.hand = HandDriver(port,h['baudrate'],h['id'])
            self.hand.connect()
            deadline = time.monotonic()+5
            while True:
                try:
                    self.state(); break
                except FeedbackNotReady:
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
                        timestamp=time.time(),enabled=[True]*7,motion_status=0,mock=True)
        robot = self.arm.robot
        if self.arm.callback_error:
            raise RuntimeError(self.arm.callback_error)
        samples = [robot.get_joint_angles(),robot.get_flange_pose(),robot.get_arm_status()]
        now = time.time()
        invalid=[]
        for name,sample in zip(('joint','flange','status'),samples):
            if sample is None:
                invalid.append(name+'=missing')
            elif not 0<=now-sample.timestamp<=self.config['arm']['feedback_max_age_s']:
                invalid.append('%s=age %.3fs'%(name,now-sample.timestamp))
        if invalid:
            raise FeedbackNotReady('Missing/stale NERO joint, flange or status feedback: '+
                                   ', '.join(invalid)+' (max age %.3fs)'%self.config['arm']['feedback_max_age_s'])
        joint,pose,status = samples
        arm_status=int(status.msg.arm_status)
        enabled = robot.get_joints_enable_status_list()
        motion_status=int(status.msg.motion_status)
        moving_normally=motion_status==1 and self.command_in_progress
        if status.msg.err_code!=0 or motion_status not in (0,1):
            raise RuntimeError('NERO reports fault: '+str(status.msg))
        if arm_status==0x06:
            # Disabled startup is readable so the near-start check can run BEFORE
            # enable. Never accept this state as readiness to move or stay enabled.
            startup_disabled=(not self.motion_started and not require_enabled and
                              len(enabled)==7 and not all(enabled))
            if not startup_disabled:
                raise EnableNotReady('NERO 关节抱闸尚未释放（0x06），禁止运动：'+str(status.msg))
        elif arm_status!=0:
            raise RuntimeError('NERO reports fault: '+str(status.msg))
        if require_enabled and (len(enabled)!=7 or not all(enabled)):
            raise EnableNotReady('NERO joints are not all enabled')
        q = validate_joints(list(joint.msg),self.config,self.observation_recovery)
        flange = pose_matrix(list(pose.msg))
        if motion_status==1 and not moving_normally:
            raise MotionNotReady('NERO 尚未到达目标；等待稳定反馈（motion_status=1）')
        return dict(joints=q.tolist(),T_base_flange=flange.tolist(),timestamp=now,
                    joint_timestamp=joint.timestamp,pose_timestamp=pose.timestamp,status_timestamp=status.timestamp,enabled=enabled,
                    arm_status=arm_status,motion_status=motion_status,enable_pending=(arm_status==0x06),
                    firmware=self.arm.firmware,mock=False)

    def enable_and_wait(self):
        """Only proceed on normal, fully enabled feedback, not SDK return alone."""
        if not self.mock:
            try:
                current=self.state(require_enabled=True)
            except EnableNotReady:
                pass
            except MotionNotReady:
                return self.wait_for_idle()
            else:
                print('NERO 已全部使能且状态正常，跳过重复使能。',file=sys.stderr,flush=True)
                return current
            # Older SDK drivers return False immediately after sending enable;
            # newer ones wait for motor bits, which can precede status 0x06->0.
            self.arm.robot.enable()
        deadline=time.monotonic()+3
        while True:
            try:
                return self.state(require_enabled=True)
            except MotionNotReady:
                return self.wait_for_idle()
            except EnableNotReady as exc:
                if time.monotonic()>=deadline:
                    raise TimeoutError('NERO 使能/抱闸释放未就绪，停止流程；请检查设备状态：'+str(exc)) from exc
                time.sleep(.05)

    def wait_for_idle(self):
        """Wait for a normal settled arm before hand commands; faults still raise."""
        if self.mock:
            return self.state(require_enabled=True)
        deadline=time.monotonic()+self.config['arm']['motion_timeout_s']
        after=time.time();previous=(after,)*3
        stable_since=None;anchor=None
        while time.monotonic()<deadline:
            try:
                state=self.state(require_enabled=True)
            except MotionNotReady:
                stable_since=None;anchor=None
            else:
                updated=newer_feedback(state,after,previous)
                if updated is None:
                    time.sleep(.025);continue
                previous=updated
                q=np.asarray(state['joints'])
                if anchor is None or np.max(np.abs(q-anchor))>np.deg2rad(.1):
                    stable_since=time.monotonic();anchor=q.copy()
                if time.monotonic()-stable_since>=max(.3,self.config['arm']['settle_s']):
                    return state
            time.sleep(.025)
        raise TimeoutError('NERO 未在超时内稳定到位；停止后续手型调整和采图')

    def hand_state(self):
        if self.mock:
            return dict(angles=self.angles.copy(),forces=[0]*6,faults=[0]*6,timestamp=time.time())
        if self.hand.read_registers(1131,1)!=[0]:
            raise RuntimeError('RH56F1 emergency stop active (register 1131); '
                               '请确认现场安全后在手部控制界面解除急停，重启采集不会自动解除')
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

    def check_execution_path(self,stage,path,before_command=False,feedback=None):
        if self.execution_check is None:
            return
        try:
            return self.execution_check(stage,path)
        except ValueError as exc:
            if self.motion_event:
                self.motion_event('path_rejected',dict(stage=stage,
                    context='before_command' if before_command else 'measured_feedback',
                    error=str(exc),details=getattr(exc,'details',None),feedback=feedback))
            if before_command:
                raise PreMotionCheckFailed(str(exc)) from exc
            raise

    def move(self,target,linear_path=None,joint_path=None):
        target = validate_joints(target,self.config)
        state = self.state(require_enabled=True)
        current = np.asarray(state['joints'])
        if linear_path is not None and joint_path is not None:
            raise ValueError('Specify only one motion path')
        if joint_path is not None:
            path=np.asarray(joint_path,dtype=float)
            if path.ndim!=2 or path.shape[1]!=7 or len(path)<2:
                raise ValueError('Expected a sampled joint segment')
            for q in path:
                validate_joints(q,self.config)
            # These are collision-screening samples, not an SDK trajectory.
            # Do not silently shortcut a path containing corners.
            if (not np.allclose(path,np.linspace(path[0],target,len(path)),atol=1e-7) or
                np.rad2deg(np.max(np.abs(path[0]-current)))>self.config['arm']['joint_tolerance_deg']):
                raise ValueError('Continuous move_j does not match the checked joint segment')
            if np.rad2deg(np.max(np.abs(np.diff(path,axis=0))))>self.config['arm']['max_joint_step_deg']+1e-6:
                raise ValueError('Continuous joint path has unchecked sampling gaps')
        elif linear_path is None and np.rad2deg(np.max(np.abs(target-current)))>self.config['arm']['max_joint_step_deg']:
            raise ValueError('Joint command exceeds maximum planned step')
        self.check_execution_path(self.active_stage,joint_path if joint_path is not None else
                                  linear_path if linear_path is not None else [current,target],
                                  before_command=True,feedback=state)
        if self.mock:
            self.q = target.copy(); return self.state()
        self.command_in_progress=True
        try:
            return self._move_and_wait(target,linear_path)
        finally:
            self.command_in_progress=False

    def _move_and_wait(self,target,linear_path):
        if linear_path is None:
            self.arm.robot.move_j(target.tolist())
        else:
            self.arm.robot.move_l(matrix_pose(fk(target)))
        sent_at=time.time()
        if self.motion_event:
            self.motion_event('command_sent',dict(mode='moveL' if linear_path is not None else 'moveJ',
                                                  target_joints=target.tolist(),sent_at=sent_at))
        previous=(sent_at,)*3
        deadline = time.monotonic()+self.config['arm']['motion_timeout_s']
        stable_since = idle_since = None
        idle_anchor=None;last_check=-float('inf');diagnostics={}
        goal=fk(target)
        started=time.monotonic()
        while time.monotonic()<deadline:
            state = self.state(require_enabled=True)
            q = np.asarray(state['joints'])
            # move_j/move_l leave trajectory generation to the controller.
            # A local affine/IK sample sequence is not its commanded trajectory.
            pos,angle = pose_distance(state['T_base_flange'],goal)
            joint_error=np.rad2deg(np.max(np.abs(q-target)))
            reached = (state.get('motion_status',0)==0 and (linear_path is not None or joint_error<.3) and
                       pos<self.config['arm']['position_tolerance_m'] and
                       np.rad2deg(angle)<self.config['arm']['rotation_tolerance_deg'])
            if not reached:
                stable_since=None
            updated=newer_feedback(state,sent_at,previous)
            if updated is None:
                time.sleep(.025);continue
            previous=updated
            now=time.monotonic()
            if state.get('motion_status',0)!=0:
                idle_since=idle_anchor=None
            elif idle_anchor is None or np.rad2deg(np.max(np.abs(q-idle_anchor)))>.1:
                idle_since=now;idle_anchor=q.copy()
            if self.execution_check and now-last_check>=.1:
                self.check_execution_path(self.active_stage,[q],feedback=state)
                last_check=now
            diagnostics=dict(mode='moveL' if linear_path is not None else 'moveJ',elapsed_s=now-started,
                             position_error_mm=pos*1000,rotation_error_deg=float(np.rad2deg(angle)),
                             joint_errors_deg=np.rad2deg(q-target).tolist(),
                             motion_status=state.get('motion_status'),enabled=state.get('enabled'),
                             joints=q.tolist(),T_base_flange=state['T_base_flange'],
                             feedback_timestamps=list(updated))
            stable_since = (stable_since or time.monotonic()) if reached else None
            if (stable_since is not None and idle_since is not None and
                time.monotonic()-max(stable_since,idle_since)>=max(.3,self.config['arm']['settle_s'])):
                return state
            time.sleep(.025)
        if self.motion_event:
            self.motion_event('motion_timeout',diagnostics)
        idle_confirmed=(idle_since is not None and time.monotonic()-idle_since>=max(.3,self.config['arm']['settle_s'])
                        and time.time()-min(previous)<=self.config['arm']['feedback_max_age_s'])
        raise MotionTimeout(diagnostics,idle_confirmed)

    def recover_observation_j7(self,current):
        """One inward-only command with a legal target; never widen command limits."""
        q=np.asarray(current['joints'],dtype=float)
        limits=np.deg2rad(self.config['arm']['joint_limits_deg'])
        if limits[6,0]<=q[6]<=limits[6,1]:
            self.observation_recovery=False
            return current
        if not self.observation_recovery:
            raise ValueError('J7 recovery requires observation permission')
        require_observation_start(current,self.config,allow_j7_recovery=True)
        target=q.copy()
        target[6]=np.deg2rad(self.config['arm']['observe_joints_deg'][6])
        # Leave one degree of room if an alternative observation preset is at a limit.
        target[6]=np.clip(target[6],limits[6,0]+np.deg2rad(1),limits[6,1]-np.deg2rad(1))
        validate_joints(target,self.config)
        print('J7 起点 %.2f° 超出常规限位；先以1%%速度仅向内回退至 %.2f°，其他关节保持，再归观测位。'%
              (np.rad2deg(q[6]),np.rad2deg(target[6])),file=sys.stderr,flush=True)
        if self.mock:
            self.q=target
            self.observation_recovery=False
            return self.state(require_enabled=True)
        def outside(value):
            return max(limits[6,0]-value,value-limits[6,1],0)
        best=outside(q[6])
        self.command_in_progress=True
        try:
            self.arm.robot.set_speed_percent(1)
            self.arm.robot.move_j(target.tolist())
            sent_at=time.time();previous=(sent_at,)*3
            deadline=time.monotonic()+min(15,self.config['arm']['motion_timeout_s'])
            stable_since=None
            while time.monotonic()<deadline:
                state=self.state(require_enabled=True)
                actual=np.asarray(state['joints'])
                excess=outside(actual[6])
                if excess>best+np.deg2rad(.5):
                    raise RuntimeError('J7 回限时向限位外运动，停止')
                best=min(best,excess)
                if np.max(np.abs(actual[:6]-q[:6]))>np.deg2rad(self.config['arm']['joint_tolerance_deg']):
                    raise RuntimeError('J7 回限时其他关节偏离保持位置，停止')
                if actual[6]<min(q[6],target[6])-np.deg2rad(.5) or actual[6]>max(q[6],target[6])+np.deg2rad(.5):
                    raise RuntimeError('J7 回限时偏离指定角度区间，停止')
                reached=abs(actual[6]-target[6])<np.deg2rad(.3) and state.get('motion_status',0)==0
                if not reached:
                    stable_since=None
                updated=newer_feedback(state,sent_at,previous)
                if updated is None:
                    time.sleep(.025);continue
                previous=updated
                stable_since=(stable_since or time.monotonic()) if reached else None
                if stable_since and time.monotonic()-stable_since>=max(.3,self.config['arm']['settle_s']):
                    validate_joints(actual,self.config)
                    self.observation_recovery=False
                    return state
                time.sleep(.025)
            raise TimeoutError('J7 回限超时；控制器可能不接受越界起点，停止，不自动重试或扩大控制器限位')
        finally:
            self.command_in_progress=False

    def prepare_observation(self,journal):
        """Only enable, move near-start arm to observation, and clear camera view."""
        initial=self.state()
        require_observation_start(initial,self.config,self.observation_recovery)
        hand=self.hand_state()
        bounds=np.asarray([(900,1740)]*4+[(1100,1350),(600,1800)])
        angles=np.asarray(hand['angles'],dtype=float)
        tolerance=self.config['hand']['angle_tolerance']
        if (angles.shape!=(6,) or not np.isfinite(angles).all() or
            np.any(angles<bounds[:,0]-tolerance) or np.any(angles>bounds[:,1]+tolerance)):
            raise ValueError('Initial hand feedback outside configured range; refusing automatic preparation')
        # Allow measured endpoint error, but interpolate only valid command values.
        # The configured observation target itself is never clamped or changed.
        hand_start=np.rint(np.clip(angles,bounds[:,0],bounds[:,1])).astype(int).tolist()
        a,h=self.config['arm'],self.config['hand']
        with Path(journal).open('a',encoding='utf-8',buffering=1) as log:
            def event(stage,phase,feedback=None):
                log.write(json.dumps(dict(stage=stage,phase=phase,timestamp=time.time(),feedback=feedback),allow_nan=False)+'\n')
            event('observation','start',dict(initial,hand=hand))
            # Any failure from this point must request a stop, including partial enable.
            self.motion_started=True
            event('enable','start')
            try:
                current=self.enable_and_wait()
            except Exception as exc:
                # Read cached official driver feedback BEFORE the outer handler
                # sends estop and changes the fault state. No query or reset.
                from nero.sdk_arm import driver_feedback
                drivers=driver_feedback(self.arm.robot) if not self.mock else []
                event('enable','failed',dict(error=str(exc),drivers=drivers))
                raise RuntimeError('NERO 使能阶段失败（尚未下发归位目标）：'+str(exc)) from exc
            require_observation_start(current,self.config,self.observation_recovery)
            event('enable','done',current)
            q=np.asarray(current['joints'])
            limits=np.deg2rad(a['joint_limits_deg'])
            if q[6]<limits[6,0] or q[6]>limits[6,1]:
                event('recover_j7','start',current)
                current=self.recover_observation_j7(current)
                event('recover_j7','done',current)
            else:
                self.observation_recovery=False
            event('observe_arm','start')
            target=np.deg2rad(a['observe_joints_deg'])
            if np.max(np.abs(np.asarray(current['joints'])-target))<=np.deg2rad(a['joint_tolerance_deg']):
                print('NERO 已在观测位允许偏差内，跳过重复归位。',file=sys.stderr,flush=True)
                event('observe_arm','skipped',current)
            else:
                if not self.mock:
                    self.arm.robot.set_speed_percent(a['speed_percent'])
                path=interpolate_joints(current['joints'],target,
                                        min(2,a['transit_step_deg'],a['max_joint_step_deg']))
                self.move(path[-1],joint_path=path)
            current=self.wait_for_idle()
            # The arm must still be at observation before any hand write.
            if np.max(np.abs(np.asarray(current['joints'])-target))>np.deg2rad(a['joint_tolerance_deg']):
                raise RuntimeError('等待稳定后机械臂偏离观测位，停止手型调整及采图')
            event('observe_arm','done',current)
            event('observe_hand','start')
            hand=self.hand_state()
            if np.max(np.abs(np.asarray(hand['angles'])-h['observe_controls']))<=h['angle_tolerance']:
                print('RH56F1 已在1800观测手型允许偏差内，跳过重复手型指令。',file=sys.stderr,flush=True)
                event('observe_hand','skipped',hand)
            else:
                for controls in hand_control_path(hand_start,h['observe_controls'],h['transition_step_units'])[1:]:
                    self.set_hand(controls)
            final=dict(self.state(require_enabled=True),hand=self.hand_state())
            require_observation_state(final,self.config)
            event('observe_hand','done',final['hand'])
            event('observation','done',final)
            return dict(completed=True,mock=self.mock,final_state=final)

    def execute(self,plan,journal,validation=None):
        from nero.planning import ExecutionPathChecker, validate_plan
        validate_plan(plan,self.config)
        if not self.mock:
            if validation is None:
                raise ValueError('Live execution requires the captured scene for measured-path checks')
            from generate_mesh_and_pointcloud.rh56f1_urdf.core.collision_cache import CollisionCache
            from nero.transforms import mount_from_model
            mount=mount_from_model(resolve_path(self.config['assembly_model']),self.config['mount'])
            self.execution_check=ExecutionPathChecker(plan,np.load(validation['scene_path'],allow_pickle=False),
                plan['screening']['table_height_m'],mount,CollisionCache(),validation['candidate'],self.config)
        initial = self.state()
        if np.rad2deg(np.max(np.abs(np.asarray(initial['joints'])-plan['start_joints'])))>self.config['arm']['joint_tolerance_deg']:
            raise RuntimeError('Arm moved since capture/planning; acquire a new trial')
        if np.max(np.abs(np.asarray(self.hand_state()['angles'])-plan['observe_controls']))>self.config['hand']['angle_tolerance']:
            raise RuntimeError('Hand changed since capture; restore observation pose and acquire a new trial')
        # Append and flush each stage before/after movement for failure recovery.
        with Path(journal).open('a',encoding='utf-8',buffering=1) as log:
            def event(stage,phase,feedback=None):
                log.write(json.dumps(dict(stage=stage,phase=phase,timestamp=time.time(),feedback=feedback),allow_nan=False)+'\n')
            self.motion_event=lambda phase,feedback:event(self.active_stage,phase,feedback)
            self.motion_started=True
            self.enable_and_wait()
            if not self.mock:
                self.arm.robot.set_speed_percent(self.config['arm']['speed_percent'])
            ready=self.state(require_enabled=True)
            # Reject an invalid measured-start transit while the hand is still
            # in its observation pose. move() checks again just before sending.
            self.active_stage='transit'
            transit=interpolate_joints(ready['joints'],plan['transit'][-1],
                min(self.config['arm']['transit_step_deg'],self.config['arm']['max_joint_step_deg']))
            self.check_execution_path('transit',transit,before_command=True,feedback=ready)
            self.active_stage='hand_prepare'
            event('hand_prepare','start')
            for controls in plan['hand_prepare'][1:]:
                feedback=self.set_hand(controls)
                event('hand_prepare','sample',feedback)
            event('hand_prepare','done',self.hand_state())
            event('preopen','start'); event('preopen','done',self.set_hand(plan['controls']))
            retract=None
            for name,values in [('transit',plan['transit']),('approach',plan['approach']),
                                ('retract',plan['approach'][::-1]),('drop',plan['drop']),('return',plan['return'])]:
                self.active_stage=name
                event(name,'start')
                speed=self.config['arm'].get('approach_speed_percent',5) if name in ('approach','retract') else self.config['arm']['speed_percent']
                if not self.mock:
                    self.arm.robot.set_speed_percent(speed)
                current=self.state(require_enabled=True)['joints']
                if name in ('approach','retract'):
                    values=cartesian_joint_path(current,fk(values[-1]),
                            self.config['arm']['joint_limits_deg'],self.config['collision']['path_step_mm']/1000,
                            self.config['arm']['max_joint_step_deg'])
                    event(name,'command',dict(speed_percent=speed,path=np.asarray(values).tolist()))
                    feedback = self.move(values[-1],linear_path=values)
                else:
                    # Reconnect from measured joints after move_l; keep dense
                    # collision samples, but send only this affine segment's end.
                    values=interpolate_joints(current,values[-1],min(self.config['arm']['transit_step_deg'],
                                                                    self.config['arm']['max_joint_step_deg']))
                    event(name,'command',dict(speed_percent=speed,path=values.tolist()))
                    feedback = self.move(values[-1],joint_path=values)
                event(name,'done',feedback)
                if name=='approach':
                    # Verify withdrawal from the actual IK branch BEFORE closing.
                    retract=cartesian_joint_path(feedback['joints'],fk(plan['approach'][0]),
                        self.config['arm']['joint_limits_deg'],self.config['collision']['path_step_mm']/1000,
                        self.config['arm']['max_joint_step_deg'])
                    if self.execution_check:
                        self.check_execution_path('retract',retract,before_command=True,feedback=feedback)
                    event('retract','checked_before_close',dict(path=retract.tolist()))
                    event('close','start'); event('close','done',self.set_hand(self.config['hand']['close_controls'],closing=True))
                if name=='drop':
                    event('release','start'); event('release','done',self.set_hand(plan['pregrasp_controls']))
            event('hand_restore','start')
            for controls in plan['hand_restore'][1:]:
                feedback=self.set_hand(controls)
                event('hand_restore','sample',feedback)
            event('hand_restore','done',self.hand_state())
            self.motion_event=self.execution_check=None
            return dict(completed=True,mock=self.mock,final_state=self.state(),final_hand=self.hand_state())

    def stop(self,allow_idle_hold=False):
        if self.stopped:
            return
        if allow_idle_hold and not self.mock:
            try:
                # No unverified "stop by retargeting" during motion. Only keep
                # power when the existing controller command has already stopped.
                initial=self.state(require_enabled=True)
                anchor=np.asarray(initial['joints']);after=time.time();previous=(after,)*3
                started=time.monotonic();confirmed=False
                while time.monotonic()-started<1.5:
                    state=self.state(require_enabled=True)
                    if state.get('motion_status')!=0 or np.rad2deg(np.max(np.abs(np.asarray(state['joints'])-anchor)))>.1:
                        raise RuntimeError('Arm is not stationary; cannot preserve hold')
                    updated=newer_feedback(state,after,previous)
                    if updated is not None:
                        previous=updated
                        if time.monotonic()-started>=max(.3,self.config['arm']['settle_s']):
                            confirmed=True;break
                    time.sleep(.025)
                if not confirmed:
                    raise RuntimeError('Cannot confirm fresh stationary feedback')
                self.hand.write_registers(1130,[1])
                self.stopped=True
                print('本轮执行已中止；已确认机械臂停稳且反馈正常：已暂停手，保留机械臂使能。',file=sys.stderr,flush=True)
                return
            except Exception as exc:
                print('Cannot preserve stationary hold; requesting emergency stop: '+str(exc),file=sys.stderr)
        if not self.mock:
            print('请求臂电子急停及手急停；臂电子急停可能导致阻尼下沉。',file=sys.stderr,flush=True)
            if self.arm and self.arm.robot:
                try:
                    self.arm.robot.electronic_emergency_stop()
                except Exception as exc:
                    print('Arm stop failed: '+str(exc),file=sys.stderr)
            if self.hand:
                try:
                    self.hand.write_registers(1131,[1])
                except Exception as exc:
                    print('Hand emergency stop failed: '+str(exc),file=sys.stderr)
        self.stopped=True

    def abort(self):
        """Abort this session; motion permission alone must not trigger estop."""
        if self.motion_started:
            self.stop()
        else:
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
    parser.add_argument('--allow-observation',action='store_true',help='Permit only configured observation positioning, not grasp execution')
    parser.add_argument('--mock',action='store_true')
    parser.add_argument('--teach-drop-current',action='store_true',help='Read current joints into config; sends no motion')
    args = parser.parse_args()
    def interrupted(signum,frame):
        raise KeyboardInterrupt('Signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGHUP,interrupted)
    robot = None
    normal_close = False
    protocol_out = sys.stdout
    try:
        # Some SDK versions print diagnostics to stdout; reserve stdout for JSON RPC.
        with contextlib.redirect_stdout(sys.stderr):
            config = load_config(args.config)
            robot = Robot(config,args.mock,observation=args.allow_observation)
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
                        normal_close = True
                        result = dict(closed=True)
                    elif operation=='status':
                        result = robot.state()
                        result['hand']=robot.hand_state()
                    elif operation=='execute' and args.allow_motion:
                        result = robot.execute(p['plan'],p['journal'],p.get('validation'))
                    elif operation=='observe' and args.allow_observation:
                        result = robot.prepare_observation(p['journal'])
                    elif operation=='stop':
                        robot.stop(); result=dict(stopped=True)
                    elif operation=='abort':
                        robot.abort(); result=dict(stopped=robot.stopped)
                    else:
                        raise ValueError('Unsupported/unauthorized operation: '+operation)
                    response = dict(id=request['id'],ok=True,result=result)
                except BaseException as exc:
                    if robot.motion_started:
                        if isinstance(exc,PreMotionCheckFailed) or (isinstance(exc,MotionTimeout) and exc.idle_confirmed):
                            robot.stop(allow_idle_hold=True)
                        else:
                            robot.stop()
                    else:
                        robot.stopped=True
                    response = dict(id=request.get('id'),ok=False,error=type(exc).__name__+': '+str(exc))
                print(json.dumps(response,allow_nan=False),file=protocol_out,flush=True)
                if request.get('operation')=='close' or robot.stopped:
                    break
    except BaseException as exc:
        if robot and robot.motion_started and isinstance(exc,KeyboardInterrupt):
            robot.stop()
        print('Robot worker failed: '+str(exc),file=sys.stderr)
        raise SystemExit(1)
    finally:
        if robot:
            # Unexpected parent loss/EOF is an abort, unlike the explicit close after q.
            if robot.motion_started and not normal_close and not robot.stopped:
                robot.stop()
            robot.close()


if __name__=='__main__':
    main()
