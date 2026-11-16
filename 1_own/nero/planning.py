"""Candidate selection, horizontal-table constraint and sampled NERO path checks."""
import numpy as np

from .kinematics import approach_plan, coarse_arm_check, fk, interpolate_joints
from .transforms import candidate_to_flange, pose_distance, transform


def apply_points(t,points):
    return np.asarray(points)@t[:3,:3].T+t[:3,3]


def hand_control_path(start,end,step_units):
    """Sample commanded six-channel interpolation, including both endpoints."""
    start,end = np.asarray(start,dtype=float),np.asarray(end,dtype=float)
    if start.shape!=(6,) or end.shape!=(6,) or not np.isfinite([start,end]).all() or step_units<=0:
        raise ValueError('Invalid hand transition')
    count=max(1,int(np.ceil(np.max(np.abs(end-start))/step_units)))
    return np.rint(np.linspace(start,end,count+1)).astype(int).tolist()


def observation_hand_path(config):
    h=config['hand']
    return hand_control_path(h['observe_controls'],h['pregrasp_controls'],h['transition_step_units'])


def feedback_limits_deg(config,allow_j7_recovery=False):
    """Extra J7 range is for observation startup feedback only, never commands."""
    limits=np.array(config['arm']['joint_limits_deg'],dtype=float,copy=True)
    if allow_j7_recovery:
        margin=config['arm'].get('observation_j7_recovery_margin_deg',0)
        limits[6]+=np.array([-margin,margin])
    return limits


def require_observation_start(state,config,allow_j7_recovery=False):
    """Bound startup motion before enabling; this is not obstacle avoidance."""
    degrees=np.rad2deg(np.asarray(state['joints'],dtype=float))
    if degrees.shape!=(7,) or not np.isfinite(degrees).all():
        raise ValueError('Missing/invalid joint feedback at observation startup')
    limits=feedback_limits_deg(config,allow_j7_recovery)
    if np.any(degrees<limits[:,0]) or np.any(degrees>limits[:,1]):
        raise ValueError('Current joints outside configured/model limits; no automatic positioning')
    error=degrees-np.asarray(config['arm']['observe_joints_deg'])
    maximum=config['arm'].get('observation_max_delta_deg',30)
    bad=np.flatnonzero(np.abs(error)>maximum+1e-8)
    if len(bad):
        details='；'.join('J%d 偏差%+.2f°'%(i+1,error[i]) for i in bad)
        raise ValueError('超出自动归观测位范围（各轴最多 %.2f°）：%s；拒绝自动使能/归位，请先调整到附近。'%(maximum,details))


def require_observation_state(state,config):
    """Check settled observation feedback without sending commands."""
    degrees=np.rad2deg(np.asarray(state['joints'],dtype=float))
    target=np.asarray(config['arm']['observe_joints_deg'],dtype=float)
    if degrees.shape!=(7,) or not np.isfinite(degrees).all():
        raise ValueError('Missing/invalid joint feedback at observation check')
    error=degrees-target
    bad=np.flatnonzero(np.abs(error)>config['arm']['joint_tolerance_deg'])
    if len(bad):
        details='；'.join('J%d 当前%.2f° / 目标%.2f° / 偏差%+.2f°'%(i+1,degrees[i],target[i],error[i]) for i in bad)
        raise ValueError('尚未到观测位（各轴允许偏差 %.2f°）：%s。实时 --once 可从各轴偏差 %.2f°以内自动归位；其他模式需预先就位。'%
                         (config['arm']['joint_tolerance_deg'],details,config['arm'].get('observation_max_delta_deg',30)))
    angles=np.asarray(state['hand']['angles'],dtype=float)
    expected=config['hand']['observe_controls']
    if angles.shape!=(6,) or not np.isfinite(angles).all() or np.max(np.abs(angles-expected))>config['hand']['angle_tolerance']:
        raise ValueError('手尚未到观测手型 %s；实时 --once 自动准备手型，其他模式需预先就位。'%expected)


def estimate_table(scene_base):
    """Dominant horizontal surface; fail if support/span is insufficient.

    Assumes the actual tabletop is horizontal in the robot base frame.
    A measured table_height_m is preferable when the camera sees little table.
    """
    points = np.asarray(scene_base)
    points = points[np.linalg.norm(points[:,:2],axis=1)<1.2]
    if len(points)<500:
        raise ValueError('Too few points to estimate tabletop; set measured table_height_m')
    bins = np.floor(points[:,2]/.005).astype(np.int64)
    levels,counts = np.unique(bins,return_counts=True)
    choices = np.argsort(counts)[::-1][:20]
    surfaces = []
    for choice in choices:
        z = (levels[choice]+.5)*.005
        support = points[np.abs(points[:,2]-z)<.008]
        span = np.percentile(support[:,:2],95,axis=0)-np.percentile(support[:,:2],5,axis=0)
        if len(support)>=max(500,len(points)*.08) and np.min(span)>.15 and np.prod(span)>.045:
            surfaces.append((len(support),float(np.median(support[:,2])),span.tolist()))
    if not surfaces:
        raise ValueError('No broad horizontal tabletop detected; set measured table_height_m')
    best = max(surfaces,key=lambda item:item[0])
    return best[1],dict(method='dominant horizontal z band',support=best[0],span_xy_m=best[2],
                        assumption='table horizontal in robot base; confirm height in preview')


def capture_stationary(before,after,camera,config,now):
    a = config['arm']
    pos,angle = pose_distance(before['T_base_flange'],after['T_base_flange'])
    if pos>a['capture_drift_m'] or np.rad2deg(angle)>a['capture_drift_deg']:
        raise ValueError('Arm moved during capture; discard frame and recapture')
    if np.rad2deg(np.max(np.abs(np.asarray(before['joints'])-after['joints'])))>.3:
        raise ValueError('Joints moved during capture (including redundant null-space motion)')
    for state in (before,after):
        if np.max(np.abs(np.asarray(state['hand']['angles'])-config['hand']['observe_controls']))>config['hand']['angle_tolerance']:
            raise ValueError('Hand must remain in the camera-clear observation pose throughout capture')
    if not before['timestamp']<=camera['requested_wall_time']<=camera['received_wall_time']<=after['timestamp']:
        raise ValueError('Camera capture was not bracketed by arm feedback')
    if not 0<=now-camera['received_wall_time']<=config['camera']['max_age_s']:
        raise ValueError('Camera frame is stale')
    if camera['serial']!=config['camera']['serial']:
        raise ValueError('Camera serial differs from calibrated camera config')
    return transform(before['T_base_flange'])


def paths_for_candidate(candidate,capture_flange,handeye,mount,start,config):
    a,c = config['arm'],config['collision']
    if a['drop_joints_deg'] is None:
        raise ValueError('drop_joints_deg is unset; teach the actual drop pose first')
    bc,bh,final = candidate_to_flange(capture_flange,handeye,candidate['T_scene_hand'],mount)
    if np.linalg.norm(final[:3,3])>a['max_reach_m']:
        raise ValueError('Target outside configured reach')
    direction = bc[:3,:3]@np.asarray(candidate['T_scene_grasp'])[:3,0]
    pre = final.copy(); pre[:3,3]-=direction*c['approach_mm']/1000
    q_pre,approach = approach_plan(final,pre,start,a['joint_limits_deg'],c['path_step_mm']/1000,a['max_joint_step_deg'])
    transit = interpolate_joints(start,q_pre,a['transit_step_deg'])
    drop = interpolate_joints(q_pre,np.deg2rad(a['drop_joints_deg']),a['transit_step_deg'])
    returning = interpolate_joints(drop[-1],np.deg2rad(a['observe_joints_deg']),a['transit_step_deg'])
    plan = dict(start_joints=np.asarray(start).tolist(),controls=candidate['controls'],
                observe_controls=config['hand']['observe_controls'],
                pregrasp_controls=config['hand']['pregrasp_controls'],
                hand_prepare=observation_hand_path(config),
                hand_restore=observation_hand_path(config)[::-1],
                T_base_camera=bc.tolist(),T_base_hand=bh.tolist(),T_base_flange_final=final.tolist(),
                T_base_flange_pre=pre.tolist(),transit=transit.tolist(),approach=approach.tolist(),
                drop=drop.tolist(),**{'return':returning.tolist()})
    validate_plan(plan,config)
    return plan


def validate_plan(plan,config):
    a = config['arm']; limits = np.deg2rad(a['joint_limits_deg'])
    if (plan['observe_controls']!=config['hand']['observe_controls'] or
        plan['pregrasp_controls']!=config['hand']['pregrasp_controls'] or
        plan['hand_prepare']!=observation_hand_path(config) or
        plan['hand_restore']!=observation_hand_path(config)[::-1]):
        raise ValueError('Hand transition differs from configured observation/pregrasp sequence')
    paths = {name:np.asarray(plan[name],dtype=float) for name in ('transit','approach','drop','return')}
    for name,path in paths.items():
        if path.ndim!=2 or path.shape[1]!=7 or not len(path) or not np.isfinite(path).all():
            raise ValueError('Invalid joint path: '+name)
        if np.any(path<limits[:,0]) or np.any(path>limits[:,1]):
            raise ValueError('Joint path outside configured limits: '+name)
        if len(path)>1 and np.rad2deg(np.max(np.abs(np.diff(path,axis=0))))>a['max_joint_step_deg']+1e-6:
            raise ValueError('Discontinuous joint path: '+name)
        if name!='approach' and not np.allclose(path,np.linspace(path[0],path[-1],len(path)),atol=1e-7):
            raise ValueError('Continuous move_j requires an affine checked joint segment: '+name)
    pairs = [(paths['transit'][0],plan['start_joints']),
             (paths['transit'][-1],paths['approach'][0]),
             (paths['approach'][0],paths['drop'][0]),
             (paths['drop'][-1],paths['return'][0]),
             (paths['return'][-1],np.deg2rad(a['observe_joints_deg']))]
    if a['drop_joints_deg'] is None:
        raise ValueError('Teach drop pose before execution')
    pairs.append((paths['drop'][-1],np.deg2rad(a['drop_joints_deg'])))
    if any(not np.allclose(x,y,atol=1e-7) for x,y in pairs):
        raise ValueError('Disconnected path stages or changed observe/drop configuration')
    pre,final = transform(plan['T_base_flange_pre']),transform(plan['T_base_flange_final'])
    for fraction,q in zip(np.linspace(0,1,len(paths['approach'])),paths['approach']):
        target = pre.copy(); target[:3,3]=(1-fraction)*pre[:3,3]+fraction*final[:3,3]
        distance,angle = pose_distance(target,fk(q))
        if distance>.002 or angle>np.deg2rad(1.1):
            raise ValueError('Approach IK disagrees with Cartesian straight path')


class PathCheckError(ValueError):
    """Collision rejection with the sampled configuration needed for replay."""
    def __init__(self,message,details):
        self.details=details
        super().__init__(message)


class ExecutionPathChecker:
    """Recheck measured-state paths using the same open-hand collision model."""
    def __init__(self,plan,scene_camera,table_height,mount,cache,candidate,config):
        from generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions import RH56F1CollisionFilter
        self.scene=apply_points(transform(plan['T_base_camera']),scene_camera)
        _,rows=np.unique(np.floor(self.scene/.005).astype(np.int64),axis=0,return_index=True)
        self.arm_scene=self.scene[rows]
        self.table,self.mount,self.cache,self.candidate,self.config=table_height,mount,cache,candidate,config
        self.single=RH56F1CollisionFilter(cache,0,config['collision']['path_step_mm']/1000,
                                        config['collision']['max_hit_voxels'])
        self.pregrasp_key=next(key for key,value in cache.manifest['entries'].items()
                              if value['controls']==config['hand']['pregrasp_controls'])

    def __call__(self,stage,path):
        key=self.pregrasp_key if stage=='return' else self.candidate['lookup_key']
        controls=self.config['hand']['pregrasp_controls'] if stage=='return' else self.candidate['controls']
        geometry=self.cache.get(key)
        minimum=float('inf')
        for index,q in enumerate(path):
            coarse_arm_check(q,self.arm_scene,self.table,self.config['collision'])
            hand=fk(q)@self.mount
            clearance=float(apply_points(hand,geometry['points_hand_m'])[:,2].min())-self.table
            minimum=min(minimum,clearance)
            if clearance<self.config['collision']['table_clearance_mm']/1000:
                raise ValueError('Hand/table clearance below threshold during '+stage)
            proxy=dict(self.candidate,lookup_key=key,controls=controls,T_scene_hand=hand.tolist(),
                       T_scene_grasp=(hand@transform(self.candidate['T_hand_grasp'])).tolist())
            result=self.single.check(self.scene,proxy)
            if result['collision']:
                raise PathCheckError('Hand intersects observed scene during '+stage,
                    dict(sample_index=index,sampled_poses=len(path),joints=np.asarray(q).tolist(),
                         T_base_hand=hand.tolist(),lookup_key=key,collision=result))
        return dict(sampled_poses=len(path),minimum_open_hand_table_clearance_m=minimum)


def check_plan(plan,scene_camera,table_height,mount,cache,candidate,config):
    """Check sampled open-hand transit and straight approach, plus coarse arm.

    Closure contact, held object, camera/bracket geometry and hidden space are
    not modelled. Return values describe screening, not collision-free planning.
    """
    from generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions import RH56F1CollisionFilter
    bc = transform(plan['T_base_camera'])
    scene_base = apply_points(bc,scene_camera)
    # Preserve full observed scene for hand checks; coarsen arm tests only.
    _,rows = np.unique(np.floor(scene_base/.005).astype(np.int64),axis=0,return_index=True)
    arm_scene = scene_base[rows]
    clearance = config['collision']['table_clearance_mm']/1000
    def geometry_key(controls):
        keys=[key for key,value in cache.manifest['entries'].items() if value['controls']==controls]
        if not keys:
            raise ValueError('Hand transition geometry missing from cache: '+str(controls))
        return keys[0]
    pregrasp_key=geometry_key(config['hand']['pregrasp_controls'])
    single = RH56F1CollisionFilter(cache,0,config['collision']['path_step_mm']/1000,
                                  config['collision']['max_hit_voxels'])
    hand_grasp = transform(candidate['T_hand_grasp'])
    minimum = float('inf'); count=0
    def poses():
        # The arm remains at observation while the thumb rotates, both before
        # transit and after returning. These controls are not width-table poses.
        for name,controls_path,q in [('hand_prepare',plan['hand_prepare'],plan['start_joints']),
                                     ('hand_restore',plan['hand_restore'],plan['return'][-1])]:
            for controls in controls_path:
                yield name,q,geometry_key(controls),controls
        for name in ('transit','approach','drop','return'):
            key = pregrasp_key if name=='return' else candidate['lookup_key']
            controls = config['hand']['pregrasp_controls'] if name=='return' else candidate['controls']
            for q in plan[name]:
                yield name,q,key,controls
    for name,q,key,controls in poses():
        hand_points = cache.get(key)['points_hand_m']
        coarse_arm_check(q,arm_scene,table_height,config['collision'])
        hand = fk(q)@mount
        z = float(apply_points(hand,hand_points)[:,2].min())
        minimum=min(minimum,z-table_height)
        if z<table_height+clearance:
            raise ValueError('Hand/table clearance below threshold during '+name)
        proxy = dict(candidate,lookup_key=key,controls=controls,
                     T_scene_hand=hand.tolist(),T_scene_grasp=(hand@hand_grasp).tolist())
        if single.check(scene_base,proxy)['collision']:
            raise ValueError('Hand intersects observed scene during '+name)
        count+=1
    return dict(sampled_poses=count,minimum_open_hand_table_clearance_m=minimum,
                table_height_m=table_height,
                hand_transition_samples=len(plan['hand_prepare'])+len(plan['hand_restore']),
                scope='Sampled hand transition/open-hand occupancy + approximate arm capsules; closure/held object/camera bracket/hidden space unmodelled')
