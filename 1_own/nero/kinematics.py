"""NERO SDK MDH FK and bounded numerical IK; numpy only, no device access."""
import numpy as np
from .transforms import transform, rotation_error, pose_distance

# Local pyAgxArm api/constants.py: ROBOT_MDH_PRESET['nero']; SDK flange = link7.
MDH = [(0.138,0,0,0),(0,0,np.pi/2,np.pi),(0.31,0,np.pi/2,np.pi),
       (0,0,np.pi/2,np.pi),(0.27001,0,np.pi/2,np.pi/2),
       (0,0,np.pi/2,np.pi/2),(0.0235,0,np.pi/2,0)]


def chain(joints):
    joints = np.asarray(joints,dtype=float)
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise ValueError('Expected seven finite joint radians')
    t = np.eye(4); result = [t.copy()]
    for (d,a,alpha,offset),q in zip(MDH,joints):
        c,s,ca,sa = np.cos(q+offset),np.sin(q+offset),np.cos(alpha),np.sin(alpha)
        t = t @ np.array([[c,-s,0,a],[ca*s,ca*c,-sa,-sa*d],[sa*s,sa*c,ca,ca*d],[0,0,0,1]])
        result.append(t.copy())
    return result


def fk(joints):
    return chain(joints)[-1]


def ik(target, initial, limits_deg, attempts=4):
    target = transform(target)
    limits = np.deg2rad(limits_deg)
    original = np.asarray(initial,dtype=float)
    rng = np.random.default_rng(7)
    for attempt in range(attempts):
        q = np.clip(original+(rng.normal(0,.25,7) if attempt else 0),limits[:,0],limits[:,1])
        for _ in range(220):
            current = fk(q)
            error = np.r_[target[:3,3]-current[:3,3],rotation_error(target[:3,:3],current[:3,:3])*.25]
            position,angle = pose_distance(target,current)
            if position < .0015 and angle < np.deg2rad(1):
                return q
            j = np.empty((6,7)); h = 1e-5
            for col in range(7):
                shifted = q.copy(); shifted[col] += h
                moved = fk(shifted)
                j[:3,col] = (moved[:3,3]-current[:3,3])/h
                j[3:,col] = rotation_error(moved[:3,:3],current[:3,:3])*.25/h
            step = j.T @ np.linalg.solve(j@j.T+np.eye(6)*.0001,error)
            largest = np.max(np.abs(step))
            if largest > .12:
                step *= .12/largest
            updated = np.clip(q+step,limits[:,0],limits[:,1])
            if np.max(np.abs(updated-q)) < 1e-8:
                break
            q = updated
    raise ValueError('NERO IK failed within configured joint limits')


def interpolate_joints(start,end,step_deg=2):
    start,end = np.asarray(start),np.asarray(end)
    count = max(1,int(np.ceil(np.rad2deg(np.max(np.abs(end-start)))/step_deg)))
    return np.linspace(start,end,count+1)


def cartesian_joint_path(start,target,limits_deg,step_m,max_step_deg):
    """Reconstruct a Cartesian corridor from the measured redundant arm state."""
    initial=fk(start); target=transform(target)
    axis=rotation_error(target[:3,:3],initial[:3,:3])
    angle=np.linalg.norm(axis)
    count=max(1,int(np.ceil(np.linalg.norm(target[:3,3]-initial[:3,3])/step_m)),
              int(np.ceil(angle/np.deg2rad(1))))
    skew=np.zeros((3,3))
    if angle>1e-9:
        x,y,z=axis/angle
        skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    path=[np.asarray(start,dtype=float)]
    for fraction in np.linspace(0,1,count+1)[1:]:
        pose=initial.copy()
        pose[:3,3]=(1-fraction)*initial[:3,3]+fraction*target[:3,3]
        theta=angle*fraction
        pose[:3,:3]=(np.eye(3)+np.sin(theta)*skew+(1-np.cos(theta))*(skew@skew))@initial[:3,:3]
        q=ik(pose,path[-1],limits_deg,attempts=1)
        if np.rad2deg(np.max(np.abs(q-path[-1])))>max_step_deg:
            raise ValueError('Discontinuous measured-state Cartesian IK path')
        path.append(q)
    return np.asarray(path)


def segment_distance(a,b,c,d):
    """Minimum between finite segments, including zero-length MDH links."""
    a,b,c,d = map(np.asarray,(a,b,c,d))
    u,v,w = b-a,d-c,a-c
    aa,bb,cc,dd,ee = u@u,u@v,v@v,u@w,v@w
    if aa < 1e-15 and cc < 1e-15:
        return np.linalg.norm(a-c)
    if aa < 1e-15:
        return np.linalg.norm(a-(c+np.clip(ee/cc,0,1)*v))
    if cc < 1e-15:
        return np.linalg.norm(c-(a+np.clip(-dd/aa,0,1)*u))
    denominator = aa*cc-bb*bb
    s = np.clip((bb*ee-cc*dd)/denominator,0,1) if denominator > 1e-15 else 0.0
    t = (bb*s+ee)/cc
    if t < 0:
        t,s = 0,np.clip(-dd/aa,0,1)
    elif t > 1:
        t,s = 1,np.clip((bb-dd)/aa,0,1)
    return float(np.linalg.norm(w+s*u-t*v))


def coarse_arm_check(joints,scene_base,table_height,config):
    """Conservative link-centre capsules; excludes adjacent connected links.

    This does not model link mesh detail, camera/bracket or finger closure.
    """
    frames = chain(joints)
    points = [t[:3,3] for t in frames]
    radius = config['arm_radius_mm']/1000
    segments = [(i,a,b) for i,(a,b) in enumerate(zip(points[:-1],points[1:])) if np.linalg.norm(b-a)>.005]
    scene = np.asarray(scene_base)
    for i,a,b in segments:
        # Base mounting segment is attached to the supporting surface.
        if i > 0 and min(a[2],b[2])-radius < table_height:
            raise ValueError('NERO link capsule intersects table')
        if i > 0 and len(scene):
            direction = b-a
            along = np.clip((scene-a)@direction/(direction@direction),0,1)
            distance = np.linalg.norm(scene-(a+along[:,None]*direction),axis=1)
            if np.any(distance < radius):
                raise ValueError('NERO link capsule intersects observed scene')
    margin = config['self_collision_margin_mm']/1000
    for left,(i,a,b) in enumerate(segments):
        for j,c,d in segments[left+1:]:
            if j-i < 3 or min(np.linalg.norm(x-y) for x in (a,b) for y in (c,d)) < .01:
                continue
            if segment_distance(a,b,c,d) < 2*radius+margin:
                raise ValueError('NERO nonadjacent link capsules overlap')


def approach_plan(final,pre,current,limits_deg,path_step_m,max_joint_step_deg):
    """Joint-space transit + continuous-branch IK along a Cartesian approach."""
    q_pre = ik(pre,current,limits_deg)
    count = max(1,int(np.ceil(np.linalg.norm(final[:3,3]-pre[:3,3])/path_step_m)))
    q = q_pre; approach = [q.copy()]
    for fraction in np.linspace(0,1,count+1)[1:]:
        target = pre.copy(); target[:3,3] = pre[:3,3]*(1-fraction)+final[:3,3]*fraction
        next_q = ik(target,q,limits_deg,attempts=1)
        if np.rad2deg(np.max(np.abs(next_q-q))) > max_joint_step_deg:
            raise ValueError('Discontinuous NERO IK branch along approach')
        approach.append(next_q.copy()); q = next_q
    return q_pre,np.asarray(approach)
