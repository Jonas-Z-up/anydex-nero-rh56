"""Metres, column-vector T_A_B; SDK uses fixed-axis xyz RPY, quaternion xyzw."""
import json
import xml.etree.ElementTree as ET
import numpy as np


def transform(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("Expected finite 4x4 transform")
    r = value[:3, :3]
    if (not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(r), 1, atol=1e-5) or
            not np.allclose(value[3], [0,0,0,1])):
        raise ValueError("Invalid rigid transform")
    return value.copy()


def quaternion_matrix(xyzw):
    q = np.asarray(xyzw, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-10:
        raise ValueError("Invalid quaternion")
    x,y,z,w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def pose_matrix(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("Pose must be [x,y,z,roll,pitch,yaw], metres/radians")
    x,y,z,r,p,yaw = pose
    cr,sr,cp,sp,cy,sy = np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(yaw),np.sin(yaw)
    t = np.eye(4)
    t[:3,:3] = [[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]]
    t[:3,3] = [x,y,z]
    return t


def matrix_pose(t):
    t = transform(t); r = t[:3,:3]
    p = np.arctan2(-r[2,0], np.hypot(r[0,0],r[1,0]))
    if abs(np.cos(p)) > 1e-8:
        roll,yaw = np.arctan2(r[2,1],r[2,2]),np.arctan2(r[1,0],r[0,0])
    else:
        roll,yaw = 0.0,np.arctan2(-r[0,1],r[1,1])
    return t[:3,3].tolist()+[float(roll),float(p),float(yaw)]


def rotation_error(target, current):
    r = np.asarray(target) @ np.asarray(current).T
    angle = np.arccos(np.clip((np.trace(r)-1)/2,-1,1))
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi-angle < 1e-5:
        values,vectors = np.linalg.eigh((r+np.eye(3))/2)
        axis = vectors[:,np.argmax(values)]
        return axis*angle
    return np.array([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])*angle/(2*np.sin(angle))


def pose_distance(a,b):
    a,b = transform(a),transform(b)
    return float(np.linalg.norm(a[:3,3]-b[:3,3])),float(np.linalg.norm(rotation_error(a[:3,:3],b[:3,:3])))


def load_handeye(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    t = np.eye(4)
    t[:3,:3] = quaternion_matrix(record["orientation"])
    t[:3,3] = record["position"]
    return transform(t)


def mount_from_model(path, mount_config):
    """Read fixed link7 -> assembly_mount -> rh_base_link, including its yaw."""
    root = ET.parse(path).getroot()
    flange = root.find(".//body[@name='%s']" % mount_config["sdk_flange_body"])
    if flange is None:
        raise ValueError("SDK flange body missing")
    def find(body, accumulated):
        if body.get("name") == mount_config["hand_body"]:
            return accumulated
        for child in body.findall("body"):
            if child.find("joint") is not None or child.find("freejoint") is not None:
                continue
            local = np.eye(4)
            local[:3,3] = np.fromstring(child.get("pos","0 0 0"),sep=" ")
            wxyz = np.fromstring(child.get("quat","1 0 0 0"),sep=" ")
            local[:3,:3] = quaternion_matrix(wxyz[[1,2,3,0]])
            result = find(child, accumulated@local)
            if result is not None:
                return result
        return None
    result = find(flange,np.eye(4))
    hand = root.find(".//body[@name='%s']" % mount_config["hand_body"])
    yaw = np.deg2rad(mount_config["hand_yaw_deg"])
    expected = pose_matrix([0,0,0,0,0,yaw])[:3,:3]
    wxyz = np.fromstring(hand.get("quat","1 0 0 0"),sep=" ") if hand is not None else np.zeros(4)
    if result is None or not np.allclose(quaternion_matrix(wxyz[[1,2,3,0]]),expected,atol=1e-6):
        raise ValueError("Assembly hand yaw does not match shared config")
    if not np.isclose(float(hand.get('pos','0 0 0').split()[2]),mount_config['alignment_hand_base_offset_m'],atol=1e-8):
        raise ValueError('Alignment hand mounting offset differs from shared config')
    return transform(result)


def candidate_to_flange(capture_flange, handeye, camera_hand, flange_hand):
    bc = transform(capture_flange) @ transform(handeye)
    bh = bc @ transform(camera_hand)
    final = bh @ np.linalg.inv(transform(flange_hand))
    return bc,bh,transform(final)
