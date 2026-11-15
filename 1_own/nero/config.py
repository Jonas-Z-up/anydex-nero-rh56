"""One configuration for rendering, calibration and collection (Python 3.8+)."""
import hashlib
import json
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "1_own/config/nero_rh56f1.json"


def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported collection config")
    crop = config['camera'].get('crop_top_fraction', 1/3)
    if not math.isfinite(crop) or not 0 <= crop < 1:
        raise ValueError('camera.crop_top_fraction must be in [0, 1)')
    a,c,h = config['arm'],config['collision'],config['hand']
    if type(c['max_hit_voxels']) is not int or c['max_hit_voxels'] < 0:
        raise ValueError('collision.max_hit_voxels must be a nonnegative integer')
    backoffs = c.get('depth_backoffs_mm', [0])
    if (not isinstance(backoffs, list) or not backoffs or backoffs[0] != 0 or
        any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 20 for v in backoffs) or
        any(b <= a for a, b in zip(backoffs, backoffs[1:]))):
        raise ValueError('collision.depth_backoffs_mm must start at 0 and increase within 0..20 mm')
    height = config['inference'].get('min_seed_height_mm')
    if height is not None and (type(height) not in (int, float) or not math.isfinite(height) or height < 0):
        raise ValueError('inference.min_seed_height_mm must be nonnegative or null')
    limits = a['joint_limits_deg']
    if len(limits)!=7 or any(len(pair)!=2 or not all(math.isfinite(v) for v in pair) or pair[0]>=pair[1] for pair in limits):
        raise ValueError('Invalid seven joint limits')
    for key in ('observe_joints_deg','drop_joints_deg'):
        values=a[key]
        if values is None and key=='drop_joints_deg':
            continue
        if len(values)!=7 or any(not math.isfinite(v) or not lo<=v<=hi for v,(lo,hi) in zip(values,limits)):
            raise ValueError('Invalid joint preset: '+key)
    bounds=[(900,1740)]*4+[(1100,1350),(600,1800)]
    for key in ('observe_controls','pregrasp_controls','close_controls'):
        values=h[key]
        if len(values)!=6 or any(type(v) is not int or not lo<=v<=hi for v,(lo,hi) in zip(values,bounds)):
            raise ValueError('Invalid six hand angles: '+key)
    for key,pairs in [('forces',[(0,1000)]*4+[(0,1500)]*2),('speeds',[(1,2500)]*6),('mode',[(0,2)]*6)]:
        values=h[key]
        if len(values)!=6 or any(type(v) is not int or not lo<=v<=hi for v,(lo,hi) in zip(values,pairs)):
            raise ValueError('Invalid hand '+key)
    for key,default,upper in [('speed_percent',10,20),('approach_speed_percent',5,5)]:
        value=a.get(key,default)
        if type(value) is not int or not 1<=value<=upper:
            raise ValueError('arm.%s must be an integer in 1..%d percent'%(key,upper))
    corridor=a.get('joint_path_tolerance_deg',1.0)
    if type(corridor) not in (int,float) or not math.isfinite(corridor) or not 0<corridor<=2:
        raise ValueError('arm.joint_path_tolerance_deg must be in (0, 2] degrees')
    if not math.isfinite(a.get('observation_max_delta_deg',30)) or not 0<a.get('observation_max_delta_deg',30)<=30:
        raise ValueError('Observation startup range must be in (0, 30] degrees')
    if not math.isfinite(a.get('observation_j7_recovery_margin_deg',0)) or not 0<=a.get('observation_j7_recovery_margin_deg',0)<=10:
        raise ValueError('J7 observation recovery margin must be in [0, 10] degrees')
    if type(h.get('auto_detect_port',False)) is not bool or not 0<=h.get('port_wait_s',0)<=10:
        raise ValueError('Invalid hand serial discovery settings')
    if type(h['transition_step_units']) is not int or not 1<=h['transition_step_units']<=100:
        raise ValueError('Hand transition sampling step must be an integer in 1..100')
    for section,keys in [(a,('feedback_max_age_s','motion_timeout_s','settle_s','max_joint_step_deg','transit_step_deg')),
                         (c,('approach_mm','path_step_mm','table_clearance_mm','arm_radius_mm')),
                         (h,('move_timeout_s','close_hold_s','angle_tolerance'))]:
        if any(not math.isfinite(section[key]) or section[key]<=0 for key in keys):
            raise ValueError('Motion/collision parameters must be positive and finite')
    if c['table_height_m'] is not None and not math.isfinite(c['table_height_m']):
        raise ValueError('Invalid table height')
    if c['extra_depth_mm']!=0:
        raise ValueError('First collection version supports only extra_depth_mm=0')
    return config


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
