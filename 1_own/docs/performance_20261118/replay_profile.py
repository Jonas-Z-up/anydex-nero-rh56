"""Offline profiling only: does not instantiate or connect robot/camera devices."""
import argparse
import collections
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / '1_own')]
spec = importlib.util.spec_from_file_location('collection', ROOT / '1_own/collect_rh56f1_grasp_data.py')
collection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collection)
from nero.config import load_config, resolve_path
from nero.transforms import load_handeye, mount_from_model

parser = argparse.ArgumentParser()
parser.add_argument('--trial', default='20261118_111242_754975')
parser.add_argument('--suffix', default='_3')
parser.add_argument('--output', type=Path, required=True)
a = parser.parse_args()
trial = ROOT / '1_own/data/rh56f1_trials' / a.trial
config = load_config()
metadata = json.loads((trial / ('inference' + a.suffix) / 'inference.json').read_text())
config['hand']['grasp_type'] = metadata['grasp_type']
state = json.loads((trial / ('capture_state' + a.suffix + '.json')).read_text())['before']
scene = np.load(trial / ('capture' + a.suffix) / 'scene.npy')
grasps = np.load(trial / ('inference' + a.suffix) / 'grasps.npy')
handeye = load_handeye(resolve_path(config['calibration_file']))
mount = mount_from_model(resolve_path(config['assembly_model']), config['mount'])
gr_type = metadata['grasp_type']
converter = collection.RH56F1Converter(grasp_type=gr_type)
t0 = time.perf_counter()
cache = collection.CollisionCache(collection.cache_path(gr_type), collection.table_path(gr_type))
detector = collection.RH56F1CollisionFilter(cache, config['collision']['approach_mm']/1000,
    config['collision']['path_step_mm']/1000, config['collision']['max_hit_voxels'])
startup = time.perf_counter()-t0
stats = collections.defaultdict(lambda: {'calls':0, 'seconds':0., 'failures':0})
ik_calls=[]
def wrap(name, f):
 def run(*args, **kwargs):
  st=time.perf_counter(); failed=False
  stats[name]['calls']+=1
  try: return f(*args, **kwargs)
  except Exception:
   failed=True; stats[name]['failures']+=1; raise
  finally:
   duration=time.perf_counter()-st
   stats[name]['seconds']+=duration
   if name=='ik': ik_calls.append({'seconds':duration,'failed':failed})
 return run
for name in ['ik', 'plan_poses', 'joint_margin', 'approach_continuous']:
 setattr(collection,name,wrap(name,getattr(collection,name)))
detector.check=wrap('collision',detector.check)
t0=time.perf_counter()
result=collection.choose_candidate(scene,grasps,state,handeye,mount,config,converter,cache,detector)
elapsed=time.perf_counter()-t0
checked=result[-1]
reasons=collections.Counter('accepted' if r.get('accepted') else ('joint_margin' if r.get('reason','').startswith('关节余量') else r.get('reason')) for r in checked)
expected=json.loads((trial/('screening'+a.suffix+'.json')).read_text())['checked']
summary={'trial':a.trial,'suffix':a.suffix,'scene_points':len(scene),'candidates':len(grasps),
 'cache_init_s':startup, 'screening_s':elapsed,'stats_inclusive':dict(stats),
 'ik_success_s':sum(r['seconds'] for r in ik_calls if not r['failed']),
 'ik_failed_s':sum(r['seconds'] for r in ik_calls if r['failed']),
 'checked':len(checked),'reasons':dict(reasons),
 'selected_input_index':checked[-1]['input_index'] if result[0] is not None else None,
 'selected_depth_backoff_mm':checked[-1]['depth_backoff_mm'] if result[0] is not None else None,
 'same_decisions_as_saved':[(r['input_index'],r['depth_backoff_mm'],r.get('accepted',False),r.get('reason')) for r in checked]==[(r['input_index'],r['depth_backoff_mm'],r.get('accepted',False),r.get('reason')) for r in expected]}
a.output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
