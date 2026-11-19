"""Compare equivalent membership methods on saved screening inputs, offline."""
from pathlib import Path
import inspect, json, sys, textwrap, time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'1_own')]
import importlib.util
spec=importlib.util.spec_from_file_location('collection',ROOT/'1_own/collect_rh56f1_grasp_data.py')
c=importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
import generate_mesh_and_pointcloud.rh56f1_urdf.core.filter_collisions as collision_module
from nero.config import load_config
config=load_config(); gr_type='tripod'
cache=c.CollisionCache(c.cache_path(gr_type),c.table_path(gr_type))
detector=c.RH56F1CollisionFilter(cache,.1,.002,4)
converter=c.RH56F1Converter(grasp_type=gr_type)
def membership_sorted(query, occupied):
 pos=np.searchsorted(occupied,query)
 inside=pos<len(occupied)
 out=np.zeros(len(query),dtype=bool)
 out[inside]=occupied[pos[inside]]==query[inside]
 return out
source=textwrap.dedent(inspect.getsource(c.RH56F1CollisionFilter.check))
source=source.replace('np.isin(query, occupied, assume_unique=True)','membership_sorted(query, occupied)')
namespace=dict(collision_module.__dict__,membership_sorted=membership_sorted)
exec(compile(source,'<offline sorted membership experiment>','exec'),namespace)
fast=namespace['check']
results=[]
for trial_name,suffix in [('20261118_110332_222417',''),('20261118_111242_754975','_3')]:
 trial=ROOT/'1_own/data/rh56f1_trials'/trial_name
 scene=np.load(trial/('capture'+suffix)/'scene.npy')
 grasps=np.load(trial/('inference'+suffix)/'grasps.npy')
 batch=converter.from_numpy(grasps,opening_margin_m=.005)
 by_index={r['input_index']:r for r in batch['converted']}
 checked=json.loads((trial/('screening'+suffix+'.json')).read_text())['checked']
 for r in checked:
  if 'collision' not in r: continue
  variant=c.backoff_candidate(by_index[r['input_index']],r['depth_backoff_mm'])
  detector.geometry(variant['lookup_key'])
  st=time.perf_counter();old=detector.check(scene,variant);old_s=time.perf_counter()-st
  st=time.perf_counter();new=fast(detector,scene,variant);new_s=time.perf_counter()-st
  results.append(dict(trial=trial_name,suffix=suffix,input_index=r['input_index'],backoff_mm=r['depth_backoff_mm'],original_s=old_s,sorted_search_s=new_s,identical_reports=old==new))
summary=dict(cases=len(results),original_s=sum(r['original_s'] for r in results),sorted_search_s=sum(r['sorted_search_s'] for r in results),all_reports_identical=all(r['identical_reports'] for r in results),results=results)
Path(__file__).with_name('collision_membership_results.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2))
