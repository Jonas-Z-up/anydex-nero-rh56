from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'1_own')]
from nero.transforms import transform,load_handeye
from nero.config import resolve_path,load_config
from nero.planning import apply_points
config=load_config(); he=load_handeye(resolve_path(config['calibration_file']))
rows=[]
for trial in sorted((ROOT/'1_own/data/rh56f1_trials').glob('20261118*')):
 for inf in sorted(trial.glob('inference*')):
  mp=inf/'inference.json'; fp=inf/'cgr_features.npz'
  if not (mp.exists() and fp.exists()):continue
  m=json.loads(mp.read_text());suffix=inf.name[len('inference'):]
  state=json.loads((trial/('capture_state'+suffix+'.json')).read_text());bc=np.asarray(state['before']['T_base_flange'])@he
  table=m['table_seed_filter']['table_height_m']
  with np.load(fp,allow_pickle=False) as data:f={k:data[k] for k in data.files}
  decoded=f['decoded_grasps']; heights=apply_points(bc,decoded[:,13:16])[:,2]-table
  obj=f['objectness_mask']; near=np.abs(heights)<=.008
  output=np.load(inf/'raw_grasps.npy');adapted=np.load(inf/'grasps.npy')
  screening=json.loads((trial/('screening'+suffix+'.json')).read_text())['checked']
  accepted=[x for x in screening if x.get('accepted')]
  r=dict(trial=trial.name,suffix=suffix,seed_count=len(decoded),objectness_kept=int(obj.sum()),
   near_table_seed_count=int(near.sum()),near_table_objectness_kept=int((near&obj).sum()),
   stage_rows={k:len(f[k]) for k in ['decoded_seed_rows','basic_filter_seed_rows','table_filter_seed_rows','width_filter_seed_rows','nms_seed_rows','output_seed_rows']},
   table_height_m=table,output_score_min=float(output[:,0].min()) if len(output) else None,
   output_score_max=float(output[:,0].max()) if len(output) else None,
   exported_native_seed_height_min_mm=float(((apply_points(bc,output[:,13:16])[:,2]-table)*1000).min()) if len(output) else None,
   exported_contact_height_min_mm=float(((apply_points(bc,adapted[:,13:16])[:,2]-table)*1000).min()) if len(output) else None,
   attempted=len(screening))
  if accepted:
   acc=accepted[0]; idx=acc['input_index']; backoff=acc['depth_backoff_mm']/1000
   raw=output[idx];contact=adapted[idx].copy();rotation=contact[4:13].reshape(3,3);contact[13:16]-=backoff*rotation[:,0]
   r['selected']=dict(input_index=idx,score=float(raw[0]),depth_backoff_mm=backoff*1000,source_depth_mm=float(raw[3]*1000),
    seed_height_mm=float((apply_points(bc,raw[None,13:16])[0,2]-table)*1000),
    final_grasp_center_height_mm=float((apply_points(bc,contact[None,13:16])[0,2]-table)*1000),
    contact_in_camera_m=contact[13:16].tolist(),source_seed_row=int(f['output_seed_rows'][idx]))
  rows.append(r)
Path(__file__).with_name('quality_metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:print(json.dumps(r))
