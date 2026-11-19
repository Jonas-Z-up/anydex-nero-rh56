from pathlib import Path
import sys,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'1_own')]
from nero.config import load_config,resolve_path
from nero.transforms import load_handeye
from nero.planning import apply_points
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
from generate_mesh_and_pointcloud.rh56f1_urdf.core.collision_cache import CollisionCache
from generate_mesh_and_pointcloud.rh56f1_urdf.core.paths import cache_path,table_path
config=load_config();he=load_handeye(resolve_path(config['calibration_file']))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
cases=[('20261118_110332_222417','_2',(145,220,295,405)),('20261118_111242_754975','_2',(215,210,360,465)),('20261118_111538_356258','_2',(195,180,355,405))]
canvas=Image.new('RGB',(1280,3*540),(21,27,35));D=ImageDraw.Draw(canvas)
extra=[]
for row,(name,suffix,box) in enumerate(cases):
 trial=ROOT/'1_own/data/rh56f1_trials'/name;capture=trial/('capture'+suffix);inf=trial/('inference'+suffix)
 meta=json.loads((inf/'inference.json').read_text());cam=json.loads((capture/'camera.json').read_text());k=cam['color_intrinsics']
 raw=np.load(inf/'raw_grasps.npy');gr=np.load(inf/'grasps.npy')
 checked=json.loads((trial/('screening'+suffix+'.json')).read_text())['checked'];accepted=next(x for x in checked if x.get('accepted'));idx=accepted['input_index']
 def uv(p):
  return np.stack([k['fx']*p[:,0]/p[:,2]+k['ppx'],k['fy']*p[:,1]/p[:,2]+k['ppy']],1)
 native_uv=uv(raw[:,13:16]);contact=gr[idx,13:16]-accepted['depth_backoff_mm']/1000*gr[idx,4:13].reshape(3,3)[:,0];contact_uv=uv(contact[None])[0]
 out=Image.open(capture/'color.png').convert('RGB');draw=ImageDraw.Draw(out)
 draw.rectangle(box,outline='#77aaff',width=2)
 for rank in reversed(range(min(len(raw),10))):
  x,y=native_uv[rank]
  if not (0<=x<640 and 0<=y<480):continue
  color='#ffad42';draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
  label=str(rank+1);draw.text((x+5,y-13),label,font=small,fill=color,stroke_width=2,stroke_fill='black')
 x,y=native_uv[idx];cx,cy=contact_uv
 draw.line((x,y,cx,cy),fill='#4dff84',width=2)
 draw.ellipse((x-7,y-7,x+7,y+7),outline='#4dff84',width=3)
 draw.line((cx-7,cy,cx+7,cy),fill='#4dff84',width=3);draw.line((cx,cy-7,cx,cy+7),fill='#4dff84',width=3)
 label='selected #%d'%(idx+1);tx=min(500,max(5,cx-125));ty=min(460,max(166,cy+12))
 draw.text((tx,ty),label,font=font,fill='#4dff84',stroke_width=2,stroke_fill='black')
 crop=Image.open(capture/'color.png').convert('RGB');draw2=ImageDraw.Draw(crop)
 with np.load(inf/'cgr_features.npz',allow_pickle=False) as f:
  seeds=f['seed_xyz_m']; obj=f['objectness_mask']; coords=uv(seeds)
 state=json.loads((trial/('capture_state'+suffix+'.json')).read_text());bc=np.asarray(state['before']['T_base_flange'])@he
 h=apply_points(bc,seeds)[:,2]-meta['table_seed_filter']['table_height_m'];near=np.abs(h)<=.008
 for x,y in coords[near&obj]:
  if 0<=x<640 and 0<=y<480:draw2.ellipse((x-1,y-1,x+1,y+1),fill='#ff5d73')
 y0=row*540
 D.text((12,y0+7),name+suffix+'  top %.3f / selected %.3f'%(raw[0,0],raw[idx,0]),fill='white',font=font)
 D.text((650,y0+7),'Seeds within +/-8 mm of estimated table: %d / 2048'%near.sum(),fill='white',font=font)
 canvas.paste(out,(0,y0+32));canvas.paste(crop,(640,y0+32))
 D.text((12,y0+514),'Orange: top-10 native seeds; green O: selected seed; green +: final grasp center',fill='#dce5ef',font=small)
 D.text((650,y0+514),'Red: near-table seeds classified as foreground; blue box: visual reference only',fill='#dce5ef',font=small)
 within=(native_uv[:,0]>=box[0])&(native_uv[:,0]<=box[2])&(native_uv[:,1]>=box[1])&(native_uv[:,1]<=box[3])
 candidates=RH56F1Converter(grasp_type=meta['grasp_type']).from_numpy(gr,opening_margin_m=.005)['converted']
 cand=next(c for c in candidates if c['input_index']==idx)
 cache=CollisionCache(cache_path(meta['grasp_type']),table_path(meta['grasp_type']))
 hand=np.asarray(cand['T_scene_hand']);hand[:3,3]-=accepted['depth_backoff_mm']/1000*np.asarray(cand['T_scene_grasp'])[:3,0]
 world=apply_points(bc,apply_points(hand,cache.get(cand['lookup_key'])['points_hand_m']))
 reasons={}
 for r in checked:
  if within[r['input_index']]:
   why=r.get('reason','accepted');why='joint margin' if why.startswith('关节余量') else why
   reasons[why]=reasons.get(why,0)+1
 extra.append(dict(trial=name,suffix=suffix,selected_rank=idx+1,selected_native_pixel=native_uv[idx].tolist(),selected_final_center_pixel=contact_uv.tolist(),visual_reference_box=box,candidates_with_native_seed_in_visual_box=int(within.sum()),screening_reasons_in_visual_box=reasons,selected_hand_lowest_sample_height_mm=float((world[:,2].min()-meta['table_seed_filter']['table_height_m'])*1000)))
canvas.save(Path(__file__).with_name('candidate_diagnostics.png'))
Path(__file__).with_name('visual_checks.json').write_text(json.dumps(extra,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(extra,ensure_ascii=False,indent=2))
