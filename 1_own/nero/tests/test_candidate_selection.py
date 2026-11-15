"""Target seeds and depth alternatives, without devices or a network forward pass."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'1_own'),str(ROOT/'1_own/script')]
import infer_grasps as inference
from nero.config import load_config
from nero.transforms import pose_matrix

spec=importlib.util.spec_from_file_location('selection_collector',ROOT/'1_own/collect_rh56f1_grasp_data.py')
collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)


def native_rows():
    rows=np.tile(np.r_[.8,.05,.03,.03,np.eye(3).ravel(),[0,0,.06],-1],(3,1))
    rows[:,0]=[.99,.9,.8]
    rows[:,13:16]=[[0,0,0],[.1,0,.06],[.2,0,.07]]
    return rows


class CandidateSelection(unittest.TestCase):
    def test_table_mask_precedes_top_k_and_preserves_full_scene_and_seed_identity(self):
        raw=native_rows();scene=raw[:,13:16].copy();before=scene.copy()
        # A rotated camera: base height comes from camera Y, not camera Z.
        bc=pose_matrix([0,0,0,np.pi/2,0,0])
        raw[:,14]=raw[:,15];raw[:,15]=.5
        mask,info=inference.filter_table_seeds(raw,scene,dict(T_base_camera=bc.tolist(),
            table_height_m=0,min_seed_height_m=.015))
        np.testing.assert_array_equal(mask,[False,True,True])
        rows,ids,_=inference.nms_with_seed_rows(raw[mask],np.array([9,7,4])[mask],1)
        self.assertEqual(ids.tolist(),[7]);self.assertAlmostEqual(rows[0,0],.9)
        self.assertEqual(info['rejected_count'],1)
        np.testing.assert_array_equal(scene,before)

    def test_backoff_preserves_hand_mount_opening_and_source_candidate(self):
        converter=collector.RH56F1Converter()
        rotation=pose_matrix([0,0,0,.3,.7,-.4])[:3,:3]
        source=converter.convert(.05,[.1,.2,.5],rotation,opening_margin_m=.005)
        source['native_depth_m']=.03;before=copy.deepcopy(source)
        variant=collector.depth_variant(source,20)
        for key in ('T_scene_grasp','T_scene_hand'):
            np.testing.assert_allclose(np.array(variant[key])[:3,3]-np.array(source[key])[:3,3],-.02*rotation[:,0])
        np.testing.assert_allclose(np.array(variant['T_scene_hand'])@np.array(variant['T_hand_grasp']),variant['T_scene_grasp'])
        self.assertEqual(variant['controls'],source['controls'])
        self.assertEqual(variant['lookup_key'],source['lookup_key'])
        self.assertAlmostEqual(variant['effective_depth_m'],.01)
        self.assertEqual(source,before)

    def test_alternatives_retry_after_ik_or_path_failure_and_all_checks_gate_acceptance(self):
        for failure_stage in ('ik','path'):
            with self.subTest(stage=failure_stage),tempfile.TemporaryDirectory() as folder:
                config=load_config();config['collision']['table_height_m']=0
                raw=native_rows()[:2];rows=inference.contact_centered(raw);original=rows.copy()
                state=dict(T_base_flange=np.eye(4).tolist(),joints=[0]*7)
                def collision(scene,candidate):
                    hit=candidate['depth_backoff_mm']==0
                    return dict(collision=hit,final_collision=hit,first_collision_backoff_m=0,
                                max_hit_voxels=10 if hit else 0)
                def plan(candidate,*args):
                    if failure_stage=='ik' and candidate['depth_backoff_mm']==10:
                        raise ValueError('IK fixture failed')
                    return dict(backoff=candidate['depth_backoff_mm'])
                def check(plan,*args):
                    if failure_stage=='path' and plan['backoff']==10:
                        raise ValueError('Path fixture failed')
                    return dict(table_height_m=0)
                with patch.object(collector,'ensure_cache',return_value=object()),\
                     patch.object(collector,'RH56F1CollisionFilter') as detector,\
                     patch.object(collector,'paths_for_candidate',side_effect=plan) as ik,\
                     patch.object(collector,'check_plan',side_effect=check) as full:
                    detector.return_value.check.side_effect=collision
                    detector.return_value.hit_points.return_value=np.array([[.1,0,.06]])
                    selected,path,_=collector.choose_plan(raw[:,13:16],rows,state,np.eye(4),np.eye(4),
                                                         config,Path(folder),raw_grasps=raw)
                self.assertEqual(selected['input_index'],1)
                self.assertEqual(selected['depth_backoff_mm'],20)
                self.assertEqual(path['depth_backoff_mm'],20)
                self.assertEqual(ik.call_count,2)
                self.assertEqual(full.call_count,1 if failure_stage=='ik' else 2)
                report=json.loads((Path(folder)/'screening.json').read_text())
                self.assertEqual(report['table_seed_filter']['rejected_input_indices'],[0])
                self.assertEqual([r['depth_backoff_mm'] for r in report['checked']],[0,10,20])
                self.assertEqual([r['accepted'] for r in report['checked']],[False,False,True])
                self.assertEqual(report['checked'][0]['collision_samples_scene_m'],[[.1,0,.06]])
                np.testing.assert_array_equal(rows,original)

    def test_shallow_native_depth_cannot_be_retreated_past_the_seed(self):
        config=load_config();config['collision']['table_height_m']=0
        raw=native_rows()[1:2];raw[:,3]=.005
        with tempfile.TemporaryDirectory() as folder,\
             patch.object(collector,'ensure_cache',return_value=object()),\
             patch.object(collector,'RH56F1CollisionFilter') as detector,\
             patch.object(collector,'paths_for_candidate') as ik:
            detector.return_value.check.return_value=dict(collision=True,final_collision=True)
            detector.return_value.hit_points.return_value=np.empty((0,3))
            selected,_,_=collector.choose_plan(raw[:,13:16],inference.contact_centered(raw),
                dict(T_base_flange=np.eye(4).tolist(),joints=[0]*7),np.eye(4),np.eye(4),config,Path(folder),raw)
            self.assertIsNone(selected);ik.assert_not_called()
            self.assertEqual(detector.return_value.check.call_count,1)

    def test_new_config_rejects_invalid_backoffs_and_heights(self):
        base=load_config()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.json'
            for values in ([],[10],[0,-10],[0,20,10],[0,10,10],[0,30],[0,float('nan')]):
                config=copy.deepcopy(base);config['collision']['depth_backoffs_mm']=values
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError,'depth_backoffs'):
                    load_config(path)
            for value in (-1,float('nan'),True):
                config=copy.deepcopy(base);config['inference']['min_seed_height_mm']=value
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError,'min_seed_height'):
                    load_config(path)


if __name__=='__main__':
    unittest.main()
