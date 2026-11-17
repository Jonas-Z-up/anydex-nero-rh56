"""Grasp-type registry: one template per type, and hand poses come from it.

Runs without hardware or MuJoCo; the geometry itself is covered by
generate_mesh_and_pointcloud/rh56f1_urdf/tests.
"""
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / '1_own')]

from nero.config import DEFAULT_CONFIG, load_config
from generate_mesh_and_pointcloud.rh56f1_urdf.core.paths import GRASP_TYPES, cache_path, table_path, template_path
from generate_mesh_and_pointcloud.rh56f1_urdf.core.templates import load_template, transition_path


class GraspTypeChecks(unittest.TestCase):
    def test_every_type_has_a_template_a_table_and_a_cache_slot(self):
        for grasp_type in GRASP_TYPES:
            template = load_template(template_path(grasp_type))
            self.assertEqual(template['grasp_type'], grasp_type)
            self.assertEqual(table_path(grasp_type).name, 'width_lookup_%s.json' % grasp_type)
            self.assertEqual(cache_path(grasp_type).name, grasp_type)
            for name in ('observe', 'pregrasp', 'close'):
                self.assertIn(name, template['poses'], grasp_type)

    def test_hand_poses_come_from_the_selected_template(self):
        raw = json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
        for grasp_type in GRASP_TYPES:
            config = copy.deepcopy(raw)
            config['grasp_type'] = grasp_type
            config['hand']['grasp_type_overrides'] = {}
            loaded = load_config_from_mapping(config)
            template = load_template(template_path(grasp_type))
            for key in ('observe_controls', 'pregrasp_controls', 'close_controls'):
                pose = key.replace('_controls', '')
                self.assertEqual(loaded['hand'][key], template['poses'][pose]['controls'], (grasp_type, key))
            self.assertEqual(loaded['hand']['grasp_type'], grasp_type)

    def test_overrides_win_and_do_not_leak_between_types(self):
        raw = json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
        raw['grasp_type'] = 'tripod'
        raw['hand']['grasp_type_overrides'] = {
            'tripod': {'close_controls': [1740, 1740, 1000, 1000, 1350, 750]},
            'envelope': {'close_controls': [1000, 1000, 1000, 1000, 1350, 600]},
        }
        loaded = load_config_from_mapping(copy.deepcopy(raw))
        self.assertEqual(loaded['hand']['close_controls'], [1740, 1740, 1000, 1000, 1350, 750])
        # The other poses still track the tripod template.
        self.assertEqual(loaded['hand']['pregrasp_controls'], [1740, 1740, 1740, 1740, 1350, 750])
        # Selecting another type picks up only its own override.
        raw['grasp_type'] = 'envelope'
        loaded = load_config_from_mapping(copy.deepcopy(raw))
        self.assertEqual(loaded['hand']['close_controls'], [1000, 1000, 1000, 1000, 1350, 600])

    def test_cache_key_overrides_are_rejected(self):
        # observe/pregrasp are sampled and looked up by exact key, so an override
        # there would silently disagree with the built cache.
        raw = json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
        raw['grasp_type'] = 'tripod'
        for key in ('observe_controls', 'pregrasp_controls'):
            raw['hand']['grasp_type_overrides'] = {'tripod': {key: [1740, 1740, 1740, 1740, 1350, 750]}}
            with self.assertRaises(ValueError):
                load_config_from_mapping(copy.deepcopy(raw))

    def test_unknown_type_is_rejected(self):
        raw = json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
        raw['grasp_type'] = 'power_grasp'
        with self.assertRaises(ValueError):
            load_config_from_mapping(raw)

    def test_transition_samples_and_close_pose_are_cacheable(self):
        # plan.check_plan looks up every sampled transition pose and the close
        # pose by exact six-channel key, so both must appear in the transition list.
        for grasp_type in GRASP_TYPES:
            template = load_template(template_path(grasp_type))
            path = transition_path(template)
            self.assertIn(template['poses']['observe']['controls'], path)
            self.assertIn(template['poses']['pregrasp']['controls'], path)
            steps = [abs(a - b) for first, second in zip(path, path[1:])
                     for a, b in zip(first, second)]
            self.assertLessEqual(max(steps), template['transition_step_units'])
            self.assertNotEqual(template['poses']['close']['controls'], template['poses']['pregrasp']['controls'])


def load_config_from_mapping(config):
    from nero.config import load_config_from
    return load_config_from(config)


if __name__ == '__main__':
    unittest.main()
