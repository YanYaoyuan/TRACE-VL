"""A100 stdlib control/statistics contracts; no project or model imports."""
import copy
import unittest
from unittest.mock import patch

import controller as c
from run_benchmark import validate_run
from score_complete import CATEGORIES, TASKS, official_macro, paired_macro


class Contracts(unittest.TestCase):
    def test_busy_or_low_memory_GPUs_are_never_taken_over(self):
        devices = '\n'.join(f'{index}, 40960, NVIDIA A100' for index in range(4))
        self.assertTrue(c.gpu_snapshot(devices, '')['idle'])
        self.assertFalse(c.gpu_snapshot(devices, '12345\n')['idle'])
        self.assertFalse(c.gpu_snapshot(devices.replace('40960', '10000', 1), '')['idle'])
        self.assertEqual(c.gpu_snapshot(devices, '12345')['unowned_processes_stopped'], 0)

    def test_GG_admission_requires_all13_fresh_caches_and_matching_package(self):
        value = {'complete': True, 'passed': True, 'engineering_only': True, 'subject': 'grid_grid',
            'package_sha256': 'package', 'protocol_sha256': 'protocol', 'fresh_cache_events': 13,
            'A_B_A_isolation_exact': True, 'cases': [{'passed': True}] * 4,
            'benchmark_questions_read': 0, 'quality_scored': False}
        c.validate_admission(value, 'package', 'protocol')
        for field, replacement in (('fresh_cache_events', 12), ('package_sha256', 'wrong'), ('quality_scored', True)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'actual_GG13_cache_TRAIN_admission_required'):
                c.validate_admission({**value, field: replacement}, 'package', 'protocol')

    def test_old9105_hash_baseline_is_immutable(self):
        baseline = {'subjects': {'grid_full': {'run_sha256': 'fixed', 'units': {'one': 'raw'}}}}
        with patch.object(c, 'old_snapshot', return_value=baseline):
            c.validate_old_snapshot(copy.deepcopy(baseline))
            changed = copy.deepcopy(baseline)
            changed['subjects']['grid_full']['units']['one'] = 'modified'
            with self.assertRaisesRegex(ValueError, 'old_three_runs_or9105_raw_predictions_changed'):
                c.validate_old_snapshot(changed)

    def test_foreign_GF_run_or_changed_inputs_cannot_resume_GG(self):
        ids = [str(index) for index in range(3035)]
        run = {'policy': c.GG_POLICY, 'subject': 'grid_grid', 'package_sha256': 'package',
            'protocol_sha256': 'protocol', 'admission_sha256': 'admission', 'ids': ids,
            'input_manifest_sha256': c.MANIFEST_SHA, 'supplemental_after_prior_scores_seen': True}
        run['id'] = c.digest(run)
        validate_run(run, 'package', 'protocol', 'admission', ids)
        for field, replacement in (('subject', 'grid_full'), ('input_manifest_sha256', 'other-input')):
            bad = {**run, field: replacement}
            bad['id'] = c.digest({key: value for key, value in bad.items() if key != 'id'})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'same_frozen_GG_run_identity_required'):
                validate_run(bad, 'package', 'protocol', 'admission', ids)

    def test_official_overall_is_mean_three_category_task_macros(self):
        totals = {task: [1 if task in CATEGORIES['backward'] else 0, 1] for task in TASKS}
        result = official_macro(totals)
        self.assertAlmostEqual(result['overall'], 100 / 3)
        self.assertEqual(result['backward'], 100)
        self.assertEqual(result['realtime'], 0)

    def test_source_bootstrap_preserves_constant_paired_effect_for_every_task(self):
        rows = [(source, task, 1) for source in ('source-a', 'source-b') for task in TASKS]
        result = paired_macro(rows)
        self.assertEqual(result['replicates'], 4000)
        self.assertEqual(result['seed'], 23)
        for effect in result['effects'].values():
            self.assertEqual(effect['delta_pp'], 100)
            self.assertEqual(effect['source_cluster_95_interval_pp'], [100, 100])


if __name__ == '__main__':
    unittest.main()
