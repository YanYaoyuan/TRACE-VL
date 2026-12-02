"""Narrow parent/geometry guards; execute on A100 CPUs, not authoring PC."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from trace_vl.core_vlm import full_history_training as helper


def arguments(arm='full'):
    return SimpleNamespace(**helper.geometry(arm), full_history_arm=arm,
        rank=8, steps=64, pixels=65536, timestamp_policy='native-index-fps',
        native_observation_policy=helper.POLICY, updates=256, accumulation=4,
        microbatch_size=1, seed=17, lr=2e-5, examples=0, native_backend='torch', native_check=True,
        temporal='none', side_attention='none', native_calibration='none',
        feature_cache='/new/common/features', init_checkpoint=helper.PARENT_CHECKPOINT,
        manifest='/bound/TRAIN', training_media_index='/bound/MEDIA')


def asset_hash(path):
    return helper.TRAIN_MANIFEST if str(path).endswith('TRAIN') else helper.TRAIN_MEDIA


def previous():
    return {'id': helper.PARENT['run'], 'ordered_release': {'id': helper.BASE_RELEASE},
        'config': {'ordered_arm': 'F', 'temporal': 'none', 'side_attention': 'none',
            'native_calibration': 'none', 'mode': 'grid', 'pool_grid': [4, 4], 'steps': 64,
            'pixels': 65536, 'rank': 8, 'recent_dense_steps': 2, 'native_prefix': 'all',
            'timestamp_policy': 'native-index-fps', 'native_observation_policy': helper.POLICY}}


class Contracts(unittest.TestCase):
    def test_full_geometry_keeps_every_native_block_without_extra_module(self):
        self.assertEqual(helper.geometry('full'), {'native_prefix': 'all', 'mode': 'full',
            'pool_grid': [4, 4], 'recent_dense_steps': 0})

    def test_unknown_geometry_is_not_a_fallback(self):
        with self.assertRaises(ValueError):
            helper.geometry('grid8')

    def test_both_declared_arms_admit_the_exact_recipe(self):
        with patch.object(helper, 'sha', side_effect=asset_hash):
            self.assertTrue(helper.validate_arguments(arguments('grid')))
            self.assertTrue(helper.validate_arguments(arguments('full')))

    def test_full_arm_cannot_keep_a_grid_only_bypass_flag(self):
        args = arguments()
        args.recent_dense_steps = 2
        with self.assertRaisesRegex(ValueError, 'geometry_differs'):
            helper.validate_arguments(args)

    def test_legacy_migration_flag_cannot_authorize_new_geometry(self):
        args = arguments()
        args.allow_native_observation_migration = True
        with self.assertRaisesRegex(ValueError, 'exact_parent'):
            helper.validate_arguments(args)

    def test_old_parent_run_is_not_accepted(self):
        record = {**helper.PARENT, 'run': 'previous-F256'}
        with self.assertRaisesRegex(ValueError, 'latest_F_parent'):
            helper.validate_parent_record(arguments(), previous(), record, helper.PARENT_COMPLETE_SHA)

    def test_changed_parent_checkpoint_receipt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'latest_F_parent'):
            helper.validate_parent_record(arguments(), previous(), helper.PARENT, '0' * 64)

    def test_admitted_migration_never_reuses_parent_optimizer(self):
        # Isolate semantic migration checks; actual parent self-hash/bytes are
        # checked by the real A100 preflight and GPU admission.
        with patch.object(helper, 'digest', return_value=helper.PARENT['run']):
            proof = helper.validate_parent_record(arguments(), previous(), helper.PARENT, helper.PARENT_COMPLETE_SHA)
        self.assertFalse(proof['full_history_continuation']['optimizer_reused'])
        self.assertEqual(proof['full_history_continuation']['geometry'], helper.geometry('full'))


if __name__ == '__main__':
    unittest.main()
