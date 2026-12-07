"""Narrow latest-F continuation with matched grid/full native history inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

PROTOCOL = 'full-history-matched-qa-continuation-v1'
BASE_RELEASE = 'c2559e24575e1d622b9927a4e026388da72442e9be4d45c1575ac5b747ca1669'
PARENT = {'run': '8dcddd43802d63366e5e8ef8572871c57c1d8d4471430908d742df1b03efde80',
          'update': 256, 'adapter_sha256': 'd5992f31936c5c8e9b05c52578f5439f048736a9664991b6fb35fd8a53b20878'}
PARENT_COMPLETE_SHA = 'cf7d8dfc92502400a6d6652f271688db244410b05774e74a205df479a1a8dc75'
PARENT_CHECKPOINT = '/data/yyy/tracevl-runs/ordered-visual-continuation-20261201-001/train/F/checkpoint-000256'
TRAIN_MANIFEST = '242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4'
TRAIN_MEDIA = '82ca359beadc901f6fa9510a9ec03a9e3bb98e78bb8841ccb64b6f05aa9c1eef'
POLICY = 'native-uniform-causal-cap128-min4-v1'
CACHE_POLICY = 'full-history-continuation-common-dense-features-v1'


def require(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def geometry(arm):
    require(arm in ('grid', 'full'), 'explicit_grid_or_full_history_arm_required')
    return {'native_prefix': 'all', 'mode': 'grid' if arm == 'grid' else 'full',
            'pool_grid': [4, 4], 'recent_dense_steps': 2 if arm == 'grid' else 0}


def authenticate_release():
    root = Path(__file__).resolve().parents[3]
    proof = json.loads((root / 'full-history-release.json').read_text())
    require(proof.get('id') == digest({k: v for k, v in proof.items() if k != 'id'})
            and proof.get('protocol') == PROTOCOL and proof.get('base_release_id') == BASE_RELEASE
            and proof.get('common_parent') == {**PARENT, 'complete_sha256': PARENT_COMPLETE_SHA},
            'full_history_release_identity_differs')
    files = proof.get('source_files', {})
    require(set(files) == {str(p.relative_to(root)) for p in (root / 'src').rglob('*.py')},
            'full_history_release_source_coverage_differs')
    for name, expected in files.items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts and sha(root / relative) == expected,
                'full_history_executed_source_changed')
    for name, module in tuple(sys.modules.items()):
        if name == 'trace_vl' or name.startswith('trace_vl.'):
            origin = getattr(module, '__file__', None)
            require(origin is not None and Path(origin).resolve().is_relative_to(root / 'src'),
                    'full_history_import_escaped_source_release')
            relative = str(Path(origin).resolve().relative_to(root))
            require(files.get(relative) == sha(origin), 'full_history_imported_source_changed')
    return proof


def validate_arguments(args):
    arm = getattr(args, 'full_history_arm', None)
    if arm is None:
        return False
    expected = {**geometry(arm), 'rank': 8, 'steps': 64, 'pixels': 65536,
        'timestamp_policy': 'native-index-fps', 'native_observation_policy': POLICY,
        'updates': 256, 'accumulation': 4, 'microbatch_size': 1, 'seed': 17,
        'lr': 2e-5, 'examples': 0, 'native_backend': 'torch', 'native_check': True,
        'temporal': 'none', 'side_attention': 'none', 'native_calibration': 'none'}
    require(all(getattr(args, key, None) == value for key, value in expected.items()),
            'full_history_frozen_recipe_or_geometry_differs')
    require(not getattr(args, 'allow_ordered_visual_continuation', False)
            and getattr(args, 'ordered_arm', None) is None
            and not getattr(args, 'allow_native_calibration_migration', False)
            and not getattr(args, 'allow_native_observation_migration', False)
            and not getattr(args, 'preservation_teacher', False)
            and getattr(args, 'preservation_weight', 0.) == 0.
            and bool(getattr(args, 'feature_cache', None))
            and bool(getattr(args, 'init_checkpoint', None))
            and bool(getattr(args, 'training_media_index', None)),
            'full_history_requires_exact_parent_cache_and_QA_only_scope')
    require(Path(args.init_checkpoint).resolve() == Path(PARENT_CHECKPOINT), 'latest_F_checkpoint_path_required')
    require(sha(args.manifest) == TRAIN_MANIFEST and sha(args.training_media_index) == TRAIN_MEDIA,
            'full_history_pinned_balanced_TRAIN_assets_changed')
    return True


def validate_parent_record(args, previous, record, complete_sha):
    require(complete_sha == PARENT_COMPLETE_SHA and all(record.get(k) == v for k, v in PARENT.items())
            and previous.get('id') == digest({k: v for k, v in previous.items() if k != 'id'})
            == PARENT['run'] and previous.get('ordered_release', {}).get('id') == BASE_RELEASE,
            'full_history_exact_latest_F_parent_required')
    expected = {'ordered_arm': 'F', 'temporal': 'none', 'side_attention': 'none',
        'native_calibration': 'none', 'mode': 'grid', 'pool_grid': [4, 4], 'steps': 64,
        'pixels': 65536, 'rank': 8, 'recent_dense_steps': 2, 'native_prefix': 'all',
        'timestamp_policy': 'native-index-fps', 'native_observation_policy': POLICY}
    require(all(previous['config'].get(k) == v for k, v in expected.items()),
            'full_history_parent_must_be_unmodified_grid_F')
    return {**record, 'parent_run': previous['id'], 'parent_configuration': previous['config'],
        'interface_migration': 'latest F256 to explicit native history geometry; fresh optimizer',
        'full_history_continuation': {'authorized': True, 'parent': PARENT,
            'arm': args.full_history_arm, 'geometry': geometry(args.full_history_arm),
            'optimizer_reused': False, 'additional_updates': 256, 'trainable_scope': 'LM LoRA only'}}


def validate_parent(args, previous, record):
    require(validate_arguments(args), 'explicit_full_history_continuation_required')
    return validate_parent_record(args, previous, record, sha(Path(args.init_checkpoint) / 'complete.json'))


def validate_curriculum(rows, args, world):
    require(world == 4 and len(rows) == len({row['id'] for row in rows}) == 4096
            and Counter(row.get('mixture_family') for row in rows) == {'general': 2048, 'temporal': 2048}
            and args.updates * world * args.accumulation * args.microbatch_size == len(rows),
            'full_history_same_balanced4096_one_pass_four_ranks_required')


def verify_loaded_initialization(args, parameters):
    import torch
    from .train import tensor_digest
    state = torch.load(Path(args.init_checkpoint) / 'training.pt', map_location='cpu', weights_only=True)
    saved = state.get('parameters', {})
    require(state.get('run') == PARENT['run'] and state.get('update') == 256
            and parameters and set(saved) == set(parameters)
            and all(name.startswith('lm_model.') and 'lora_' in name for name in parameters)
            and sum(v.numel() for v in parameters.values()) == 6193152
            and tensor_digest(saved) == PARENT['adapter_sha256'], 'full_history_LoRA_parameter_schema_differs')
    for name, parameter in parameters.items():
        old = saved[name]
        require(parameter.requires_grad and old.shape == parameter.shape and old.dtype == parameter.dtype
                and bool(torch.isfinite(old).all()) and torch.equal(old, parameter.detach().cpu()),
                'full_history_parent_LoRA_not_exactly_loaded')
    return {'parent_lora_exact': True, 'parent_lora_sha256': PARENT['adapter_sha256'],
        'loaded_lora_sha256': tensor_digest(parameters), 'lora_parameters': 6193152,
        'added_parameters': 0, 'fresh_optimizer': True, 'parent_optimizer_reused': False}


def load_parameters(net, checkpoint, receipt):
    import torch
    from .train import tensor_digest, parameter_groups
    state = torch.load(Path(checkpoint) / 'training.pt', map_location='cpu', weights_only=True)
    saved = state.get('parameters', {})
    actual = {name: value for name, value in net.named_parameters() if 'lora_' in name}
    require(not hasattr(net, 'temporal') and not hasattr(net, 'side_adapters')
            and not hasattr(net, 'calibrators') and actual and set(saved) == set(actual)
            and state.get('run') == receipt['run'] and state.get('update') == receipt['update']
            and tensor_digest(saved) == receipt['adapter_sha256']
            and sum(v.numel() for v in actual.values()) == 6193152,
            'full_history_checkpoint_LoRA_identity_differs')
    for name, value in actual.items():
        old = saved[name]
        require(name.startswith('lm_model.') and old.shape == value.shape and old.dtype == value.dtype
                and bool(torch.isfinite(old).all()) and torch.equal(old, value.detach().cpu()),
                'full_history_live_LoRA_checkpoint_copy_differs')
    groups = {key: {'sha256': tensor_digest(values), 'parameters': sum(p.numel() for p in values.values())}
        for key, values in parameter_groups(actual).items()}
    require(receipt.get('parameter_groups') == groups, 'full_history_checkpoint_parameter_groups_differ')
    return {'exact_checkpoint_copy': True, 'parameter_sha256': tensor_digest(actual),
            'lora_parameters': 6193152, 'added_parameters': 0, 'parameter_tensors': len(actual)}


def observation_binding(args, run):
    require(validate_arguments(args), 'full_history_observation_admission_required')
    release = authenticate_release()
    require(run.get('full_history_release') == release, 'full_history_observation_release_differs')
    names = ('native.py', 'data.py', 'feature_cache.py', 't2_evaluate.py', '../v3/backbone.py')
    producers = {name: sha(Path(__file__).parent / name) for name in names}
    require(all(run['code'].get(name) == value for name, value in producers.items()),
            'full_history_dense_feature_producer_differs')
    return {'policy': CACHE_POLICY, 'sampling_policy': POLICY, 'new_release_id': release['id'],
        'minimum_actual_frames': 4, 'maximum_actual_frames': 128, 'common_parent': PARENT,
        'training_media_index_sha256': sha(args.training_media_index), 'frozen_visual_producers': producers,
        'helper_sha256': sha(__file__), 'consumer_geometry_excluded_from_dense_cache_identity': True}


def training_samples(backbone, args, rows, run):
    from .t2_evaluate import CappedEvaluationSamples, EvaluationMedia
    binding = observation_binding(args, run)
    require(run.get('native_observation_binding') == binding, 'full_history_observation_binding_differs')
    child = argparse.Namespace(**vars(args))
    child.feature_cache = str(Path(args.feature_cache) / CACHE_POLICY / digest(binding))
    return CappedEvaluationSamples(backbone, child, rows, run, EvaluationMedia(args.training_media_index, child.feature_cache))
