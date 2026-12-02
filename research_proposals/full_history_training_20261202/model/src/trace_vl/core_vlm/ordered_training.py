"""Explicit common-parent F/T/S continuation helpers for the existing QA loop.

No calibration flags, checkpoint identity aliases or optimizer migration. The
new release authenticates its own sources and frozen-observation namespace.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import torch

from .ordered_native import KINDS, make_ordered_qa
from .prepare import digest
from .t2_evaluate import CappedEvaluationSamples, EvaluationMedia

COMMON_PARENT = {
    'run': '3477cca32c47e39843209ac793173044ce2a6f6788b7ee53e7a269e0fb62cde6',
    'update': 256,
    'adapter_sha256': '0472d53a3e710e5c8e50f4d8ed64f730d33b28e2e8f6a52316006b9df14e9b95',
}
PARENT_FILES = {
    'training.pt': 'af61cb5c8b8ba915b59c48a0ee56da057a9314fec8022f2dc71a737e6c342fa1',
    'adapter/adapter_config.json': 'da662b4e70865dec4af717796ba896f0e8726858b255aebda6cbfe0573f124bf',
    'adapter/adapter_model.safetensors': '23b1d18dff334f5c2c404c89dd0cf1161407ffa111a0142119bdf45c3f04c7dd',
}
POLICY = 'native-uniform-causal-cap128-min4-v1'
TRAIN_MANIFEST = '242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4'
TRAIN_MEDIA = '82ca359beadc901f6fa9510a9ec03a9e3bb98e78bb8841ccb64b6f05aa9c1eef'
PROTOCOL = 'ordered-visual-balanced-common-parent-train-v1'
CACHE_POLICY = 'ordered-visual-frozen-native-training-v1'
SOURCE_KEY = 'src/trace_vl/core_vlm/native.py'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def authenticate_release():
    root = Path(__file__).resolve().parents[3]
    proof = json.loads((root / 'ordered-release.json').read_text())
    payload = {key: value for key, value in proof.items() if key != 'id'}
    require(proof.get('id') == hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
            'ordered release identity differs')
    require(proof.get('protocol') == PROTOCOL and proof.get('common_parent') == COMMON_PARENT,
            'ordered release protocol or common parent differs')
    expected_files = proof.get('source_files', {})
    actual_files = {str(p.relative_to(root)) for p in (root / 'src').rglob('*.py')}
    require(set(expected_files) == actual_files and SOURCE_KEY in expected_files,
            'ordered release source coverage differs')
    for name, expected in expected_files.items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts and sha(root / relative) == expected,
                'ordered executed source differs')
    for name, module in tuple(sys.modules.items()):
        if name == 'trace_vl' or name.startswith('trace_vl.'):
            origin = getattr(module, '__file__', None)
            require(origin is not None and Path(origin).resolve().is_relative_to(root / 'src'),
                    'ordered import escaped its authenticated source release')
            relative = str(Path(origin).resolve().relative_to(root))
            require(expected_files.get(relative) == sha(origin), 'ordered imported dependency differs')
    return proof


def validate_arguments(args):
    arm = getattr(args, 'ordered_arm', None)
    enabled = getattr(args, 'allow_ordered_visual_continuation', False)
    if arm is None and not enabled:
        require(getattr(args, 'temporal', 'none') not in ('ordered', 'symmetric'),
                'ordered architecture requires explicit continuation admission')
        return False
    require(enabled is True and arm in KINDS, 'explicit ordered continuation arm admission required')
    require(not getattr(args, 'allow_native_calibration_migration', False)
            and not getattr(args, 'allow_native_observation_migration', False)
            and getattr(args, 'native_calibration', 'none') == 'none'
            and getattr(args, 'side_attention', 'none') == 'none'
            and getattr(args, 'temporal', 'none') == KINDS[arm],
            'ordered continuation cannot borrow legacy migration or architecture flags')
    expected = {'mode': 'grid', 'pool_grid': [4, 4], 'rank': 8, 'pixels': 65536,
        'steps': 64, 'recent_dense_steps': 2, 'timestamp_policy': 'native-index-fps',
        'native_prefix': 'all', 'native_observation_policy': POLICY,
        'updates': 256, 'accumulation': 4, 'microbatch_size': 1,
        'seed': 17, 'lr': 2e-5, 'ordered_adapter_lr_factor': 50., 'examples': 0,
        'native_backend': 'torch', 'native_check': True}
    require(all(getattr(args, key, None) == value for key, value in expected.items()),
            'ordered pilot requires the frozen native grid4 recent2 balanced256 configuration')
    require(bool(getattr(args, 'init_checkpoint', None)) and bool(getattr(args, 'feature_cache', None))
            and bool(getattr(args, 'training_media_index', None))
            and not getattr(args, 'preservation_teacher', False)
            and getattr(args, 'preservation_weight', 0.) == 0.,
            'ordered pilot requires common parent frozen shared vision and QA CE only')
    require(sha(args.manifest) == TRAIN_MANIFEST and sha(args.training_media_index) == TRAIN_MEDIA,
            'ordered TRAIN curriculum or qualified media differs')
    return True


def validate_curriculum(rows, args, world):
    require(world == 4 and len(rows) == len({row['id'] for row in rows}) == 4096
            and Counter(row.get('mixture_family') for row in rows) == {'general': 2048, 'temporal': 2048}
            and args.updates * world * args.accumulation * args.microbatch_size == len(rows),
            'ordered pilot requires a common complete balanced4096 one-pass schedule on four ranks')


def validate_parent(args, previous, record):
    require(validate_arguments(args), 'explicit ordered continuation required')
    payload = {key: value for key, value in previous.items() if key != 'id'}
    require(previous.get('id') == hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
            'common parent run identity differs')
    require(previous['id'] == COMMON_PARENT['run']
            and all(record.get(key) == value for key, value in COMMON_PARENT.items())
            and all(record['files'].get(name) == value for name, value in PARENT_FILES.items()),
            'new common continued-F256 checkpoint identity differs')
    expected = {'mode': 'grid', 'pool_grid': [4, 4], 'rank': 8, 'steps': 64, 'pixels': 65536,
        'recent_dense_steps': 2, 'timestamp_policy': 'native-index-fps', 'native_prefix': 'all',
        'native_observation_policy': POLICY, 'temporal': 'none', 'side_attention': 'none',
        'native_calibration': 'none', 'preservation_teacher': False}
    require(all(previous['config'].get(key) == value for key, value in expected.items()),
            'new common parent must be the audited capped uncalibrated native baseline')
    return {**record, 'parent_run': previous['id'], 'parent_configuration': previous['config'],
        'interface_migration': 'audited capped continued-F256 to matched F/T/S; fresh optimizer',
        'ordered_visual_continuation': {'authorized': True, 'parent': COMMON_PARENT,
            'ordered_arm': args.ordered_arm, 'temporal': KINDS[args.ordered_arm],
            'optimizer_reused': False, 'additional_updates': 256,
            'maximum_actual_frames': 128, 'minimum_actual_frames': 4}}


def parameter_schema(net, arm):
    require(arm in KINDS and getattr(net, 'ordered_arm', None) == arm, 'ordered factory arm differs')
    require(not hasattr(net, 'calibrators') and not hasattr(net, 'side_adapters'),
            'ordered factory allocated an unrelated module')
    require(all(name.startswith(('lm_model.', 'temporal.')) for name, _ in net.named_parameters()),
            'ordered factory allocated an unknown parameter root')
    temporal = {name: value for name, value in net.named_parameters() if name.startswith('temporal.')}
    expected = {} if arm == 'F' else {
        'temporal.down.weight': (32, net.bb.hidden), 'temporal.up.weight': (net.bb.hidden, 32)}
    require(temporal.keys() == expected.keys() and hasattr(net, 'temporal') == (arm != 'F'),
            'ordered adapter parameter schema differs')
    for name, value in temporal.items():
        require(tuple(value.shape) == expected[name] and value.dtype == torch.float32,
                'ordered adapter shape or FP32 storage differs')
    if temporal:
        require(net.temporal.kind == KINDS[arm] and net.temporal.allow_empty_history is True,
                'ordered adapter mode or native opt-in differs')
    return temporal


def verify_loaded_initialization(args, parameters):
    from .train import tensor_digest
    state = torch.load(Path(args.init_checkpoint) / 'training.pt', map_location='cpu', weights_only=True)
    saved = state.get('parameters', {})
    lora = {name: value for name, value in parameters.items() if name.startswith('lm_model.') and 'lora_' in name}
    temporal = {name: value for name, value in parameters.items() if name.startswith('temporal.')}
    require(set(parameters) == set(lora) | set(temporal)
            and saved.keys() == lora.keys() and state.get('run') == COMMON_PARENT['run']
            and state.get('update') == 256 and tensor_digest(saved) == COMMON_PARENT['adapter_sha256'],
            'ordered parent saved LoRA parameter identity differs')
    for name, value in lora.items():
        old = saved[name]
        require(isinstance(old, torch.Tensor) and old.shape == value.shape and old.dtype == value.dtype
                and bool(torch.isfinite(old).all()) and torch.equal(old, value.detach().cpu()),
                'ordered parent LoRA was not copied exactly')
    expected_count = 0
    # Use exact schema rather than depending on dictionary iteration for counts.
    if args.ordered_arm == 'F':
        require(not temporal, 'F must allocate no temporal adapter')
    else:
        require(set(temporal) == {'temporal.down.weight', 'temporal.up.weight'}
                and temporal['temporal.down.weight'].shape[0] == 32
                and temporal['temporal.up.weight'].shape == temporal['temporal.down.weight'].shape[::-1]
                and all(p.dtype == torch.float32 and bool(torch.isfinite(p).all()) for p in temporal.values())
                and not bool(torch.count_nonzero(temporal['temporal.up.weight'])),
                'ordered adapter must have the declared FP32 down and exact-zero up')
        expected_count = sum(p.numel() for p in temporal.values())
    return {'parent_lora_exact': True, 'parent_lora_sha256': tensor_digest(saved),
        'loaded_lora_sha256': tensor_digest(lora), 'initial_temporal_sha256': tensor_digest(temporal),
        'added_parameters': expected_count, 'zero_up': True, 'fresh_optimizer': True,
        'parent_optimizer_reused': False}


def make_optimizer(groups, args):
    values = [value for group in groups.values() for value in group.values()]
    require(groups['lora'] and not groups['calibration']
            and bool(groups['temporal']) == (args.ordered_arm != 'F')
            and len(values) == len({id(value) for value in values}), 'ordered optimizer groups differ or overlap')
    specs = [{'params': list(groups['lora'].values()), 'lr': args.lr, 'lr_multiplier': 1.}]
    if groups['temporal']:
        specs.append({'params': list(groups['temporal'].values()),
            'lr': args.lr * args.ordered_adapter_lr_factor, 'lr_multiplier': args.ordered_adapter_lr_factor})
    optimizer = torch.optim.AdamW(specs, lr=args.lr, weight_decay=0.)
    require(not optimizer.state, 'ordered continuation must start with empty AdamW state')
    return optimizer


def gradient_audit(parameters, global_active_pairs):
    result = {}
    for name, value in parameters.items():
        if value.grad is None or not bool(torch.isfinite(value.grad).all()):
            raise RuntimeError('ordered parameter is unused or has nonfinite QA gradient')
        result[name] = float(value.grad.detach().float().norm())
    if parameters and global_active_pairs > 0 and not any(value > 0 for value in result.values()):
        raise RuntimeError('signal-bearing ordered update has no QA gradient')
    return result


def load_ordered_parameters(net, checkpoint, receipt, arm):
    from .train import tensor_digest
    temporal = parameter_schema(net, arm)
    state = torch.load(Path(checkpoint) / 'training.pt', map_location='cpu', weights_only=True)
    saved = state.get('parameters', {})
    actual = {name: value for name, value in net.named_parameters()
              if (name.startswith('lm_model.') and 'lora_' in name) or name.startswith('temporal.')}
    require({name for name, value in net.named_parameters() if value.requires_grad} == set(actual),
            'ordered runtime has an undeclared or frozen trainable parameter set')
    require(saved and saved.keys() == actual.keys() and state.get('run') == receipt['run']
            and state.get('update') == receipt['update']
            and tensor_digest(saved) == receipt['adapter_sha256'], 'ordered saved parameter identity differs')
    if temporal:
        net.temporal.load_state_dict({name.removeprefix('temporal.'): saved[name] for name in temporal}, strict=True)
    for name, value in actual.items():
        old = saved[name]
        require(isinstance(old, torch.Tensor) and old.shape == value.shape and old.dtype == value.dtype
                and bool(torch.isfinite(old).all()) and torch.equal(old, value.detach().cpu()),
                'ordered loaded parameter does not exactly match checkpoint')
    lora = {name: value for name, value in actual.items() if name.startswith('lm_model.')}
    groups = {'lora': lora, 'temporal': temporal, 'calibration': {}}
    expected_groups = {key: {'sha256': tensor_digest(values),
        'parameters': sum(value.numel() for value in values.values())} for key, values in groups.items()}
    require(receipt.get('parameter_groups') == expected_groups, 'ordered checkpoint group proof differs')
    return {'exact_checkpoint_copy': True, 'parameter_sha256': tensor_digest(actual),
        'lora_sha256': tensor_digest(lora), 'temporal_sha256': tensor_digest(temporal),
        'lora_parameters': sum(value.numel() for value in lora.values()),
        'added_parameters': sum(value.numel() for value in temporal.values()), 'parameter_tensors': len(actual)}


def validate_subject(args, training, receipt, common_training, common_receipt):
    arm = getattr(args, 'ordered_arm', None) or getattr(args, 'subject', None)
    release = authenticate_release()
    require(arm in KINDS and common_training.get('id') == COMMON_PARENT['run']
            and all(common_receipt.get(key) == value for key, value in COMMON_PARENT.items())
            and all(common_receipt.get('files', {}).get(key) == value for key, value in PARENT_FILES.items()),
            'ordered evaluation common parent or subject differs')
    cfg = training['config']
    initial = training.get('initial_checkpoint', {})
    migration = initial.get('ordered_visual_continuation', {})
    require(training.get('protocol') == PROTOCOL and training.get('ordered_release') == release
            and cfg.get('ordered_arm') == arm and cfg.get('temporal') == KINDS[arm]
            and cfg.get('allow_ordered_visual_continuation') is True
            and not cfg.get('allow_native_calibration_migration', False)
            and not cfg.get('allow_native_observation_migration', False)
            and cfg.get('native_calibration', 'none') == 'none'
            and cfg.get('side_attention', 'none') == 'none'
            and not cfg.get('preservation_teacher', False)
            and cfg.get('updates') == receipt.get('update') == 256
            and cfg.get('accumulation') == 4 and cfg.get('microbatch_size') == 1
            and cfg.get('seed') == 17 and cfg.get('lr') == 2e-5
            and cfg.get('ordered_adapter_lr_factor') == 50.
            and training.get('world_size') == 4
            and training.get('manifest_sha256') == TRAIN_MANIFEST
            and all(initial.get(key) == value for key, value in COMMON_PARENT.items())
            and migration.get('authorized') is True and migration.get('parent') == COMMON_PARENT
            and migration.get('optimizer_reused') is False and migration.get('ordered_arm') == arm,
            'ordered evaluation subject differs from the matched new continuation')
    expected = {'mode': 'grid', 'pool_grid': [4, 4], 'rank': 8, 'steps': 64, 'pixels': 65536,
        'recent_dense_steps': 2, 'timestamp_policy': 'native-index-fps', 'native_prefix': 'all',
        'native_observation_policy': POLICY}
    require(all(cfg.get(key) == value for key, value in expected.items()), 'ordered observation configuration differs')
    return {'ordered_arm': arm, 'native_prefix': 'all', 'temporal_kind': KINDS[arm],
        'common_parent': COMMON_PARENT, 'interface_migration': migration,
        'side_readers': False, 'carried_lm_state': False, 'official_protocol_admitted': False}


def observation_binding(args, run):
    require(validate_arguments(args), 'ordered capped samples require explicit admission')
    release = authenticate_release()
    initial = run.get('initial_checkpoint', {})
    require(run.get('ordered_release') == release
            and all(initial.get(key) == value for key, value in COMMON_PARENT.items()),
            'ordered observation binding lacks authenticated release or new common parent')
    names = ('native.py', 'data.py', 'feature_cache.py', 't2_evaluate.py', '../v3/backbone.py')
    producer = {name: sha(Path(__file__).parent / name) for name in names}
    require(all(run['code'].get(name) == value for name, value in producer.items()),
            'ordered frozen visual producer identity differs')
    return {'policy': CACHE_POLICY, 'sampling_policy': POLICY,
        'minimum_actual_frames': 4, 'maximum_actual_frames': 128,
        'selection': '2*min(64,floor(eligible_actual_PTS/2)); inherited uniform actual distinct indices',
        'common_parent': COMMON_PARENT, 'new_release_id': release['id'],
        'training_media_index_sha256': sha(args.training_media_index),
        'helper_sha256': sha(__file__), 'frozen_visual_producers': producer}


class OrderedTrainingSamples(CappedEvaluationSamples):
    def __init__(self, backbone, args, rows, run):
        binding = observation_binding(args, run)
        require(run.get('native_observation_binding') == binding, 'ordered run observation binding differs')
        child = argparse.Namespace(**vars(args))
        child.feature_cache = str(Path(args.feature_cache) / CACHE_POLICY / digest(binding))
        self.observation_binding = binding
        super().__init__(backbone, child, rows, run, EvaluationMedia(args.training_media_index, child.feature_cache))


@torch.no_grad()
def validate_initial_native(net, steps, record):
    from .train import tensor_digest
    require(net.ordered_arm in KINDS, 'ordered zero-init parity requires the declared factory')
    if hasattr(net, 'temporal'):
        require(not bool(torch.count_nonzero(net.temporal.up.weight)), 'ordered parity requires zero output projection')
    flags = [(module, module.training) for module in net.modules()]
    parameters = {name: p for name, p in net.named_parameters() if p.requires_grad}
    before = tensor_digest(parameters)
    try:
        net.eval()
        control = make_ordered_qa(net.bb, 'F', answer_end_token_id=net.answer_end_token_id,
                                  expected_native_sha256=net.native_source_sha256)
        left, right = net.prefix(steps, record), control.prefix(steps, record)
        require(torch.equal(left[0], right[0]) and torch.equal(left[1], right[1])
                and left[2].pos == right[2].pos, 'ordered zero-init prefix or native positions differ')
        logits, targets, _ = net.answer_logits(steps, record)
        expected, target, _ = control.answer_logits(steps, record)
        require(torch.equal(logits, expected) and torch.equal(targets, target),
                'ordered zero-init teacher forced full-vocabulary/EOS parity differs')
        raw, first = net.generate_native(steps, record, max_new_tokens=8,
            eos_ids=net.answer_end_token_id, return_first_logits=True)
        baseline, baseline_first = control.generate_native(steps, record, max_new_tokens=8,
            eos_ids=net.answer_end_token_id, return_first_logits=True)
        require(raw == baseline and torch.equal(first, baseline_first),
                'ordered zero-init raw generation or first full-vocabulary logits differ')
        require(before == tensor_digest(parameters), 'ordered parity mutated trainable parameters')
        return {'passed': True, 'protocol': 'ordered-exact-initial-native-parity-v1',
            'ordered_arm': net.ordered_arm, 'prefix_exact': True, 'MRoPE_exact': True,
            'teacher_forced_max_all_vocab_logit_gap': 0., 'cached_max_all_vocab_logit_gap': 0.,
            'answer_EOS_targets_exact': True, 'raw_generation_exact': True,
            'observed_blocks': len(steps), 'active_emitted_pairs': max(len(steps) - 3, 0),
            'architecture': net.architecture_config(), 'parameters_unchanged': True}
    finally:
        for module, training in flags:
            module.training = training
