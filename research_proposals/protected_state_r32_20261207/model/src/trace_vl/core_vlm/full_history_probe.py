"""Two actual TRAIN QA updates per geometry; no development score or training claim."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time

from .full_history_training import (
    PARENT, PARENT_CHECKPOINT, PARENT_COMPLETE_SHA, TRAIN_MANIFEST, TRAIN_MEDIA,
    authenticate_release, digest, geometry, load_parameters, require, sha,
)

FIXTURE = Path('/data/yyy/tracevl-runs/f-input-budget-20261202-002/TRAIN-fixture')
TRAIN = Path('/data/yyy/tracevl-runs/native-calibration-20261201-001/train.jsonl')
MEDIA = TRAIN.with_name('train-media-index.json')


def tree_signature(value):
    import torch
    from .train import tensor_digest
    if isinstance(value, torch.Tensor):
        return {'sha256': tensor_digest({'value': value.reshape(-1)}),
                'shape': list(value.shape), 'dtype': str(value.dtype)}
    if isinstance(value, dict):
        return [[str(type(k)), str(k), tree_signature(v)] for k, v in sorted(value.items(), key=lambda x: str(x[0]))]
    if isinstance(value, (tuple, list)):
        return [tree_signature(v) for v in value]
    require(value is None or isinstance(value, (int, float, str, bool)), 'unsupported_probe_optimizer_tree')
    return value


def run_arm(arm, args, release, row, media, cache_run):
    import torch
    from trace_vl.v3.backbone import Backbone
    from trace_vl.v3.config import BackboneConfig, StreamConfig
    from .native_recent import make_native_qa, validate_native_path
    from .ordered_native import make_ordered_qa
    from .t2_evaluate import CappedEvaluationSamples
    from .train import checked_checkpoint, gradient_norm, parameter_delta_norm, restore_checkpoint, save_checkpoint, tensor_digest
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    folder = args.out / 'private' / arm
    folder.mkdir(parents=True)
    bb = Backbone(BackboneConfig(name=args.model, dtype='bfloat16', local_files_only=True),
        StreamConfig(pixels_per_frame=65536), device='cuda:0')
    bb.add_lora(8, 16, dropout=0., adapter=str(Path(PARENT_CHECKPOINT) / 'adapter'))
    bb.enable_checkpointing()
    require(bool(getattr(bb.model, 'is_gradient_checkpointing', False)), 'probe_gradient_checkpointing_not_enabled')
    shape = geometry(arm)
    net = make_native_qa(bb, answer_end_token_id=bb.tokenizer.eos_token_id, **shape)
    receipt = checked_checkpoint(PARENT_CHECKPOINT, PARENT['run'])
    loaded = load_parameters(net, PARENT_CHECKPOINT, receipt)
    require(loaded['parameter_sha256'] == PARENT['adapter_sha256'], 'probe_parent_digest_changed')
    params = {name: value for name, value in net.named_parameters() if value.requires_grad}
    require(sum(p.numel() for p in params.values()) == 6193152, 'probe_LoRA_trainability_differs')
    sample_args = argparse.Namespace(steps=64, pixels=65536, timestamp_policy='native-index-fps',
        feature_cache=str(args.out / 'private/features'), decode_workers=2, native_check=True)
    samples = CappedEvaluationSamples(bb, sample_args, [row], cache_run, media)
    steps, record = samples.batch([row])[0]
    require(len(steps) == 64 and len(set(record['native_layout'].audit['frame_indices'])) == 128,
            'probe_real_TRAIN_must_reach128_distinct_frames')
    native = validate_native_path(net, steps, record)
    native = {key: value for key, value in native.items() if key not in ('target_ids', 'cached_generation')}
    if arm == 'grid':
        baseline = make_ordered_qa(bb, 'F', answer_end_token_id=bb.tokenizer.eos_token_id,
            expected_native_sha256=release['source_files']['src/trace_vl/core_vlm/native.py'])
        net.eval()
        baseline.eval()
        with torch.no_grad():
            left, right = net.prefix(steps, record), baseline.prefix(steps, record)
            require(torch.equal(left[0], right[0]) and torch.equal(left[1], right[1]), 'probe_grid_original_F_prefix_differs')
            a, logits_a = net.generate_native(steps, record, max_new_tokens=8, eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
            b, logits_b = baseline.generate_native(steps, record, max_new_tokens=8, eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
            require(a == b and torch.equal(logits_a, logits_b), 'probe_grid_original_F_raw8_differs')
        native['exact_standard_F_prefix_and_raw8'] = True
        del baseline, left, right, logits_a, logits_b
    require(tensor_digest(params) == PARENT['adapter_sha256'], 'probe_parity_mutated_parent_parameters')
    optimizer = torch.optim.AdamW(list(params.values()), lr=2e-5, weight_decay=0.)
    require(not optimizer.state, 'probe_optimizer_not_fresh')
    updates = []
    torch.cuda.reset_peak_memory_stats()
    for update in (1, 2):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        before = {name: parameter.detach().clone() for name, parameter in params.items()}
        loss, _ = net(steps, record)
        require(bool(torch.isfinite(loss)), 'probe_nonfinite_QA_loss')
        loss.backward()
        require(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in params.values()),
                'probe_missing_or_nonfinite_LoRA_gradient')
        norm = gradient_norm(params)
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
        optimizer.step()
        delta = parameter_delta_norm(params, before)
        require(math.isfinite(norm) and norm > 0 and math.isfinite(delta) and delta > 0,
                'probe_actual_QA_gradient_and_optimizer_movement_required')
        updates.append({'update': update, 'all_gradients_finite': True,
            'lora_gradient_norm': norm, 'lora_delta_norm': delta})
        del before, loss
    run_id = digest({'protocol': 'full-history-two-QA-engineering-v1', 'release_id': release['id'],
        'arm': arm, 'parent': PARENT, 'fixture_sha256': sha(args.fixture)})
    net.eval()
    with torch.no_grad():
        teacher, targets, _ = net.answer_logits(steps, record)
        generated, first = net.generate_native(steps, record, max_new_tokens=8,
            eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
    expected_optimizer = digest(tree_signature(optimizer.state_dict()))
    save_checkpoint(folder, 2, run_id, bb, params, optimizer, 0, 1, [])
    checkpoint = folder / 'checkpoint-000002'
    saved = torch.load(checkpoint / 'training.pt', map_location='cpu', weights_only=True)
    with torch.no_grad():
        next(iter(params.values())).add_(1.)
    optimizer.state.clear()
    torch.rand(1)
    torch.rand(1, device='cuda:0')
    restored, _ = restore_checkpoint(checkpoint, run_id, params, optimizer, 0, 1)
    require(restored == 2 and tensor_digest(params) == checked_checkpoint(checkpoint, run_id)['adapter_sha256']
            and digest(tree_signature(optimizer.state_dict())) == expected_optimizer
            and torch.equal(torch.get_rng_state(), saved['rng'][0]['cpu'])
            and torch.equal(torch.cuda.get_rng_state(), saved['rng'][0]['cuda']), 'probe_exact_checkpoint_roundtrip_failed')
    with torch.no_grad():
        teacher_after, targets_after, _ = net.answer_logits(steps, record)
        generation_after, first_after = net.generate_native(steps, record, max_new_tokens=8,
            eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
    require(torch.equal(teacher, teacher_after) and torch.equal(targets, targets_after)
            and generated == generation_after and torch.equal(first, first_after), 'probe_roundtrip_all_vocab_or_raw8_differs')
    return {'passed': True, 'actual_updates': 2, 'real_TRAIN_frames': 128, 'native': native,
        'parent_exact': loaded, 'updates': updates, 'fresh_optimizer': True,
        'gradient_checkpointing': {'enabled': True, 'use_reentrant': False},
        'roundtrip': {'parameters_exact': True, 'optimizer_exact': True, 'RNG_exact': True,
            'teacher_all_vocab_exact': True, 'targets_EOS_exact': True, 'raw8_first_all_vocab_exact': True},
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()}


def main():
    import torch
    import transformers
    from .control import checkpoint_identity
    from .data import read_split
    from .native_backend import prepare_backend
    from .native_calibration_evaluate import load_training
    from .t2_evaluate import EvaluationMedia
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, default=FIXTURE / 'train.jsonl')
    parser.add_argument('--media-index', type=Path, default=FIXTURE / 'media-index.json')
    parser.add_argument('--model', default='/data/yyy/tracevl-data/core-pool-probe-2efc7cc/model')
    args = parser.parse_args()
    os.umask(0o077)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and int(os.environ.get('WORLD_SIZE', '1')) == 1,
            'single_GPU0_TRAIN_probe_required')
    require(not args.out.exists(), 'fresh_probe_root_required')
    release = authenticate_release()
    require(sha(TRAIN) == TRAIN_MANIFEST and sha(MEDIA) == TRAIN_MEDIA
            and sha(Path(PARENT_CHECKPOINT) / 'complete.json') == PARENT_COMPLETE_SHA,
            'probe_parent_or_TRAIN_bytes_changed')
    training, receipt = load_training(PARENT_CHECKPOINT)
    require(training['id'] == PARENT['run'] and all(receipt[k] == v for k, v in PARENT.items())
            and checkpoint_identity(args.model) == training['model'], 'probe_exact_parent_or_model_required')
    rows = read_split(args.fixture, 'train')
    original = {r['id']: r for r in read_split(TRAIN, 'train')}
    require(len(rows) == 1 and rows[0] == original.get(rows[0]['id']), 'probe_unmodified_existing_TRAIN_fixture_required')
    payload = json.loads(MEDIA.read_text())
    index = payload.get('videos', payload)
    fixture_media = json.loads(args.media_index.read_text())
    require(fixture_media.get('videos') == {rows[0]['video']: index[rows[0]['video']]}, 'probe_TRAIN_media_metadata_changed')
    args.out.mkdir(parents=True)
    media = EvaluationMedia(args.media_index, args.out / 'private/features')
    item = media.get(rows[0]['video'])
    require(sha(rows[0]['video']) == item['sha256'], 'probe_TRAIN_video_bytes_changed')
    backend = prepare_backend('torch')
    package = Path(__file__).parent
    cache_run = {'manifest_sha256': sha(args.fixture), 'ids': [rows[0]['id']],
        'videos': {rows[0]['video']: item['sha256']}, 'model': training['model'],
        'torch': str(torch.__version__), 'transformers': transformers.__version__,
        'code': {n: sha(package / n) for n in ('native.py', 'data.py', 'feature_cache.py', '../v3/backbone.py')},
        'config': {'steps': 64, 'pixels': 65536, 'timestamp_policy': 'native-index-fps'}}
    started = time.monotonic()
    arms = {}
    for arm in ('full', 'grid'):
        arms[arm] = run_arm(arm, args, release, rows[0], media, cache_run)
        gc.collect()
        torch.cuda.empty_cache()
    result = {'complete': True, 'passed': True, 'engineering_only': True,
        'protocol': 'full-history-two-QA-engineering-v1', 'release_id': release['id'],
        'actual_updates_per_arm': 2, 'arms': arms, 'same_parent': PARENT,
        'new_parameters': 0, 'benchmark_questions_read': 0, 'quality_result': False,
        'deterministic_algorithms_actually_enabled': torch.are_deterministic_algorithms_enabled(),
        'backend': backend, 'seconds': time.monotonic() - started}
    (args.out / 'receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'complete': True, 'passed': True, 'receipt_sha256': sha(args.out / 'receipt.json')}))


if __name__ == '__main__':
    main()
