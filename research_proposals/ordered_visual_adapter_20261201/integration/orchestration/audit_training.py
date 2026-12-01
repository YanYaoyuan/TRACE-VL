"""CPU-only full checkpoint/schedule audit, executed explicitly on A100.

No model construction, CUDA call, inference or development prediction reads.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def require(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--target', type=int, choices=(2, 256), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU_only_audit_required')
    sys.path.insert(0, str(args.stage / 'source/src'))
    import torch
    from trace_vl.core_vlm import ordered_training as ot
    from trace_vl.core_vlm.native_calibration_evaluate import load_training
    from trace_vl.core_vlm.train import parameter_groups, tensor_digest, sample_indices
    release = ot.authenticate_release()
    root, target = args.root, args.target
    results, schedule, first_order, paired_temporal = {}, None, None, None
    for arm in ('T', 'S', 'F'):
        folder = root / 'train' / arm
        training, receipt = load_training(folder / f'checkpoint-{target:06d}')
        cfg = training['config']
        require(training.get('protocol') == ot.PROTOCOL and training.get('ordered_release') == release
            and cfg.get('ordered_arm') == arm and cfg.get('temporal') == ot.KINDS[arm]
            and cfg.get('allow_ordered_visual_continuation') is True
            and not cfg.get('allow_native_calibration_migration', False)
            and not cfg.get('allow_native_observation_migration', False)
            and cfg.get('native_calibration') == 'none' and cfg.get('side_attention') == 'none'
            and cfg.get('updates') == 256 and cfg.get('seed') == 17
            and cfg.get('accumulation') == 4 and cfg.get('microbatch_size') == 1
            and training.get('world_size') == 4 and cfg.get('lr') == 2e-5
            and cfg.get('ordered_adapter_lr_factor') == 50.
            and training.get('manifest_sha256') == ot.TRAIN_MANIFEST,
            'matched_real_four_rank_configuration_required')
        initial_parent = training.get('initial_checkpoint', {})
        migration = initial_parent.get('ordered_visual_continuation', {})
        require(all(initial_parent.get(key) == value for key, value in ot.COMMON_PARENT.items())
            and migration.get('parent') == ot.COMMON_PARENT and migration.get('optimizer_reused') is False,
            'common_parent_or_fresh_optimizer_provenance_differs')
        initial = read(folder / 'initialization.json')
        init = initial['ordered_initialization']
        require(initial.get('id') == initial.get('run') == training['id']
            and initial['lora_sha256'] == ot.COMMON_PARENT['adapter_sha256']
            and init.get('parent_lora_exact') is True and init.get('fresh_optimizer') is True
            and init.get('parent_optimizer_reused') is False
            and init.get('loaded_lora_sha256') == ot.COMMON_PARENT['adapter_sha256'],
            'actual_parent_copy_or_initialization_proof_differs')
        if arm != 'F':
            value = initial['parameter_groups']['temporal']['sha256']
            require(value == init['initial_temporal_sha256'] and init['zero_up'] is True,
                    'initial_adapter_digest_or_zero_output_proof_differs')
            require(paired_temporal is None or paired_temporal == value, 'T_S_initial_parameters_not_identical')
            paired_temporal = value
        else:
            require(initial['parameter_groups']['temporal']['parameters'] == 0, 'F_allocated_adapter')
        ids = training['ids']
        require(len(ids) == len(set(ids)) == 4096 and ids == sorted(ids), 'fixed_unique_sorted4096_required')
        complete_schedule = [[[ids[i] for i in sample_indices(4096, update, 4, 4, rank, 17)]
                              for rank in range(4)] for update in range(256)]
        schedule_digest = hashlib.sha256(json.dumps(complete_schedule).encode()).hexdigest()
        require(training.get('ordered_schedule_sha256') == initial.get('ordered_schedule_sha256') == schedule_digest
            and (schedule is None or schedule == schedule_digest), 'arm_independent_complete_schedule_differs')
        schedule = schedule_digest
        state = torch.load(folder / f'checkpoint-{target:06d}' / 'training.pt', map_location='cpu', weights_only=True)
        require(receipt['update'] == state['update'] == target and state['run'] == training['id']
            and len(state['rng']) == 4
            and all(set(value) == {'cpu', 'cuda'} and all(isinstance(t, torch.Tensor) and t.dtype == torch.uint8
                and t.numel() > 0 for t in value.values()) for value in state['rng']),
            'checkpoint_update_or_four_rank_rng_state_differs')
        parameters = state['parameters']
        groups = parameter_groups(parameters)
        require(set(parameters) == set(groups['lora']) | set(groups['temporal']) and not groups['calibration']
            and bool(groups['temporal']) == (arm != 'F')
            and all(isinstance(p, torch.Tensor) and bool(torch.isfinite(p).all()) for p in parameters.values()),
            'finite_declared_full_parameter_set_required')
        if arm != 'F':
            temporal = groups['temporal']
            require(set(temporal) == {'temporal.down.weight', 'temporal.up.weight'}
                and temporal['temporal.down.weight'].ndim == 2
                and temporal['temporal.down.weight'].shape[0] == 32
                and temporal['temporal.up.weight'].shape == temporal['temporal.down.weight'].shape[::-1]
                and all(p.dtype == torch.float32 for p in temporal.values()), 'FP32_temporal_schema_differs')
        group_proof = {key: {'sha256': tensor_digest(value), 'parameters': sum(p.numel() for p in value.values())}
                       for key, value in groups.items()}
        require(group_proof == receipt['parameter_groups']
            and tensor_digest(parameters) == receipt['adapter_sha256'], 'actual_serialized_parameter_digests_differ')
        def finite(value):
            if isinstance(value, torch.Tensor): return bool(torch.isfinite(value).all())
            if isinstance(value, dict): return all(finite(item) for item in value.values())
            if isinstance(value, (list, tuple)): return all(finite(item) for item in value)
            return not isinstance(value, float) or math.isfinite(value)
        require(finite(state['optimizer']) and len(state['optimizer']['param_groups']) == (1 if arm == 'F' else 2)
            and [group.get('lr_multiplier') for group in state['optimizer']['param_groups']]
                == ([1.] if arm == 'F' else [1., 50.]), 'finite_optimizer_and_group_multipliers_required')
        metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line.strip()]
        require(metrics == state['metrics'] and len(metrics) == target, 'checkpoint_and_log_updates_differ')
        for update, entry in enumerate(metrics):
            require(entry['update'] == update + 1 and entry['question_ids_by_rank'] == complete_schedule[update]
                and entry['ordered_schedule_sha256'] == schedule_digest
                and entry['effective_batch_size'] == 16 and entry['teacher_questions'] == 0
                and all(math.isfinite(entry[key]) and entry[key] > 0
                    for key in ('lora_gradient_norm_after_clip', 'lora_parameter_update_l2'))
                and entry['ordered_active_pairs_global'] > 0, 'real_fixed_order_QA_update_audit_failed')
            if arm != 'F':
                grad, movement = entry['ordered_gradient_norms_after_clip'], entry['ordered_parameter_update_l2']
                require(set(grad) == set(movement) == set(groups['temporal'])
                    and all(math.isfinite(v) and v >= 0 for v in (*grad.values(), *movement.values()))
                    and any(v > 0 for v in grad.values()), 'finite_connected_ordered_QA_gradient_required')
        order = [entry['question_ids_by_rank'] for entry in metrics]
        require(first_order is None or first_order == order, 'T_S_F_actual_rank_order_differs')
        first_order = order
        if arm != 'F':
            require(metrics[0]['ordered_parameter_update_l2']['temporal.up.weight'] > 0
                and metrics[1]['ordered_parameter_update_l2']['temporal.down.weight'] > 0,
                'up_then_down_actual_optimizer_movement_required')
        for rank in range(4):
            parity = read(folder / f'native-parity-rank{rank}.json')
            require(parity.get('passed') is True and parity.get('ordered_arm') == arm
                and all(parity.get(key) is True for key in ('prefix_exact', 'MRoPE_exact',
                    'answer_EOS_targets_exact', 'raw_generation_exact', 'parameters_unchanged'))
                and parity.get('teacher_forced_max_all_vocab_logit_gap') == 0.
                and parity.get('cached_max_all_vocab_logit_gap') == 0., 'four_real_rank_native_QA_parities_required')
        status = read(folder / 'status.json')
        require(status.get('update') == target and status.get('target_updates') == 256
            and status.get('completed') == (target == 256), 'honest_partial_or_complete_status_required')
        results[arm] = {'passed': True, 'updates': target, 'presentations': 16 * target,
            'serialized_parameters_finite': True, 'full_and_group_digests_verified': True,
            'four_rank_RNG_states_present': True, 'four_rank_initial_QA_parity': True,
            'rank_parameter_equality_enforced_by_pinned_checkpoint_writer': True,
            'individual_adapter_movement_verified': arm != 'F',
            'parameter_sha256': receipt['adapter_sha256'], 'complete_sha256': sha(folder / f'checkpoint-{target:06d}/complete.json')}
    result = {'complete': True, 'passed': True, 'target_update': target, 'source_release': release['id'],
        'world_size': 4, 'arms': results, 'same_initial_LoRA': True, 'T_S_same_initial_adapter': True,
        'same_complete_schedule': True, 'same_actual_ID_order': True, 'schedule_sha256': schedule,
        'quality_read': False, 'audit_source_sha256': sha(__file__),
        'rank_exactness_limit': 'Pinned writer gathers all four actual parameter digests and refuses unequal ranks before checkpoint publication; this CPU audit independently verifies the single published parameter copy and four RNG states, not four separately saved model copies.'}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'complete': True, 'passed': True, 'target_update': target, 'quality_read': False}), flush=True)


if __name__ == '__main__':
    main()
