"""Real-backbone initialization parity for the native T2 side reader.

This helper performs inference only when explicitly called on the model host.
Teacher-forced and cached paths each have their own matched native control.
Their cross-path numerical difference is descriptive, never a parity gate.
"""
from __future__ import annotations

import math

import torch

from .native import NativeVideoQALoss
from .native_generate import greedy_from_cache
from .t2_native import recent_native_record


def _difference(left, right, label):
    if (left.shape != right.shape or left.numel() < 1
            or not bool(torch.isfinite(left).all() & torch.isfinite(right).all())):
        raise RuntimeError(f'{label}: finite, matching full-vocabulary logits required')
    return float((left.float() - right.float()).abs().max())


def _choice(logits, record, backbone):
    if 'options' not in record:
        return None
    ids = [backbone.ids(chr(65 + index)) for index in range(len(record['options']))]
    if any(len(value) != 1 or not 0 <= value[0] < logits.shape[-1] for value in ids):
        raise ValueError('initial MC parity requires single-token in-vocabulary option letters')
    return int(logits[[value[0] for value in ids]].argmax())


@torch.no_grad()
def validate_initial_native(net, steps, record):
    """Validate zero-output T2 against the SAME native recent model/LM LoRA.

    All original module training flags, including mixed backbone/adapter flags,
    are restored on success or failure. Native controls receive no side-memory
    context; no live ingestion state is touched. Returned values are JSON-safe.
    """
    bb = net.bb
    if bb.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('initial native parity is declared for FP32 or BF16 backbones')
    if not net.side_enabled or len(net.side_adapters) != 2:
        raise ValueError('initial validation requires two enabled T2 readers')
    if any(bool(torch.count_nonzero(adapter.out.weight)) for adapter in net.side_adapters.values()):
        raise ValueError('initial native validation must run before the zero output projections train')
    limit = 1e-5 if bb.dtype == torch.float32 else .05
    modules, seen = [], set()
    for root in (net, bb.model, bb.language_model, getattr(bb, 'peft', None)):
        if root is not None:
            for module in root.modules():
                if id(module) not in seen:
                    seen.add(id(module))
                    modules.append((module, module.training))
    try:
        net.eval()
        bb.model.eval()
        bb.language_model.eval()
        recent, recent_record = recent_native_record(bb, steps, record, net.recent_dense_steps)
        native = NativeVideoQALoss(bb, mode='full', answer_end_token_id=net.answer_end_token_id)
        native.eval()
        embeds, positions, counter, _, native_info = native.prefix(recent, recent_record)
        t2_embeds, t2_positions, t2_counter, _, prefix_info = net.prefix(steps, record)
        if (not torch.equal(embeds, t2_embeds) or not torch.equal(positions, t2_positions)
                or counter.pos != t2_counter.pos):
            raise RuntimeError('T2 initialization does not preserve the native recent prefix/positions')
        if (embeds.shape[1] < 2 or not bool((positions[:, -1] == positions[0, -1]).all())
                or int(positions[0, -1]) + 1 != counter.pos):
            raise RuntimeError('native cache control must finish at one exact text continuation position')

        t2_logits, t2_targets, info = net.answer_logits(steps, record)
        native_logits, native_targets, _ = native.answer_logits(recent, recent_record)
        same_targets = bool(torch.equal(t2_targets, native_targets))
        full_gap = _difference(t2_logits, native_logits, 'teacher-forced native parity')
        full_argmax = bool(torch.equal(t2_logits.argmax(-1), native_logits.argmax(-1)))
        t2_full_choice = _choice(t2_logits[0, 0], record, bb)
        native_full_choice = _choice(native_logits[0, 0], record, bb)
        if not same_targets or full_gap > limit or not full_argmax or t2_full_choice != native_full_choice:
            raise RuntimeError(f'teacher-forced native parity failed: targets_equal={same_targets}, '
                               f'max_logit_gap={full_gap}, argmax_equal={full_argmax}, '
                               f'choice_equal={t2_full_choice == native_full_choice}, tolerance={limit}')

        t2_generation, t2_first = net.generate_native(steps, record, max_new_tokens=1,
            eos_ids=net.answer_end_token_id, return_first_logits=True)
        # Match T2's CACHE execution shape exactly. A direct full-prefill
        # comparison would also measure GDN kernel/chunking roundoff.
        cache = bb.new_cache()
        bb.lm(embeds[:, :-1], positions[:, :-1], cache=cache, use_cache=True)
        last_token = int(recent_record['native_layout'].inputs['input_ids'][0, -1])
        native_generation, native_first = greedy_from_cache(bb, cache, int(positions[0, -1]),
            [last_token], max_new_tokens=1, eos_ids=net.answer_end_token_id, return_first_logits=True)
        del cache
        cached_gap = _difference(t2_first, native_first, 'cached native parity')
        cached_argmax = bool(torch.equal(t2_first.argmax(-1), native_first.argmax(-1)))
        generation_equal = all(t2_generation[name] == native_generation[name] for name in
                               ('token_ids', 'stop_token_id', 'stop_reason', 'predicted_tokens', 'eos', 'truncated'))
        t2_cached_choice = _choice(t2_first, record, bb)
        native_cached_choice = _choice(native_first, record, bb)
        if (cached_gap > limit or not cached_argmax or not generation_equal
                or t2_cached_choice != native_cached_choice):
            raise RuntimeError(f'cached native parity failed: max_logit_gap={cached_gap}, '
                               f'argmax_equal={cached_argmax}, generation_equal={generation_equal}, '
                               f'choice_equal={t2_cached_choice == native_cached_choice}, tolerance={limit}')
        cross_t2 = _difference(t2_logits[0, 0], t2_first, 'descriptive T2 full/cache difference')
        cross_native = _difference(native_logits[0, 0], native_first, 'descriptive native full/cache difference')
        if not all(math.isfinite(value) for value in (full_gap, cached_gap, cross_t2, cross_native)):
            raise RuntimeError('initial native parity recorded a nonfinite difference')
        audit = record['native_layout'].audit
        return {'passed': True, 'protocol': 't2-initial-native-matched-execution-parity-v1',
                'dtype': str(bb.dtype), 'tolerance': limit, 'shared_lm_and_lora': True,
                'zero_output_projections': True, 'native_controls_side_context': False,
                'teacher_forced': {'max_all_vocab_logit_gap': full_gap, 'target_ids_equal': same_targets,
                    'argmax_all_answer_positions_equal': full_argmax,
                    'choice_equal': t2_full_choice == native_full_choice,
                    't2_choice': t2_full_choice, 'native_choice': native_full_choice,
                    'target_ids': t2_targets.tolist(), 'answer_positions': len(t2_targets)},
                'cached_generation': {'max_all_vocab_logit_gap': cached_gap,
                    'argmax_equal': cached_argmax, 'generation_equal': generation_equal,
                    'choice_equal': t2_cached_choice == native_cached_choice,
                    't2_choice': t2_cached_choice, 'native_choice': native_cached_choice,
                    't2': t2_generation, 'native': native_generation,
                    'native_cache_prefill_tokens': int(embeds.shape[1] - 1),
                    'native_cache_tail_token_ids': [last_token], 'native_cache_tail_position': int(positions[0, -1])},
                'descriptive_crosspath': {'used_as_gate': False,
                    't2_teacher_forced_to_cache_first_logit_gap': cross_t2,
                    'native_teacher_forced_to_cache_first_logit_gap': cross_native,
                    'note': 'Different prefill/chunking kernels can round GDN state differently; '
                            'only matched teacher-forced and matched cached comparisons are parity gates.'},
                'observation': {'id': record.get('id'), 'source': record.get('source_group', record.get('video')),
                    'query_time': float(record['query_time']), 'observed_blocks': len(steps),
                    'actual_observed_frames': 2 * len(steps), 'recent_blocks': len(recent),
                    'recent_frame_times': [[float(t) for t in step.frame_times] for step in recent],
                    'video_sha256': audit.get('video_sha256'),
                    'decoded_rgb_sha256': audit.get('decoded_rgb_sha256'),
                    'timestamp_policy': audit.get('timestamp_policy'),
                    'recent_native_input_ids_sha256': recent_record['native_layout'].audit.get('input_ids_sha256')},
                'tokens': {'recent_native_prefix_tokens': int(embeds.shape[1]),
                    'recent_native_visual_tokens': native_info['visual_tokens_total'],
                    'teacher_forced_sequence_tokens': info['sequence_tokens'],
                    'bank_blocks': prefix_info['bank_blocks'], 'bank_visual_tokens': prefix_info['bank_visual_tokens'],
                    'bank_selected_step_indices': prefix_info['bank_selected_step_indices'],
                    'bank_block_midpoints': prefix_info['bank_block_midpoints']}}
    finally:
        for module, training in modules:
            module.training = training
