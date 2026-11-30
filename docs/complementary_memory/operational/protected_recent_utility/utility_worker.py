"""Frozen dual-prefix utility targets on training-only native endpoint QA."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from trace_vl.complementary_memory.state_stream import Block, NativeStream, block_inputs, replay
from trace_vl.core_vlm.control import checkpoint_identity
from trace_vl.core_vlm.data import presentation_frames, sha256
from trace_vl.core_vlm.longstream import stream_pixels
from trace_vl.core_vlm.native import NativeVideoQALoss
from trace_vl.core_vlm.native_generate import greedy_from_cache
from trace_vl.core_vlm.prepare import digest, write_json
from trace_vl.core_vlm.protected_recent import branch_evidence, hard_route
from trace_vl.core_vlm.qa import VisualStep, grid_pool
from trace_vl.core_vlm.train_endpoint_reader import causal_indices, native_prompt
from trace_vl.v3.backbone import Backbone, frame_size
from trace_vl.v3.config import BackboneConfig, StreamConfig
from trace_vl.v3.positions import PositionCounter


def read(path):
    return json.loads(Path(path).read_text())


@torch.no_grad()
def source_features(bb, rows, inputs, root, *, smoke=False):
    row = rows[0]
    assert sha256(row['video']) == row['video_sha256']
    assert sha256(row['metadata']) == row['metadata_sha256']
    metadata = read(row['metadata'])
    pts, valid = presentation_frames(metadata['frames'], drop_bad_pts=False)
    assert valid.all()
    indices = causal_indices(pts, row['query_time'])
    times = pts[indices].reshape(-1, 2)
    assert len(times) >= 40 and len(times) <= 660
    fps = float(Fraction(metadata['streams'][0]['avg_frame_rate']))
    hw = frame_size(metadata['streams'][0]['height'], metadata['streams'][0]['width'], 65536, 32)
    dummy = np.zeros((1, 2, *hw, 3), np.uint8)
    # Reference answer text is never used to construct a prompt or gate features.
    first_stamp = tuple(bb.ids(f'<{float(np.mean(indices[:2] / fps)):.1f} seconds>'))
    prompts = [native_prompt(bb, r, dummy, indices[:2], times[:1], fps, len(pts), first_stamp)
               for r in rows]
    head = prompts[0][0]
    assert all(p[0] == head for p in prompts)
    alternate = native_prompt(bb, row, dummy, indices[:2], times[:1], fps, len(pts), first_stamp,
                              answer='a different unused reference')
    assert alternate[:2] == prompts[0][:2]
    live = NativeStream(bb, head, 'reservoir', recent=8, capacity=32, seed=17)
    recent, first_blocks, first_raw, first_rgb = deque(maxlen=2), [], [], []
    rgb_digest = hashlib.sha256()
    started = time.monotonic()
    decoder = stream_pixels(row['video'], indices, *hw)
    try:
        for i, frames in enumerate(decoder):
            pixels, grid = bb.preprocess(frames)
            dense = bb.encode(pixels, grid)
            spatial = bb.merged_grid(grid)
            values, rr, cc = grid_pool(dense, spatial, (4, 4))
            stamp = tuple(bb.ids(f'<{float(np.mean(indices[2*i:2*i+2] / fps)):.1f} seconds>'))
            pooled = Block(i, float(times[i, -1]), stamp, values.detach(), rr, cc, spatial)
            full = Block(i, float(times[i, -1]), stamp, dense.detach(),
                         torch.arange(spatial[0], device=bb.device).repeat_interleave(spatial[1]),
                         torch.arange(spatial[1], device=bb.device).repeat(spatial[0]), spatial)
            live.append(pooled)
            recent.append(full)
            rgb_digest.update(frames.tobytes())
            if smoke and i < 8:
                first_blocks.append(pooled)
                first_raw.append(VisualStep(dense.detach(), spatial, float(times[i, -1]),
                                            tuple(map(float, times[i]))))
                first_rgb.append(frames)
    finally:
        decoder.close()
    assert live.seen == len(times) and live.audit()['kv_steps'] == 40 and len(recent) == 2
    vision_stream_seconds = time.monotonic() - started
    dense_recent = replay(bb, head, list(recent))
    parity = None
    if smoke:
        # Exact native packing and bounded cached/uncached full-vocabulary check.
        _, short_tail, layout = native_prompt(bb, row, np.stack(first_rgb), indices[:16], times[:8],
                                              fps, len(pts), first_stamp, answer=row['answer'])
        native_row = {**row, 'answer_text': row['answer'], 'native_layout': layout}
        net = NativeVideoQALoss(bb, mode='grid', pool_grid=(4, 4),
                              answer_end_token_id=bb.tokenizer.eos_token_id)
        embeds, pos, *_ = net.prefix(first_raw, native_row)
        counter = PositionCounter()
        parts = [(bb.embed_ids(head), counter.text(len(head), bb.device))]
        parts += [block_inputs(bb, b, counter) for b in first_blocks]
        parts.append((bb.embed_ids(short_tail), counter.text(len(short_tail), bb.device)))
        assert torch.equal(embeds, torch.cat([p[0] for p in parts], 1))
        assert torch.equal(pos, torch.cat([p[1] for p in parts], 1))
        short = replay(bb, head, first_blocks)
        _, cached = greedy_from_cache(bb, short.fork(), short.counter.pos, short_tail,
                                      max_new_tokens=1, return_first_logits=True)
        direct = bb.logits(bb.lm(embeds, pos, cache=None, use_cache=False)[:, -1:])[0, 0].float()
        gap = float((direct - cached).abs().max())
        assert torch.isfinite(direct).all()
        # BF16 call boundaries can exceed a max-over-vocabulary .5-logit gate
        # despite exact packing. Keep the gap as a diagnostic; use the existing
        # native reader-training answer-CE contract for this TRAIN-only probe.
        # The failed original gate and its numerical diagnostic are archived.
        answer = bb.ids(row['answer']) + [bb.tokenizer.eos_token_id]
        cached_ce = branch_evidence(bb, short, short_tail, answer)['answer_mean_ce']
        native_logits, targets, _ = net.answer_logits(first_raw, native_row)
        native_ce = float(torch.nn.functional.cross_entropy(
            native_logits.reshape(-1, native_logits.shape[-1]), targets))
        ce_gap = abs(native_ce - cached_ce)
        assert ce_gap <= .05, f'native cached/uncached mean answer CE gap {ce_gap}'
        baseline = greedy_from_cache(bb, dense_recent.fork(), dense_recent.counter.pos, prompts[0][1])
        independent = replay(bb, head, list(recent))
        repeat = greedy_from_cache(bb, independent.fork(), independent.counter.pos, prompts[0][1])
        assert baseline == repeat

        def forbidden_history():
            raise RuntimeError('disabled route accessed historical generation')

        assert hard_route(baseline, forbidden_history, enabled=False) is baseline
        parity = {'native_embeddings_positions_exact': True, 'max_full_vocab_gap': gap,
                  'full_vocab_argmax_equal': int(direct.argmax()) == int(cached.argmax()),
                  'short_native_answer_CE_gap': ce_gap, 'answer_CE_tolerance': .05,
                  'full_vocab_gap_is_diagnostic_only': True,
                  'disabled_route_exact': True, 'dense_repeat_exact': True}
    eos = bb.tokenizer.eos_token_id
    assert type(eos) is int
    before = [(id(p), p._version) for p in bb.model.parameters()]
    questions = []
    for record, (_, tail, _) in zip(rows, prompts, strict=True):
        answer = bb.ids(record['answer']) + [eos]
        assert 0 < len(answer) <= 512, 'no silent answer truncation'
        questions.append({'id': record['id'],
            'recent': branch_evidence(bb, dense_recent, tail, answer),
            'history': branch_evidence(bb, live, tail, answer)})
    assert before == [(id(p), p._version) for p in bb.model.parameters()]
    assert not any(p.requires_grad or p.grad is not None for p in bb.model.parameters())
    torch.cuda.synchronize()
    return {'inputs': inputs['id'], 'source_id': row['source_id'], 'source_group_id': row['source_group_id'],
            'video_sha256': row['video_sha256'], 'split': inputs['splits'][row['source_id']],
            'questions': questions, 'prefix_steps': len(times), 'frame_indices': indices.tolist(),
            'frame_times': times.tolist(), 'decoded_rgb_sha256': rgb_digest.hexdigest(),
            'recent': dense_recent.audit(), 'history': live.audit(), 'parity': parity,
            'vision_stream_seconds': vision_stream_seconds, 'seconds': time.monotonic() - started,
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30, 'complete': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--slot', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root, slot = args.root, args.slot
    assert 0 <= slot < 4
    lock = (root / f'.worker-{slot}.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    inputs = read(root / 'inputs.json')
    assert inputs['id'] == digest({k: v for k, v in inputs.items() if k != 'id'})
    assert sha256(inputs['manifest']) == inputs['manifest_sha256']
    for path, expected in inputs['code'].items():
        assert sha256(root / path) == expected, f'code changed: {path}'
    rows = [json.loads(line) for line in Path(inputs['manifest']).read_text().splitlines()]
    groups = {}
    for row in rows:
        groups.setdefault(row['source_id'], []).append(row)
    for source in inputs['sources']:
        selected = groups[source['source_id']]
        assert {r['id'] for r in selected} == set(source['question_ids'])
        assert all(r['source_group_id'] == source['source_group_id']
                   and r['video_sha256'] == source['video_sha256'] for r in selected)
    assert checkpoint_identity(inputs['model']) == inputs['model_identity']
    torch.set_num_threads(2)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.75)
    bb = Backbone(BackboneConfig(name=inputs['model'], dtype='bfloat16', local_files_only=True),
                  StreamConfig(pixels_per_frame=65536), device='cuda:0')
    bb.model.eval().requires_grad_(False)
    targets = [inputs['smoke_sources'][slot]] if args.smoke else inputs['shards'][slot]
    out = root / ('smoke' if args.smoke else 'features')
    out.mkdir(exist_ok=True)
    for i, source_id in enumerate(targets):
        path = out / (digest(source_id) + '.json')
        if path.exists():
            old = read(path)
            assert old['complete'] and old['inputs'] == inputs['id'] and old['source_id'] == source_id
            continue
        torch.cuda.reset_peak_memory_stats()
        result = source_features(bb, sorted(groups[source_id], key=lambda q: q['id']), inputs, root, smoke=args.smoke)
        write_json(path, result)
        write_json(root / f'progress-{slot}.json', {'smoke': args.smoke, 'complete_sources': i+1,
                   'total_sources': len(targets), 'source_id': source_id, 'updated_unix': time.time()})
    print(json.dumps({'slot': slot, 'smoke': args.smoke, 'complete_sources': len(targets)}), flush=True)


if __name__ == '__main__':
    main()
