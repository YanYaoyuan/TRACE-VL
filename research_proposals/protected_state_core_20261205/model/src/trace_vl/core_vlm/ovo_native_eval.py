"""Causal generative OVO development baselines, with bounded live state.

All models share this declared pooled streaming interface. These partial,
previously filtered development results are not native-model leaderboard scores.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import time
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from trace_vl.complementary_memory import native_state as native
from trace_vl.complementary_memory.state_stream import (
    Block,
    NativeStream,
    block_inputs,
    replay,
    segment_layout,
)
from trace_vl.core_vlm import longstream
from trace_vl.core_vlm.native import NativeVideoQALoss, prepare_native
from trace_vl.core_vlm.native_generate import greedy_from_cache
from trace_vl.core_vlm.official_ovo import OVOMCProtocol
from trace_vl.core_vlm.prepare import digest, write_json
from trace_vl.core_vlm.qa import VisualStep, grid_pool
from trace_vl.v3.backbone import Backbone, frame_size
from trace_vl.v3.config import BackboneConfig, StreamConfig
from trace_vl.v3.positions import PositionCounter

from .control import checkpoint_identity
from .data import presentation_frames, sha256
from .train import checked_checkpoint

VARIANTS = ('original', 'plain', 'reservoir64')
POLICIES = ('reservoir40', 'recent8', 'native_recent2', 'text_only')


def read(path):
    return json.loads(Path(path).read_text())


def code_identity():
    package = Path(__file__).parents[1]
    return {str(p.relative_to(package)): sha256(p) for p in sorted(package.rglob('*.py'))}


def schedule(metadata, end):
    """Two-Hz completed pairs, including valid queries shorter than four seconds."""
    pts, keep = presentation_frames(metadata['frames'], drop_bad_pts=True)
    times, valid = pts - pts[0], np.flatnonzero(keep)
    if not np.isfinite(end) or not 0 <= end <= times[valid[-1]] + 1e-5:
        raise ValueError('query outside causal media')
    slots = np.arange(0., end + 1e-8, .5)
    indices = np.unique(valid[np.maximum(0, np.searchsorted(times[valid], slots, side='right') - 1)])
    indices = indices[:len(indices) // 2 * 2]
    if len(indices) < 2:
        raise ValueError('query has no complete two-frame observation')
    return indices, times[indices].reshape(-1, 2)


def load(root):
    inputs, data = read(root / 'inputs.json'), read(root / 'data.json')
    if (inputs['id'] != digest({k: v for k, v in inputs.items() if k != 'id'})
            or data['id'] != digest({k: v for k, v in data.items() if k != 'id'})
            or inputs['data_id'] != data['id'] or inputs['data_sha256'] != sha256(root / 'data.json')
            or inputs['code'] != code_identity() or inputs['versions'] != native.versions()):
        raise ValueError('immutable runtime/data identity changed')
    return inputs, data


def prompt_parts(bb, record, indices, times, metadata, hw):
    # The official free-text record has no options; the internal MC template
    # therefore cannot be appended a second time by native packing.
    frames = np.zeros((1, 2, *hw, 3), np.uint8)
    fps = float(Fraction(metadata['streams'][0]['avg_frame_rate']))
    audit = {'source_fps': fps, 'source_frame_count': len(metadata['frames']),
             'frame_indices': list(map(int, indices[:2])),
             'decoded_rgb_sha256': hashlib.sha256(frames.tobytes()).hexdigest()}
    layout = prepare_native(bb.processor, frames, np.asarray(times[:1]), record, audit,
                            allow_native_timestamp_approximation=True)
    return segment_layout(layout.inputs['input_ids'][0].tolist(), bb.video_token, bb.vision_start,
                          bb.vision_end, native.stamp_ids(bb, indices[:2], fps))


@torch.no_grad()
def parity(bb, head, tail, blocks, raw, frames, record, indices, times, metadata, *, full_generation):
    n, fps = len(blocks), float(Fraction(metadata['streams'][0]['avg_frame_rate']))
    images = np.stack(frames)
    audit = {'source_fps': fps, 'source_frame_count': len(metadata['frames']),
             'frame_indices': list(map(int, indices[:2*n])),
             'decoded_rgb_sha256': hashlib.sha256(images.tobytes()).hexdigest()}
    layout = prepare_native(bb.processor, images, np.asarray(times[:n]), record, audit,
                            allow_native_timestamp_approximation=True)
    net = NativeVideoQALoss(bb, mode='grid', pool_grid=(4, 4),
                            answer_end_token_id=bb.tokenizer.eos_token_id)
    packed_record = {**record, 'native_layout': layout}
    embeds, positions, *_ = net.prefix(raw, packed_record)
    counter = PositionCounter()
    parts = [(bb.embed_ids(head), counter.text(len(head), bb.device))]
    parts += [block_inputs(bb, b, counter) for b in blocks]
    parts.append((bb.embed_ids(tail), counter.text(len(tail), bb.device)))
    assert torch.equal(embeds, torch.cat([p[0] for p in parts], 1))
    assert torch.equal(positions, torch.cat([p[1] for p in parts], 1))
    stream = replay(bb, head, blocks)
    generated, cached = greedy_from_cache(bb, stream.fork(), stream.counter.pos, tail,
                                          max_new_tokens=16, return_first_logits=True)
    direct = bb.logits(bb.lm(embeds, positions, cache=None, use_cache=False)[:, -1:])[0, 0].float()
    gap = float((cached - direct).abs().max())
    assert gap <= .5 and torch.isfinite(direct).all(), f'cached/native gap {gap}'
    same = int(cached.argmax()) == int(direct.argmax())
    assert same or float(direct.topk(2).values.diff().abs()[0]) <= 2 * gap
    sequence_equal = None
    if full_generation:
        # Model generation config may have multiple EOS IDs. This reference
        # keeps the same raw-greedy rule and stop set as the cached path.
        from .native_generate import _eos_ids
        stop = _eos_ids(bb, None)
        expected, counter = [], PositionCounter(stream.counter.pos)
        counter.text(len(tail), bb.device)
        for _ in range(16):
            values = bb.logits(bb.lm(embeds, positions, cache=None, use_cache=False)[:, -1:])[0, 0]
            token = int(values.argmax())
            if token in stop:
                break
            expected.append(token)
            embeds = torch.cat([embeds, bb.embed_ids([token])], 1)
            positions = torch.cat([positions, counter.text(1, bb.device)], 1)
        sequence_equal = expected == generated['token_ids']
        assert sequence_equal, 'cached/native greedy sequence differs in smoke'
    return {'steps': n, 'exact_packing': True, 'max_full_vocabulary_logit_gap': gap,
            'first_token_equal': same, 'full_greedy_sequence_equal': sequence_equal,
            'tolerance': .5, 'native_timestamp_max_error_seconds': layout.audit['timestamp_max_error_seconds']}


@torch.no_grad()
def evaluate_source(bb, inputs, source, root, variant, *, smoke):
    started = time.monotonic()
    assert sha256(source['video']) == source['video_sha256']
    assert sha256(source['metadata']) == source['metadata_sha256']
    metadata = read(source['metadata'])
    indices, times = source['indices'], source['times']
    actual_indices, actual_times = schedule(metadata, source['queries'][-1]['query_time'])
    assert actual_indices.tolist() == indices and actual_times.tolist() == times
    protocol = OVOMCProtocol(root / 'upstream')
    hw = frame_size(metadata['streams'][0]['height'], metadata['streams'][0]['width'], 65536, 32)
    assert min(hw) >= 128, '4x4 pooling does not fit resized spatial grid'
    fps = float(Fraction(metadata['streams'][0]['avg_frame_rate']))
    queries = source['queries']
    records = {q['id']: protocol.inference_record(question=q['question'], options=q['options'],
                                                query_time=q['query_time']) for q in queries}
    prompts = {q['id']: prompt_parts(bb, records[q['id']], indices, times, metadata, hw) for q in queries}
    head = prompts[queries[0]['id']][0]
    assert all(p[0] == head for p in prompts.values())
    live = NativeStream(bb, head, 'reservoir', recent=8, capacity=32,
                        seed=native.memory_seed(source['source_group'], 17))
    recent, dense_recent = deque(maxlen=8), deque(maxlen=2)
    collected = ([], [], [])
    packing, cursor, completed = None, 0, []
    lineage = hashlib.sha256()
    out = root / ('smoke' if smoke else 'full') / variant
    torch.cuda.reset_peak_memory_stats()

    def ask(q):
        assert live.seen == q['planned_encoder_calls'] and live.seen > 0
        assert times[live.seen - 1][-1] <= q['query_time']
        before, rng = live.snapshot(), live.rng.getstate()
        saved_kv = [(live.cache.layers[i].keys.clone(), live.cache.layers[i].values.clone()) for i in bb.full_layers]
        tail = prompts[q['id']][1]
        predictions = {'reservoir40': greedy_from_cache(bb, live.fork(), live.counter.pos, tail)}
        streams = {'reservoir40': live.audit()}
        read_steps = {'reservoir40': sorted(set(live.owners) - {-1})}
        for name, blocks in (('recent8', recent), ('native_recent2', dense_recent)):
            fresh = replay(bb, head, list(blocks))
            streams[name] = fresh.audit()
            read_steps[name] = [b.index for b in blocks]
            predictions[name] = greedy_from_cache(bb, fresh.fork(), fresh.counter.pos, tail)
            del fresh
        text = bb.processor.apply_chat_template(
            [{'role': 'user', 'content': [{'type': 'text', 'text': records[q['id']]['question']}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        predictions['text_only'] = greedy_from_cache(bb, bb.new_cache(), 0, bb.ids(text))
        if smoke and not completed:
            assert predictions['reservoir40'] == greedy_from_cache(bb, live.fork(), live.counter.pos, tail)
        live.verify(before)
        assert live.rng.getstate() == rng
        for i, (keys, values) in zip(bb.full_layers, saved_kv, strict=True):
            assert torch.equal(live.cache.layers[i].keys, keys)
            assert torch.equal(live.cache.layers[i].values, values)
        write_json(out / 'questions' / f"{digest(q['id'])}.json", {
            'completed': True, 'inputs': inputs['id'], 'variant': variant, 'id': q['id'],
            'source_key': source['source_key'], 'video_sha256': source['video_sha256'],
            'query_time': q['query_time'], 'steps_seen': live.seen, 'last_frame_time': times[live.seen - 1][-1],
            'predictions': predictions, 'stream': live.audit(), 'live_KV_values_unchanged': True,
            'streams': streams, 'read_steps': read_steps,
            'question_prompt_sha256': hashlib.sha256(records[q['id']]['question'].encode()).hexdigest()})
        completed.append(q['id'])

    pixels = longstream.stream_pixels(source['video'], indices, *hw)
    try:
        for i, frames in enumerate(pixels):
            end = float(times[i][-1])
            while cursor < len(queries) and queries[cursor]['query_time'] < end:
                ask(queries[cursor])
                cursor += 1
            values, grid = bb.preprocess(frames)
            dense = bb.encode(values, grid)
            spatial = bb.merged_grid(grid)
            tokens, rr, cc = grid_pool(dense, spatial, (4, 4))
            stamp = tuple(native.stamp_ids(bb, indices[2*i:2*i+2], fps))
            block = Block(i, end, stamp, tokens.detach(), rr, cc, spatial)
            recent.append(block)
            dense_recent.append(Block(i, end, stamp, dense.detach(),
                torch.arange(spatial[0], device=bb.device).repeat_interleave(spatial[1]),
                torch.arange(spatial[1], device=bb.device).repeat(spatial[0]), spatial))
            live.append(block)
            lineage.update(hashlib.sha256(frames.tobytes()).digest())
            assert live.audit()['kv_steps'] <= 40
            if packing is None:
                for store, value in zip(collected, (block, VisualStep(dense, spatial, end,
                                                        tuple(map(float, times[i]))), frames), strict=True):
                    store.append(value)
                if len(collected[0]) == min(8, len(times)):
                    last = queries[-1]['id']
                    packing = parity(bb, head, prompts[last][1], *collected, records[last],
                                     indices, times, metadata, full_generation=smoke)
                    collected = ([], [], [])
            while cursor < len(queries) and queries[cursor]['query_time'] <= end:
                ask(queries[cursor])
                cursor += 1
            if i % 30 == 0:
                write_json(root / f'progress-{variant}-{inputs["worker_slot"]}.json', {
                    'mode': 'smoke' if smoke else 'full', 'variant': variant,
                    'source': source['source_key'], 'step': i + 1, 'steps': len(times),
                    'questions_completed_in_source': len(completed), 'updated_unix': time.time()})
        while cursor < len(queries):
            ask(queries[cursor])
            cursor += 1
    finally:
        pixels.close()
    assert len(completed) == len(queries) and packing is not None
    torch.cuda.synchronize()
    write_json(out / 'sources' / f"{source['source_key']}.json", {
        'completed': True, 'inputs': inputs['id'], 'source_key': source['source_key'],
        'video_sha256': source['video_sha256'], 'steps': live.seen, 'questions': len(completed),
        'decoded_lineage_sha256': lineage.hexdigest(), 'parity': packing,
        'seconds': time.monotonic() - started, 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30})


def worker(args):
    inputs, data = load(args.root)
    if checkpoint_identity(data['model']) != data['model_identity']:
        raise ValueError('base model changed')
    inputs['worker_slot'] = args.slot  # operational progress key; not part of immutable identity
    keys = [data['smoke_sources'][args.slot]] if args.smoke else data['shards'][args.slot]
    sources = [s for s in data['sources'] if s['source_key'] in keys]
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    for variant in VARIANTS:
        out = args.root / ('smoke' if args.smoke else 'full') / variant
        out.mkdir(parents=True, exist_ok=True)
        with (out / f'.worker-{args.slot}.lock').open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bb = Backbone(BackboneConfig(name=data['model'], dtype='bfloat16', local_files_only=True),
                          StreamConfig(pixels_per_frame=65536), device='cuda:0')
            if variant != 'original':
                c = data['checkpoints'][variant]
                assert checked_checkpoint(Path(c['path']), c['receipt']['run']) == c['receipt']
                bb.add_lora(8, 16, dropout=0., adapter=str(Path(c['path']) / 'adapter'))
            bb.model.eval().requires_grad_(False)
            for source in sources:
                done = out / 'sources' / f"{source['source_key']}.json"
                if done.exists():
                    previous = read(done)
                    assert previous['completed'] and previous['inputs'] == inputs['id']
                    continue
                evaluate_source(bb, inputs, source, args.root, variant, smoke=args.smoke)
            del bb
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--slot', type=int, choices=range(4), required=True)
    parser.add_argument('--smoke', action='store_true')
    worker(parser.parse_args())
