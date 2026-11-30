"""A100 same-frame dense/pooled read control on immutable OVO development data.

The reference package remains untouched. Both arms use fresh state, the same
original model, prompt and up-to-four causal frames. Only spatial tokens differ.
"""
from __future__ import annotations

import argparse
import bisect
import fcntl
import hashlib
import json
import math
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from trace_vl.complementary_memory import native_state as native
from trace_vl.complementary_memory.state_stream import Block, replay
from trace_vl.core_vlm import ovo_native_eval as reference
from trace_vl.core_vlm.control import checkpoint_identity
from trace_vl.core_vlm.data import decode_frame_indices, sha256
from trace_vl.core_vlm.native_generate import greedy_from_cache
from trace_vl.core_vlm.official_ovo import OVOMCProtocol
from trace_vl.core_vlm.prepare import digest, write_json
from trace_vl.core_vlm.qa import grid_pool
from trace_vl.v3.backbone import Backbone, frame_size
from trace_vl.v3.config import BackboneConfig, StreamConfig


def read(path):
    return json.loads(Path(path).read_text())


def recent_observation(source, question):
    """Preserve valid one-block questions rather than dropping short examples."""
    times, indices, steps = source['times'], source['indices'], source['steps']
    n, cutoff = question['planned_encoder_calls'], question['query_time']
    if (type(steps) is not int or steps < 1 or len(times) != steps or len(indices) != 2 * steps
            or type(n) is not int or not 1 <= n <= steps
            or type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff < 0):
        raise ValueError('invalid source dimensions, completed blocks or query cutoff')
    if (any(type(i) is not int or i < 0 for i in indices)
            or any(a >= b for a, b in zip(indices, indices[1:]))):
        raise ValueError('source frame indices must be strictly increasing integers')
    flat = []
    for pair in times:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in pair)):
            raise ValueError('two finite causal PTS values per block are required')
        flat.extend(pair)
    if any(a >= b for a, b in zip(flat, flat[1:])):
        raise ValueError('source PTS values must be strictly increasing')
    if n != bisect.bisect_right([pair[-1] for pair in times], cutoff):
        raise ValueError('completed-block count disagrees with the causal cutoff')
    first = max(0, n - 2)
    selected = {'block_indices': list(range(first, n)),
                'frame_indices': list(indices[2 * first:2 * n]),
                'times': [[float(t) for t in pair] for pair in times[first:n]]}
    if max(t for pair in selected['times'] for t in pair) > cutoff:
        raise ValueError('selected frame is later than the query')
    return selected


def load_inputs(root):
    inputs = read(root / 'inputs.json')
    if inputs['id'] != digest({k: v for k, v in inputs.items() if k != 'id'}):
        raise ValueError('spatial-control input identity changed')
    for name, expected in inputs['code'].items():
        if Path(name).name != name or sha256(root / name) != expected:
            raise ValueError(f'operational source changed: {name}')
    base = Path(inputs['reference_root'])
    reference_inputs, data = reference.load(base)
    if (reference_inputs['id'] != inputs['reference_inputs']
            or sha256(base / 'report.json') != inputs['reference_report_sha256']
            or data['model'] != inputs['model'] or data['model_identity'] != inputs['model_identity']):
        raise ValueError('reference model, inputs or report changed')
    if 'reference_data_id' in inputs and data['id'] != inputs['reference_data_id']:
        raise ValueError('reference data identity changed')
    if 'reference_data_sha256' in inputs and sha256(base / 'data.json') != inputs['reference_data_sha256']:
        raise ValueError('reference data bytes changed')
    config = inputs['config']
    if (config['pixels'] != 65536 or config['max_new_tokens'] != 16
            or type(config['decode_timeout']) is not int or config['decode_timeout'] < 1
            or type(config['max_source_selected_frames']) is not int or config['max_source_selected_frames'] < 2):
        raise ValueError('invalid fixed observation/generation/decode configuration')
    chosen = inputs['selected']
    if len(chosen) != len({q['id'] for q in chosen}) or len(inputs['shards']) != 4:
        raise ValueError('duplicate selection or missing shards')
    assigned = sum(inputs['shards'], [])
    if len(assigned) != len(chosen) or set(assigned) != {q['id'] for q in chosen}:
        raise ValueError('shard coverage differs from selection')
    if len(inputs['smoke_ids']) != 4 or len(set(inputs['smoke_ids'])) != 4:
        raise ValueError('four distinct smoke question IDs are required')
    if len(inputs['smoke_ids']) != 4 or not set(inputs['smoke_ids']) <= set(assigned):
        raise ValueError('smoke question IDs are outside the fixed population')
    return inputs, data, read(base / 'report.json')


def tokens_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


@torch.no_grad()
def evaluate_source(bb, inputs, source, questions, root, output, protocol, slot, smoke, receipts):
    assert sha256(source['video']) == source['video_sha256']
    assert sha256(source['metadata']) == source['metadata_sha256']
    metadata = read(source['metadata'])
    hw = frame_size(metadata['streams'][0]['height'], metadata['streams'][0]['width'], 65536, 32)
    fps = float(Fraction(metadata['streams'][0]['avg_frame_rate']))
    observations = {q['id']: recent_observation(source, q) for q in questions}
    union = sorted({i for observation in observations.values() for i in observation['frame_indices']})
    assert len(union) <= inputs['config']['max_source_selected_frames']
    decode_started = time.monotonic()
    images = decode_frame_indices(source['video'], union, *hw, inputs['config']['decode_timeout'],
                                  stop_after_selection=True)
    decode_seconds = time.monotonic() - decode_started
    rgb = dict(zip(union, images, strict=True))
    encoded = {}
    base = Path(inputs['reference_root'])
    pending_records = []
    for q in questions:
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        observation = observations[q['id']]
        frames = np.stack([rgb[i] for i in observation['frame_indices']])
        dense_blocks, pooled_blocks = [], []
        for j, block_index in enumerate(observation['block_indices']):
            if block_index not in encoded:
                pair = frames[2 * j:2 * j + 2]
                values, grid = bb.preprocess(pair)
                dense = bb.encode(values, grid)
                spatial = bb.merged_grid(grid)
                pooled, rows, cols = grid_pool(dense, spatial, (4, 4))
                stamp = tuple(native.stamp_ids(bb, source['indices'][2 * block_index:2 * block_index + 2], fps))
                end = source['times'][block_index][-1]
                full = Block(block_index, end, stamp, dense.detach(),
                             torch.arange(spatial[0], device=bb.device).repeat_interleave(spatial[1]),
                             torch.arange(spatial[1], device=bb.device).repeat(spatial[0]), spatial)
                compact = Block(block_index, end, stamp, pooled.detach(), rows, cols, spatial)
                encoded[block_index] = (full, compact)
            full, compact = encoded[block_index]
            dense_blocks.append(full)
            pooled_blocks.append(compact)
        record = protocol.inference_record(question=q['question'], options=q['options'], query_time=q['query_time'])
        head, tail = reference.prompt_parts(bb, record, source['indices'], source['times'], metadata, hw)
        predictions, streams, visual_tokens = {}, {}, {}
        positions = []
        for policy, blocks in (('dense2', dense_blocks), ('pool2', pooled_blocks)):
            fresh = replay(bb, head, blocks)
            positions.append(fresh.counter.pos)
            before, rng = fresh.snapshot(), fresh.rng.getstate()
            predictions[policy] = greedy_from_cache(bb, fresh.fork(), fresh.counter.pos, tail,
                                                    max_new_tokens=inputs['config']['max_new_tokens'])
            fresh.verify(before)
            assert fresh.rng.getstate() == rng
            streams[policy] = fresh.audit()
            visual_tokens[policy] = sum(b.tokens.shape[0] for b in blocks)
            del fresh
        assert positions[0] == positions[1], 'spatial pooling changed the native next position'
        reference_path = base / 'full/original/questions' / f"{digest(q['id'])}.json"
        assert sha256(reference_path) == receipts[str(reference_path)]
        saved_reference = read(reference_path)
        assert saved_reference['inputs'] == inputs['reference_inputs'] and saved_reference['id'] == q['id']
        assert saved_reference['variant'] == 'original' and saved_reference['steps_seen'] == q['planned_encoder_calls']
        assert saved_reference['video_sha256'] == source['video_sha256']
        assert predictions['dense2'] == saved_reference['predictions']['native_recent2'], 'dense reference reproduction failed'
        prompt_sha = hashlib.sha256(record['question'].encode()).hexdigest()
        assert prompt_sha == saved_reference['question_prompt_sha256']
        torch.cuda.synchronize()
        pending_records.append({'completed': True, 'inputs': inputs['id'], 'id': q['id'],
            'source_key': source['source_key'], 'video_sha256': source['video_sha256'],
            'query_time': q['query_time'], 'frame_indices': observation['frame_indices'], 'times': observation['times'],
            'decoded_rgb_sha256': hashlib.sha256(frames.tobytes()).hexdigest(), 'predictions': predictions,
            'streams': streams, 'visual_tokens': visual_tokens, 'dense_reproduced': True, 'next_position_equal': True,
            'head_token_ids_sha256': tokens_digest(head), 'tail_token_ids_sha256': tokens_digest(tail),
            'question_prompt_sha256': prompt_sha, 'seconds': time.monotonic() - started,
            'source_decode_seconds': decode_seconds, 'decode_seconds': decode_seconds,
            'source_decoded_frames': len(union), 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30})
        write_json(root / f'progress-{"smoke" if smoke else "full"}-{slot}.json', {
            'source_key': source['source_key'], 'current': q['id'], 'source_questions_finished': len(pending_records),
            'source_questions': len(questions), 'updated_unix': time.time()})
    # Publish only after every comparison for the source has reproduced.
    for row in pending_records:
        write_json(output / 'questions' / f"{digest(row['id'])}.json", row)


def worker(args):
    inputs, data, reference_report = load_inputs(args.root)
    if checkpoint_identity(inputs['model']) != inputs['model_identity']:
        raise ValueError('base model bytes changed')
    all_questions = {q['id']: (source, q) for source in data['sources'] for q in source['queries']}
    for selected in inputs['selected']:
        assert selected['id'] in all_questions
        assert all_questions[selected['id']][0]['source_key'] == selected['source_key']
    selected_ids = [inputs['smoke_ids'][args.slot]] if args.smoke else inputs['shards'][args.slot]
    groups = defaultdict(list)
    for key in selected_ids:
        source, question = all_questions[key]
        groups[source['source_key']].append(question)
    # A source's union must not be decoded simultaneously by multiple full workers.
    if not args.smoke:
        assigned_sources = [{all_questions[key][0]['source_key'] for key in shard} for shard in inputs['shards']]
        assert sum(map(len, assigned_sources)) == len(set().union(*assigned_sources))
    sources = {s['source_key']: s for s in data['sources']}
    output = args.root / ('smoke' if args.smoke else 'full')
    output.mkdir(parents=True, exist_ok=True)
    with (output / f'.worker-{args.slot}.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.manual_seed(17)
        torch.use_deterministic_algorithms(True)
        bb = Backbone(BackboneConfig(name=inputs['model'], dtype='bfloat16', local_files_only=True),
                      StreamConfig(pixels_per_frame=inputs['config']['pixels']), device='cuda:0')
        bb.model.eval().requires_grad_(False)
        protocol = OVOMCProtocol(Path(inputs['reference_root']) / 'upstream')
        complete = 0
        for source_key, questions in groups.items():
            questions.sort(key=lambda q: (q['query_time'], q['id']))
            paths = [output / 'questions' / f"{digest(q['id'])}.json" for q in questions]
            present = [p.exists() for p in paths]
            for q, path in zip(questions, paths, strict=True):
                if path.exists():
                    saved = read(path)
                    assert saved['completed'] and saved['inputs'] == inputs['id'] and saved['id'] == q['id']
                    assert saved['source_key'] == source_key and saved['dense_reproduced']
            if all(present):
                complete += len(questions)
                continue
            if any(present):
                raise RuntimeError('partial source publication preserved; use a fresh run rather than mixing decode costs')
            evaluate_source(bb, inputs, sources[source_key], questions, args.root, output, protocol,
                            args.slot, args.smoke, reference_report['prediction_receipt_sha256'])
            complete += len(questions)
            write_json(args.root / f'progress-{"smoke" if args.smoke else "full"}-{args.slot}.json', {
                'completed_questions': complete, 'total_questions': len(selected_ids),
                'completed_source': source_key, 'updated_unix': time.time()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--slot', type=int, choices=range(4), required=True)
    parser.add_argument('--smoke', action='store_true')
    worker(parser.parse_args())
