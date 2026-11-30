"""Frozen TRAIN utility-gate transfer to the sealed OVO development interface.

Both baseline branches are regenerated and must exactly match their immutable
Original4B references. A source is published only after all questions, decoded
lineage and native-packing checks pass. No gold enters features or routing.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from collections import deque
from fractions import Fraction
from pathlib import Path

import torch
from trace_vl.complementary_memory import native_state as native
from trace_vl.complementary_memory.state_stream import Block, NativeStream, replay
from trace_vl.core_vlm import longstream
from trace_vl.core_vlm import ovo_native_eval as reference
from trace_vl.core_vlm.control import checkpoint_identity
from trace_vl.core_vlm.data import sha256
from trace_vl.core_vlm.native_generate import greedy_from_cache
from trace_vl.core_vlm.official_ovo import OVOMCProtocol
from trace_vl.core_vlm.prepare import digest, write_json
from trace_vl.core_vlm.protected_gate import gate_decision
from trace_vl.core_vlm.protected_recent import branch_features, hard_route
from trace_vl.core_vlm.qa import VisualStep, grid_pool
from trace_vl.v3.backbone import Backbone, frame_size
from trace_vl.v3.config import BackboneConfig, StreamConfig


def read(path):
    return json.loads(Path(path).read_text())


def checked_identity(record, expected=None):
    identity = digest({key: value for key, value in record.items() if key != 'id'})
    if record.get('id') != identity or expected is not None and identity != expected:
        raise ValueError('immutable JSON identity changed')


def load_inputs(root):
    inputs = read(root / 'inputs.json')
    checked_identity(inputs)
    for name, expected in inputs['code'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != expected:
            raise ValueError(f'new runtime source changed: {name}')
    base = Path(inputs['reference_root'])
    old, data = read(base / 'inputs.json'), read(base / 'data.json')
    checked_identity(old, inputs['reference_inputs'])
    checked_identity(data, inputs['reference_data_id'])
    if (sha256(base / 'data.json') != inputs['reference_data_sha256']
            or sha256(base / 'data.json') != old['data_sha256'] or data['id'] != old['data_id']
            or sha256(base / 'report.json') != inputs['reference_report_sha256']
            or old['versions'] != native.versions()):
        raise ValueError('frozen baseline inputs/data/report/runtime changed')
    # Extra gate modules make reference.load's whole-package equality too
    # restrictive. Every original helper must still match its frozen bytes.
    package = Path(reference.__file__).parents[1]
    for name, expected in old['code'].items():
        if sha256(package / name) != expected:
            raise ValueError(f'baseline execution helper changed: {name}')
    report = read(base / 'report.json')
    if not report['completed'] or report['questions_per_model'] != 674 or report['sources'] != 260:
        raise ValueError('complete immutable OVO baseline required')
    if inputs['model'] != data['model'] or inputs['model_identity'] != data['model_identity']:
        raise ValueError('Original4B model identity differs from the reference')
    gate_root = Path(inputs['gate_root'])
    if sha256(gate_root / 'gate.json') != inputs['gate_sha256']:
        raise ValueError('frozen TRAIN gate file changed')
    gate = read(gate_root / 'gate.json')
    checked_identity(gate, inputs['gate_id'])
    training = read(gate_root / 'inputs.json')
    checked_identity(training, inputs['gate_training_inputs'])
    if (gate['inputs'] != inputs['gate_training_inputs']
            or gate['inputs_sha256'] != sha256(gate_root / 'inputs.json')
            or gate['validation_used_for_parameter_updates'] is not False
            or gate['hyperparameter_search'] is not False
            or gate['train_sources'] != 128 or gate['validation_sources'] != 32):
        raise ValueError('gate is not the completed fixed training-only fit')
    training_bytes = {source['video_sha256'] for source in training['sources']}
    if training_bytes & {source['video_sha256'] for source in data['sources']}:
        raise ValueError('gate TRAIN/validation media overlaps OVO development')
    assigned = [key for shard in inputs['shards'] for key in shard]
    expected = {source['source_key'] for source in data['sources']}
    if (len(inputs['shards']) != 4 or len(assigned) != 260 or len(set(assigned)) != 260
            or set(assigned) != expected or len(inputs['smoke_sources']) != 4
            or len(set(inputs['smoke_sources'])) != 4 or not set(inputs['smoke_sources']) <= expected
            or inputs['config'] != {'pixels': 65536, 'max_new_tokens': 16}):
        raise ValueError('frozen shard/smoke/observation configuration changed')
    return inputs, data, gate, report


def reference_artifact(base, receipts, relative):
    path = base / relative
    if sha256(path) != receipts[str(path)]:
        raise ValueError(f'baseline receipt changed: {relative}')
    return read(path), sha256(path)


def saved_kv(bb, stream):
    return [(stream.cache.layers[index].keys.clone(), stream.cache.layers[index].values.clone())
            for index in bb.full_layers]


def verify_kv(bb, stream, saved):
    for index, (keys, values) in zip(bb.full_layers, saved, strict=True):
        if (not torch.equal(stream.cache.layers[index].keys, keys)
                or not torch.equal(stream.cache.layers[index].values, values)):
            raise RuntimeError('a disposable query changed live KV values')


@torch.no_grad()
def evaluate_source(bb, inputs, source, root, gate, receipts, *, slot, smoke):
    started = time.monotonic()
    base = Path(inputs['reference_root'])
    assert sha256(source['video']) == source['video_sha256']
    assert sha256(source['metadata']) == source['metadata_sha256']
    metadata = read(source['metadata'])
    indices, times = source['indices'], source['times']
    actual_indices, actual_times = reference.schedule(metadata, source['queries'][-1]['query_time'])
    assert actual_indices.tolist() == indices and actual_times.tolist() == times
    protocol = OVOMCProtocol(base / 'upstream')
    hw = frame_size(metadata['streams'][0]['height'], metadata['streams'][0]['width'], 65536, 32)
    fps = float(Fraction(metadata['streams'][0]['avg_frame_rate']))
    queries = source['queries']
    records = {q['id']: protocol.inference_record(question=q['question'], options=q['options'],
                                                query_time=q['query_time']) for q in queries}
    prompts = {q['id']: reference.prompt_parts(bb, records[q['id']], indices, times, metadata, hw)
               for q in queries}
    head = prompts[queries[0]['id']][0]
    assert all(prompt[0] == head for prompt in prompts.values())
    seed = native.memory_seed(source['source_group'], 17)
    live = NativeStream(bb, head, 'reservoir', recent=8, capacity=32, seed=seed)
    dense_recent = deque(maxlen=2)
    collected = ([], [], [])
    packing, cursor, completed = None, 0, []
    lineage = hashlib.sha256()
    versions = [(id(parameter), parameter._version) for parameter in bb.model.parameters()]
    torch.cuda.reset_peak_memory_stats()

    def ask(query):
        assert live.seen == query['planned_encoder_calls'] and live.seen > 0
        assert times[live.seen - 1][-1] <= query['query_time']
        before, rng, kv = live.snapshot(), live.rng.getstate(), saved_kv(bb, live)
        tail = prompts[query['id']][1]
        recent = replay(bb, head, list(dense_recent))
        recent_before, recent_rng, recent_kv = recent.snapshot(), recent.rng.getstate(), saved_kv(bb, recent)
        features = {'recent': branch_features(bb, recent, tail), 'history': branch_features(bb, live, tail)}
        decision = gate_decision(gate, features['recent'], features['history'])
        predictions = {
            'recent': greedy_from_cache(bb, recent.fork(), recent.counter.pos, tail, max_new_tokens=16),
            'history': greedy_from_cache(bb, live.fork(), live.counter.pos, tail, max_new_tokens=16)}
        predictions['gate'] = hard_route(predictions['recent'], predictions['history'], decision['use_history'])
        assert predictions['gate'] is predictions['history' if decision['use_history'] else 'recent']
        old, old_sha = reference_artifact(base, receipts,
                                          Path('full/original/questions') / f"{digest(query['id'])}.json")
        assert old['completed'] and old['inputs'] == inputs['reference_inputs'] and old['variant'] == 'original'
        assert old['id'] == query['id'] and old['source_key'] == source['source_key']
        assert old['video_sha256'] == source['video_sha256'] and old['steps_seen'] == live.seen
        prompt_sha = hashlib.sha256(records[query['id']]['question'].encode()).hexdigest()
        assert prompt_sha == old['question_prompt_sha256']
        assert predictions['recent'] == old['predictions']['native_recent2'], 'dense recent reference mismatch'
        assert predictions['history'] == old['predictions']['reservoir40'], 'history reference mismatch'
        assert recent.audit() == old['streams']['native_recent2']
        assert live.audit() == old['streams']['reservoir40']
        live.verify(before)
        recent.verify(recent_before)
        assert live.rng.getstate() == rng and recent.rng.getstate() == recent_rng
        verify_kv(bb, live, kv)
        verify_kv(bb, recent, recent_kv)
        assert features['recent']['feature_names'][32] == features['history']['feature_names'][32] == 'full_vocab_entropy'
        completed.append({'completed': True, 'inputs': inputs['id'], 'id': query['id'],
            'source_key': source['source_key'], 'video_sha256': source['video_sha256'],
            'query_time': query['query_time'], 'steps_seen': live.seen,
            'last_frame_time': times[live.seen - 1][-1], 'predictions': predictions,
            'decision': decision, 'features': features,
            'entropy_use_history': features['history']['features'][32] < features['recent']['features'][32],
            'streams': {'recent': recent.audit(), 'history': live.audit()},
            'read_steps': {'recent': [block.index for block in dense_recent],
                           'history': sorted(set(live.owners) - {-1})},
            'question_prompt_sha256': prompt_sha, 'reference_prediction_sha256': old_sha,
            'exact_recent_reference': True, 'exact_history_reference': True,
            'live_KV_values_unchanged': True, 'recent_KV_values_unchanged': True})

    decoder = longstream.stream_pixels(source['video'], indices, *hw)
    try:
        for index, frames in enumerate(decoder):
            end = float(times[index][-1])
            while cursor < len(queries) and queries[cursor]['query_time'] < end:
                ask(queries[cursor])
                cursor += 1
            values, grid = bb.preprocess(frames)
            dense = bb.encode(values, grid)
            spatial = bb.merged_grid(grid)
            tokens, rr, cc = grid_pool(dense, spatial, (4, 4))
            stamp = tuple(native.stamp_ids(bb, indices[2*index:2*index+2], fps))
            block = Block(index, end, stamp, tokens.detach(), rr, cc, spatial)
            dense_recent.append(Block(index, end, stamp, dense.detach(),
                torch.arange(spatial[0], device=bb.device).repeat_interleave(spatial[1]),
                torch.arange(spatial[1], device=bb.device).repeat(spatial[0]), spatial))
            live.append(block)
            lineage.update(hashlib.sha256(frames.tobytes()).digest())
            assert live.audit()['kv_steps'] <= 40
            if packing is None:
                for store, value in zip(collected, (block, VisualStep(dense, spatial, end,
                                                tuple(map(float, times[index]))), frames), strict=True):
                    store.append(value)
                if len(collected[0]) == min(8, len(times)):
                    last = queries[-1]['id']
                    packing = reference.parity(bb, head, prompts[last][1], *collected, records[last],
                                               indices, times, metadata, full_generation=smoke)
                    collected = ([], [], [])
            while cursor < len(queries) and queries[cursor]['query_time'] <= end:
                ask(queries[cursor])
                cursor += 1
            if index % 30 == 0:
                write_json(root / f'progress-{slot}.json', {'mode': 'smoke' if smoke else 'full',
                    'source_key': source['source_key'], 'step': index + 1, 'steps': len(times),
                    'questions_completed_in_source': len(completed), 'updated_unix': time.time()})
        while cursor < len(queries):
            ask(queries[cursor])
            cursor += 1
    finally:
        decoder.close()
    assert {q['id'] for q in completed} == {q['id'] for q in queries} and len(completed) == len(queries)
    assert packing is not None and live.seen == source['steps']
    old_source, old_source_sha = reference_artifact(base, receipts,
                                                  Path('full/original/sources') / f"{source['source_key']}.json")
    assert old_source['completed'] and old_source['inputs'] == inputs['reference_inputs']
    assert old_source['decoded_lineage_sha256'] == lineage.hexdigest(), 'decoded RGB lineage changed'
    assert old_source['video_sha256'] == source['video_sha256'] and old_source['steps'] == live.seen
    assert versions == [(id(parameter), parameter._version) for parameter in bb.model.parameters()]
    assert not any(parameter.requires_grad or parameter.grad is not None for parameter in bb.model.parameters())
    torch.cuda.synchronize()
    return {'completed': True, 'inputs': inputs['id'], 'source_key': source['source_key'],
            'video_sha256': source['video_sha256'], 'steps': live.seen, 'questions': completed,
            'decoded_lineage_sha256': lineage.hexdigest(), 'decoded_lineage_matches_reference': True,
            'reference_source_sha256': old_source_sha, 'parity': packing,
            'effective_history_seed': seed, 'memory_seed_rule': 'native.memory_seed(source_group,17)',
            'TRAIN_history_seed': 17, 'seed_transfer': 'TRAIN constant17; OVO frozen source-hashed17',
            'gate_id': gate['id'], 'gate_sha256': inputs['gate_sha256'],
            'exact_recent_reproductions': len(completed), 'exact_history_reproductions': len(completed),
            'seconds': time.monotonic() - started, 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--slot', type=int, choices=range(4), required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / f'.worker-{args.slot}.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs, data, gate, report = load_inputs(root)
        assert checkpoint_identity(inputs['model']) == inputs['model_identity']
        torch.set_num_threads(2)
        torch.manual_seed(17)
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.75)
        bb = Backbone(BackboneConfig(name=inputs['model'], dtype='bfloat16', local_files_only=True),
                      StreamConfig(pixels_per_frame=65536), device='cuda:0')
        bb.model.eval().requires_grad_(False)
        keys = [inputs['smoke_sources'][args.slot]] if args.smoke else inputs['shards'][args.slot]
        sources = {source['source_key']: source for source in data['sources']}
        out = root / ('smoke' if args.smoke else 'full') / 'sources'
        out.mkdir(parents=True, exist_ok=True)
        for count, key in enumerate(keys):
            path = out / f'{key}.json'
            if path.exists():
                done = read(path)
                assert done['completed'] and done['inputs'] == inputs['id'] and done['source_key'] == key
                assert len(done['questions']) == len(sources[key]['queries'])
                continue
            result = evaluate_source(bb, inputs, sources[key], root, gate,
                                     report['prediction_receipt_sha256'], slot=args.slot, smoke=args.smoke)
            write_json(path, result)
            write_json(root / f'progress-{args.slot}.json', {'mode': 'smoke' if args.smoke else 'full',
                'completed_sources': count + 1, 'total_sources': len(keys), 'source_key': key,
                'questions_in_last_source': len(result['questions']), 'updated_unix': time.time()})
        print(json.dumps({'slot': args.slot, 'smoke': args.smoke, 'completed_sources': len(keys)}), flush=True)


if __name__ == '__main__':
    main()
