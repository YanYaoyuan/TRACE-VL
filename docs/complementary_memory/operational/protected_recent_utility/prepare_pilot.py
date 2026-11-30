"""Freeze question-blind train/source holdout selection from qualified TRAIN data."""
import json
from pathlib import Path

from trace_vl.core_vlm.control import checkpoint_identity
from trace_vl.core_vlm.data import presentation_frames, sha256
from trace_vl.core_vlm.prepare import aliases, digest, write_json
from trace_vl.core_vlm.train_endpoint_reader import causal_indices, training_sources

ROOT = Path(__file__).parent
MANIFEST = Path('/data/yyy/tracevl-runs/reader-scale1024-data-20261127-001/native-endpoint-scale.private.jsonl')
EXPECTED = '4429de41c80f3f6579b9af34983db03300d73aab9395d3d1107473355027cddc'
BASELINE = Path('/data/yyy/tracevl-runs/ovo-native-baselines-20261130-001')


def keys(row):
    result = set()
    for field in ('source_id', 'source_key', 'source_group', 'source_group_id', 'video', 'original_video'):
        if row.get(field):
            value = str(row[field])
            result.update(aliases(value))
            if value.startswith('source:'):
                result.update(aliases(value[len('source:'):]))
    for field in ('source_aliases', 'aliases'):
        values = row.get(field, [])
        if isinstance(values, str):
            values = [values]
        for value in values:
            result.update(aliases(value))
    for query in row.get('queries', []):
        result.update(keys(query))
    return result


def main():
    assert sha256(MANIFEST) == EXPECTED
    qualified = json.loads((MANIFEST.parent / 'report.json').read_text())
    assert qualified['completed'] and qualified['manifest_sha256'] == EXPECTED
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    groups = training_sources(rows)
    assert len(groups) == 1024 and len(rows) == 5082
    assert all(r['split'] == 'candidate_train_scale' for r in rows)
    data = json.loads((BASELINE / 'data.json').read_text())
    assert data['id'] == '8161c4e62d5dfddd4b661198b971e0db06396e526b00a5e462db4c5ec5e47105'
    blocked = list(data['sources'])
    anchored = Path('/data/yyy/tracevl-runs/complementary-test-a-plain-fa8b205-001/inputs.json')
    anchored_data = json.loads(anchored.read_text())
    assert len(anchored_data['sources']) == 77
    blocked.extend(anchored_data['sources'])
    old_reader = Path('/data/yyy/tracevl-data/trained-reader-20261125-001/dev.jsonl')
    blocked.extend(json.loads(line) for line in old_reader.read_text().splitlines())
    blocked_hashes = {r['video_sha256'] for r in blocked if 'video_sha256' in r}
    blocked_keys = set().union(*(keys(r) for r in blocked))
    eligible, exclusions = [], []
    for records in groups:
        row = records[0]
        if row['video_sha256'] in blocked_hashes or keys(row) & blocked_keys:
            exclusions.append(row['source_id'])
        else:
            eligible.append(records)
    # No answers, loss values, question semantics or durations choose the split.
    eligible.sort(key=lambda records: digest(['TRACEVL_PROTECTED_UTILITY_SPLIT_20261130',
                                              records[0]['source_group_id'], records[0]['video_sha256']]))
    selected, seen_groups, seen_bytes = [], set(), set()
    for records in eligible:
        row = records[0]
        if row['source_group_id'] in seen_groups or row['video_sha256'] in seen_bytes:
            continue
        selected.append(records)
        seen_groups.add(row['source_group_id'])
        seen_bytes.add(row['video_sha256'])
        if len(selected) == 160:
            break
    assert len(selected) == 160
    splits = {records[0]['source_id']: 'train' if i < 128 else 'validation'
              for i, records in enumerate(selected)}
    source_steps, sources = {}, []
    for records in selected:
        row = records[0]
        assert Path(row['video']).resolve().is_relative_to(MANIFEST.parent.resolve() / 'videos')
        assert sha256(row['video']) == row['video_sha256']
        assert sha256(row['metadata']) == row['metadata_sha256']
        metadata = json.loads(Path(row['metadata']).read_text())
        pts, valid = presentation_frames(metadata['frames'], drop_bad_pts=False)
        assert valid.all()
        steps = len(causal_indices(pts, row['query_time'])) // 2
        assert 40 <= steps <= 660
        source_steps[row['source_id']] = steps
        sources.append({'source_id': row['source_id'], 'source_group_id': row['source_group_id'],
                        'video_sha256': row['video_sha256'], 'split': splits[row['source_id']],
                        'question_ids': [r['id'] for r in records]})
    assert len({s['source_group_id'] for s in sources}) == len({s['video_sha256'] for s in sources}) == 160
    shards, costs = [[] for _ in range(4)], [0] * 4
    for source_id in sorted(source_steps, key=lambda k: (-source_steps[k], k)):
        slot = min(range(4), key=lambda i: costs[i])
        shards[slot].append(source_id)
        costs[slot] += source_steps[source_id]
    # Fixed duration extremes per worker for compute/parity checks, no outcomes.
    smoke = [shard[0 if i % 2 == 0 else -1] for i, shard in enumerate(shards)]
    operational = ('prepare_pilot.py', 'utility_worker.py', 'utility_controller.py', 'fit_gate.py', 'test_fit_gate.py')
    source_code = {str(p.relative_to(ROOT)): sha256(p) for p in (ROOT / 'source/src/trace_vl').rglob('*.py')}
    inputs = {'protocol': 'protected-recent-training-utility-pilot-v2', 'model': data['model'],
              'model_identity': data['model_identity'], 'manifest': str(MANIFEST),
              'manifest_sha256': EXPECTED, 'data_qualification_sha256': sha256(MANIFEST.parent / 'report.json'),
              'sources': sources, 'splits': splits, 'source_steps': source_steps,
              'shards': shards, 'smoke_sources': smoke, 'source_steps_per_shard': costs,
              'gate_config': {'entropy_feature': 'full_vocab_entropy'},
              'known_development_exclusion': {'OVO_data_id': data['id'], 'OVO_sources': 260,
                  'anchored_input_sha256': sha256(anchored), 'anchored_sources': 77,
                  'old_reader_dev_sha256': sha256(old_reader), 'excluded_train_sources': exclusions,
                  'method': 'known aliases and exact media bytes; unknown reencodings remain uncertified'},
              'config': {'train_sources': 128, 'validation_sources': 32, 'projection_dim': 32,
                  'projection_seed': 17, 'ridge': 1.0, 'utility_threshold': .05, 'fit_target_clip': 5.,
                  'pixels': 65536, 'recent_dense_steps': 2, 'history_pooled_recent': 8,
                  'history_pooled_capacity': 32, 'history_seed': 17, 'LM_frozen': True},
              'parity_contract': {'native_embeddings_positions': 'exact',
                  'recent_disabled_generation': 'exact', 'short_mean_answer_CE_gap': .05,
                  'max_full_vocab_logit_gap': 'recorded diagnostic, not a gate',
                  'amendment': 'v1 max-logit .5 failed before full extraction; first8 BF16 debug showed max.578125, argmax equality and answerCE gap.00324249. Reuse established native-training .05 CE contract; preserve failed inputs/logs and unchanged selected sources.'},
              'code': {**source_code, **{n: sha256(ROOT / n) for n in operational}},
              'scope': 'Native TRAIN QA, weak grounding, source-separated gate validation. Query-time router only; no public accuracy or writer claim.'}
    assert checkpoint_identity(inputs['model']) == inputs['model_identity']
    inputs['id'] = digest(inputs)
    assert not (ROOT / 'inputs.json').exists()
    write_json(ROOT / 'inputs.json', inputs)
    print(json.dumps({'prepared': True, 'inputs': inputs['id'], 'train_sources': 128,
                      'validation_sources': 32, 'QA': sum(len(r) for r in selected),
                      'cost_steps': costs, 'excluded': len(exclusions)}), flush=True)


if __name__ == '__main__':
    main()
