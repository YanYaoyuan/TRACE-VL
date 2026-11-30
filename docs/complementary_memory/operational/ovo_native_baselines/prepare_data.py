"""A100-only immutable development preparation; no model inference."""
import hashlib
import json
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from trace_vl.core_vlm.data import sha256
from trace_vl.core_vlm.official_ovo import git_blob
from trace_vl.core_vlm.prepare import aliases, digest, write_json
from trace_vl.core_vlm.train import checked_checkpoint
from trace_vl.streaming_vision.media import VideoProbeCache
from trace_vl.v3.temporal import video_half

ROOT = Path(__file__).parent
DEV = Path('/nas-data/vlm/yyy/tracevl-data/core-transfer-v1-f1c19a7')
RAW = Path('/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json')
MANIFEST_SHA = '5f196abfa6f1515f16924f96ce63434fca98009886bce63e25b60099a5ac6c54'


def read(path):
    return json.loads(Path(path).read_text())


def schedule(metadata, end):
    from trace_vl.core_vlm.data import presentation_frames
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


def main():
    started = time.time()
    assert sha256(DEV / 'ovo.jsonl') == MANIFEST_SHA
    rows = [json.loads(l) for l in (DEV / 'ovo.jsonl').read_text().splitlines()]
    assert len(rows) == 674 and len({r['id'] for r in rows}) == 674
    assert all(r['split'] == 'val' for r in rows)
    # Only development IDs are inspected for label compatibility. Final records
    # are neither exported nor used in any model or selection decision.
    raw = RAW.read_bytes()
    assert git_blob(raw) == '72a84caa67e077f381434bbc811fc96b445c51be'
    wanted = {r['id']: r for r in rows}
    matched = set()
    for annotation in json.loads(raw):
        key = f"ovo-{annotation['id']}"
        if key not in wanted:
            continue
        assert key not in matched
        r = wanted[key]
        assert all(r[k] == annotation[k] for k in ('question', 'options', 'task'))
        assert r['answer'] == annotation['gt'] and r['query_time'] == float(annotation['realtime'])
        assert Path(r['video']).is_relative_to(Path('/nas-data/vlm/data/OVO_Bench/src_videos'))
        assert str(Path(r['video']).relative_to('/nas-data/vlm/data/OVO_Bench/src_videos')) == annotation['video']
        matched.add(key)
    assert matched == wanted.keys()
    split = read('/nas-data/vlm/yyy/tracevl-runs/ovo-transfer-cdbac0c-001/transfer/inventory.json')['hash_split']
    assert all(video_half(str(Path(r['video']).relative_to('/nas-data/vlm/data/OVO_Bench/src_videos')),
                          split['seed'], split['fraction']) == 'diagnostic' for r in rows)
    reference = read('/data/yyy/tracevl-runs/reader-role-intervention-3388f63-001/inputs.json')['reference']
    plain = Path(reference['plain'])
    reservoir = Path('/data/yyy/tracevl-runs/endpoint-reader-pilot-798eee2-001/reservoir/checkpoint-000064')
    checkpoints = {}
    for name, path in (('plain', plain), ('reservoir64', reservoir)):
        run = read(path.parent / 'run.json')
        checkpoints[name] = {'path': str(path), 'receipt': checked_checkpoint(path, run['id'])}
    plain_run = read(plain.parent / 'run.json')
    native_manifest = Path(plain_run['config']['manifest'])
    assert sha256(native_manifest) == plain_run['manifest_sha256']
    plain_ids = set(plain_run['ids'])
    training_aliases, actual_ids = set(), set()
    for line in native_manifest.read_text().splitlines():
        r = json.loads(line)
        if r['id'] in plain_ids:
            assert r['split'] == 'train'
            actual_ids.add(r['id'])
            training_aliases.update(r.get('source_aliases', []))
            training_aliases.update(aliases(r.get('relative_video', r['video'])))
    assert actual_ids == plain_ids
    train_hashes = set(plain_run['videos'].values())
    fine = Path('/data/yyy/tracevl-runs/finevideo-reader-pilot-data-20261127-001/native-endpoint-pilot.private.jsonl')
    assert sha256(fine) == read(reservoir.parent / 'run.json')['manifest_sha256']
    fine_rows = [json.loads(l) for l in fine.read_text().splitlines()]
    fine_ids = set(read(reservoir.parent / 'run.json')['source_order'])
    assert {r['source_id'] for r in fine_rows} == fine_ids
    train_hashes.update(r['video_sha256'] for r in fine_rows)
    for r in fine_rows:
        training_aliases.update(aliases(r['source_id']))
        training_aliases.update(r.get('source_aliases', []))
    assert not any(training_aliases & set(r['source_aliases']) for r in rows), 'known source alias overlap'
    expected_hashes = read(DEV / 'complete.json')['videos']
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['video']].append(r)
    assert len(grouped) == 260
    total_bytes = sum(Path(p).stat().st_size for p in grouped)
    assert shutil.disk_usage(ROOT).free > total_bytes + 30 * 2**30
    cache = VideoProbeCache(ROOT / 'media', stage_media=True)
    sources = []

    def prepare(video):
        local, metadata, checksum = cache.source(video, stage=True)
        assert checksum == expected_hashes[video] and checksum not in train_hashes
        queries = sorted(grouped[video], key=lambda r: (r['query_time'], r['id']))
        indices, times = schedule(metadata, queries[-1]['query_time'])
        queries = [{**q, 'planned_encoder_calls': int(np.searchsorted(times[:, -1], q['query_time'], side='right'))}
                   for q in queries]
        assert all(q['planned_encoder_calls'] > 0 for q in queries)
        meta = ROOT / 'metadata' / f'{digest(video)}.json'
        content = json.dumps(metadata, indent=2, ensure_ascii=False) + '\n'
        if not meta.exists():
            meta.parent.mkdir(exist_ok=True)
            meta.write_text(content)
        assert meta.read_text() == content
        return {'source_key': digest(['ovo-native-v1', video]), 'source_group': queries[0]['source_group'],
                'original_video': video, 'video': str(local), 'video_sha256': checksum,
                'metadata': str(meta), 'metadata_sha256': sha256(meta), 'queries': queries,
                'indices': indices.tolist(), 'times': times.tolist(), 'steps': len(times)}

    with ThreadPoolExecutor(4) as pool:
        pending = {pool.submit(prepare, v): v for v in sorted(grouped)}
        for future in as_completed(pending):
            sources.append(future.result())
            write_json(ROOT / 'prepare-progress.json', {'completed_sources': len(sources), 'total_sources': 260,
                       'elapsed_seconds': time.time() - started, 'media_staged_on_data': True})
    sources.sort(key=lambda s: s['source_key'])
    bins, loads = [[], [], [], []], [0] * 4
    for s in sorted(sources, key=lambda s: (-s['steps'], s['source_key'])):
        slot = min(range(4), key=lambda i: (loads[i], i))
        bins[slot].append(s['source_key'])
        loads[slot] += s['steps']
    ordered = sorted(sources, key=lambda s: (s['steps'], s['source_key']))
    smoke = [ordered[i * len(ordered) // 5]['source_key'] for i in (1, 2, 3, 4)]
    value = {'model': reference['model'], 'model_identity': reference['model_identity'],
             'checkpoints': checkpoints, 'sources': sources, 'shards': bins, 'shard_steps': loads,
             'smoke_sources': smoke, 'questions': len(rows), 'manifest_sha256': MANIFEST_SHA,
             'annotation_sha256': hashlib.sha256(raw).hexdigest(), 'annotation_git_blob': git_blob(raw),
             'source_split': split, 'known_training_alias_overlap': 0, 'exact_training_byte_overlap': 0,
             'training_provenance': {'plain_run': plain_run['id'], 'plain_manifest': sha256(native_manifest),
                                     'reservoir_manifest': sha256(fine)},
             'tasks': dict(Counter(r['task'] for r in rows)), 'total_steps': sum(loads),
             'staged_bytes': total_bytes, 'preparation_seconds': time.time() - started,
             'scope': 'Previously filtered OVO development subset; nine MC tasks only; not official overall. '
                      'Known aliases and exact bytes do not certify pretraining or perceptual independence.'}
    value['id'] = digest(value)
    write_json(ROOT / 'data.json', value)
    print('DATA_PREPARED=' + json.dumps({k: v for k, v in value.items() if k not in ('sources', 'model_identity')}), flush=True)


if __name__ == '__main__':
    main()
