"""A100 data qualification; TRAIN selection never reads development scores."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = Path('/data/yyy/tracevl-runs/t1-mainline-20261130-001')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def qualify_train():
    from trace_vl.core_vlm.train import checked_checkpoint, sample_indices

    cfg = json.loads((ROOT / 'protocol.json').read_text())
    manifest = Path(cfg['training_population']['manifest'])
    assert sha(manifest) == cfg['training_population']['sha256']
    all_rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    assert len(all_rows) == 39997 and all(row['split'] == 'train' for row in all_rows)
    probes = json.loads((PARENT / 'qualification-probes.json').read_text())
    assert not probes['errors']
    rows = []
    for row in all_rows:
        info = probes['videos'][row['video']]
        obs = row.get('observation', {})
        start, end = float(obs.get('start', 0)), obs.get('end', 'video_end')
        end = info['duration'] if end == 'video_end' else float(end)
        end = min(end, float(row.get('query_time', end)))
        if math.isfinite(end) and end - start >= 64 and info['frames'] >= 128:
            actual = Path(row['video']).stat()
            if (actual.st_size, actual.st_mtime_ns) != (info['bytes'], info['mtime_ns']):
                raise ValueError('TRAIN media changed since audited parent: ' + row['video'])
            rows.append(row)
    rows.sort(key=lambda row: row['id'])
    assert len(rows) == 2418 and len({r['source_group'] for r in rows}) == 833
    selected_raw = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    selected = ROOT / 'train.jsonl'
    if selected.exists() and selected.read_text() != selected_raw:
        raise ValueError('selected TRAIN changed')
    selected.write_text(selected_raw)
    checkpoint = Path(cfg['common_initialization']['checkpoint'])
    parent = json.loads((checkpoint.parent / 'run.json').read_text())
    receipt = checked_checkpoint(checkpoint, parent['id'])
    assert parent['id'] == cfg['common_initialization']['run_id']
    assert receipt['adapter_sha256'] == cfg['common_initialization']['audited_parameter_digest']
    schedule = []
    for update in range(256):
        schedule.append([[rows[i]['id'] for i in sample_indices(len(rows), update, 4, 4, rank, 17)]
                         for rank in range(4)])
    exposed = [qid for update in schedule for rank in update for qid in rank]
    assert len(exposed) == 4096 and len(set(exposed)) == len(rows)
    write(ROOT / 'schedule.json', schedule)
    flow = sorted(rows, key=lambda row: hashlib.sha256(('T2-flow17:' + row['id']).encode()).hexdigest())[:32]
    (ROOT / 'flow.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in flow))
    result = {'complete': True, 'manifest_sha256': sha(selected), 'eligible_questions': len(rows),
              'eligible_sources': len({r['source_group'] for r in rows}), 'updates_per_arm': 256,
              'qa_presentations_per_arm': 4096, 'distinct_qa_presentations_per_arm': len(set(exposed)),
              'repeat_presentations_per_arm': len(exposed) - len(set(exposed)),
              'families': dict(Counter(r.get('mixture_family') for r in rows)),
              'schedule_sha256': sha(ROOT / 'schedule.json'), 'common_initialization': receipt,
              'media_identity': 'inherited parent SHA256 plus current size/mtime continuity; decoder validates actual128 PTS',
              'scope': cfg['scope'], 'observed_unix': time.time()}
    write(ROOT / 'qualification.json', result)
    print('T2_QUALIFIED=' + json.dumps(result), flush=True)


def qualify_eval():
    from trace_vl.core_vlm.data import presentation_frames, probe_video, read_split
    import numpy as np

    cfg = json.loads((ROOT / 'protocol.json').read_text())
    old = json.loads((PARENT / 'evaluation_qualification.json').read_text())
    assert not old['known_training_overlaps'] and not old['media_errors']
    rows = {}
    for name in ('nextqa', 'ovo'):
        item = cfg['evaluation'][name]
        path = Path(item['manifest'])
        assert sha(path) == item['sha256']
        rows[name] = read_split(path, 'val')
        assert len(rows[name]) == item['questions']
    paths = sorted({r['video'] for group in rows.values() for r in group})
    entries = {}
    meta_dir = ROOT / 'media-metadata'
    meta_dir.mkdir(exist_ok=True)

    def probe(path):
        expected = old['media'][path]
        before = Path(path).stat()
        if (before.st_size, before.st_mtime_ns) != (expected['bytes'], expected['mtime_ns']):
            raise ValueError('development media identity changed: ' + path)
        target = meta_dir / (hashlib.sha256(path.encode()).hexdigest() + '.json')
        if target.is_file():
            entry = json.loads(target.read_text())
        else:
            entry = {'metadata': probe_video(path, timeout=600), **expected}
            write(target, entry)
        presentation_frames(entry['metadata']['frames'], drop_bad_pts=False)
        after = Path(path).stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        return entry

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        tasks = {pool.submit(probe, path): path for path in paths}
        for done, future in enumerate(concurrent.futures.as_completed(tasks), 1):
            entries[tasks[future]] = future.result()
            if done % 20 == 0:
                write(ROOT / 'eval-metadata-status.json', {'complete': False, 'checked': done, 'total': len(paths)})
    counts = {}
    for name, group in rows.items():
        actual = Counter()
        for row in group:
            metadata = entries[row['video']]['metadata']
            pts, keep = presentation_frames(metadata['frames'], drop_bad_pts=False)
            times = pts - pts[0]
            obs = row.get('observation', {})
            start, end = float(obs.get('start', 0)), obs.get('end', 'video_end')
            end = float(times[np.flatnonzero(keep)[-1]]) if end == 'video_end' else float(end)
            query = row.get('query_time')
            query = end if query is None else float(query)
            available = int((keep & (times >= start) & (times <= min(end, query))).sum())
            frames = min(128, available - available % 2)
            if frames < 4:
                raise ValueError('entire cohort held: insufficient completed recent blocks: ' + row['id'])
            actual[frames] += 1
        counts[name] = dict(actual)
    write(ROOT / 'eval-media-index.json', entries)
    write(ROOT / 'eval-metadata-status.json', {'complete': True, 'checked': len(paths),
          'questions': {name: len(group) for name, group in rows.items()}, 'actual_frame_counts': counts,
          'media_index_sha256': sha(ROOT / 'eval-media-index.json'),
          'training_exclusion': 'all selected rows inherit parent TRAIN; all dev IDs/media retain audited parent exclusions',
          'observed_unix': time.time()})
    print('T2_EVAL_MEDIA_READY=' + json.dumps(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval-index', action='store_true')
    args = parser.parse_args()
    qualify_eval() if args.eval_index else qualify_train()
