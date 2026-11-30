"""Qualify the existing TRAIN population for a 32-distinct-frame T1 pilot.

Metadata frame counts are a technical eligibility screen, not a new full-decode
certificate. The native training decoder subsequently verifies actual sampled
PTS and distinct frames. No answer or development score affects eligibility.
"""
import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path('/data/yyy/tracevl-runs/t1-mainline-20261130-001')
MANIFEST = Path('/data/yyy/tracevl-data/core-scale40k-54e161a/manifest.jsonl')
EXPECTED = '0494dd154d813ebaea11124a3a605e585d05715dcfecb5c7ec527f1e670c3a21'


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def probe(path):
    before = Path(path).stat()
    args = ['ffprobe', '-v', 'error', '-threads', '1', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames,duration,width,height:format=duration', '-of', 'json', path]
    result = subprocess.run(args, capture_output=True, text=True, check=True, timeout=90)
    info = json.loads(result.stdout)
    stream = info['streams'][0]
    count = stream.get('nb_frames', '')
    method = 'container-stream-nb_frames'
    if not str(count).isdigit():
        result = subprocess.run(['ffprobe', '-v', 'error', '-threads', '1', '-select_streams', 'v:0',
            '-count_frames', '-show_entries', 'stream=nb_read_frames', '-of', 'json', path],
            capture_output=True, text=True, check=True, timeout=600)
        count = json.loads(result.stdout)['streams'][0]['nb_read_frames']
        method = 'ffprobe-count_frames'
    duration = float(stream.get('duration') or info.get('format', {}).get('duration', 'nan'))
    after = Path(path).stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('media changed during eligibility probe')
    valid = int(count) >= 32 and math.isfinite(duration) and duration > 0
    return {'frames': int(count), 'duration': duration if math.isfinite(duration) else None,
            'eligible': valid, 'method': method, 'bytes': before.st_size, 'mtime_ns': before.st_mtime_ns}


def main():
    begin = time.monotonic()
    raw = MANIFEST.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(rows) == 39997 and all(r['split'] == 'train' for r in rows)
    paths = sorted({r['video'] for r in rows})
    checked, errors = {}, {}
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        tasks = {pool.submit(probe, p): p for p in paths}
        for future in concurrent.futures.as_completed(tasks):
            path = tasks[future]
            try:
                checked[path] = future.result()
            except Exception as exc:
                errors[path] = repr(exc)
            if (len(checked) + len(errors)) % 1000 == 0:
                print(json.dumps({'checked': len(checked), 'errors': len(errors),
                                  'total': len(paths), 'seconds': time.monotonic()-begin}), flush=True)
    write(ROOT / 'qualification-probes.json', {'videos': checked, 'errors': errors})
    if errors:
        raise RuntimeError('Unresolved media probes; no training population published')
    eligible = [r for r in rows if checked[r['video']]['eligible']]
    assert len(eligible) >= 30000, 'unexpected technical exclusion rate'
    target = ROOT / 'train.jsonl'
    data = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in eligible).encode()
    target.write_bytes(data)
    summary = {'complete': True, 'original_manifest': str(MANIFEST), 'original_manifest_sha256': EXPECTED,
        'manifest': str(target), 'manifest_sha256': hashlib.sha256(data).hexdigest(),
        'original_questions': len(rows), 'eligible_questions': len(eligible), 'eligible_videos':
        len({r['video'] for r in eligible}), 'original_videos': len(paths),
        'source_groups': len({r['source_group'] for r in eligible}),
        'option_counts': dict(Counter(len(r['options']) for r in eligible)),
        'minimum_actual_frames': 32, 'training_blocks': 16,
        'eligibility': 'frame-count and duration only; native decoder checks sampled PTS and distinctness',
        'scope': 'existing TRAIN only; 128 updates are 2048 QA presentations, not a full-corpus epoch',
        'seconds': time.monotonic()-begin}
    write(ROOT / 'qualification.json', summary)
    print('QUALIFIED=' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
