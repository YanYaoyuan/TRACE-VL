"""Bounded TRAIN-only engineering clip producer, not a benchmark preprocessor.

Only an explicit build_fixture call reads media or starts ffmpeg. All detailed
paths, TRAIN selection metadata, PTS, command output and failures stay private.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

MANIFEST_SHA256 = '242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4'
POLICY = 'train-prefix-8s-preserved-pts-transcode-engineering-v1'
MAX_CANDIDATES = 8
MAX_PREFIX_SECONDS = Fraction(8)
TOTAL_SECONDS = 480


class TechnicalError(RuntimeError):
    pass


def _sha(path):
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise TechnicalError('artifact_changed_during_hash')
    return h.hexdigest()


def _write_new(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def _number(value, code):
    if value is None or isinstance(value, bool):
        raise TechnicalError(code)
    try:
        result = Fraction(str(value))
        if not math.isfinite(float(result)):
            raise ValueError
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
        raise TechnicalError(code) from error
    return result


def _seconds(value):
    with localcontext() as context:
        context.prec = 30
        return format(Decimal(value.numerator) / Decimal(value.denominator), 'f')


def _run(command, folder, name, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TechnicalError('producer_wall_budget_exceeded')
    try:
        process = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                 text=True, timeout=min(120., remaining), check=False)
    except subprocess.TimeoutExpired as error:
        (folder / (name + '.private.error.txt')).write_text(str(error))
        raise TechnicalError(name + '_timeout') from error
    _write_new(folder / (name + '.private.command.json'), command)
    (folder / (name + '.private.stdout.txt')).write_text(process.stdout)
    (folder / (name + '.private.stderr.txt')).write_text(process.stderr)
    if process.returncode:
        raise TechnicalError(name + '_failed')
    return process.stdout


def _probe(path, folder, name, deadline, *, first_seconds=None):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0']
    if first_seconds is not None:
        command += ['-read_intervals', '%+' + str(first_seconds)]
    command += ['-show_frames', '-show_streams', '-show_format', '-of', 'json', str(path)]
    try:
        metadata = json.loads(_run(command, folder, name, deadline))
    except json.JSONDecodeError as error:
        raise TechnicalError(name + '_invalid_json') from error
    streams, frames = metadata.get('streams'), metadata.get('frames')
    if not isinstance(streams, list) or len(streams) != 1 or not isinstance(frames, list) or not frames:
        raise TechnicalError(name + '_missing_video_or_frames')
    stream = streams[0]
    if (type(stream.get('width')) is not int or stream['width'] <= 0
            or type(stream.get('height')) is not int or stream['height'] <= 0
            or _number(stream.get('avg_frame_rate'), name + '_invalid_fps') <= 0):
        raise TechnicalError(name + '_invalid_video_geometry_or_fps')
    pts = [_number(frame.get('best_effort_timestamp_time'), name + '_invalid_pts') for frame in frames]
    if any(left >= right for left, right in zip(pts, pts[1:])):
        raise TechnicalError(name + '_nonincreasing_pts')
    return metadata, pts


def _duration(metadata, code):
    # Stream duration is measured separately from a potentially longer audio
    # track/container. A missing video duration is a technical hold, not guessed.
    result = _number(metadata['streams'][0].get('duration'), code)
    if result <= 0:
        raise TechnicalError(code)
    return result


def _candidates(manifest):
    rows = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('split') != 'train':
            continue
        # Labels/options/answers are never consulted or copied. ID is used only
        # for the predetermined private ordering; it is not exported.
        if not isinstance(row.get('id'), str) or not isinstance(row.get('video'), str):
            raise TechnicalError('invalid_train_selector_fields')
        rows.append((row['id'], str((manifest.parent / row['video']).resolve())))
    rows.sort(key=lambda item: item[0])
    if len({item[0] for item in rows}) != len(rows):
        raise TechnicalError('duplicate_train_selector_ids')
    result, seen = [], set()
    for _identifier, video in rows:
        if video in seen:
            continue
        seen.add(video)
        result.append(Path(video))
        if len(result) == MAX_CANDIDATES:
            break
    if not result:
        raise TechnicalError('no_train_candidates')
    return result


def _one(source, folder, deadline, producer_sha):
    folder.mkdir(exist_ok=False)
    source_sha = _sha(source)
    source_metadata, source_pts = _probe(source, folder, 'source_probe', deadline, first_seconds=9)
    source_duration = _duration(source_metadata, 'source_video_duration_missing')
    cutoff = min(MAX_PREFIX_SECONDS, source_duration)
    normalized = [point - source_pts[0] for point in source_pts]
    if source_duration > cutoff and normalized[-1] < cutoff:
        raise TechnicalError('bounded_source_probe_does_not_cover_cutoff')
    expected_pts = [point for point in normalized if 0 <= point < cutoff]
    if len(expected_pts) < 8:
        raise TechnicalError('source_prefix_fewer_than_eight_frames')
    stream = source_metadata['streams'][0]
    time_base = _number(stream.get('time_base'), 'source_time_base_missing')
    if time_base <= 0 or time_base.denominator > 1_000_000_000:
        raise TechnicalError('source_time_base_unsupported')
    clip = folder / 'engineering-prefix.mp4'
    cutoff_arg = _seconds(cutoff)
    command = ['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-threads', '1', '-noautorotate',
               '-i', str(source), '-map', '0:v:0', '-vf',
               'setpts=PTS-STARTPTS,trim=end=' + cutoff_arg, '-t', cutoff_arg,
               '-an', '-vsync', '0', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
               '-enc_time_base', str(time_base), '-video_track_timescale', str(time_base.denominator),
               '-map_metadata', '-1', '-metadata:s:v:0', 'rotate=0', '-threads', '1', '-n', str(clip)]
    _run(command, folder, 'prefix_transcode', deadline)
    clip_metadata, clip_pts = _probe(clip, folder, 'clip_probe', deadline)
    clip_normalized = [point - clip_pts[0] for point in clip_pts]
    if clip_normalized != expected_pts:
        raise TechnicalError('transcoded_pts_not_exact_source_prefix')
    duration = _duration(clip_metadata, 'clip_video_duration_missing')
    if duration < cutoff or clip_normalized[-1] >= duration:
        raise TechnicalError('measured_clip_duration_does_not_bound_query')
    output = _run(['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-threads', '1', '-noautorotate',
                   '-i', str(clip), '-map', '0:v:0', '-an', '-vsync', '0',
                   '-progress', 'pipe:1', '-nostats', '-f', 'null', '-'],
                  folder, 'full_clip_decode', deadline)
    progress = [line.split('=', 1) for line in output.splitlines() if '=' in line]
    values = dict(progress)
    if values.get('progress') != 'end' or int(values.get('frame', '-1').strip()) != len(clip_pts):
        raise TechnicalError('full_decode_count_not_exact')
    if _sha(source) != source_sha:
        raise TechnicalError('source_changed_after_transcode')
    metadata_path = folder / 'clip-metadata.private.json'
    _write_new(metadata_path, clip_metadata)
    clip_sha, metadata_sha = _sha(clip), _sha(metadata_path)
    qualification = {'schema': 'qualified-native-clip-receipt-v1', 'complete': True, 'passed': True,
        'producer_sha256': producer_sha, 'source_sha256': source_sha,
        'clip_sha256': clip_sha, 'metadata_sha256': metadata_sha,
        # Existing TRAIN observations normalize the source's first presentation
        # time to zero. This is a prefix with no approximate source seek.
        'source_offset_seconds': 0., 'query_source_seconds': float(cutoff),
        'clip_duration_seconds': float(duration), 'clip_policy': POLICY,
        'end_exclusive': True, 'pts_strictly_increasing': True, 'decode_verified': True,
        'frame_count': len(clip_pts), 'qualification_scope': 'TRAIN-only engineering media; no official protocol claim'}
    receipt = folder / 'clip-qualification.private.json'
    _write_new(receipt, qualification)
    descriptor = folder / 'clip-descriptor.private.json'
    _write_new(descriptor, {'schema': 'qualified-native-clip-v1', 'path': str(clip),
        'clip_sha256': clip_sha, 'metadata_path': str(metadata_path), 'metadata_sha256': metadata_sha,
        'qualification_path': str(receipt), 'qualification_sha256': _sha(receipt)})
    private = folder / 'private-source-to-clip-proof.json'
    _write_new(private, {'PRIVATE_A100_ONLY': True, 'source': str(source), 'source_sha256': source_sha,
        'source_pts_origin': str(source_pts[0]), 'source_normalized_prefix_pts': [str(x) for x in expected_pts],
        'clip_pts_origin': str(clip_pts[0]), 'clip_normalized_pts': [str(x) for x in clip_normalized],
        'source_video_duration': str(source_duration), 'clip_video_duration': str(duration),
        'query_cutoff': str(cutoff), 'pts_exact_fraction_equality': True,
        'full_decode_frame_count': len(clip_pts), 'descriptor': str(descriptor),
        'metadata_path': str(metadata_path), 'qualification_path': str(receipt)})
    return {'descriptor': str(descriptor), 'privateproofpath': str(private),
        'publicproof': {'complete': True, 'passed': True, 'producer_sha256': producer_sha,
            'engineering_only': True, 'official_media_qualified': False,
            'source_prefix_pts_exact': True, 'clip_pts_strict': True, 'full_decode_verified': True,
            'clip_frame_count': len(clip_pts), 'cutoff_seconds': float(cutoff),
            'clip_duration_seconds': float(duration), 'private_identifiers_exported': False}}


def build_fixture(manifest, output):
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    if _sha(manifest) != MANIFEST_SHA256:
        raise TechnicalError('TRAIN_manifest_identity_differs')
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + TOTAL_SECONDS
    producer_sha = _sha(__file__)
    attempts = []
    for index, source in enumerate(_candidates(manifest)):
        if time.monotonic() >= deadline:
            raise TechnicalError('producer_wall_budget_exceeded')
        try:
            result = _one(source, output / f'candidate-{index:02d}', deadline, producer_sha)
        except (TechnicalError, OSError, ValueError, KeyError) as error:
            code = str(error) if isinstance(error, TechnicalError) else type(error).__name__
            attempts.append({'candidate_index': index, 'technical_error_code': code,
                             'private_source': str(source)})
            _write_new(output / f'candidate-{index:02d}.private.failure.json', attempts[-1])
            continue
        attempts.append({'candidate_index': index, 'passed': True, 'private_source': str(source)})
        _write_new(output / 'private-candidate-selection.json', {
            'PRIVATE_A100_ONLY': True, 'manifest_sha256': MANIFEST_SHA256,
            'selection': 'First eight unique source videos in sorted TRAIN-id order; technical failures only',
            'gold_fields_consulted': False, 'attempts': attempts})
        result['publicproof']['candidate_attempts'] = len(attempts)
        return result
    _write_new(output / 'private-candidate-selection.json', {
        'PRIVATE_A100_ONLY': True, 'manifest_sha256': MANIFEST_SHA256,
        'gold_fields_consulted': False, 'attempts': attempts})
    raise TechnicalError('no_fixed_TRAIN_candidate_qualified')
