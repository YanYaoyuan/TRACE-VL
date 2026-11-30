"""Opt-in maximum-prefix contracts; run only on the A100 host or in CI."""
import argparse
import copy
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from trace_vl.core_vlm import data, evaluate


@pytest.fixture
def media(tmp_path, monkeypatch):
    video = tmp_path / 'observations.mp4'
    video.write_bytes(b'fixed fake media; decoder inputs are inspected below')
    metadata = {'frames': [{'best_effort_timestamp_time': str(8 + i / 8)} for i in range(64)],
                'streams': [{'height': 32, 'width': 32, 'avg_frame_rate': '8/1'}]}
    calls = []
    monkeypatch.setattr(data, 'probe_video', lambda *_args: metadata)

    def decode(_video, chosen, height, width, _timeout, **kwargs):
        calls.append({'indices': chosen.tolist(), **kwargs})
        return np.broadcast_to(np.asarray(chosen, dtype=np.uint8)[:, None, None, None],
                               (len(chosen), height, width, 3)).copy()

    monkeypatch.setattr(data, 'decode_frame_indices', decode)
    return video, metadata, calls


@pytest.mark.parametrize(('available', 'expected'), [(16, 16), (19, 18), (27, 26), (31, 30),
                                                     (32, 32), (33, 32), (64, 32), (3, 2)])
def test_maximum_prefix_uses_even_distinct_uniform_actual_frames_without_moving_query(media, available, expected):
    video, _, calls = media
    row = {'video': str(video), 'protocol': 'online', 'query_time': (available - 1) / 8}
    original = copy.deepcopy(row)
    images, times, resolved, audit = data.decode_observation(
        row, steps=16, pixels=1024, allow_short_prefix=True)
    selected = np.linspace(0, available - 1, expected).round().astype(int).tolist()
    assert calls[-1]['indices'] == selected
    assert len(selected) == len(set(selected)) == expected
    assert selected[0] == 0 and selected[-1] == available - 1
    assert images.shape == (expected // 2, 2, 32, 32, 3)
    np.testing.assert_array_equal(images.mean(axis=(2, 3, 4)).reshape(-1), selected)
    np.testing.assert_array_equal(times.reshape(-1), np.array(selected) / 8)
    assert np.all(times <= row['query_time'])
    assert row == original and resolved['query_time'] == original['query_time']
    assert audit['sampling'] == {'policy': 'uniform-max-even-causal-prefix-v1',
        'allow_short_prefix': True, 'maximum_frames': 32, 'selected_frames': expected,
        'available_causal_frames': available}


def test_default_still_rejects_short_prefix_before_decoding_and_opt_in_never_repeats_one_frame(media):
    video, _, calls = media
    row = {'video': str(video), 'query_time': 30 / 8}
    with pytest.raises(ValueError, match='32 distinct causal frames'):
        data.decode_observation(row, steps=16, pixels=1024)
    assert calls == []
    with pytest.raises(ValueError, match='need two distinct causal frames, found 1'):
        data.decode_observation({**row, 'query_time': 0.}, steps=16, pixels=1024, allow_short_prefix=True)
    assert calls == []


def test_sufficient_prefix_opt_in_preserves_all_original_observations_exactly(media):
    video, _, _ = media
    row = {'video': str(video), 'protocol': 'offline'}
    fixed = data.decode_observation(row, steps=16, pixels=1024)
    maximum = data.decode_observation(row, steps=16, pixels=1024, allow_short_prefix=True)
    np.testing.assert_array_equal(fixed[0], maximum[0])
    np.testing.assert_array_equal(fixed[1], maximum[1])
    assert fixed[2] == maximum[2]
    assert fixed[3]['sampling'] == 'uniform-frame-index-within-observation-v1'
    assert {k: v for k, v in fixed[3].items() if k != 'sampling'} == {
        k: v for k, v in maximum[3].items() if k != 'sampling'}


def test_short_prefix_respects_vfr_pts_nonzero_start_and_observation_end(media):
    video, metadata, calls = media
    metadata['frames'] = [{'best_effort_timestamp_time': str(t)}
                          for t in (8., 8.125, 8.5, 8.75, 9., 9.5, 10., 10.5, 11.)]
    row = {'video': str(video), 'query_time': 2.5, 'observation': {'start': .5, 'end': 2.1}}
    _, times, resolved, audit = data.decode_observation(row, steps=16, pixels=1024, allow_short_prefix=True)
    assert calls[-1]['indices'] == [2, 3, 5, 6]
    np.testing.assert_array_equal(times, [[.5, .75], [1.5, 2.]])
    assert resolved['query_time'] == 2.5 and resolved['observation'] == row['observation']
    assert audit['sampling']['available_causal_frames'] == 5


def test_short_prefix_does_not_relax_timestamp_validation_or_mix_sampling_policies(media):
    video, metadata, calls = media
    row = {'video': str(video), 'query_time': 4.}
    with pytest.raises(ValueError, match='uniform sampling'):
        data.decode_observation(row, steps=16, pixels=1024, recent_hz=2., allow_short_prefix=True)
    with pytest.raises(ValueError, match='must be boolean'):
        data.decode_observation(row, steps=16, pixels=1024, allow_short_prefix=1)
    metadata['frames'][3] = dict(metadata['frames'][2])
    with pytest.raises(ValueError, match='strictly increasing'):
        data.decode_observation(row, steps=16, pixels=1024, allow_short_prefix=True)
    assert calls == []


def test_evaluation_cli_requires_explicit_short_prefix_opt_in(monkeypatch):
    seen = []
    monkeypatch.setattr(evaluate, 'run', seen.append)
    command = ['evaluate', '--model', 'base', '--manifest', 'dev.jsonl', '--out', 'new-eval',
               '--steps', '16', '--recent-dense-steps', '2']
    monkeypatch.setattr(sys, 'argv', command)
    evaluate.main()
    assert seen[-1].allow_short_prefix is False
    monkeypatch.setattr(sys, 'argv', [*command, '--allow-short-prefix'])
    evaluate.main()
    assert seen[-1].allow_short_prefix is True
    assert seen[-1].steps == 16 and seen[-1].recent_dense_steps == 2


def test_evaluation_identity_separates_fixed_and_maximum_prefix_protocols(tmp_path, monkeypatch):
    video = tmp_path / 'v.mp4'
    video.write_bytes(b'unchanged media')
    row = {'id': 'q', 'video': str(video), 'question': 'Q?', 'options': ['x', 'y'], 'answer': 0}
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(json.dumps({**row, 'split': 'val'}) + '\n')
    tracker = SimpleNamespace(log=lambda *_a, **_k: None, summary=lambda *_a: None,
                              upload=lambda *_a, **_k: None, finish=lambda: None)
    monkeypatch.setattr(evaluate.Tracker, 'start', lambda *_a, **_k: tracker)
    monkeypatch.setattr(evaluate, 'checkpoint_identity', lambda *_a: {'fixed': 'model'})
    monkeypatch.setattr(evaluate, 'read_split', lambda *_a: [row])
    identities = []

    def save_identity(path, identity):
        identities.append(identity)
        path.write_text(json.dumps(identity))
        units = path.parent / 'questions'
        units.mkdir()
        (units / (hashlib.sha256(b'q').hexdigest() + '.json')).write_text(
            json.dumps({'id': 'q', 'run': identity['id'], 'answer': 'A', 'choice': 0}))

    monkeypatch.setattr(evaluate, 'ensure_run_manifest', save_identity)
    for allowed in (False, True):
        args = argparse.Namespace(shards=1, shard=0, max_new_tokens=8, manifest=str(manifest), split='val',
            limit=0, out=str(tmp_path / 'eval' / str(allowed)), model='unused', checkpoint=None,
            mode='grid', pool_grid=[4, 4], steps=16, pixels=65536, recent_dense_steps=2,
            allow_short_prefix=allowed, report_only=True, mc_choice_score=True)
        evaluate.run(args)
    assert identities[0]['config']['allow_short_prefix'] is False
    assert identities[1]['config']['allow_short_prefix'] is True
    assert identities[0]['protocol'] == 'core-native-qa-eval-v1'
    assert identities[1]['protocol'] == 'core-native-qa-eval-max-even-prefix-v1'
    assert identities[0]['id'] != identities[1]['id']
