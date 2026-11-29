import copy

import pytest

from trace_vl.core_vlm.timed_supervision import build_activity_aux, mixed_training_sources


def record():
    return {'source_id': 'train-v1', 'source_group_id': 'g1', 'video': '/data/v1.mp4',
            'video_sha256': 'vhash', 'metadata': '/data/v1.json', 'metadata_sha256': 'mhash',
            'query_time': 600., 'split': 'candidate_train_scale', 'timed_annotations': [
                {'kind': 'activities', 'scene_id': 1, 'index': 0, 'evidence_interval': [1., 11.],
                 'annotation_text': 'A person picks up a red box.', 'gap_to_endpoint': 589.,
                 'visual_grounding_verified': False},
                {'kind': 'activities', 'scene_id': 2, 'index': 0, 'evidence_interval': [590., 598.],
                 'annotation_text': 'The person walks out of the room.', 'gap_to_endpoint': 2.,
                 'visual_grounding_verified': False}]}


def test_causal_candidates_keep_provenance_and_do_not_contaminate_questions():
    source = record()
    before = copy.deepcopy(source)
    rows, report = build_activity_aux([source], allow_weak_labels=True)
    assert source == before
    assert len(rows) == 2 and report['sources_with_historical_aux'] == 1
    assert {r['age_bin'] for r in rows} == {'current_0_8', 'history_ge300'}
    assert all('red box' not in r['question'] and 'walks' not in r['question'] for r in rows)
    assert all(r['memory_necessity_verified'] is False and r['question_has_target_interval'] for r in rows)
    assert all(r['query_time'] == 600. and r['video_sha256'] == 'vhash' for r in rows)
    assert (rows, report) == build_activity_aux([source], allow_weak_labels=True)


@pytest.mark.parametrize('mutation', ['future', 'gap', 'split', 'verified', 'group'])
def test_refuse_invalid_provenance_and_future_labels(mutation):
    source = record()
    if mutation == 'future':
        source['timed_annotations'][0]['evidence_interval'] = [590., 610.]
    elif mutation == 'gap':
        source['timed_annotations'][0]['gap_to_endpoint'] = 1.
    elif mutation == 'split':
        source['split'] = 'reserved_test'
    elif mutation == 'verified':
        source['timed_annotations'][0]['visual_grounding_verified'] = True
    else:
        other = copy.deepcopy(source)
        other['source_id'] = 'v2'
        with pytest.raises(ValueError):
            build_activity_aux([source, other], allow_weak_labels=True)
        return
    with pytest.raises(ValueError):
        build_activity_aux([source], allow_weak_labels=True)


def test_weak_labels_are_explicit_and_audio_captions_are_not_visual_truth():
    with pytest.raises(ValueError):
        build_activity_aux([record()])
    source = record()
    source['timed_annotations'][0]['annotation_text'] = 'The narrator explains the topic.'
    rows, report = build_activity_aux([source], allow_weak_labels=True)
    assert len(rows) == 1 and report['sources_with_historical_aux'] == 0
    assert report['exclusions']['audio_meta_or_uncertainty_cue'] == 1


def test_mixed_profile_preserves_original_source_schedule_and_keeps_native_parser_strict():
    from trace_vl.core_vlm.train_endpoint_reader import training_sources

    records = [record()]
    for i in range(2, 7):
        row = record()
        row.update(source_id=f'v{i}', source_group_id=f'g{i}')
        records.append(row)
    native = [{**{k: v for k, v in row.items() if k != 'timed_annotations'},
               'id': 'native-' + row['source_id'], 'question': 'What happens?', 'answer': 'An activity.',
               'endpoint_rule': 'actual_full_video_container_end', 'evidence_intervals': None,
               'memory_necessity_verified': False, 'label_provenance': 'FineVideo native qAndA'} for row in records]
    auxiliary, _ = build_activity_aux(records, allow_weak_labels=True)
    auxiliary = [{**row, 'evidence_sampled_steps': [2, 3]} for row in auxiliary]
    merged = native + auxiliary
    with pytest.raises(ValueError):
        training_sources(merged)
    actual = mixed_training_sources(merged)
    expected = training_sources(native)
    assert [r[0]['source_id'] for r in actual] == [r[0]['source_id'] for r in expected]
    got_native = {r['id']: r for group in actual for r in group if r['id'].startswith('native-')}
    assert got_native == {r['id']: r for r in native}
    bad = copy.deepcopy(merged)
    bad[-1]['evidence_sampled_steps'] = []
    with pytest.raises(ValueError):
        mixed_training_sources(bad)


def test_visual_review_speech_specific_captions_remain_quarantined():
    source = record()
    source['timed_annotations'][0]['annotation_text'] = 'The presenter continues his question about spending.'
    source['timed_annotations'][1]['annotation_text'] = 'The person shows the room and mentions the cat door.'
    rows, report = build_activity_aux([source], allow_weak_labels=True)
    assert not rows
    assert report['exclusions']['audio_meta_or_uncertainty_cue'] == 2
