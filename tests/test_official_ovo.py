import os
from pathlib import Path

import pytest

from trace_vl.core_vlm.official_ovo import OVOMCProtocol, git_blob, result, summarize


def row(identity='q', answer=0, task='EPM'):
    return {'id': identity, 'video': 'video.mp4', 'task': task, 'question': 'Which?',
            'options': ['one', 'two'], 'answer': answer}


def test_substring_compatibility_and_strict_disagreement():
    rows = [row('a'), row('b', 1), row('c'), row('d')]
    predictions = [{'id': 'a', 'response': 'A'}, {'id': 'b', 'response': 'A or B'},
                   {'id': 'c', 'response': None}, {'id': 'd', 'response': ' A\n'}]
    value = summarize(rows, predictions)
    assert value['per_task']['EPM'] == {'n': 4, 'upstream_percent': 75., 'strict_percent': 50.}
    assert value['official_overall'] is None and value['category_macros']['backward']['upstream_percent'] is None
    assert len(value['upstream_results']['backward']) == 4


def test_coverage_and_duplicates():
    for predictions in ([], [{'id': 'other', 'response': 'A'}],
                        [{'id': 'q', 'response': 'A'}, {'id': 'q', 'response': 'A'}]):
        with pytest.raises(ValueError):
            summarize([row()], predictions)
    with pytest.raises(ValueError):
        summarize([row(), row()], [{'id': 'q', 'response': 'A'}])


def test_invalid_result_and_unsupported_far():
    for bad in (row(answer=True), row(answer=2), row(task='REC')):
        with pytest.raises(ValueError):
            result(bad, 'A')
    with pytest.raises(ValueError):
        result(row(), 0)


def test_pinned_source_change_fails_closed(tmp_path):
    (tmp_path / 'constant.py').write_text('BR_PROMPT_TEMPLATE = "changed"\n')
    with pytest.raises(ValueError, match='source changed'):
        OVOMCProtocol(tmp_path)
    assert git_blob(b'') == 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'


@pytest.mark.skipif('TRACE_OVO_UPSTREAM' not in os.environ, reason='pinned upstream provided on A100')
def test_actual_upstream_prompt_and_scorer():
    import importlib.util

    root = Path(os.environ['TRACE_OVO_UPSTREAM'])
    protocol = OVOMCProtocol(root)

    def module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        value = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(value)
        return value

    constants = module('ovo_constants_fixture', root / 'constant.py')
    for options in (['one', 'two'], ['a; b', 'three', 'four']):
        assert protocol.prompt('Which?', options) == constants.BR_PROMPT_TEMPLATE.format(
            'Which?', '; '.join(f'{chr(65+i)}. {v}' for i, v in enumerate(options)) + ';')
    packed = protocol.inference_record(question='Which?', options=['one', 'two'], query_time=8.)
    assert packed['question'] == protocol.prompt('Which?', ['one', 'two'])
    assert 'options' not in packed and 'answer' not in packed
    score_module = module('ovo_scorer_fixture', root / 'utils/OVOBenchScore.py')
    rows = [row(str(i), i % 2) for i in range(8)]
    predictions = [{'id': str(i), 'response': value}
                   for i, value in enumerate((None, 'B', 'A or B', '', ' A ', 'b', 'wrong', 'Answer: B'))]
    ours = summarize(rows, predictions)
    scorer = score_module.OVOBenchOfflineScore(None, None)
    scored, _ = scorer.calculate_score_backward_realtime(ours['upstream_results']['backward'])
    assert ours['per_task']['EPM']['upstream_percent'] == 100 * sum(r['score'] for r in scored) / 8
