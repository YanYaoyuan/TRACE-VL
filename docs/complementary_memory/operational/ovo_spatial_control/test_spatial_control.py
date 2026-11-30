"""A100 CPU-only checks for same-frame causal selection; no model loading."""
import copy

import pytest

from control_worker import recent_observation


def source():
    return {'steps': 4, 'indices': [0, 5, 10, 15, 20, 25, 30, 35],
            'times': [[0., .5], [1., 1.5], [2., 2.5], [3., 3.5]]}


@pytest.mark.parametrize('n,cutoff,indices,blocks', [
    (1, .8, [0, 5], [0]),
    (2, 1.5, [0, 5, 10, 15], [0, 1]),
    (3, 3., [10, 15, 20, 25], [1, 2]),
    (4, 3.5, [20, 25, 30, 35], [2, 3]),
])
def test_same_recent_frames_and_short_queries(n, cutoff, indices, blocks):
    original = source()
    before = copy.deepcopy(original)
    result = recent_observation(original, {'planned_encoder_calls': n, 'query_time': cutoff})
    assert result['frame_indices'] == indices and result['block_indices'] == blocks
    assert result['times'] == [original['times'][i] for i in blocks]
    assert max(t for pair in result['times'] for t in pair) <= cutoff
    assert original == before


@pytest.mark.parametrize('n,cutoff', [(0, .8), (5, 4.), (True, .8), (2, 1.4), (1, 2.),
                                  (1, -.1), (1, float('nan')), (1, float('inf')), (1, True)])
def test_invalid_completed_count_or_future_observation_fails(n, cutoff):
    with pytest.raises(ValueError):
        recent_observation(source(), {'planned_encoder_calls': n, 'query_time': cutoff})


@pytest.mark.parametrize('change', [
    {'steps': 5}, {'indices': [0, 5]},
    {'indices': [0, 5, 10, 15, 20, 25, 30, 30]},
    {'indices': [0, 5, 10, 15, 20, 25, 30, True]},
    {'times': [[0., .5], [1., 1.5], [2., float('nan')], [3., 3.5]]},
    {'times': [[0., .5], [.5, 1.5], [2., 2.5], [3., 3.5]]},
    {'times': [[0., .5], [1., 1.5], [2.], [3., 3.5]]},
])
def test_malformed_indices_pts_or_dimensions_fail(change):
    value = source()
    value.update(change)
    with pytest.raises(ValueError):
        recent_observation(value, {'planned_encoder_calls': 4, 'query_time': 3.5})
