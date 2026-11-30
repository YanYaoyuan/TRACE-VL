import numpy as np
import pytest

from trace_vl.core_vlm.ovo_native_eval import schedule


def metadata(times):
    return {'frames': [{'best_effort_timestamp_time': str(t)} for t in times]}


def test_short_queries_preserved_and_incomplete_pair_not_consumed():
    meta = metadata(np.arange(0, 4.01, .1))
    indices, times = schedule(meta, .8)
    assert indices.tolist() == [0, 5]
    np.testing.assert_allclose(times, [[0., .5]])
    indices, times = schedule(meta, 1.)
    assert indices.tolist() == [0, 5]  # the 1.0s frame has no completed partner
    assert (times <= 1.).all()


def test_variable_rate_schedule_uses_actual_pts_and_original_frame_numbers():
    meta = metadata([10., 10.14, 10.49, 10.49, 10.8, 11.02, 11.48, 11.8])
    indices, times = schedule(meta, 1.6)
    assert indices.tolist() == [0, 2, 4, 6]
    np.testing.assert_allclose(times, [[0., .49], [.8, 1.48]])
    assert times.max() <= 1.6


@pytest.mark.parametrize('end', [-1., float('nan'), 2.1, .1])
def test_invalid_or_empty_causal_observation_fails_without_silent_drop(end):
    with pytest.raises(ValueError):
        schedule(metadata(np.arange(0, 2.01, .1)), end)
