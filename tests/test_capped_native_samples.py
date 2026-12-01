"""A100 CPU source contracts; no model/download/GPU required."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trace_vl.core_vlm import capped_native_samples as subject
from trace_vl.core_vlm import t2_evaluate
from trace_vl.core_vlm.mixed_data import balanced_selection
from trace_vl.core_vlm.train import sample_indices


def arguments(tmp_path, **changes):
    index = tmp_path / "media.json"
    if not index.exists():
        index.write_text('{"videos":{}}\n')
    values = dict(native_observation_policy=subject.POLICY, allow_native_calibration_migration=True,
                  init_checkpoint="private/common-f256", feature_cache=str(tmp_path / "cache"),
                  training_media_index=str(index), steps=64, mode="grid", pool_grid=[4, 4],
                  recent_dense_steps=2, native_prefix="all", side_attention="none", temporal="none",
                  preservation_teacher=False, microbatch_size=1, pixels=65536,
                  timestamp_policy="native-index-fps")
    values.update(changes)
    return SimpleNamespace(**values)


def test_new_namespace_is_shared_by_three_calibration_arms_but_binds_media_and_producer(tmp_path):
    run = {"code": subject.VISUAL_PRODUCERS, "initial_checkpoint": subject.COMMON_F256}
    args = arguments(tmp_path)
    full = subject.observation_binding(args, run)
    recent = subject.observation_binding(arguments(tmp_path, native_calibration="unnormalized"), run)
    assert full == recent
    old_root = Path(args.feature_cache)
    root = subject.cache_policy_root(old_root, full)
    assert root != old_root and subject.POLICY in root.parts
    Path(args.training_media_index).write_text('{"videos":{},"revision":2}\n')
    changed = subject.observation_binding(args, run)
    assert subject.cache_policy_root(old_root, changed) != root
    forged = {**full, "helper_sha256": "0" * 64}
    assert subject.cache_policy_root(old_root, forged) != root


@pytest.mark.parametrize("change", [dict(steps=16), dict(recent_dense_steps=1),
    dict(allow_native_calibration_migration=False), dict(temporal="causal-memory"),
    dict(side_attention="unary"), dict(training_media_index=None), dict(feature_cache=None)])
def test_unsafe_interface_or_legacy_cache_paths_are_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        subject.validate_arguments(arguments(tmp_path, **change))


def test_modified_visual_producer_and_unbound_run_are_rejected(tmp_path):
    args = arguments(tmp_path)
    broken = {"code": {**subject.VISUAL_PRODUCERS, "data.py": "0" * 64}, "initial_checkpoint": subject.COMMON_F256}
    with pytest.raises(ValueError, match="visual producer"):
        subject.observation_binding(args, broken)
    run = {"code": subject.VISUAL_PRODUCERS, "initial_checkpoint": subject.COMMON_F256,
           "native_observation_binding": {"forged": True}}
    with pytest.raises(ValueError, match="run identity"):
        subject.CappedNativeTrainingSamples(object(), args, [], run)


def test_changed_f256_initializer_is_rejected(tmp_path):
    run = {"code": subject.VISUAL_PRODUCERS,
           "initial_checkpoint": {**subject.COMMON_F256, "adapter_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="completed native F256"):
        subject.observation_binding(arguments(tmp_path), run)


def test_exact_existing_decoder_and_capping_with_original_query(monkeypatch):
    assert subject.CappedNativeTrainingSamples._decode is t2_evaluate.CappedEvaluationSamples._decode
    assert subject.CappedNativeTrainingSamples.batch is t2_evaluate.CappedEvaluationSamples.batch
    row = {"video": "synthetic.mp4", "protocol": "online", "query_time": 1.5,
           "observation": {"start": .25, "end": 2.0}, "answer": 1}
    original = copy.deepcopy(row)
    metadata = {"frames": [{"best_effort_timestamp_time": str(3 + i * .25)} for i in range(9)]}
    seen = {}

    def decode(record, *, steps, pixels, media):
        seen.update(steps=steps, pixels=pixels, row=copy.deepcopy(record))
        assert media[1] is metadata
        indices = list(range(1, 7))
        times = np.array([[.25, .5], [.75, 1.0], [1.25, 1.5]])
        return np.zeros((3, 2, 1, 1, 3), dtype=np.uint8), times, record, {"frame_indices": indices, "query_time": record["query_time"]}

    monkeypatch.setattr(t2_evaluate, "decode_observation", decode)
    samples = subject.CappedNativeTrainingSamples.__new__(subject.CappedNativeTrainingSamples)
    samples.args = SimpleNamespace(steps=64, pixels=65536)
    samples.media = SimpleNamespace(get=lambda _path: {"metadata": metadata, "sha256": "1" * 64})
    _images, times, record, audit = samples._decode(row)
    assert row == original == seen["row"] == record
    assert seen["steps"] == 3 and times.max() == row["query_time"]
    assert audit["t2_maximum_frames"] == 128 and audit["t2_actual_frames"] == 6
    assert audit["t2_available_causal_frames"] == 6 and audit["t2_warmup_capped"] is True


@pytest.mark.parametrize(("available", "expected"), [(4, 2), (31, 15), (127, 63), (128, 64), (129, 64)])
def test_odd_real_frames_are_not_repeated_or_shifted(available, expected):
    metadata = {"frames": [{"best_effort_timestamp_time": str(i * .125)} for i in range(available)]}
    row = {"protocol": "offline", "observation": {"start": 0., "end": "video_end"}}
    blocks, count = t2_evaluate.capped_blocks(row, metadata, 64)
    assert (blocks, count) == (expected, available)


def test_under4_frames_holds_instead_of_dropping_or_repeating():
    metadata = {"frames": [{"best_effort_timestamp_time": str(i)} for i in range(3)]}
    with pytest.raises(ValueError, match="no row was dropped"):
        t2_evaluate.capped_blocks({"protocol": "offline"}, metadata, 64)


def test_balanced_source_round_robin_is_answer_independent_and_one_pass():
    families = {}
    for family in ("general", "temporal"):
        families[family] = [{"id": f"synthetic-{family}-{i}", "source_group": f"synthetic-{family}-source-{i // 3}",
                             "split": "train", "mixture_family": family, "answer": i % 2} for i in range(2100)]
    selected = balanced_selection(families["temporal"], families["general"], 2048, 17)
    changed = {family: [{**row, "answer": 1 - row["answer"]} for row in rows] for family, rows in families.items()}
    other = balanced_selection(changed["temporal"], changed["general"], 2048, 17)
    assert [row["id"] for row in selected] == [row["id"] for row in other]
    assert sum(row["mixture_family"] == "general" for row in selected) == 2048
    schedule = [selected[index]["id"] for update in range(256) for rank in range(4)
                for index in sample_indices(4096, update, 4, 4, rank, 17)]
    assert len(schedule) == len(set(schedule)) == 4096

