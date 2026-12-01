"""Causal observations, gold-independent inference and audited T2 scoring."""
import argparse
import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from trace_vl.core_vlm import data
from trace_vl.core_vlm import t2_evaluate as evaluation


def metadata(points):
    return {"frames": [{"best_effort_timestamp_time": str(point)} for point in points],
            "streams": [{"width": 32, "height": 32, "avg_frame_rate": "4/1"}]}


def decode_with_fake_pixels(monkeypatch, row, info, maximum=64):
    selected = []

    def decode(video, indices, height, width, timeout, **kwargs):
        selected.extend(indices.tolist())
        return np.zeros((len(indices), height, width, 3), dtype=np.uint8)

    monkeypatch.setattr(data, "decode_frame_indices", decode)
    owner = SimpleNamespace(media=SimpleNamespace(get=lambda _: {
        "metadata": info, "sha256": "a" * 64}),
        args=SimpleNamespace(steps=maximum, pixels=1024))
    return evaluation.CappedEvaluationSamples._decode(owner, row), selected


def test_capped_decode_retains_original_decoder_indices_actual_vfr_pts_and_query(monkeypatch):
    row = {"id": "early-query", "video": "/fixture.mkv", "query_time": 2.3,
           "observation": {"start": .4, "end": "video_end"}}
    original = copy.deepcopy(row)
    info = metadata([100., 100.1, 100.4, 100.9, 101.6, 102.3, 102.300001, 103.])
    (images, times, resolved, audit), chosen = decode_with_fake_pixels(monkeypatch, row, info)
    assert chosen == [2, 3, 4, 5]
    assert images.shape == (2, 2, 32, 32, 3)
    np.testing.assert_allclose(times.reshape(-1), [.4, .9, 1.6, 2.3], atol=1e-12)
    assert float(times.max()) <= row["query_time"]
    assert resolved["query_time"] == original["query_time"] and row == original
    assert audit["frame_indices"] == chosen
    assert audit["t2_actual_frames"] == 4 and audit["t2_available_causal_frames"] == 4
    assert audit["t2_maximum_frames"] == 128 and audit["t2_warmup_capped"]


def test_odd_available_prefix_uses_distinct_even_cap_and_spans_all_eligible_frames(monkeypatch):
    info = metadata([100. + index / 4 for index in range(129)])
    row = {"id": "odd-prefix", "video": "/fixture.mkv", "query_time": 32.}
    (_, times, resolved, audit), selected = decode_with_fake_pixels(monkeypatch, row, info)
    assert len(selected) == len(set(selected)) == 128
    assert selected == sorted(selected) and selected[0] == 0 and selected[-1] == 128
    assert times.shape == (64, 2) and resolved["query_time"] == 32.
    assert audit["t2_available_causal_frames"] == 129
    assert not audit["t2_warmup_capped"]


@pytest.mark.parametrize("query", [0., .25, .5])
def test_too_short_query_fails_without_dropping_or_moving_it(query):
    row = {"id": "keep-this-id", "video": "/fixture.mkv", "query_time": query}
    before = copy.deepcopy(row)
    with pytest.raises(ValueError, match="two completed causal.*no row was dropped"):
        evaluation.capped_blocks(row, metadata([100. + i / 4 for i in range(10)]), 64)
    assert row == before


@pytest.mark.parametrize("points", [[100., 100.5, 100.5, 101.], [100., "N/A", 101., 102.]])
def test_bad_pts_cannot_be_silently_filtered_to_make_a_cohort_fit(points):
    with pytest.raises(ValueError, match="finite strictly increasing"):
        evaluation.capped_blocks({"query_time": 10.}, metadata(points), 64)


def test_online_query_is_required_but_offline_endpoint_is_resolved_without_mutating_row():
    info = metadata([20. + index / 4 for index in range(8)])
    with pytest.raises(ValueError, match="original query time"):
        evaluation.capped_blocks({}, info, 64)
    row = {"protocol": "offline", "observation": {"end": 1.25}}
    assert evaluation.capped_blocks(row, info, 64) == (3, 6)
    assert "query_time" not in row


def test_option_nll_is_normalized_only_over_choices_and_gold_changes_no_model_score():
    logits = torch.tensor([1000., -1000., 2., 1.])
    original = logits.clone()
    first = evaluation.option_scores(logits, [2, 3], 0)
    second = evaluation.option_scores(logits, [2, 3], 1)
    assert first["choice"] == second["choice"] == 0
    assert first["first_vocab_argmax"] == second["first_vocab_argmax"] == 0
    assert first["option_logits"] == second["option_logits"] == [2., 1.]
    assert first["option_log_probs"] == second["option_log_probs"]
    assert first["gold_option_nll"] == pytest.approx(math.log1p(math.exp(-1.)))
    assert second["gold_option_nll"] == pytest.approx(1. + first["gold_option_nll"])
    assert torch.equal(logits, original)


def test_side_checkpoint_copies_exact_values_without_loading_lora(tmp_path):
    net = SimpleNamespace(side_adapters=nn.ModuleDict({
        "15": nn.Linear(3, 4, bias=False), "27": nn.Linear(3, 4, bias=False)}))
    expected = {name: torch.randn_like(value) for name, value in net.side_adapters.state_dict().items()}
    parameters = {"side_adapters." + name: value for name, value in expected.items()}
    parameters["lm_model.example.lora_A.default.weight"] = torch.ones(2, 3)
    torch.save({"parameters": parameters}, tmp_path / "training.pt")
    evaluation.load_side_parameters(net, tmp_path)
    for name, value in net.side_adapters.state_dict().items():
        assert torch.equal(value, expected[name])


@pytest.mark.parametrize("defect", ["missing", "extra", "shape", "dtype", "nan"])
def test_side_checkpoint_rejects_any_incompatible_tensor_before_partial_copy(tmp_path, defect):
    net = SimpleNamespace(side_adapters=nn.ModuleDict({
        "15": nn.Linear(3, 4, bias=False), "27": nn.Linear(3, 4, bias=False)}))
    with torch.no_grad():
        for parameter in net.side_adapters.parameters():
            parameter.zero_()
    parameters = {"side_adapters." + name: torch.ones_like(value)
                  for name, value in net.side_adapters.state_dict().items()}
    last = "side_adapters.27.weight"
    if defect == "missing":
        del parameters[last]
    elif defect == "extra":
        parameters["side_adapters.unknown.weight"] = torch.ones(4, 3)
    elif defect == "shape":
        parameters[last] = torch.ones(3, 4)
    elif defect == "dtype":
        parameters[last] = parameters[last].to(torch.bfloat16)
    else:
        parameters[last][0, 0] = float("nan")
    torch.save({"parameters": parameters}, tmp_path / "training.pt")
    with pytest.raises(ValueError, match="names differ|tensor differs"):
        evaluation.load_side_parameters(net, tmp_path)
    assert all(torch.count_nonzero(value) == 0 for value in net.side_adapters.state_dict().values())


def prediction(row, text, values, count=4):
    scores = evaluation.option_scores(torch.tensor(values), [0, 1], row["answer"])
    return {"run": "fixed", "id": row["id"], "video": row["video"], "answer": text,
            **scores, "correct": True,
            "observation": {"frame_indices": list(range(count)),
                            "frame_times": [[i / 4, (i + 1) / 4] for i in range(0, count, 2)]},
            "timing": {"sample_preparation_seconds": 1., "generation_seconds": 2.}}


def scored_fixture():
    rows = [{"id": str(index), "video": f"video-{index // 2}",
             "source_group": f"source-{index // 2}", "options": ["left", "right"],
             "answer": gold, "task": task}
            for index, (gold, task) in enumerate([(0, "EPM"), (1, "EPM"), (0, "OCR"), (0, "ASI")])]
    predictions = [prediction(row, text, values, count) for row, text, values, count in zip(
        rows, ["A", "B because the person moves right", "B", "A"],
        [[0., 1.], [0., 1.], [1., 0.], [1., 0.]], [4, 6, 4, 8], strict=True)]
    return rows, predictions


def test_report_recomputes_strict_choice_format_and_available_task_macros():
    rows, predictions = scored_fixture()
    report = evaluation.summarize(rows, predictions[::-1], "fixed")
    assert report["completed"] and report["n"] == 4
    assert report["strict_accuracy"] == .5 and report["option_accuracy"] == .75
    assert report["format_valid_fraction"] == .75
    assert report["source_videos"] == 2
    assert report["actual_frame_count_histogram"] == {"4": 2, "6": 1, "8": 1}
    assert report["by_task"]["EPM"]["strict_accuracy"] == .5
    assert report["ovo_available_category_macros"]["backward"]["strict_accuracy"] == .75
    assert report["ovo_available_category_macros"]["realtime"]["strict_accuracy"] == 0.
    assert report["sample_preparation_seconds_sum"] == 4.
    assert report["generation_seconds_sum"] == 8.
    assert "not official" in report["scope"]


@pytest.mark.parametrize("defect", ["missing", "duplicate", "forged_nll", "forged_choice"])
def test_report_requires_full_coverage_and_reproducible_scores(defect):
    rows, predictions = scored_fixture()
    if defect == "missing":
        predictions.pop()
    elif defect == "duplicate":
        predictions[-1] = predictions[0]
    elif defect == "forged_nll":
        predictions[-1]["gold_option_nll"] += .1
    else:
        predictions[-1]["choice"] = 1 - predictions[-1]["choice"]
    with pytest.raises(ValueError, match="coverage|IDs differ|does not reproduce"):
        evaluation.summarize(rows, predictions, "fixed")


def test_run_excludes_true_gold_from_both_prefix_and_generation_records(tmp_path, monkeypatch):
    """Exercise orchestration with a fake scorer, not a model on the authoring PC."""
    seen = []

    class FakeBackbone:
        def __init__(self, *args, **kwargs):
            self.device = torch.device("cpu")
            self.tokenizer = SimpleNamespace(eos_token_id=0)

        def add_lora(self, *args, **kwargs):
            pass

        def ids(self, letter):
            return [{"A": 1, "B": 2}[letter]]

    class FakeNet:
        def __init__(self, *args, **kwargs):
            pass

        def eval(self):
            return self

        def requires_grad_(self, value):
            assert not value
            return self

        def prefix(self, steps, record):
            seen.append(("prefix", record["answer"]))
            return None, None, None, None, {"bank_blocks": 2}

        def generate_native(self, steps, record, **kwargs):
            seen.append(("generation", record["answer"]))
            return {"response": "B", "token_ids": [2]}, torch.tensor([-2., .2, 1.2, -3.])

        def close(self):
            pass

    class FakeSamples:
        hits, writes = 0, 0

        def __init__(self, bb, args, rows, *unused):
            assert all(row["answer"] == 0 for row in rows)

        def batch(self, rows):
            self.writes += 1
            return [(["visual-0", "visual-1"], {**row, "native_layout": SimpleNamespace(audit={
                "frame_indices": [0, 1, 2, 3], "frame_times": [[0., .25], [.5, .75]]})}) for row in rows]

    monkeypatch.setattr(evaluation, "Backbone", FakeBackbone)
    monkeypatch.setattr(evaluation, "T2NativeVideoQALoss", FakeNet)
    monkeypatch.setattr(evaluation, "CappedEvaluationSamples", FakeSamples)
    monkeypatch.setattr(evaluation, "EvaluationMedia", lambda *args: SimpleNamespace(
        get=lambda _: {"sha256": "a" * 64}))
    monkeypatch.setattr(evaluation, "load_side_parameters", lambda *args: None)
    monkeypatch.setattr(evaluation, "checkpoint_identity", lambda _: {"base": "same"})
    monkeypatch.setattr(evaluation, "checked_checkpoint", lambda *args: {"update": 256})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    checkpoint = tmp_path / "training" / "checkpoint-000256"
    checkpoint.mkdir(parents=True)
    config = {"side_attention": "pair", "side_width": 8, "history_blocks": 64,
              "recent_dense_steps": 2, "pool_grid": [4, 4], "seed": 17, "rank": 8,
              "steps": 64, "pixels": 65536, "timestamp_policy": "native-index-fps"}
    (checkpoint.parent / "run.json").write_text(json.dumps({
        "id": "trained", "config": config, "model": {"base": "same"}}))
    saved = []
    for gold in (0, 1):
        manifest = tmp_path / f"manifest-{gold}.jsonl"
        manifest.write_text(json.dumps({"id": "same-question", "video": "fixture.mkv", "split": "val",
            "question": "Where?", "options": ["left", "right"], "answer": gold, "query_time": .75}) + "\n")
        out = tmp_path / f"output-{gold}"
        args = argparse.Namespace(model="same-base", checkpoint=str(checkpoint), manifest=str(manifest),
            out=str(out), feature_cache=str(tmp_path / "cache"), media_index=None, split="val",
            steps=64, pixels=65536, timestamp_policy="native-index-fps", max_new_tokens=8,
            decode_workers=1, shards=1, shard=0, device="cpu", limit=0, expected_count=1,
            native_check=False, report_only=False)
        result = evaluation.run(args)
        assert result["completed_this_invocation"] == 1
        files = list((out / "questions").glob("*.json"))
        assert len(files) == 1
        saved.append(json.loads(files[0].read_text()))
    assert seen == [("prefix", 0), ("generation", 0), ("prefix", 0), ("generation", 0)]
    assert saved[0]["answer"] == saved[1]["answer"] == "B"
    assert saved[0]["option_logits"] == saved[1]["option_logits"]
    assert saved[0]["gold_option_nll"] - saved[1]["gold_option_nll"] == pytest.approx(1.)
    assert not saved[0]["correct"] and saved[1]["correct"]
