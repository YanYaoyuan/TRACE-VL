"""CPU-only contracts for the separately deployed, frozen T2 summarizer.

On A100 set TRACE_T2_SUMMARY_PATH to the run-root summarize.py. The fallback
loads the repository report artifact for hosted CI. No model or checkpoint is
loaded by these tests.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def summary():
    fallback = Path(__file__).resolve().parents[1] / "reports/t2-quick-20261130/summarize.py"
    path = Path(os.environ.get("TRACE_T2_SUMMARY_PATH", str(fallback))).resolve()
    if not path.is_file():
        pytest.fail(f"T2 summary artifact is missing: {path}")
    spec = importlib.util.spec_from_file_location("_trace_t2_summary_contract_target", path)
    if spec is None or spec.loader is None:
        pytest.fail(f"cannot load T2 summary artifact: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metric(nll, *, strict=0, choice=0, valid=1):
    return {"nll": nll, "strict": strict, "choice": choice, "format": valid}


def uneven_rows():
    # Both sources contain both tasks, so every cluster bootstrap replicate has
    # a defined task macro. Sources and task populations are deliberately uneven.
    rows = [{"id": "a-x", "source_group": "a", "video": "a.mp4", "task": "x"},
            {"id": "a-y", "source_group": "a", "video": "a.mp4", "task": "y"},
            {"id": "b-x", "source_group": "b", "video": "b.mp4", "task": "x"}]
    rows.extend({"id": f"b-y-{i}", "source_group": "b", "video": "b.mp4", "task": "y"}
                for i in range(7))
    return rows


def test_per_question_weight_is_not_equal_video_or_equal_task_weight(summary):
    rows = uneven_rows()
    pair = {row["id"]: metric(.5) for row in rows}
    reference = {row["id"]: metric(1.5 if row["task"] == "x" else .5) for row in rows}
    per_question = summary.paired(rows, pair, reference)
    task_macro = summary.paired(rows, pair, reference, macro=True)

    # Two improved questions among ten => .2; equal task means => (1+0)/2.
    # Averaging the two video means instead would incorrectly give .3125.
    assert per_question["nll_gain_reference_minus_pair"]["estimate"] == pytest.approx(.2)
    assert per_question["nll_gain_reference_minus_pair"]["estimate"] != pytest.approx(.3125)
    # Resampling two entire sources gives only .125, .2, or .5. A question-level
    # bootstrap would incorrectly admit a zero lower endpoint for this fixture.
    assert per_question["nll_gain_reference_minus_pair"]["ci95"] == pytest.approx([.125, .5])
    assert task_macro["nll_gain_reference_minus_pair"]["estimate"] == pytest.approx(.5)
    assert per_question["source_clusters"] == task_macro["source_clusters"] == 2
    assert per_question["questions"] == task_macro["questions"] == 10
    assert per_question["defined_draws"] == task_macro["defined_draws"] == 4000
    assert per_question["bootstrap_draws"] == task_macro["bootstrap_draws"] == 4000
    assert per_question["seed"] == task_macro["seed"] == 23
    assert not per_question["task_macro"] and task_macro["task_macro"]


@pytest.mark.parametrize("macro", [False, True])
def test_identical_arms_have_exact_zero_cluster_intervals(summary, macro):
    rows = uneven_rows()
    values = {row["id"]: metric(.2 + i / 20, strict=i % 2, choice=(i + 1) % 2)
              for i, row in enumerate(rows)}
    result = summary.paired(rows, values, values, macro=macro)
    for key in ("nll_gain_reference_minus_pair", "strict_gain_pp", "choice_gain_pp"):
        assert result[key]["estimate"] == 0
        assert result[key]["ci95"] == [0., 0.]


@pytest.mark.parametrize("macro", [False, True])
def test_constant_difference_is_constant_under_cluster_resampling(summary, macro):
    rows = uneven_rows()
    pair = {row["id"]: metric(.5, strict=1, choice=1) for row in rows}
    reference = {row["id"]: metric(.75, strict=0, choice=0) for row in rows}
    result = summary.paired(rows, pair, reference, macro=macro)
    expected = {"nll_gain_reference_minus_pair": .25, "strict_gain_pp": 100., "choice_gain_pp": 100.}
    for key, value in expected.items():
        assert result[key]["estimate"] == pytest.approx(value)
        assert result[key]["ci95"] == pytest.approx([value, value])


def test_nll_direction_and_accuracy_percentage_points_reverse_together(summary):
    rows = [{"id": str(i), "source_group": str(i), "video": f"{i}.mp4", "task": "x"}
            for i in range(3)]
    pair = {"0": metric(.5, strict=1, choice=1),
            "1": metric(.5, strict=1, choice=1),
            "2": metric(.5, strict=0, choice=1)}
    reference = {"0": metric(.75, strict=0, choice=0),
                 "1": metric(.75, strict=0, choice=1),
                 "2": metric(.75, strict=1, choice=0)}
    forward = summary.paired(rows, pair, reference)
    reverse = summary.paired(rows, reference, pair)
    assert forward["nll_gain_reference_minus_pair"]["estimate"] == pytest.approx(.25)
    assert forward["strict_gain_pp"]["estimate"] == pytest.approx(100 / 3)
    assert forward["choice_gain_pp"]["estimate"] == pytest.approx(200 / 3)
    for key in ("nll_gain_reference_minus_pair", "strict_gain_pp", "choice_gain_pp"):
        assert reverse[key]["estimate"] == pytest.approx(-forward[key]["estimate"])
        lo, hi = forward[key]["ci95"]
        assert reverse[key]["ci95"] == pytest.approx([-hi, -lo])


def test_aggregate_preserves_raw_strict_choice_format_counts(summary):
    rows = [{"id": str(i)} for i in range(3)]
    values = {"0": metric(.2, strict=1, choice=1, valid=1),
              "1": metric(.5, strict=0, choice=1, valid=0),
              "2": metric(.8, strict=0, choice=0, valid=1),
              "unused": metric(999., strict=1, choice=1, valid=1)}
    result = summary.aggregate(rows, values)
    assert result["questions"] == 3
    assert result["strict_correct"] == 1 and result["strict_accuracy"] == pytest.approx(1 / 3)
    assert result["choice_correct"] == 2 and result["choice_accuracy"] == pytest.approx(2 / 3)
    assert result["valid_format"] == 2 and result["format_fraction"] == pytest.approx(2 / 3)
    assert result["gold_option_nll"] == pytest.approx(.5)


def completion_tree(root, summary):
    histories, markers = set(), set()
    for arm in summary.ARMS:
        folder = root / "train" / arm
        folder.mkdir(parents=True)
        for name in ("run.json", "initialization.json", "metrics.jsonl"):
            path = folder / name
            path.write_text("OUTCOME HISTORY MUST NOT BE READ BY COMPLETION GATE")
            histories.add(path)
        path = folder / "checkpoint-000256/complete.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"update": 256, "files": {"training.pt": "not-an-authentication-fixture"}}))
        markers.add(path)
    for dataset, (count, _) in summary.DATASETS.items():
        for arm in summary.ARMS:
            folder = root / "eval" / dataset / arm
            folder.mkdir(parents=True)
            for name in ("run.json", "predictions.jsonl"):
                path = folder / name
                path.write_text("OUTCOME HISTORY MUST NOT BE READ BY COMPLETION GATE")
                histories.add(path)
            path = folder / "report.json"
            path.write_text(json.dumps({"completed": True, "n": count, "scores": "uninspected"}))
            markers.add(path)
    return histories, markers


def guard_history_reads(monkeypatch, histories):
    original = Path.read_text
    accessed = []

    def guarded(path, *args, **kwargs):
        if path in histories:
            pytest.fail(f"completion gate inspected outcome history: {path}")
        accessed.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded)
    return accessed


@pytest.mark.parametrize("missing", ["eval/ovo/marginal/report.json",
                                     "eval/nextqa/pair/predictions.jsonl",
                                     "train/unary/checkpoint-000256/complete.json"])
def test_missing_any_arm_completion_refuses_before_outcome_inspection(summary, tmp_path, monkeypatch, missing):
    histories, _ = completion_tree(tmp_path, summary)
    (tmp_path / missing).unlink()
    accessed = guard_history_reads(monkeypatch, histories)
    with pytest.raises(ValueError, match="All-arm completion gate held"):
        summary.completion_gate(tmp_path)
    assert accessed == []


@pytest.mark.parametrize("bad_marker,change", [
    ("eval/ovo/unary/report.json", {"completed": False}),
    ("eval/nextqa/marginal/report.json", {"n": 1743}),
    ("train/pair/checkpoint-000256/complete.json", {"update": 255}),
])
def test_invalid_complete_markers_never_open_outcome_histories(summary, tmp_path, monkeypatch, bad_marker, change):
    histories, markers = completion_tree(tmp_path, summary)
    path = tmp_path / bad_marker
    value = json.loads(path.read_text())
    path.write_text(json.dumps({**value, **change}))
    accessed = guard_history_reads(monkeypatch, histories)
    with pytest.raises(ValueError, match="All-arm completion gate held"):
        summary.completion_gate(tmp_path)
    assert set(accessed).issubset(markers)


def test_complete_six_evaluations_and_three_checkpoints_only_open_markers(summary, tmp_path, monkeypatch):
    histories, markers = completion_tree(tmp_path, summary)
    accessed = guard_history_reads(monkeypatch, histories)
    summary.completion_gate(tmp_path)
    assert set(accessed) == markers
    assert len(accessed) == 9
