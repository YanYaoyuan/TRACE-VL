"""CPU contracts for the separately frozen native-path control summarizer.

TRACE_NATIVE_SUMMARY_PATH selects the A100 run-root artifact. The fallback
selects the repository report script for CI. No model/checkpoint is loaded.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def summary():
    fallback = Path(__file__).resolve().parents[1] / "reports/native-path-20261201/summarize.py"
    path = Path(os.environ.get("TRACE_NATIVE_SUMMARY_PATH", str(fallback))).resolve()
    if not path.is_file():
        pytest.fail(f"native-path summarizer is missing: {path}")
    spec = importlib.util.spec_from_file_location("_native_path_summary_contract_target", path)
    if spec is None or spec.loader is None:
        pytest.fail(f"cannot load native-path summarizer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metric(nll, strict=0, choice=0):
    return {"nll": nll, "strict": strict, "choice": choice, "format": 1}


def uneven_rows():
    rows = [{"id": "a-x", "source_group": "a", "video": "a.mp4", "task": "x"},
            {"id": "a-y", "source_group": "a", "video": "a.mp4", "task": "y"},
            {"id": "b-x", "source_group": "b", "video": "b.mp4", "task": "x"}]
    rows += [{"id": f"b-y-{i}", "source_group": "b", "video": "b.mp4", "task": "y"}
             for i in range(7)]
    return rows


def test_question_weight_task_macro_and_source_bootstrap_are_distinct(summary):
    rows = uneven_rows()
    alternative = {row["id"]: metric(.5) for row in rows}
    reference = {row["id"]: metric(1.5 if row["task"] == "x" else .5) for row in rows}
    ordinary = summary.paired(rows, alternative, reference)
    macro = summary.paired(rows, alternative, reference, macro=True)
    key = "nll_gain_reference_minus_alternative"
    # Two improved QAs out of ten => .2, rather than the equal-video mean .3125.
    # Equal task weights give (1+0)/2. Whole-source resampling cannot yield zero.
    assert ordinary[key]["estimate"] == pytest.approx(.2)
    assert ordinary[key]["estimate"] != pytest.approx(.3125)
    assert ordinary[key]["ci95"] == pytest.approx([.125, .5])
    assert macro[key]["estimate"] == pytest.approx(.5)
    assert ordinary["questions"] == macro["questions"] == 10
    assert ordinary["source_clusters"] == macro["source_clusters"] == 2
    assert ordinary["bootstrap_draws"] == macro["bootstrap_draws"] == 4000
    assert ordinary["defined_draws"] == macro["defined_draws"] == 4000
    assert ordinary["seed"] == macro["seed"] == 23


@pytest.mark.parametrize("macro", [False, True])
def test_identical_subjects_have_zero_point_estimates_and_intervals(summary, macro):
    rows = uneven_rows()
    values = {row["id"]: metric(.2 + i / 20, i % 2, (i + 1) % 2) for i, row in enumerate(rows)}
    result = summary.paired(rows, values, values, macro=macro)
    for key in ("nll_gain_reference_minus_alternative", "strict_gain_pp", "choice_gain_pp"):
        assert result[key]["estimate"] == 0
        assert result[key]["ci95"] == [0., 0.]


def test_training_and_history_estimands_keep_signs_without_requiring_both_positive(summary):
    rows = uneven_rows()
    initial = {row["id"]: metric(.9, 0, 0) for row in rows}
    recent = {row["id"]: metric(.6, 1, 1) for row in rows}
    full = {row["id"]: metric(.8, 0, 1) for row in rows}
    training = summary.paired(rows, recent, initial)
    history = summary.paired(rows, full, recent)
    # Positive training gain is initial−R NLL; negative history gain is R−F.
    # A constant per-QA difference must stay constant under source resampling.
    expected = ((training, .3, 100., 100.), (history, -.2, -100., 0.))
    for result, nll, strict, choice in expected:
        for key, value in (("nll_gain_reference_minus_alternative", nll),
                           ("strict_gain_pp", strict), ("choice_gain_pp", choice)):
            assert result[key]["estimate"] == pytest.approx(value)
            assert result[key]["ci95"] == pytest.approx([value, value])


def completion_tree(root, summary):
    cfg = {"evaluation": {"nextqa": {"questions": 1744}, "ovo": {"questions": 674}}}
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
        path.write_text(json.dumps({"update": 256, "files": {"training.pt": "completion-marker-only"}}))
        markers.add(path)
    for dataset, info in cfg["evaluation"].items():
        for subject in summary.SUBJECTS:
            folder = root / "eval" / dataset / subject
            folder.mkdir(parents=True)
            for name in ("run.json", "predictions.jsonl"):
                path = folder / name
                path.write_text("OUTCOME HISTORY MUST NOT BE READ BY COMPLETION GATE")
                histories.add(path)
            path = folder / "report.json"
            path.write_text(json.dumps({"completed": True, "n": info["questions"], "scores": "uninspected"}))
            markers.add(path)
    return cfg, histories, markers


def guard_reads(monkeypatch, histories):
    original = Path.read_text
    accessed = []

    def guarded(path, *args, **kwargs):
        if path in histories:
            pytest.fail(f"native completion gate inspected outcomes: {path}")
        accessed.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded)
    return accessed


@pytest.mark.parametrize("missing", ["train/recent/checkpoint-000256/complete.json",
                                     "eval/ovo/full/report.json"])
def test_missing_one_of_two_checkpoints_or_six_evaluations_blocks_before_outcomes(summary, tmp_path, monkeypatch, missing):
    cfg, histories, _ = completion_tree(tmp_path, summary)
    (tmp_path / missing).unlink()
    accessed = guard_reads(monkeypatch, histories)
    with pytest.raises(ValueError, match="Complete native-path comparison held"):
        summary.gate(tmp_path, cfg)
    assert accessed == []


@pytest.mark.parametrize("bad_marker,change,message", [
    ("train/full/checkpoint-000256/complete.json", {"update": 128}, "native checkpoint incomplete"),
    ("eval/ovo/recent/report.json", {"completed": False}, "native complete-cohort marker differs"),
])
def test_invalid_complete_markers_do_not_open_quality_histories(summary, tmp_path, monkeypatch, bad_marker, change, message):
    cfg, histories, markers = completion_tree(tmp_path, summary)
    path = tmp_path / bad_marker
    value = json.loads(path.read_text())
    path.write_text(json.dumps({**value, **change}))
    accessed = guard_reads(monkeypatch, histories)
    with pytest.raises(ValueError, match=message):
        summary.gate(tmp_path, cfg)
    assert set(accessed).issubset(markers)


def test_all_two_checkpoint_and_six_evaluation_markers_admit_without_reading_outcomes(summary, tmp_path, monkeypatch):
    cfg, histories, markers = completion_tree(tmp_path, summary)
    accessed = guard_reads(monkeypatch, histories)
    summary.gate(tmp_path, cfg)
    assert set(accessed) == markers
    assert len(accessed) == 8
