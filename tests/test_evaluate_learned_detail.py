"""Bounded stdlib/numpy scoring tests; no model, CUDA, or checkpoint execution."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1]/"scripts/evaluate_learned_detail.py"
SPEC = importlib.util.spec_from_file_location("learned_detail_evaluation_test", SCRIPT)
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=True))


@pytest.fixture
def complete(tmp_path):
    root, baseline = tmp_path/"learned", tmp_path/"baseline"
    ids = [f"question-{i:04d}" for i in range(512)]
    original = {"schema": "trace-detail-budget-screen-v1", "expected_ids": ids,
        "config_sha256": "b"*64, "checkpoint_sha256": "c"*64}
    original["id"] = E.digest(original)
    write(baseline/"run.json", original)
    write(baseline/"report.json", {"complete": True, "run": original["id"]})
    refs = {arm: {"writer_run": arm+"-run", "writer_arm": arm,
        "parameter_sha256": ("1" if arm == "mean" else "2")*64,
        "complete_sha256": ("3" if arm == "mean" else "4")*64,
        "label_manifest_sha256": "5"*64} for arm in E.LEARNED}
    run = {"schema": "trace-learned-detail-evaluation-run-v1", "expected_ids": ids,
        "arms": list(E.ARMS), "learned_public_policy": "learned_utility", "seed": 17,
        "config_sha256": "a"*64, "checkpoint_sha256": "c"*64, "writers": refs,
        "baseline_root": str(baseline), "baseline_run": original,
        "baseline_run_sha256": E.sha(baseline/"run.json"),
        "baseline_report_sha256": E.sha(baseline/"report.json"),
        "reader_trainable": False, "full_history_FA": True, "recent_dense_steps": 2,
        "source_group_by_id": {q: "large-source" if i < 511 else "small-source" for i, q in enumerate(ids)},
        "gold_by_id": {q: 0 for q in ids}, "options_count_by_id": {q: 2 for q in ids},
        "observation_id_by_id": {q: E.digest([q, "observation"]) for q in ids}}
    units, grid_hashes = {}, {}
    for i, qid in enumerate(ids):
        units[qid] = {}
        for arm in E.ARMS:
            correct = arm == "upper_tail" or arm == "mean" and i < 511
            nll = 2. if arm == "grid4" else (1. if i < 511 else 3.) if arm == "mean" else .5
            unit = {"run": original["id"] if arm == "grid4" else "pending", "id": qid,
                "source_group": run["source_group_by_id"][qid], "policy": "grid4" if arm == "grid4" else "learned_utility",
                "seed": 17, "gold": 0, "options_count": 2, "raw_response": " A\n" if correct else "B",
                "raw_prediction": 0 if correct else 1, "raw_accuracy": correct, "parser_valid": True,
                "option_normalized_gold_nll": nll, "teacher_answer_eos_nll": nll+.25,
                "observation_id": run["observation_id_by_id"][qid],
                "config_sha256": original["config_sha256"] if arm == "grid4" else run["config_sha256"],
                "checkpoint_sha256": run["checkpoint_sha256"],
                "prefix_audit": {"visual_tokens_total": 528, "visual_tokens_per_step": [16, 256, 256],
                    "recent_dense_steps": 2, "full_FA": True, "native_MRoPE_preserved": True,
                    "observed_frame_times": [[0., 1.], [2., 3.], [4., 5.]], "actual_query_time": 5.,
                    "detail_selection": {}},
                "timing": {name: 1. for name in E.TIMING}}
            if arm != "grid4":
                unit["writer_arm"] = arm
                unit["writer_identity"] = refs[arm]
                unit["prefix_audit"]["detail_selection"] = {"policy": "learned_utility",
                    "writer_parameter_sha256": refs[arm]["parameter_sha256"], "writer_checkpoint_verified": True,
                    "writer_frozen_external_component": True, "writer_registered_for_QA_training": False,
                    "writer_checkpoint": {k: refs[arm][k] for k in ("writer_run", "writer_arm", "parameter_sha256", "label_manifest_sha256")}}
            units[qid][arm] = unit
            if arm == "grid4":
                path = E.baseline_path(run, qid)
                write(path, unit)
                grid_hashes[path.name] = E.sha(path)
    run["baseline_grid4_units_sha256"] = E.digest(grid_hashes)
    run["id"] = E.digest(run)
    for qid in ids:
        for arm in E.LEARNED:
            units[qid][arm]["run"] = run["id"]
            write(E.path_for(root, qid, arm), units[qid][arm])
    write(root/"run.json", run)
    return root, run, units


def test_complete_source_weighted_report_and_distinct_arm_names(complete):
    root, run, _ = complete
    report = E.score(root)
    assert report["complete"] and report["coverage"]["total_units"] == 1536
    means = report["overall"]["arm_source_means"]
    assert means["mean"]["raw_accuracy"] == 50.
    assert means["mean"]["option_normalized_gold_nll"] == 2.
    contrast = report["overall"]["higher_is_better_contrasts"]
    assert set(contrast) == set(E.CONTRASTS)
    assert contrast["mean_minus_grid4"]["option_normalized_gold_nll"]["estimate"] == 0.
    assert contrast["upper_tail_minus_grid4"]["option_normalized_gold_nll"]["estimate"] == 1.5
    assert contrast["upper_tail_minus_mean"]["raw_accuracy"]["estimate"] == 50.
    assert report["provenance"]["baseline_recomputed"] is False
    assert report == E.score(root)
    assert report["resources"]["arms"]["mean"]["timing"]["cell_seconds"]["sum_over_actual_units"] == 512.


def test_complete_only_gate_precedes_any_prediction_value_read(complete, monkeypatch):
    root, run, _ = complete
    E.path_for(root, run["expected_ids"][-1], "upper_tail").unlink()
    E.path_for(root, run["expected_ids"][0], "mean").write_text("deliberately invalid JSON")
    original = E.read
    seen = []
    def guarded(path):
        seen.append(str(path))
        return original(path)
    monkeypatch.setattr(E, "read", guarded)
    with pytest.raises(ValueError, match="all_three_complete512"):
        E.score(root)
    assert seen == [str(root/"run.json")]


@pytest.mark.parametrize("response,expected", [(" A\n", 0), ("a", None), ("Answer: A", None),
    ("A because", None), ("C", None), ("", None)])
def test_strict_raw_parser(response, expected):
    assert E.raw_letter(response, 2) == expected


@pytest.mark.parametrize("change,error", [
    (lambda v: v.update(raw_response="Answer: A"), "strict_raw_greedy_parser"),
    (lambda v: v.update(option_normalized_gold_nll=float("nan")), "nonfinite_learned_unit"),
    (lambda v: v.update(writer_arm="upper_tail"), "actual_learned_writer_arm_or_weights_changed"),
    (lambda v: v["writer_identity"].update(parameter_sha256="f"*64), "actual_learned_writer_arm_or_weights_changed"),
    (lambda v: v.update(observation_id="different"), "learned_unit_identity_changed"),
    (lambda v: v["prefix_audit"]["detail_selection"].update(policy="residual"), "prefix_must_use"),
    (lambda v: v["prefix_audit"].update(full_FA=False), "actual_full_FA"),
])
def test_invalid_unit_cannot_be_scored(complete, change, error):
    root, run, units = complete
    qid = run["expected_ids"][0]
    unit = copy.deepcopy(units[qid]["mean"])
    change(unit)
    write(E.path_for(root, qid, "mean"), unit)
    with pytest.raises(ValueError, match=error):
        E.score(root)


@pytest.mark.parametrize("field,new", [("actual_query_time", 6.),
    ("observed_frame_times", [[0., 1.], [2., 3.], [4., 5.1]])])
def test_same_budget_cannot_hide_different_observed_prefix(complete, field, new):
    root, run, units = complete
    qid = run["expected_ids"][0]
    unit = copy.deepcopy(units[qid]["mean"])
    unit["prefix_audit"][field] = new
    write(E.path_for(root, qid, "mean"), unit)
    with pytest.raises(ValueError, match="paired_actual_prefix_or_budget_changed"):
        E.score(root)


def test_mutated_baseline_cannot_be_reused(complete):
    root, run, units = complete
    qid = run["expected_ids"][0]
    unit = copy.deepcopy(units[qid]["grid4"])
    unit["option_normalized_gold_nll"] = .25
    write(E.baseline_path(run, qid), unit)
    with pytest.raises(ValueError, match="baseline_grid4_units_changed"):
        E.score(root)


def test_swapping_writer_arm_directories_is_not_a_cache_hit(complete):
    root, run, units = complete
    qid = run["expected_ids"][0]
    write(E.path_for(root, qid, "mean"), units[qid]["upper_tail"])
    with pytest.raises(ValueError, match="actual_learned_writer_arm_or_weights_changed"):
        E.score(root)


def test_joint_bootstrap_has_expected_constant_effect_and_sign():
    rows = []
    for i in range(8):
        values = {arm: {"option_normalized_gold_nll": 3.-j*.5,
            "teacher_answer_eos_nll": 5.-j*.25, "raw_accuracy": j > 0, "parser_valid": True}
            for j, arm in enumerate(E.ARMS)}
        rows.append({"id": str(i), "source_group": str(i), "units": values})
    result = E.paired_statistics(rows)
    for metric, effect in (("option_normalized_gold_nll", .5), ("teacher_answer_eos_nll", .25)):
        row = result["higher_is_better_contrasts"]["mean_minus_grid4"][metric]
        assert row["estimate"] == effect
        assert row["source_paired95_interval"] == [effect, effect]
        assert row["direction"] == "positive"
    assert result["bootstrap"]["shared_source_draws_all_arms_and_metrics"] is True
    assert result["bootstrap"]["replicates"] == 4000
    assert result["bootstrap"]["seed"] == 23


def test_extra_unit_is_not_silently_dropped(complete):
    root, _, _ = complete
    write(root/"private/questions/mean/unexpected.json", {})
    with pytest.raises(ValueError, match="all_three_complete512"):
        E.score(root)


def test_atomic_immutable_resume(tmp_path):
    path = tmp_path/"nested/value.json"
    E.atomic(path, {"a": 1}, immutable=True)
    E.atomic(path, {"a": 1}, immutable=True)
    with pytest.raises(ValueError, match="immutable_learned_detail_artifact_changed"):
        E.atomic(path, {"a": 2}, immutable=True)
