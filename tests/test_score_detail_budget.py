import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/score_detail_budget.py"
SPEC = importlib.util.spec_from_file_location("score_detail_budget", SCRIPT)
SCORER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORER)


def unit_path(root, policy, seed, qid):
    import hashlib

    return root / "private/questions" / policy / f"seed{seed}" / (hashlib.sha256(qid.encode()).hexdigest() + ".json")


@pytest.fixture
def complete_root(tmp_path):
    ids = [f"q{i:03d}" for i in range(512)]
    run = {"expected_ids": ids, "policies": list(SCORER.POLICIES), "random_seeds": list(SCORER.RANDOM_SEEDS),
           "config_sha256": "a" * 64, "checkpoint_sha256": "b" * 64,
           "source_group_by_id": {qid: "many" if i < 511 else "one" for i, qid in enumerate(ids)},
           "gold_by_id": {qid: 0 for qid in ids}, "options_count_by_id": {qid: 2 for qid in ids},
           "observation_id_by_id": {qid: "observation-" + qid for qid in ids}}
    run["id"] = SCORER.digest(run)
    (tmp_path / "run.json").write_text(json.dumps(run))
    for qid in ids:
        source = run["source_group_by_id"][qid]
        for policy in SCORER.POLICIES:
            for seed in SCORER.seeds(policy):
                if policy == "grid4":
                    response, nll = ("A", 2.) if source == "many" else ("B", 10.)
                elif policy == "residual":
                    response, nll = ("B", 1.) if source == "many" else ("A", 7.)
                else:
                    response = {17: "A", 23: "B", 41: "A because I think so"}[seed]
                    nll = {17: 3., 23: 6., 41: 9.}[seed] + (source == "one")
                prediction = SCORER.raw_letter(response, 2)
                unit = {"run": run["id"], "id": qid, "source_group": source, "policy": policy, "seed": seed,
                        "gold": 0, "options_count": 2, "raw_response": response, "raw_prediction": prediction,
                        "raw_accuracy": prediction == 0, "parser_valid": prediction is not None,
                        "option_normalized_gold_nll": nll, "teacher_answer_eos_nll": .01,
                        "observation_id": run["observation_id_by_id"][qid],
                        "config_sha256": run["config_sha256"], "checkpoint_sha256": run["checkpoint_sha256"],
                        "prefix_audit": {"visual_tokens_total": 80, "visual_tokens_per_step": [16, 64]},
                        "timing": {"raw_greedy_seconds": .1, "teacher_answer_eos_seconds": .2,
                                   "cell_seconds": 1., "peak_allocated_GiB": 2., "peak_reserved_GiB": 3.}}
                path = unit_path(tmp_path, policy, seed, qid)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(unit))
    return tmp_path, run


def change_unit(root, policy, seed, qid, change):
    path = unit_path(root, policy, seed, qid)
    unit = json.loads(path.read_text())
    change(unit)
    path.write_text(json.dumps(unit))


def test_complete_score_averages_seed_then_question_then_equal_sources(complete_root):
    root, _ = complete_root
    result = SCORER.score(root)
    means = result["overall"]["policy_source_means"]
    assert result["coverage"]["total_units"] == 2560
    assert result["overall"]["source_groups"] == 2
    assert means["grid4"]["option_normalized_gold_nll"] == 6.
    assert means["residual"]["option_normalized_gold_nll"] == 4.
    assert means["random"]["option_normalized_gold_nll"] == 6.5
    #511 questions in one source do not outweigh the single-question source.
    assert means["grid4"]["raw_accuracy"] == means["residual"]["raw_accuracy"] == 50.
    assert means["random"]["raw_accuracy"] == pytest.approx(100 / 3)
    assert means["random"]["parser_valid"] == pytest.approx(200 / 3)
    assert means["residual"]["teacher_answer_eos_nll"] == pytest.approx(.01)
    contrasts = result["overall"]["higher_is_better_contrasts"]
    nll = contrasts["residual_minus_grid4"]["option_normalized_gold_nll"]
    assert nll["estimate"] == 2. and nll["source_paired95_interval"] == [1., 3.]
    assert nll["direction"] == "positive"
    assert contrasts["random_minus_grid4"]["option_normalized_gold_nll"]["estimate"] == -.5
    assert contrasts["residual_minus_random"]["option_normalized_gold_nll"]["estimate"] == 2.5
    raw = contrasts["residual_minus_grid4"]["raw_accuracy"]
    assert raw["estimate"] == 0. and raw["source_paired95_interval"] == [-100., 100.]
    resources = result["resources"]["policies"]
    assert resources["grid4"]["timing"]["cell_seconds"]["sum_over_actual_units"] == 512
    assert resources["random"]["timing"]["cell_seconds"]["sum_over_actual_units"] == 1536
    assert SCORER.score(root) == result


def test_incomplete_population_is_refused_before_any_prediction_read(complete_root):
    root, run = complete_root
    unit_path(root, "random", 41, run["expected_ids"][-1]).unlink()
    unit_path(root, "grid4", 17, run["expected_ids"][0]).write_text("not JSON: must not be read")
    with pytest.raises(ValueError, match="all_five_complete512"):
        SCORER.score(root)


@pytest.mark.parametrize("response,count,prediction", [(" A\n", 2, 0), ("B", 2, 1), ("E", 5, 4),
    ("A.", 2, None), ("a", 2, None), ("Answer: A", 2, None), ("C", 2, None), ("", 2, None)])
def test_strict_raw_parser_does_not_extract_letters_or_use_option_argmax(response, count, prediction):
    assert SCORER.raw_letter(response, count) == prediction


@pytest.mark.parametrize("field,value,error", [
    ("observation_id", "different-observation", "unit_identity"),
    ("config_sha256", "c" * 64, "unit_identity"),
    ("checkpoint_sha256", "c" * 64, "unit_identity"),
    ("option_normalized_gold_nll", float("nan"), "nonfinite"),
    ("teacher_answer_eos_nll", -1., "finite_nonnegative"),
    ("raw_prediction", True, "strict_raw_parser"),
    ("raw_accuracy", False, "strict_raw_parser"),
])
def test_score_rejects_identity_nonfinite_and_raw_accuracy_corruption(complete_root, field, value, error):
    root, run = complete_root
    change_unit(root, "grid4", 17, run["expected_ids"][0], lambda unit: unit.update({field: value}))
    with pytest.raises(ValueError, match=error):
        SCORER.score(root)


def test_budget_mismatch_cannot_pass_as_matched_control(complete_root):
    root, run = complete_root
    change_unit(root, "residual", 17, run["expected_ids"][0],
                lambda u: u.update(prefix_audit={"visual_tokens_total": 81, "visual_tokens_per_step": [17, 64]}))
    with pytest.raises(ValueError, match="matched_visual_token_budget"):
        SCORER.score(root)


def test_run_mutation_or_new_random_seed_population_is_refused(complete_root):
    root, _ = complete_root
    run = json.loads((root / "run.json").read_text())
    run["random_seeds"] = [17, 23, 41, 43]
    (root / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="canonical_frozen_run"):
        SCORER.score(root)


def test_missing_or_nonfinite_timing_is_not_silently_ignored(complete_root):
    root, run = complete_root
    change_unit(root, "random", 23, run["expected_ids"][0],
                lambda u: u["timing"].update(cell_seconds=float("inf")))
    with pytest.raises(ValueError, match="nonfinite"):
        SCORER.score(root)
