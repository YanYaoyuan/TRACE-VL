"""CPU contracts for final-only coverage and paired NLL interpretation."""

import hashlib
import json

import pytest
from summarize import paired_metric, primary_decision, require_complete_populations


def test_source_cluster_nll_is_question_weighted_and_negative_means_improvement():
    rows = [{"id": str(index), "video": "synthetic", "source_group": "A" if index < 3 else "B"} for index in range(4)]
    right = {row["id"]: {"gold_option_nll": 1.} for row in rows}
    left = {row["id"]: {"gold_option_nll": .9 if index < 3 else 1.9} for index, row in enumerate(rows)}
    value = paired_metric(rows, left, right, "gold_option_nll")
    assert value["source_clusters"] == 2 and value["n"] == 4
    assert value["delta_left_minus_right"] == pytest.approx(.15)
    assert value["ci95"] == pytest.approx([-.1, .9])
    improved = {row["id"]: {"gold_option_nll": .5} for row in rows}
    assert paired_metric(rows, improved, right, "gold_option_nll")["ci95"][1] < 0


def test_both_controls_must_pass_and_one_cluster_has_no_claimed_interval():
    comparisons = {"conserved_minus_none": {"ci95": [-.2, -.1]},
                   "conserved_minus_unnormalized": {"ci95": [-.1, .01]}}
    assert not primary_decision(comparisons)["passed"]
    comparisons["conserved_minus_unnormalized"]["ci95"] = [-.1, -.01]
    assert primary_decision(comparisons)["passed"]
    rows = [{"id": "synthetic", "video": "A"}]
    assert paired_metric(rows, {"synthetic": {"m": 0}}, {"synthetic": {"m": 1}}, "m")["ci95"] is None


def test_one_missing_unit_holds_all_quality_reporting(tmp_path):
    subjects = ("initial_full", "none", "unnormalized", "conserved")
    marker = {"complete": True, "all_three_checkpoints_complete": True, "populations": {}}
    cfg = {"evaluation": {"datasets": {"nextqa": {"questions": 2}, "ovo": {"questions": 2}}}}
    for arm in subjects[1:]:
        folder = tmp_path / "train" / arm / "checkpoint-000256"
        folder.mkdir(parents=True)
        (folder / "complete.json").write_text(json.dumps({"update": 256, "files": {"synthetic": "hash"}}))
    missing = None
    for dataset in ("nextqa", "ovo"):
        for subject in subjects:
            folder = tmp_path / "eval" / dataset / subject
            (folder / "questions").mkdir(parents=True)
            (folder / "run.json").write_text(json.dumps({"ids": ["synthetic-a", "synthetic-b"]}))
            for qid in ("synthetic-a", "synthetic-b"):
                path = folder / "questions" / (hashlib.sha256(qid.encode()).hexdigest() + ".json")
                path.write_text("{}")
                missing = path
            marker["populations"][dataset + "/" + subject] = {
                "run_sha256": hashlib.sha256((folder / "run.json").read_bytes()).hexdigest(),
                "question_count": 2, "expected_count": 2}
    (tmp_path / "all-eight-inference-complete.json").write_text(json.dumps(marker))
    require_complete_populations(tmp_path, cfg)
    missing.unlink()
    with pytest.raises(RuntimeError, match="incomplete"):
        require_complete_populations(tmp_path, cfg)
