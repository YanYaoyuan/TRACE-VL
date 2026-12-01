"""Source-only CPU contracts; run on A100 after review, never load a model."""

import math
import struct

import pytest

import independent_final_audit as audit_module
from build_anonymous_bundle import anonymous
from independent_final_audit import (
    EMPTY_SHA,
    LEGACY_F256_RUN,
    METRICS,
    SUBJECTS,
    clustered_statistics,
    loaded_tensor_receipt,
    metric_from_logits,
    numeric_equal,
)


def test_legacy_initial_full_has_no_parameter_groups():
    marker = {"run": LEGACY_F256_RUN, "update": 256, "adapter_sha256": "a" * 64}
    loaded = {"exact_checkpoint_copy": True, "added_parameters": 0,
              "parameter_sha256": "a" * 64, "lora_sha256": "a" * 64,
              "calibration_sha256": EMPTY_SHA}
    loaded_tensor_receipt(loaded, marker)
    with pytest.raises(ValueError, match="live_loaded_tensor"):
        loaded_tensor_receipt({**loaded, "lora_sha256": "b" * 64}, marker)
    with pytest.raises(ValueError, match="missing_groups_not_legacy"):
        loaded_tensor_receipt(loaded, {**marker, "run": "b" * 64})


def test_new_checkpoint_separates_lora_and_calibration_digests():
    marker = {"adapter_sha256": "a" * 64, "parameter_groups": {
        "lora": {"sha256": "b" * 64}, "calibration": {"sha256": "c" * 64}}}
    loaded = {"exact_checkpoint_copy": True, "parameter_sha256": "a" * 64,
              "lora_sha256": "b" * 64, "calibration_sha256": "c" * 64}
    loaded_tensor_receipt(loaded, marker)
    with pytest.raises(ValueError, match="live_loaded_tensor"):
        loaded_tensor_receipt({**loaded, "calibration_sha256": EMPTY_SHA}, marker)


def test_raw_logits_recompute_fp64_nll_and_strict_generation_independently():
    values = [-3.25, 2.125, 1.5]
    z = max(values) + math.log(sum(math.exp(x - max(values)) for x in values))
    log_probs = [x - z for x in values]
    # Saved FP32 NLL is allowed within tolerance; the RETURNED estimator stays FP64.
    saved = struct.unpack("f", struct.pack("f", -log_probs[1]))[0]
    row = {"options": ["one", "two", "three"], "answer": 1}
    unit = {"option_logits": values, "option_log_probs": log_probs,
            "gold_option_nll": saved, "choice": 1, "answer": " B. "}
    actual = metric_from_logits(row, unit, 1e-6, 1e-6)
    assert actual["gold_option_nll"] == -log_probs[1]
    assert actual["gold_option_nll"] != saved
    assert actual["strict_correct"] == actual["choice_correct"] == actual["format_valid"] == 1
    assert metric_from_logits(row, {**unit, "answer": "The answer is B"}, 1e-6, 1e-6)["strict_correct"] == 0
    with pytest.raises(ValueError, match="saved_choice_or_NLL"):
        metric_from_logits(row, {**unit, "gold_option_nll": saved + .01}, 1e-6, 1e-6)


def test_question_weighted_source_bootstrap_and_anonymous_rank_export():
    # Input order intentionally differs from lexicographic source order.
    population = [{"id": "q0", "video": "vB", "source_group": "B"}]
    population += [{"id": f"q{i}", "video": "vA", "source_group": "A"} for i in range(1, 4)]
    metrics = {subject: {row["id"]: {key: 0. for key in METRICS} for row in population}
               for subject in SUBJECTS}
    for row in population:
        metrics["conserved"][row["id"]]["gold_option_nll"] = 1. if row["source_group"] == "B" else -1.
    pairs, sufficient, private = clustered_statistics(population, metrics, samples=4000, seed=23)
    result = pairs["conserved_minus_none"]["nll"]
    assert result["delta_left_minus_right"] == -.5  # Question weighted, not the source mean (0).
    assert result["ci95"] == [-1., 1.]
    assert [item["question_count"] for item in sufficient] == [3, 1]
    assert private["source_labels_in_bootstrap_order"] == ["A", "B"]
    assert private["rows"][0]["source_rank"] == 1
    anonymous({"source_labels": False, "cluster_sufficient_statistics": sufficient})
    with pytest.raises(ValueError, match="forbidden_private_field"):
        anonymous(private)
    with pytest.raises(ValueError, match="forbidden_private_field"):
        anonymous({"option_logits": [0.]})


def test_independent_comparison_checks_both_interval_endpoints():
    actual = {"delta": -.01, "ci95": [-.04, .02]}
    numeric_equal(actual, {**actual, "unit": "extra frozen explanatory field"}, 1e-10)
    with pytest.raises(ValueError, match="numeric_summary_mismatch"):
        numeric_equal(actual, {"delta": -.01, "ci95": [-.04, -.02]}, 1e-10)


def test_incomplete_controller_rejects_before_any_quality_file_is_read(tmp_path, monkeypatch):
    reads = []

    def status_only(path):
        reads.append(path)
        assert path == tmp_path / "status.json", "quality read occurred before completion"
        return {"stage": "train-none"}

    monkeypatch.setattr(audit_module, "read", status_only)
    with pytest.raises(ValueError, match="wait_controller_not_complete"):
        audit_module.metadata_gate(tmp_path, {})
    assert reads == [tmp_path / "status.json"]
