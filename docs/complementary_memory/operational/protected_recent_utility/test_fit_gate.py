"""Meaningful CPU fixtures for the fixed gate; execute on A100/CI only."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("protected_recent_fit_gate", Path(__file__).with_name("fit_gate.py"))
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def test_source_weighting_is_not_question_weighting():
    sources = [
        {"features": np.zeros((1, 70)), "recent_ce": np.array([2.0]), "history_ce": np.array([1.0])},
        {"features": np.ones((3, 70)), "recent_ce": np.ones(3), "history_ce": np.full(3, 2.0)},
    ]
    actual = gate.fit_fixed_ridge(sources)
    np.testing.assert_allclose(actual[0], 0.5)
    np.testing.assert_allclose(actual[1], 0.5)
    assert actual[3] == pytest.approx(0.0, abs=1e-12)
    repeated = [{key: np.repeat(value, 7, axis=0) for key, value in sources[0].items()}, sources[1]]
    alternative = gate.fit_fixed_ridge(repeated)
    for expected, observed in zip(actual, alternative, strict=True):
        np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)


def make_inputs():
    sources = [{"source_id": f"s{index:03}", "source_group_id": f"g{index:03}",
                "video_sha256": f"{index:064x}", "split": "train" if index < 128 else "validation",
                "question_ids": [f"q{index:03}"]} for index in range(160)]
    value = {"sources": sources, "gate_config": {"entropy_feature": "entropy"}}
    value["id"] = gate.digest(value)
    return value


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


@pytest.mark.parametrize("field", ["source_group_id", "video_sha256"])
def test_train_validation_overlap_rejected_before_fitting(tmp_path, field):
    inputs = make_inputs()
    inputs["sources"][-1][field] = inputs["sources"][0][field]
    inputs.pop("id")
    inputs["id"] = gate.digest(inputs)
    save(tmp_path / "inputs.json", inputs)
    with pytest.raises(ValueError, match="overlap"):
        gate.run(tmp_path)
    assert not (tmp_path / "gate.json").exists()
    assert not (tmp_path / "report.json").exists()


def make_features(root, inputs):
    (root / "features").mkdir()
    names = [f"sketch_{index}" for index in range(32)] + ["entropy", "top_probability", "margin"]
    for index, source in enumerate(inputs["sources"]):
        base = np.sin(np.arange(35, dtype=float) + index / 7.0).tolist()
        recent = {"features": base, "feature_names": names, "answer_mean_ce": 1.5 + (index % 5) / 10.0}
        history = {"features": [-value for value in base], "feature_names": names,
                   "answer_mean_ce": 1.25 + (index % 3) / 10.0}
        record = {key: value for key, value in source.items() if key != "question_ids"}
        record.update(inputs=inputs["id"], complete=True,
                      questions=[{"id": source["question_ids"][0], "recent": recent, "history": history}])
        save(root / "features" / f"{index:03}.json", record)


def test_validation_labels_and_features_cannot_update_parameters(tmp_path, capsys):
    inputs = make_inputs()
    save(tmp_path / "inputs.json", inputs)
    make_features(tmp_path, inputs)
    first_report = gate.run(tmp_path)
    first = gate.read(tmp_path / "gate.json")
    for index in range(128, 160):
        path = tmp_path / "features" / f"{index:03}.json"
        record = gate.read(path)
        question = record["questions"][0]
        question["recent"]["features"] = [value + 100.0 for value in question["recent"]["features"]]
        question["recent"]["answer_mean_ce"] += 10.0
        question["history"]["answer_mean_ce"] += 15.0
        save(path, record)
    second_report = gate.run(tmp_path)
    second = gate.read(tmp_path / "gate.json")
    for key in ("means", "scales", "coefficients", "intercept", "threshold", "ridge_lambda"):
        assert first[key] == second[key]
    assert first_report["validation"] != second_report["validation"]
    assert second_report["completed"] is True
    assert second_report["validation"]["bootstrap"]["clusters"] == 32
    assert second_report["gate_sha256"] == gate.file_digest(tmp_path / "gate.json")
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_partial_feature_cohort_produces_no_parameters_or_scores(tmp_path):
    inputs = make_inputs()
    save(tmp_path / "inputs.json", inputs)
    make_features(tmp_path, inputs)
    (tmp_path / "features" / "159.json").unlink()
    with pytest.raises(ValueError, match="partial"):
        gate.run(tmp_path)
    assert not (tmp_path / "gate.json").exists()
    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("complete", [False, None])
def test_source_requires_explicit_atomic_completion(tmp_path, complete):
    inputs = make_inputs()
    save(tmp_path / "inputs.json", inputs)
    make_features(tmp_path, inputs)
    path = tmp_path / "features" / "159.json"
    record = gate.read(path)
    if complete is None:
        record.pop("complete")
    else:
        record["complete"] = complete
    save(path, record)
    with pytest.raises(ValueError, match="incomplete"):
        gate.run(tmp_path)
    assert not (tmp_path / "gate.json").exists()
    assert not (tmp_path / "report.json").exists()
