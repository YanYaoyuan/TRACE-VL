"""Fit one fixed training-only branch-utility probe after full feature extraction.

Inputs and feature records are immutable artifacts. This script has no model
calls, does not update on validation data, and refuses partial/smoke cohorts.
The outcome is free-text answer-token CE on a training-pool holdout, not public
benchmark accuracy, verified historical necessity, or an achieved model gain.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

TRAIN_SOURCES = 128
VALIDATION_SOURCES = 32
BRANCH_DIMENSION = 35
RIDGE_LAMBDA = 1.0
UTILITY_CLIP = 5.0
ROUTE_THRESHOLD = 0.05
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 7
ARMS = ("recent", "history", "gate", "entropy", "answer_aware_CE_oracle")
SCOPE = (
    "Training-only free-text answer-token CE utility probe on a frozen "
    "source-separated FineVideo training-pool holdout; not public model gain, "
    "verified visual grounding, historical necessity, or a novel writer claim. "
    "The answer-aware CE oracle uses gold answers and is an upper bound only."
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    def reject_constant(value):
        raise ValueError(f"nonfinite JSON constant: {value}")

    return json.loads(path.read_text(), parse_constant=reject_constant)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_json(path, value):
    encoded = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def expected_question_ids(source):
    if "question_ids" in source:
        identities = source["question_ids"]
    elif "questions" in source:
        identities = [row["id"] if isinstance(row, dict) else row for row in source["questions"]]
    else:
        raise ValueError("each frozen input source must declare question_ids or questions")
    require(isinstance(identities, list) and identities, "nonempty expected source questions required")
    require(all(isinstance(key, str) and key for key in identities), "invalid expected QA identity")
    require(len(identities) == len(set(identities)), "duplicate expected QA identity")
    return set(identities)


def valid_identity(source):
    require(isinstance(source, dict), "source record must be an object")
    for name in ("source_id", "source_group_id", "video_sha256"):
        require(isinstance(source.get(name), str) and source[name], f"invalid source {name}")
    sha = source["video_sha256"]
    require(len(sha) == 64 and all(char in "0123456789abcdef" for char in sha), "invalid video SHA256")
    require(source.get("split") in ("train", "validation"), "invalid gate split")


def branch_vector(branch):
    require(isinstance(branch, dict), "branch features must be an object")
    names, raw = branch.get("feature_names"), branch.get("features")
    require(isinstance(names, list) and len(names) == BRANCH_DIMENSION, "expected 35 named branch features")
    require(all(isinstance(name, str) and name for name in names), "invalid branch feature name")
    require(len(names) == len(set(names)), "duplicate branch feature names")
    require(isinstance(raw, list) and len(raw) == BRANCH_DIMENSION, "expected 35 branch feature values")
    require(all(type(value) in (int, float) and math.isfinite(value) for value in raw), "nonfinite or invalid features")
    ce = branch.get("answer_mean_ce")
    require(type(ce) in (int, float) and math.isfinite(ce) and ce >= 0, "invalid answer-token CE")
    return names, np.asarray(raw, dtype=np.float64), float(ce)


def entropy_index(inputs, names):
    configuration = inputs.get("gate_config", {})
    require(isinstance(configuration, dict), "invalid gate_config")
    configured = configuration.get("entropy_feature")
    if configured is not None:
        require(isinstance(configured, str) and configured in names, "configured entropy feature missing")
        return names.index(configured)
    candidates = [index for index, name in enumerate(names)
                  if name in ("entropy", "mean_entropy", "entropy_mean", "next_token_entropy", "full_vocab_entropy")]
    require(len(candidates) == 1, "declare one entropy feature in gate_config.entropy_feature")
    return candidates[0]


def load_cohort(root):
    input_path = root / "inputs.json"
    input_sha = file_digest(input_path)
    inputs = read(input_path)
    require(file_digest(input_path) == input_sha, "inputs changed while reading")
    require(isinstance(inputs, dict) and isinstance(inputs.get("id"), str), "missing input identity")
    require(inputs["id"] == digest({key: value for key, value in inputs.items() if key != "id"}),
            "input identity does not match immutable input bytes")
    expected = inputs.get("sources")
    require(isinstance(expected, list) and len(expected) == TRAIN_SOURCES + VALIDATION_SOURCES,
            "full 128-train/32-validation source population required; no smoke fitting")
    source_index, group_owners, byte_owners = {}, {}, {}
    global_expected_questions = set()
    for source in expected:
        valid_identity(source)
        key = source["source_id"]
        require(key not in source_index, "duplicate selected source ID")
        require(source["source_group_id"] not in group_owners, "source-group overlap or duplicate")
        require(source["video_sha256"] not in byte_owners, "exact-video-byte overlap or duplicate")
        ids = expected_question_ids(source)
        require(not global_expected_questions.intersection(ids), "QA ID overlaps selected sources")
        global_expected_questions.update(ids)
        source_index[key] = (source, ids)
        group_owners[source["source_group_id"]] = key
        byte_owners[source["video_sha256"]] = key
    counts = {split: sum(source["split"] == split for source in expected)
              for split in ("train", "validation")}
    require(counts == {"train": TRAIN_SOURCES, "validation": VALIDATION_SOURCES}, "frozen split counts differ")
    paths = sorted((root / "features").glob("*.json"))
    require(len(paths) == len(expected), "partial or extra feature files; no scores produced")
    sources, seen, observed_qa, common_names, receipts = [], set(), set(), None, {}
    for path in paths:
        receipt = file_digest(path)
        record = read(path)
        require(file_digest(path) == receipt, "source features changed while reading")
        valid_identity(record)
        require(record.get("complete") is True and record.get("completed", True) is True,
                "source feature extraction incomplete")
        require(record.get("inputs") == inputs["id"], "feature input identity mismatch")
        key = record["source_id"]
        require(key in source_index and key not in seen, "unselected or repeated feature source")
        wanted, wanted_ids = source_index[key]
        for name in ("source_group_id", "video_sha256", "split"):
            require(record[name] == wanted[name], f"feature source mismatch: {name}")
        rows = record.get("questions")
        require(isinstance(rows, list) and rows, "nonempty completed source questions required")
        identities, vectors, recent_ce, history_ce = [], [], [], []
        branch_entropies = []
        for question in rows:
            require(isinstance(question, dict), "QA feature record must be an object")
            qid = question.get("id")
            require(isinstance(qid, str) and qid in wanted_ids and qid not in observed_qa,
                    "unselected or repeated QA feature identity")
            require(question.get("completed", True) is True and question.get("complete", True) is True,
                    "incomplete QA extraction")
            rnames, rvector, rce = branch_vector(question.get("recent"))
            hnames, hvector, hce = branch_vector(question.get("history"))
            require(rnames == hnames, "branch feature-name mismatch")
            if common_names is None:
                common_names = rnames
            require(rnames == common_names, "feature names/order differ across questions")
            eindex = entropy_index(inputs, common_names)
            identities.append(qid)
            vectors.append(np.concatenate((rvector, hvector)))
            recent_ce.append(rce)
            history_ce.append(hce)
            branch_entropies.append((rvector[eindex], hvector[eindex]))
            observed_qa.add(qid)
        require(len(identities) == len(wanted_ids) and set(identities) == wanted_ids, "partial source QA coverage")
        order = np.argsort(np.asarray(identities))
        sources.append({"source_id": key, "source_group_id": record["source_group_id"],
                        "video_sha256": record["video_sha256"], "split": record["split"],
                        "question_ids": [identities[index] for index in order],
                        "features": np.asarray(vectors)[order],
                        "recent_ce": np.asarray(recent_ce)[order],
                        "history_ce": np.asarray(history_ce)[order],
                        "entropy": np.asarray(branch_entropies)[order]})
        receipts[str(path.relative_to(root))] = receipt
        seen.add(key)
    require(seen == set(source_index) and observed_qa == global_expected_questions, "full population coverage mismatch")
    names = [f"{branch}.{name}" for branch in ("recent", "history") for name in common_names]
    require(len(names) == 70 and len(set(names)) == 70, "joined feature dimension differs")
    return inputs, sorted(sources, key=lambda row: row["source_id"]), names, receipts, input_sha


def fit_fixed_ridge(training):
    features = np.concatenate([source["features"] for source in training])
    target = np.concatenate([np.clip(source["recent_ce"] - source["history_ce"], -UTILITY_CLIP, UTILITY_CLIP)
                             for source in training])
    weights = np.concatenate([np.full(len(source["features"]), 1.0 / (len(training) * len(source["features"])))
                              for source in training])
    means = np.sum(features * weights[:, None], axis=0)
    variance = np.sum((features - means) ** 2 * weights[:, None], axis=0)
    scales = np.sqrt(variance)
    scales[scales < 1e-12] = 1.0
    normalized = (features - means) / scales
    intercept = float(np.dot(weights, target))
    matrix = normalized.T @ (weights[:, None] * normalized) + RIDGE_LAMBDA * np.eye(features.shape[1])
    coefficients = np.linalg.solve(matrix, normalized.T @ (weights * (target - intercept)))
    require(np.isfinite(coefficients).all() and np.isfinite(means).all() and np.isfinite(scales).all(),
            "nonfinite ridge parameters")
    return means, scales, coefficients, intercept


def source_scores(source, parameters):
    means, scales, coefficients, intercept = parameters
    predicted = ((source["features"] - means) / scales) @ coefficients + intercept
    choose_history = predicted > ROUTE_THRESHOLD
    entropy_history = source["entropy"][:, 1] < source["entropy"][:, 0]
    recent, history = source["recent_ce"], source["history_ce"]
    arrays = {"recent": recent, "history": history,
              "gate": np.where(choose_history, history, recent),
              "entropy": np.where(entropy_history, history, recent),
              "answer_aware_CE_oracle": np.minimum(recent, history)}
    return {"source_id_sha256": digest(source["source_id"]),
            "source_group_id_sha256": digest(source["source_group_id"]),
            "video_sha256": source["video_sha256"], "questions": len(recent),
            "mean_answer_token_CE": {arm: float(np.mean(arrays[arm])) for arm in ARMS},
            "gate_history_fraction": float(np.mean(choose_history)),
            "entropy_history_fraction": float(np.mean(entropy_history))}


def aggregate(scores, *, intervals):
    values = np.asarray([[source["mean_answer_token_CE"][arm] for arm in ARMS] for source in scores])
    result = {"sources": len(scores), "questions": sum(source["questions"] for source in scores),
              "source_mean_answer_token_CE": {arm: float(values[:, index].mean()) for index, arm in enumerate(ARMS)},
              "source_mean_gate_history_fraction": float(np.mean([source["gate_history_fraction"] for source in scores])),
              "source_mean_entropy_history_fraction": float(np.mean([source["entropy_history_fraction"] for source in scores]))}
    if not intervals:
        return result
    clusters = {}
    for index, source in enumerate(scores):
        clusters.setdefault(source["video_sha256"], []).append(index)
    keys = sorted(clusters)
    groups = [clusters[key] for key in keys]
    sums = np.asarray([values[group].sum(axis=0) for group in groups])
    counts = np.asarray([len(group) for group in groups])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(0, len(groups), size=(BOOTSTRAP_DRAWS, len(groups)))
    draws = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)[:, None]
    result["delta_minus_recent"] = {}
    for index, arm in enumerate(ARMS):
        differences = draws[:, index] - draws[:, 0]
        result["delta_minus_recent"][arm] = {
            "mean": float((values[:, index] - values[:, 0]).mean()),
            "CI95": [float(value) for value in np.percentile(differences, [2.5, 97.5])],
        }
    result["bootstrap"] = {"unit": "exact_video_byte_cluster", "clusters": len(groups),
                           "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                           "estimator": "equal source means of mean question answer-token CE"}
    return result


def run(root):
    inputs, sources, names, receipts, input_sha = load_cohort(root)
    training = [source for source in sources if source["split"] == "train"]
    validation = [source for source in sources if source["split"] == "validation"]
    parameters = fit_fixed_ridge(training)
    means, scales, coefficients, intercept = parameters
    gate = {"inputs": inputs["id"], "inputs_sha256": input_sha,
            "method": "source_weighted_fixed_ridge_branch_utility_v1", "feature_names": names,
            "means": means.tolist(), "scales": scales.tolist(), "coefficients": coefficients.tolist(),
            "intercept": intercept, "threshold": ROUTE_THRESHOLD, "ridge_lambda": RIDGE_LAMBDA,
            "fit_target": "clip(recent_answer_mean_CE-history_answer_mean_CE,-5,+5)",
            "fit_objective": "sum_source(mean_question(squared_error))/128 + lambda*sum(coefficients**2)",
            "intercept_penalized": False, "normalization": "train-only source-balanced population mean/std; constant scale=1",
            "route": "history iff predicted utility > threshold; otherwise exact recent branch",
            "train_sources": len(training), "validation_sources": len(validation),
            "train_source_ids_sha256": digest([source["source_id"] for source in training]),
            "train_question_ids_sha256": digest([source["question_ids"] for source in training]),
            "validation_source_ids_sha256": digest([source["source_id"] for source in validation]),
            "feature_receipts_sha256": digest(receipts), "validation_used_for_parameter_updates": False,
            "hyperparameter_search": False, "model_forwards": 0,
            "architecture": {"weights": "Original4B frozen",
                             "history": "carried pooled Reservoir8+32",
                             "recent": "fresh dense recent2 independent prefix",
                             "matched_compute_claim": False},
            "scope": SCOPE}
    gate["id"] = digest(gate)
    train_scores = [source_scores(source, parameters) for source in training]
    validation_scores = [source_scores(source, parameters) for source in validation]
    result = {"completed": True, "inputs": inputs["id"], "inputs_sha256": input_sha,
              "gate_id": gate["id"], "feature_receipts": receipts, "train": aggregate(train_scores, intervals=False),
              "validation": aggregate(validation_scores, intervals=True),
              "validation_source_scores": validation_scores,
              "validation_used_for_parameter_updates": False, "hyperparameter_search": False,
              "official_overall": None, "scope": SCOPE}
    # Both results are constructed only after the complete immutable cohort has
    # passed all checks. The report records the exact weights-file digest.
    require(file_digest(root / "inputs.json") == input_sha, "inputs changed during fitting")
    require(all(file_digest(root / name) == expected for name, expected in receipts.items()),
            "features changed during fitting")
    atomic_json(root / "gate.json", gate)
    result["gate_sha256"] = file_digest(root / "gate.json")
    atomic_json(root / "report.json", result)
    public = {key: result[key] for key in ("completed", "inputs", "gate_id", "train", "validation", "scope")}
    print(json.dumps(public, sort_keys=True, ensure_ascii=False, allow_nan=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    require(args.root.is_dir(), "existing experiment root required")
    with (args.root / ".fit-gate.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root)


if __name__ == "__main__":
    main()
