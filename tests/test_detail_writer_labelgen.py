"""Bounded metadata selection and interrupted-publication tests; no QA model."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PATH = Path(__file__).resolve().parents[1] / "scripts/generate_detail_writer_labels.py"
SPEC = importlib.util.spec_from_file_location("detail_writer_labelgen_tested", PATH)
labels = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(labels)


def population(tmp_path, sizes=(2, 3, 2, 4)):
    rows, media = [], {}
    for source, count in enumerate(sizes):
        video = str((tmp_path / ("video-%d.mp4" % source)).resolve())
        source_sha = ("%064x" % (source + 1))
        media[video] = {"sha256": source_sha,
                        "metadata": {"frames": [{"best_effort_timestamp_time": str(i)} for i in range(12)]}}
        for q in range(count):
            rows.append({"id": "s%d-q%d" % (source, q), "video": video,
                         "media_sha256": source_sha, "split": "train", "protocol": "offline",
                         "observation": {"start": 0, "end": "video_end"},
                         "question": "question %d" % q, "answer": "answer %d" % q})
    return rows, media


def test_selection_is_order_and_question_answer_independent(tmp_path):
    rows, media = population(tmp_path)
    expected, counts = labels.choose_groups(rows, media, set(), count=3)
    changed = copy.deepcopy(list(reversed(rows)))
    for row in changed:
        row["question"], row["answer"] = "unrelated text", "changed gold"
    actual, actual_counts = labels.choose_groups(changed, media, set(), count=3)
    assert actual == expected and actual_counts == counts
    assert counts["eligible_exact_groups"] == 3
    assert sorted(len(group["question_ids"]) for group in actual) == [2, 2, 3]
    assert not any("s3-" in qid for group in actual for qid in group["question_ids"])


def test_all_natural_questions_kept_without_truncation(tmp_path):
    rows, media = population(tmp_path, sizes=(3,))
    selected, _ = labels.choose_groups(rows, media, set(), count=1)
    assert selected[0]["question_ids"] == ["s0-q0", "s0-q1", "s0-q2"]
    with pytest.raises(ValueError, match="insufficient_natural"):
        labels.choose_groups(rows[:1], media, set(), count=1)


def test_source_disjointness_and_saved_hash_are_hard_gates(tmp_path):
    rows, media = population(tmp_path, sizes=(2,))
    source_sha = rows[0]["media_sha256"]
    with pytest.raises(ValueError, match="raw_source_bytes_overlap"):
        labels.choose_groups(rows, media, {source_sha}, count=1)
    rows[0]["media_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="TRAIN_row_media_SHA_changed"):
        labels.choose_groups(rows, media, set(), count=1)


def test_saved_cutoff_changes_observation_group_not_question(tmp_path):
    rows, media = population(tmp_path, sizes=(2,))
    baseline, _ = labels.metadata_observation(rows[0], media)
    changed = copy.deepcopy(rows[0]); changed["query_time"] = 8.
    shortened, steps = labels.metadata_observation(changed, media)
    assert baseline["cutoff_seconds"] == 11 and shortened["cutoff_seconds"] == 8
    assert labels.digest(baseline) != labels.digest(shortened) and steps == 4


def test_actual_native_observation_covers_whole_prefix_and_is_causal():
    steps = [SimpleNamespace(grid=(5, 7), frame_times=(2. * i, 2. * i + 1)) for i in range(4)]
    record = {"query_time": 7., "native_layout": SimpleNamespace(audit={
        "video_sha256": "a" * 64, "frame_indices": list(range(8))})}
    result = labels.actual_observation(steps, record, "b" * 64)
    assert result["grids"] == [[5, 7]] * 4 and result["frame_times"] == list(range(8))
    assert result["pixels"] == 65536 and result["sampling_policy"] == labels.POLICY
    record["query_time"] = 6.
    with pytest.raises(ValueError, match="causal_binding_invalid"):
        labels.actual_observation(steps, record, "b" * 64)


def complete_group():
    return {"complete": True, "split": "train", "exact_observation_id": "a" * 64,
            "observation": {"source_sha256": "b" * 64}, "question_ids": ["q1", "q2"],
            "label_step_indices": [0, 1],
            "steps": [{"step_index": 0, "grid": [4, 4], "tokens": torch.arange(32).reshape(16, 2).float()}],
            "reference_nll": torch.tensor([1., 2.]),
            "removed_nll": torch.tensor([[.8, 1.2], [2.2, 1.9]])}


def test_orphan_shard_resumes_after_pt_publication_before_receipt(tmp_path):
    path, group = tmp_path / "group.pt", complete_group()
    labels.write_shard(path, group, torch)
    original_bytes = path.read_bytes()
    # The publication exists; JSON group-completion was never written.
    labels.write_shard(path, copy.deepcopy(group), torch)
    assert path.read_bytes() == original_bytes
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["complete"] is True and payload["groups"][0]["question_ids"] == ["q1", "q2"]
    # Signed counterfactual deltas are preserved, including negative values.
    delta = payload["groups"][0]["removed_nll"] - payload["groups"][0]["reference_nll"][:, None]
    assert bool((delta < 0).any()) and bool((delta > 0).any())


def test_orphan_shard_rejects_changed_labels_features_or_identity(tmp_path):
    path, group = tmp_path / "group.pt", complete_group()
    labels.write_shard(path, group, torch)
    for field in ("nll", "features", "qid"):
        changed = copy.deepcopy(group)
        if field == "nll":
            changed["removed_nll"][0, 0] += 1
        elif field == "features":
            changed["steps"][0]["tokens"][0, 0] += 1
        else:
            changed["question_ids"][0] = "other"
        with pytest.raises(ValueError, match="differs_from_real_labels"):
            labels.write_shard(path, changed, torch)


def test_immutable_scalar_publication_rejects_changes(tmp_path):
    path = tmp_path / "scalar.json"
    labels.publish(path, {"complete": True, "nll": 1.25})
    labels.publish(path, {"complete": True, "nll": 1.25})
    with pytest.raises(ValueError, match="immutable_teacher_label"):
        labels.publish(path, {"complete": True, "nll": .25})
