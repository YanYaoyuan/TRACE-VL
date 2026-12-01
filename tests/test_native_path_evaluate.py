"""CPU/mock contracts for native-path evaluation; no model weights are needed."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from trace_vl.core_vlm import native_path_evaluate as evaluation


def test_model_record_removes_gold_before_prompt_cache_and_keeps_input_immutable():
    row = {"id": "q", "question": "Where?", "options": ["left", "right"], "answer": 1,
           "answer_text": "right", "gold_answer": "B", "label": 1, "query_time": 9.}
    before = copy.deepcopy(row)
    result = evaluation.model_record(row)
    assert row == before and result["answer"] == 0
    assert not {"answer_text", "gold_answer", "label"}.intersection(result)
    assert result["question"] == row["question"] and result["options"] == row["options"]
    assert result["query_time"] == row["query_time"]


def feature_fixture(tmp_path):
    root = tmp_path / "shared"
    package = root / "source/src/trace_vl/core_vlm"
    package.mkdir(parents=True)
    code = {}
    for name in (*evaluation.CACHE_CODE, "t2_evaluate.py"):
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name + " frozen producer\n")
        code[name] = evaluation.sha256(path)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("frozen manifest\n")
    rows = [{"id": "a", "video": "/media/a.mp4"}, {"id": "b", "video": "/media/b.mp4"}]
    videos = {row["video"]: str(index) * 64 for index, row in enumerate(rows)}
    model = {"model.safetensors": "a" * 64}
    media_index = root / "eval-media-index.json"
    media_index.write_text("{}\n")
    protocol = {"evaluation": {"nextqa": {"sha256": evaluation.sha256(manifest), "questions": 2}}}
    (root / "protocol.json").write_text(json.dumps(protocol))
    reference = {"protocol": evaluation.PRODUCER_PROTOCOL, "manifest_sha256": evaluation.sha256(manifest),
                 "ids": [row["id"] for row in rows], "model": model, "videos": videos, "code": dict(code),
                 "media_index_sha256": evaluation.sha256(media_index),
                 "config": {"steps": 64, "pixels": 65536, "timestamp_policy": "native-index-fps", "split": "val"}}
    reference["id"] = evaluation.digest(reference)
    folder = root / "eval/nextqa/pair"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(reference))
    predictions = [{"id": row["id"], "video": row["video"], "run": reference["id"],
                    "observation": {"frame_indices": [0, 1, 2, 3],
                                    "video_sha256": videos[row["video"]]}} for row in rows]
    (folder / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in predictions))
    args = SimpleNamespace(shared_eval_root=str(root), feature_cache=str(root / "eval-features"),
                           manifest=str(manifest), media_index=str(media_index), steps=64,
                           pixels=65536, timestamp_policy="native-index-fps", split="val")
    return args, rows, model, code, videos, reference, predictions


def test_shared_feature_namespace_is_frozen_t2_producer_not_new_eval_source(tmp_path):
    args, rows, model, code, videos, reference, _ = feature_fixture(tmp_path)
    code["native_path_evaluate.py"] = "new evaluator source"
    producer, observations, receipt, _ = evaluation.shared_feature_binding(args, rows, model, code, videos)
    expected = evaluation.digest({"capping_policy": evaluation.PRODUCER_PROTOCOL,
                                  "producer": code["t2_evaluate.py"],
                                  "media_index": evaluation.sha256(args.media_index)})
    assert producer == reference and set(observations) == {"a", "b"}
    assert receipt["outer_namespace"] == expected
    assert receipt["cache_root"] == str(Path(args.feature_cache) / expected)
    code["native_path_evaluate.py"] = "changed executed evaluator source"
    assert evaluation.shared_feature_binding(args, rows, model, code, videos)[2] == receipt


@pytest.mark.parametrize("defect", ["ids", "count", "model", "media", "index", "source", "producer", "coverage", "cache"])
def test_shared_binding_fails_closed_on_any_changed_input_or_producer(tmp_path, defect):
    args, rows, model, code, videos, _, predictions = feature_fixture(tmp_path)
    if defect == "ids":
        rows = rows[::-1]
    elif defect == "count":
        rows = rows[:1]
    elif defect == "model":
        model = {"different": "checkpoint"}
    elif defect == "media":
        videos[rows[0]["video"]] = "f" * 64
    elif defect == "index":
        Path(args.media_index).write_text('{"changed": true}')
    elif defect == "source":
        code["data.py"] = "f" * 64
    elif defect == "producer":
        root = Path(args.shared_eval_root)
        (root / "source/src/trace_vl/core_vlm/t2_evaluate.py").write_text("changed producer")
    elif defect == "coverage":
        path = Path(args.shared_eval_root) / "eval/nextqa/pair/predictions.jsonl"
        path.write_text(json.dumps(predictions[0]) + "\n")
    else:
        args.feature_cache = str(tmp_path / "new-cache")
    with pytest.raises(ValueError):
        evaluation.shared_feature_binding(args, rows, model, code, videos)


def subject_fixture(subject):
    common = {"checkpoint": "/plain/checkpoint-000128", "run_id": "common",
              "audited_parameter_digest": "parameter-sha"}
    config = {"mode": "grid", "pool_grid": [4, 4], "recent_dense_steps": 2, "steps": 64,
              "pixels": 65536, "timestamp_policy": "native-index-fps", "updates": 256,
              "rank": 8,
              "native_prefix": "all" if subject == "full" else "recent"}
    training = {"config": config, "initial_checkpoint": {"adapter_sha256": "parameter-sha", "parent_run": "common"}}
    receipt = {"update": 256}
    args = SimpleNamespace(subject=subject, checkpoint="/new/checkpoint-000256", steps=64,
                           pixels=65536, timestamp_policy="native-index-fps")
    if subject == "initial_recent":
        args.checkpoint = common["checkpoint"]
        config.update(steps=16, native_prefix="all")
        receipt = {"run": "common", "adapter_sha256": "parameter-sha", "update": 128}
    return args, training, receipt, {"common_initialization": common}


@pytest.mark.parametrize("subject", ["recent", "full", "initial_recent"])
def test_subject_requires_exact_native_interface_and_fixed_final_checkpoint(subject):
    args, training, receipt, protocol = subject_fixture(subject)
    proof = evaluation.check_subject(args, training, receipt, protocol)
    assert proof["native_prefix"] == ("all" if subject == "full" else "recent")
    assert proof["added_parameters"] == 0 and not proof["carried_lm_state"]
    if subject == "initial_recent":
        assert proof["interface_migration"]["read_only"]
        assert proof["interface_migration"]["additional_training_updates"] == 0
        assert proof["interface_migration"]["from_observation_steps"] == 16
    receipt["update"] -= 1
    with pytest.raises(ValueError):
        evaluation.check_subject(args, training, receipt, protocol)


@pytest.mark.parametrize("key,value", [("native_prefix", "all"), ("side_attention", "unary"),
                                      ("temporal", "causal-memory"), ("steps", 16)])
def test_trained_recent_rejects_hidden_interface_changes(key, value):
    args, training, receipt, protocol = subject_fixture("recent")
    training["config"][key] = value
    with pytest.raises(ValueError):
        evaluation.check_subject(args, training, receipt, protocol)


class PlainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_model = nn.Module()
        self.lm_model.lora_A = nn.Linear(3, 2, bias=False)


def test_lora_copy_is_exact_and_plain_factory_has_no_extra_allocators(tmp_path):
    net = PlainNet()
    parameters = {name: value.detach().clone() for name, value in net.named_parameters()}
    torch.save({"parameters": parameters}, tmp_path / "training.pt")
    receipt = evaluation.validate_loaded_lora(net, tmp_path)
    assert receipt["lora_parameters"] == 6 and receipt["added_parameters"] == 0
    with torch.no_grad():
        net.lm_model.lora_A.weight.add_(.1)
    with pytest.raises(ValueError, match="tensor differs"):
        evaluation.validate_loaded_lora(net, tmp_path)


@pytest.mark.parametrize("defect", ["extra", "side", "frozen_allocator", "dtype", "nan"])
def test_extra_inactive_parameters_and_incompatible_lora_never_load_silently(tmp_path, defect):
    net = PlainNet()
    parameters = {name: value.detach().clone() for name, value in net.named_parameters()}
    if defect == "extra":
        parameters["allocator.weight"] = torch.zeros(1)
    elif defect == "side":
        net.side_adapters = nn.ModuleDict()
    elif defect == "frozen_allocator":
        net.allocator = nn.Linear(2, 2).requires_grad_(False)
    elif defect == "dtype":
        parameters["lm_model.lora_A.weight"] = parameters["lm_model.lora_A.weight"].bfloat16()
    else:
        parameters["lm_model.lora_A.weight"][0, 0] = float("nan")
    torch.save({"parameters": parameters}, tmp_path / "training.pt")
    with pytest.raises(ValueError):
        evaluation.validate_loaded_lora(net, tmp_path)


def prefix_fixture(subject="recent", blocks=4):
    times = [i / 4 for i in range(2 * blocks)]
    observation = {"frame_indices": list(range(2 * blocks)),
                   "frame_times": [times[i:i + 2] for i in range(0, len(times), 2)],
                   "query_time": times[-1], "input_ids_sha256": "prompt-sha"}
    full = subject == "full"
    counts = [16] * (blocks - 2) + [64, 64] if full else [64, 64]
    proof = {"native_prefix": "all" if full else "recent", "observed_blocks": blocks,
             "frame_times": times, "lm_prefix_frame_times": times if full else times[-4:],
             "source_native_input_ids_sha256": "prompt-sha", "prefix_tokens": 200,
             "side_readers": False, "carried_lm_state": False,
             "visual_tokens_per_step": counts, "visual_tokens_total": sum(counts),
             "historical_visual_tokens": 16 * (blocks - 2) if full else 0,
             "prefix_step_indices": list(range(blocks - 2, blocks))}
    return observation, proof


@pytest.mark.parametrize("subject", ["recent", "full", "initial_recent"])
@pytest.mark.parametrize("blocks", [2, 9, 64])
def test_native_prefix_retains_complete_audit_but_intentionally_changes_visible_history(subject, blocks):
    observation, proof = prefix_fixture(subject, blocks)
    row = {"id": "q"}
    evaluation.validate_observation(row, observation, {"q": {"observation": copy.deepcopy(observation)}})
    evaluation.validate_native_prefix(proof, observation, subject)


@pytest.mark.parametrize("defect", ["future", "repeat", "shift", "history", "carried", "tokens"])
def test_prefix_proofs_reject_future_repeat_cutoff_changes_and_hidden_history(defect):
    observation, proof = prefix_fixture()
    expected = {"q": {"observation": copy.deepcopy(observation)}}
    if defect == "future":
        observation["query_time"] -= .01
        expected["q"]["observation"] = copy.deepcopy(observation)
    elif defect == "repeat":
        observation["frame_indices"][1] = 0
        expected["q"]["observation"] = copy.deepcopy(observation)
    elif defect == "shift":
        observation["frame_times"][0][0] += .01
    elif defect == "history":
        proof["historical_visual_tokens"] = 16
    elif defect == "carried":
        proof["carried_lm_state"] = True
    else:
        proof["visual_tokens_total"] += 1
    with pytest.raises(ValueError):
        evaluation.validate_observation({"id": "q"}, observation, expected)
        evaluation.validate_native_prefix(proof, observation, "recent")


def test_missing_frozen_feature_entry_fails_before_any_decode_or_publish(tmp_path):
    owner = SimpleNamespace(_path=lambda key: tmp_path / (key + ".pt"))
    with pytest.raises(ValueError, match="no relabeled decode"):
        evaluation.FrozenEvaluationSamples._read_or_decode(owner, "missing")


def test_evaluation_loop_never_passes_gold_or_teacher_forces_and_partial_smoke_cannot_report(tmp_path, monkeypatch):
    seen = []
    rows = [{"id": str(i), "video": "fixture.mp4", "question": "Where?", "options": ["left", "right"],
             "answer": 1, "answer_text": "private gold"} for i in range(1744)]
    observation, proof = prefix_fixture()
    expected = {row["id"]: {"observation": observation} for row in rows}

    class FakeBackbone:
        def __init__(self, *args, **kwargs):
            self.device = torch.device("cpu")
            self.tokenizer = SimpleNamespace(eos_token_id=0)

        def add_lora(self, *args, **kwargs):
            pass

        def ids(self, letter):
            return [{"A": 1, "B": 2}[letter]]

    class FakeNet:
        def eval(self):
            return self

        def requires_grad_(self, value):
            assert value is False

        def prefix(self, steps, record):
            seen.append(("prefix", record["answer"], "answer_text" in record))
            return torch.empty(1, 200, 2), None, None, "A", proof

        def generate_native(self, steps, record, **kwargs):
            seen.append(("generation", record["answer"], "answer_text" in record))
            assert kwargs["return_first_logits"] and kwargs["max_new_tokens"] == 8
            return {"response": "B", "token_ids": [2], "max_new_tokens": 8}, torch.tensor([0., .2, 1.2])

        def answer_logits(self, *args):
            raise AssertionError("evaluation must never teacher-force a gold answer")

        def close(self):
            seen.append(("close",))

    class FakeSamples:
        hits, writes = 0, 0

        def __init__(self, bb, args, inputs, reference, media):
            assert all(row["answer"] == 0 and "answer_text" not in row for row in inputs)
            assert args.feature_cache == str(tmp_path / "frozen-outer")
            assert reference == {"torch": str(torch.__version__), "transformers": "mock-version"}
            self.key_by_id = {row["id"]: "shared" for row in inputs}
            self.provenance = {"shared": {"kind": "external-proven-worker"}}

        def batch(self, selected):
            self.hits += 1
            return [([None] * 4, {**row, "native_layout": SimpleNamespace(audit=observation)}) for row in selected]

    monkeypatch.setattr(evaluation, "read_split", lambda *args: rows)
    monkeypatch.setattr(evaluation, "select_records", lambda items, limit: items)
    monkeypatch.setattr(evaluation, "checkpoint_identity", lambda *args: {"base": "fixed"})
    monkeypatch.setattr(evaluation, "checked_checkpoint", lambda *args: {"update": 256})
    monkeypatch.setattr(evaluation, "sha256", lambda *args: "source-sha")
    monkeypatch.setattr(evaluation, "EvaluationMedia", lambda *args: SimpleNamespace(get=lambda _: {"sha256": "media-sha"}))
    monkeypatch.setattr(evaluation, "shared_feature_binding", lambda *args: (
        {"torch": str(torch.__version__), "transformers": "mock-version"}, expected,
        {"cache_root": str(tmp_path / "frozen-outer"), "media_index_sha256": "index-sha"}, {}))
    monkeypatch.setattr(evaluation, "check_subject", lambda *args: {"native_prefix": "recent"})
    monkeypatch.setattr(evaluation, "validate_loaded_lora", lambda *args: {"exact_checkpoint_copy": True})
    monkeypatch.setattr(evaluation, "Backbone", FakeBackbone)
    monkeypatch.setattr(evaluation, "make_native_qa", lambda *args, **kwargs: FakeNet())
    monkeypatch.setattr(evaluation, "FrozenEvaluationSamples", FakeSamples)
    import transformers
    monkeypatch.setattr(transformers, "__version__", "mock-version")
    checkpoint = tmp_path / "train/recent/checkpoint-000256"
    checkpoint.mkdir(parents=True)
    training = {"model": {"base": "fixed"}, "config": {"rank": 8}}
    training["id"] = hashlib.sha256(json.dumps(training, sort_keys=True).encode()).hexdigest()
    (checkpoint.parent / "run.json").write_text(json.dumps(training))
    args = argparse.Namespace(subject="recent", model="base", checkpoint=str(checkpoint),
        manifest="manifest", out=str(tmp_path / "out"), feature_cache="unused", shared_eval_root="shared",
        media_index="index", split="val", steps=64, pixels=65536, timestamp_policy="native-index-fps",
        max_new_tokens=8, decode_workers=2, shards=4, shard=0, device="cpu", limit=0,
        expected_count=1744, question_limit_per_shard=1, native_check=False, report_only=False)
    evaluation.run(args)
    assert seen == [("prefix", 0, False), ("generation", 0, False), ("close",)]
    prediction = json.loads(next((Path(args.out) / "questions").glob("*.json")).read_text())
    assert prediction["correct"] and prediction["choice"] == 1
    assert prediction["vision_cache_external_producer"] == {"kind": "external-proven-worker"}
    args.report_only = True
    args.question_limit_per_shard = 0
    with pytest.raises(ValueError, match="incomplete evaluation"):
        evaluation.run(args)
    assert not (Path(args.out) / "report.json").exists()
