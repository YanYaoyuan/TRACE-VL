"""CPU/mock contracts: matched identities, raw generation and strict reload."""
import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from trace_vl.core_vlm import native_calibration_evaluate as evaluation
from trace_vl.core_vlm.calibration_generation import generation_context_proof


def context(empty=False):
    return SimpleNamespace(history_block_ids=((-1, -1, -1, -1, -1, -1),) if empty else
                          ((0, 0, -1, -1, -1, -1),),
                          block_intervals=((),) if empty else (((0., 1.),),), cutoffs=(5.,),
                          active_queries=((False, False, False, True, True),))


@pytest.mark.parametrize("empty", [False, True])
def test_context_proof_is_immutable_query_bound_answer_blind_and_supports_no_history(empty):
    value = context(empty)
    before = copy.deepcopy(value)
    proof = generation_context_proof(value, question_token_ids=[7, 8], prefix_tokens=6, prefill_tokens=5)
    changed_question = generation_context_proof(value, question_token_ids=[8, 7], prefix_tokens=6, prefill_tokens=5)
    assert value == before and proof["historical_blocks"] == int(not empty)
    assert proof["query_start"] == 3 and proof["explicit_per_call"] and not proof["carried_lm_state"]
    assert proof["query_token_ids_sha256"] != changed_question["query_token_ids_sha256"]
    assert proof["context_sha256"] == changed_question["context_sha256"]
    assert "question_token_ids" not in proof and "answer" not in proof


@pytest.mark.parametrize("fault", ["future", "mask", "prefix", "slots", "tokens"])
def test_context_proof_fails_closed_on_future_or_inconsistent_source_query_metadata(fault):
    value, tokens, prefix = context(), [7], 6
    if fault == "future":
        value.block_intervals = (((0., 6.),),)
    elif fault == "mask":
        value.active_queries = ((False, True, False, True, True),)
    elif fault == "prefix":
        prefix = 7
    elif fault == "slots":
        value.history_block_ids = ((2, 2, -1, -1, -1, -1),)
    else:
        tokens = []
    with pytest.raises(ValueError):
        generation_context_proof(value, question_token_ids=tokens, prefix_tokens=prefix, prefill_tokens=5)


def subject_fixture(subject):
    common_config = {"mode": "grid", "pool_grid": [4, 4], "rank": 8, "steps": 64,
                     "pixels": 65536, "timestamp_policy": "native-index-fps", "recent_dense_steps": 2}
    common = {"id": evaluation.COMMON_F256["run"], "config": common_config}
    receipt = {**evaluation.COMMON_F256, "files": {"training.pt": "old"}}
    args = SimpleNamespace(subject=subject, checkpoint="/new/checkpoint-000256",
                           common_full_checkpoint="/old/checkpoint-000256", pixels=65536,
                           timestamp_policy="native-index-fps")
    if subject == "initial_full":
        args.checkpoint = args.common_full_checkpoint
        return args, common, receipt, common, receipt
    config = {**common_config, "native_calibration": subject, "updates": 256,
              "native_observation_policy": evaluation.POLICY, "allow_native_calibration_migration": True,
              "accumulation": 4, "seed": 17, "lr": 2e-5, "calibration_lr_factor": 50.}
    initial = {**evaluation.COMMON_F256, "parent_run": evaluation.COMMON_F256["run"],
               "native_calibration_migration": {"authorized": True, "optimizer_reused": False, "calibration": subject}}
    return args, {"id": "new", "config": config, "initial_checkpoint": initial}, {"update": 256}, common, receipt


@pytest.mark.parametrize("subject", evaluation.SUBJECTS)
def test_subjects_are_common_F256_or_exact_matched_final256(subject):
    fixture = subject_fixture(subject)
    proof = evaluation.check_subject(*fixture)
    assert proof["native_prefix"] == "all" and not proof["carried_lm_state"]
    assert proof["added_parameters"] == (65792 if subject in ("unnormalized", "conserved") else 0)
    broken = copy.deepcopy(fixture)
    broken[2]["update"] = 255
    with pytest.raises(ValueError):
        evaluation.check_subject(*broken)


@pytest.mark.parametrize("key,value", [("native_calibration", "conserved"), ("native_prefix", "recent"),
                                      ("native_observation_policy", "strict"), ("rank", 16),
                                      ("calibration_lr_factor", 1.), ("side_attention", "pair")])
def test_subject_rejects_hidden_capacity_observation_mode_and_schedule_drift(key, value):
    fixture = subject_fixture("unnormalized")
    fixture[1]["config"][key] = value
    with pytest.raises(ValueError):
        evaluation.check_subject(*fixture)


class MockCalibration(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.weight = nn.Parameter(torch.zeros(16, 8, 256))
        self.bias = nn.Parameter(torch.zeros(16, 8))


class MockNet(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.lm_model = nn.Module()
        self.lm_model.lora_A = nn.Linear(3, 2, bias=False)
        if mode != "none":
            self.calibrators = nn.ModuleDict({str(i): MockCalibration(mode) for i in (15, 27)})


def saved_checkpoint(tmp_path, net):
    parameters = {name: value.detach().clone() for name, value in net.named_parameters()}
    receipt = {"run": "run", "update": 256, "adapter_sha256": evaluation.tensor_digest(parameters)}
    torch.save({"parameters": parameters, "run": "run", "update": 256}, tmp_path / "training.pt")
    return receipt


@pytest.mark.parametrize("mode", ["none", "unnormalized", "conserved"])
def test_exact_parameter_reload_includes_calibration_and_excludes_inactive_allocators(tmp_path, mode):
    net = MockNet(mode)
    receipt = saved_checkpoint(tmp_path, net)
    proof = evaluation.validate_loaded_parameters(net, tmp_path, receipt, mode)
    assert proof["exact_checkpoint_copy"] and proof["parameter_sha256"] == receipt["adapter_sha256"]
    assert proof["added_parameters"] == (0 if mode == "none" else 65792)
    with torch.no_grad():
        next(net.parameters()).add_(1.)
    with pytest.raises(ValueError, match="tensor differs"):
        evaluation.validate_loaded_parameters(net, tmp_path, receipt, mode)


def test_wrong_calibration_mode_and_frozen_extra_parameter_are_rejected(tmp_path):
    net = MockNet("unnormalized")
    receipt = saved_checkpoint(tmp_path, net)
    with pytest.raises(ValueError, match="mode/layers"):
        evaluation.validate_loaded_parameters(net, tmp_path, receipt, "conserved")
    net.unused = nn.Linear(1, 1).requires_grad_(False)
    with pytest.raises(ValueError, match="inactive parameter"):
        evaluation.validate_loaded_parameters(net, tmp_path, receipt, "unnormalized")


@pytest.mark.parametrize("mode", ["none", "conserved"])
def test_generation_finishes_before_gold_scoring_and_uses_explicit_context(monkeypatch, mode):
    row = {"id": "q", "question": "Where?", "options": ["left", "right"], "answer": 1,
           "answer_text": "right", "gold_answer": "B", "label": 1}
    record = evaluation.model_record(row)
    proof, events = {"context": "hash"}, []

    class Generator:
        bb = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2), ids=lambda text: [ord(text) - 65])

        def generate_native(self, _steps, actual, **kwargs):
            assert actual["answer"] == 0 and "answer_text" not in actual and "gold_answer" not in actual
            assert kwargs["max_new_tokens"] == 8 and kwargs["return_first_logits"]
            assert kwargs.get("return_context_audit", False) == (mode != "none")
            events.append("generated")
            result = {"response": "B", "token_ids": [1]}
            if mode != "none":
                result["calibration_context"] = proof
            return result, torch.tensor([1., 3., 0.])

    original = evaluation.option_scores

    def score(logits, letters, gold):
        assert events == ["generated"] and gold == 1
        events.append("scored")
        return original(logits, letters, gold)

    monkeypatch.setattr(evaluation, "option_scores", score)
    generated, scores = evaluation.generate_then_score(Generator(), [], record, row, proof, mode)
    assert events == ["generated", "scored"] and generated["calibration_context"] == proof
    assert scores["choice"] == 1 and scores["correct"]
    assert row["answer"] == 1 and record["answer"] == 0


def test_leaked_gold_and_changed_actual_generation_context_stop_before_scoring():
    row = {"options": ["a", "b"], "answer": 1}
    with pytest.raises(ValueError, match="leaked"):
        evaluation.generate_then_score(None, [], {"answer": 1}, row, {}, "none")
    fake = SimpleNamespace(bb=SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2)),
                           generate_native=lambda *_args, **_kwargs: ({"calibration_context": {}}, torch.zeros(3)))
    with pytest.raises(ValueError, match="actual generation context"):
        evaluation.generate_then_score(fake, [], {"answer": 0}, row, {"expected": "x"}, "conserved")


def comparison_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "COHORTS", {"nextqa": 2, "ovo": 1})
    for mode in ("none", "unnormalized", "conserved"):
        folder = tmp_path / "train" / mode / "checkpoint-000256"
        folder.mkdir(parents=True)
        (folder / "complete.json").write_text(json.dumps({"update": 256, "files": {"training.pt": "x"}}))
    for dataset, count in evaluation.COHORTS.items():
        for subject in evaluation.SUBJECTS:
            folder = tmp_path / "eval" / dataset / subject
            (folder / "questions").mkdir(parents=True)
            ids = [f"{dataset}-{i}" for i in range(count)]
            run = {"protocol": evaluation.PROTOCOL, "config": {"subject": subject}, "ids": ids,
                   "manifest_sha256": dataset, "videos": {}, "feature_cache_producer": {},
                   "common_full_checkpoint": {}, "runtime_backend": {"backend": "torch"},
                   "model": {}, "code": {}, "torch": "test", "transformers": "test", "peft": "test"}
            run["id"] = evaluation.digest(run)
            (folder / "run.json").write_text(json.dumps(run))
            for qid in ids:
                (folder / "questions" / (evaluation.hashlib.sha256(qid.encode()).hexdigest() + ".json")).write_text("{}")
    return tmp_path / "eval/nextqa/none"


def test_no_quality_summary_until_three_checkpoints_and_all_eight_populations_complete(tmp_path, monkeypatch):
    out = comparison_fixture(tmp_path, monkeypatch)
    evaluation.require_complete_comparison(out)
    missing = next((tmp_path / "eval/ovo/conserved/questions").glob("*.json"))
    missing.unlink()
    with pytest.raises(ValueError, match="all eight"):
        evaluation.require_complete_comparison(out)


def test_global_summary_gate_rejects_cross_arm_backend_or_observation_drift(tmp_path, monkeypatch):
    out = comparison_fixture(tmp_path, monkeypatch)
    path = tmp_path / "eval/ovo/unnormalized/run.json"
    run = json.loads(path.read_text())
    run.pop("id")
    run["runtime_backend"] = {"backend": "unadmitted"}
    run["id"] = evaluation.digest(run)
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="common model, sources or backend"):
        evaluation.require_complete_comparison(out)


def test_torch_backend_requires_actual_reference_closures_and_rejects_optimized_provider(tmp_path, monkeypatch):
    path = tmp_path / "native_hf.py"
    path.write_text("# exact HF fixture\n")
    expected_sha = evaluation.sha256(path)
    monkeypatch.setattr(evaluation, "HF_SOURCE_SHA256", expected_sha)
    monkeypatch.setattr(evaluation, "prepare_backend", lambda policy: {"policy": policy, "hub_kernels": False})

    def wrapper(bad=False):
        def torch_function():
            return None
        implementation = (lambda: None) if bad else torch_function
        is_new_implementation = bad

        def selected():
            return implementation() if is_new_implementation else torch_function()
        return selected

    names = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update")
    hf = SimpleNamespace(__file__=path, **{name: wrapper() for name in names})
    monkeypatch.setattr(evaluation.importlib, "import_module", lambda _name: hf)
    monkeypatch.setattr(evaluation, "_origin", lambda fn: {"module": "native_hf", "qualname": fn.__name__,
                                                          "file_sha256": expected_sha})
    args = SimpleNamespace(backend="torch", backend_installation=None, backend_admission=None)
    proof = evaluation.runtime_backend_proof(args)
    assert proof["backend"] == "torch" and len(proof["providers"]) == 4
    hf.torch_chunk_gated_delta_rule = wrapper(True)
    with pytest.raises(ValueError, match="optimized or unknown"):
        evaluation.runtime_backend_proof(args)


def test_failed_or_old_bf16_kernel_receipt_cannot_enable_ieee_policy(tmp_path, monkeypatch):
    path = tmp_path / "native_hf.py"
    path.write_text("# exact HF fixture\n")
    expected_sha = evaluation.sha256(path)
    monkeypatch.setattr(evaluation, "HF_SOURCE_SHA256", expected_sha)
    monkeypatch.setattr(evaluation.importlib, "import_module", lambda _name: SimpleNamespace(__file__=path))
    installation = {"policy": "fp32-input-ieee-dot-native-hf-conv-candidate", "triton_fp32_default": "ieee",
                    "hf_source_sha256": expected_sha, "triton_cache_dir": "/new/cache"}
    install_path, admission_path = tmp_path / "installation.json", tmp_path / "admission.json"
    install_path.write_text(json.dumps(installation))
    args = SimpleNamespace(backend="fp32-ieee", backend_installation=install_path, backend_admission=admission_path)
    for admission in ({"complete": True, "passed": False, "bridge_policy_proof": installation},
                      {"complete": True, "passed": True, "protocol": "old-bf16-policy",
                       "bridge_policy_proof": installation}):
        admission_path.write_text(json.dumps(admission))
        with pytest.raises(ValueError, match="new IEEE full-model admission"):
            evaluation.runtime_backend_proof(args)
