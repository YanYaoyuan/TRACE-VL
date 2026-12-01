"""CPU contracts for exact F256 initialization and joint-QA training recovery."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from trace_vl.core_vlm import calibration_training as subject
from trace_vl.core_vlm import train
from trace_vl.core_vlm.calibrated_native import build_native_context, load_calibration_parameters
from trace_vl.core_vlm.conditional_calibration import CalibrationContext, HistoricalCalibration


def arguments(tmp_path, mode="conserved", **changes):
    values = dict(init_checkpoint=str(tmp_path / "parent" / "checkpoint-000256"), model="synthetic-base",
                  native_calibration=mode, calibration_lr_factor=50., allow_native_calibration_migration=True,
                  allow_native_observation_migration=False, native_observation_policy=subject.POLICY,
                  native_prefix="all", steps=64, mode="grid", pool_grid=[4, 4], rank=8, pixels=65536,
                  recent_dense_steps=2, timestamp_policy="native-index-fps", side_attention="none",
                  temporal="none", preservation_teacher=False, preservation_weight=0., microbatch_size=1,
                  training_media_index="private/media-index.json", feature_cache="private/features",
                  updates=256, accumulation=4, seed=17, lr=2e-5, examples=0)
    values.update(changes)
    return SimpleNamespace(**values)


def parent(args, monkeypatch, **changes):
    path = Path(args.init_checkpoint)
    path.mkdir(parents=True)
    config = dict(mode="grid", pool_grid=[4, 4], rank=8, steps=64, pixels=65536,
                  timestamp_policy="native-index-fps", recent_dense_steps=2, native_prefix="all",
                  side_attention="none", temporal="none", native_observation_policy="strict")
    config.update(changes)
    previous = {"id": subject.COMMON_F256["run"], "model": {"weights": "same"}, "config": config}
    (path.parent / "run.json").write_text(json.dumps(previous))
    monkeypatch.setattr(train, "checkpoint_identity", lambda _: {"weights": "same"})
    monkeypatch.setattr(train, "checked_checkpoint", lambda *_: dict(subject.COMMON_F256))
    return previous


@pytest.mark.parametrize("mode", ["none", "unnormalized", "conserved"])
def test_all_three_arms_share_exact_f256_parent_but_never_parent_optimizer(tmp_path, monkeypatch, mode):
    args = arguments(tmp_path, mode)
    parent(args, monkeypatch)
    proof = train.initial_checkpoint(args)
    assert {key: proof[key] for key in subject.COMMON_F256} == subject.COMMON_F256
    migration = proof["native_calibration_migration"]
    assert migration["optimizer_reused"] is False
    assert migration["from_steps"] == migration["to_maximum_steps"] == 64
    assert migration["new_calibration_parameters"] == (0 if mode == "none" else 65792)


@pytest.mark.parametrize("change", [dict(steps=16), dict(native_prefix="recent"), dict(side_attention="pair"),
    dict(temporal="causal"), dict(native_calibration="conserved"), dict(native_observation_policy=subject.POLICY)])
def test_parent_cannot_be_plain128_recent_side_or_precalibrated(tmp_path, monkeypatch, change):
    args = arguments(tmp_path)
    parent(args, monkeypatch, **change)
    with pytest.raises(ValueError):
        train.initial_checkpoint(args)


def test_other_checkpoint_and_implicit_calibration_are_rejected(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    parent(args, monkeypatch)
    monkeypatch.setattr(train, "checked_checkpoint", lambda *_: {**subject.COMMON_F256, "update": 128})
    with pytest.raises(ValueError, match="F256"):
        train.initial_checkpoint(args)
    args.allow_native_calibration_migration = False
    with pytest.raises(ValueError, match="explicit"):
        subject.validate_arguments(args)


def test_parameter_partition_and_optimizer_never_duplicate_or_mislabel_calibration():
    parameters = {"lm_model.layer.lora_A.default.weight": torch.nn.Parameter(torch.ones(2, 2)),
                  "calibrators.15.weight": torch.nn.Parameter(torch.zeros(2, 8, 4)),
                  "calibrators.27.bias": torch.nn.Parameter(torch.zeros(2, 8))}
    groups = train.parameter_groups(parameters)
    assert groups["temporal"] == {}
    assert set(groups["lora"]) == {next(iter(parameters))}
    assert set(groups["calibration"]) == set(parameters) - set(groups["lora"])
    optimizer = subject.make_optimizer(groups, 2e-5, 50.)
    assert [group["lr"] for group in optimizer.param_groups] == [2e-5, 1e-3]
    ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(ids) == len(set(ids)) == len(parameters)
    control = subject.make_optimizer({**groups, "calibration": {}}, 2e-5, 50.)
    assert len(control.param_groups) == 1
    overlap = {**groups, "calibration": {"malformed": parameters[next(iter(parameters))]}}
    with pytest.raises(ValueError, match="overlap"):
        subject.make_optimizer(overlap, 2e-5, 50.)


def test_peft_initialization_is_compared_with_parent_training_tensors(tmp_path, monkeypatch):
    args = arguments(tmp_path, "none")
    path = Path(args.init_checkpoint)
    path.mkdir(parents=True)
    name = "lm_model.layer.lora_A.default.weight"
    saved = {name: torch.arange(4, dtype=torch.float32).reshape(2, 2)}
    pins = {"run": "synthetic-parent", "update": 256, "adapter_sha256": train.tensor_digest(saved)}
    monkeypatch.setattr(subject, "COMMON_F256", pins)
    torch.save({"run": pins["run"], "update": 256, "parameters": saved}, path / "training.pt")
    parameters = {name: torch.nn.Parameter(saved[name].clone())}
    proof = subject.verify_loaded_initialization(args, parameters)
    assert proof["parent_lora_exact"] and proof["loaded_lora_sha256"] == pins["adapter_sha256"]
    with torch.no_grad():
        parameters[name][0, 0] += .01
    with pytest.raises(ValueError, match="exact copy"):
        subject.verify_loaded_initialization(args, parameters)


@pytest.mark.parametrize("mode", ["conserved", "unnormalized"])
def test_history_free_short_keeps_every_parameter_in_ddp_graph_with_zero_gradient(mode):
    adapter = HistoricalCalibration(2, 4, mode)
    q = torch.randn(1, 2, 3, 4, requires_grad=True)
    key = torch.randn(1, 1, 3, 4)
    value = torch.randn(1, 1, 3, 4)
    context = CalibrationContext(((-1, -1, -1),), ((),), (1.,), ((False, False, True),))
    correction = adapter(q, q, key, value, context)
    assert torch.equal(correction, torch.zeros_like(correction))
    correction.sum().backward()
    audit = subject.gradient_audit(dict(adapter.named_parameters()))
    assert set(audit) == {"weight", "bias"} and all(value == 0. for value in audit.values())


def test_four_frame_native_context_has_no_invented_history_and_never_reads_gold():
    token = 999
    ids = [10] + [token] * 16 + [11] + [token] * 16 + [12, 801, 802, 14]
    layout = SimpleNamespace(inputs={"input_ids": torch.tensor([ids])}, question="synthetic question")
    record = {"native_layout": layout, "query_time": 1., "answer": 0}
    steps = [SimpleNamespace(grid=(4, 4), frame_times=pair) for pair in ((.1, .2), (.3, .4))]
    bb = SimpleNamespace(video_token=token, ids=lambda _: [801, 802])
    info = {"visual_tokens_per_step": [16, 16]}
    result = build_native_context(bb, steps, record, info, len(ids), len(ids))
    assert result.block_intervals == ((),) and set(result.history_block_ids[0]) == {-1}
    assert result == build_native_context(bb, steps, {**record, "answer": 1}, info, len(ids), len(ids))
    assert result.active_queries[0][-3:] == (True, True, True)


def test_one_balanced_pass_rejects_repeats_or_population_drift(tmp_path):
    args = arguments(tmp_path)
    rows = [{"id": f"synthetic-{index:05}", "mixture_family": "general" if index < 2048 else "temporal"}
            for index in range(4096)]
    subject.validate_curriculum(rows, args, 4)
    altered = copy.deepcopy(rows)
    altered[-1]["id"] = altered[0]["id"]
    with pytest.raises(ValueError, match="4096-QA"):
        subject.validate_curriculum(altered, args, 4)
    altered = copy.deepcopy(rows)
    altered[-1]["mixture_family"] = "general"
    with pytest.raises(ValueError, match="4096-QA"):
        subject.validate_curriculum(altered, args, 4)


def test_complete_checkpoint_restores_calibration_not_present_in_peft(tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file

    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.tensor([1, 2], dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda _: None)
    modules = torch.nn.ModuleDict({str(index): HistoricalCalibration(2, 4) for index in (15, 27)})
    parameters = {"lm_model.layer.lora_A.default.weight": torch.nn.Parameter(torch.ones(2, 2)),
                  **{"calibrators." + name: p for name, p in modules.named_parameters()}}
    groups = train.parameter_groups(parameters)

    class Peft:
        def save_pretrained(self, path, safe_serialization):
            assert safe_serialization
            path.mkdir()
            (path / "adapter_config.json").write_text("{}")
            save_file({name: value.detach().clone() for name, value in groups["lora"].items()},
                      path / "adapter_model.safetensors")

    optimizer = subject.make_optimizer(groups, 2e-5, 50.)
    for parameter in parameters.values():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    expected = train.tensor_digest(parameters)
    train.save_checkpoint(tmp_path, 16, "calibration-run", SimpleNamespace(peft=Peft()), parameters,
                          optimizer, 0, 1, [{"update": 16}])
    checkpoint = tmp_path / "checkpoint-000016"
    assert set(load_file(checkpoint / "adapter/adapter_model.safetensors")) == set(groups["lora"])
    with torch.no_grad():
        for parameter in parameters.values():
            parameter.zero_()
    train.restore_checkpoint(checkpoint, "calibration-run", parameters, optimizer, 0, 1)
    assert train.tensor_digest(parameters) == expected
    with torch.no_grad():
        for parameter in modules.parameters():
            parameter.zero_()
    load_calibration_parameters(SimpleNamespace(calibrators=modules), checkpoint)
    assert train.tensor_digest(parameters) == expected
