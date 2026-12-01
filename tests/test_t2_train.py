"""T2 initialization and full-reader training-state recovery contracts."""
import json
from types import SimpleNamespace

import pytest
import torch

from trace_vl.core_vlm import train


def parent_run(tmp_path, monkeypatch, **changes):
    parent = tmp_path / "parent"
    checkpoint = parent / "checkpoint-000128"
    checkpoint.mkdir(parents=True)
    config = {"mode": "grid", "pool_grid": [4, 4], "rank": 8, "steps": 16,
              "pixels": 65536, "timestamp_policy": "native-index-fps",
              "recent_dense_steps": 2, "temporal": "none", "side_attention": "none"}
    config.update(changes)
    run = {"id": "audited-parent", "config": config, "model": {"weights": "same-base"}}
    (parent / "run.json").write_text(json.dumps(run))
    monkeypatch.setattr(train, "checkpoint_identity", lambda _: {"weights": "same-base"})
    monkeypatch.setattr(train, "checked_checkpoint", lambda path, run_id: {
        "run": run_id, "update": 128, "adapter_sha256": "audited-parent-adapter"})
    return checkpoint


def arguments(checkpoint, side="pair"):
    return SimpleNamespace(init_checkpoint=str(checkpoint), model="same-base", side_attention=side,
        mode="grid", pool_grid=[4, 4], rank=8, steps=64, pixels=65536,
        timestamp_policy="native-index-fps", recent_dense_steps=2)


@pytest.mark.parametrize("mode", ["pair", "marginal", "unary"])
def test_t2_explicitly_migrates_common_plain_lora_without_resuming_parent_optimizer(
        tmp_path, monkeypatch, mode):
    checkpoint = parent_run(tmp_path, monkeypatch)
    record = train.initial_checkpoint(arguments(checkpoint, mode))
    assert record["update"] == 128 and record["parent_run"] == "audited-parent"
    assert record["parent_configuration"]["steps"] == 16
    assert "fresh side readers/optimizer" in record["interface_migration"]


@pytest.mark.parametrize("defect", ["temporal", "side_attention", "rank", "pixels", "timestamp_policy"])
def test_t2_migration_still_rejects_wrong_parent_architecture_or_base_interface(
        tmp_path, monkeypatch, defect):
    changed = {"temporal": "causal-memory", "side_attention": "unary", "rank": 16,
               "pixels": 32768, "timestamp_policy": "strict"}
    checkpoint = parent_run(tmp_path, monkeypatch, **{defect: changed[defect]})
    with pytest.raises(ValueError, match="plain-grid|configuration differs"):
        train.initial_checkpoint(arguments(checkpoint))


def test_old_non_t2_continuation_cannot_silently_change_observed_frame_count(tmp_path, monkeypatch):
    checkpoint = parent_run(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="steps"):
        train.initial_checkpoint(arguments(checkpoint, "none"))


def test_complete_training_checkpoint_restores_readers_absent_from_peft_file(tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file

    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.tensor([4, 5, 6], dtype=torch.uint8))
    restored_cuda_rng = []
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state: restored_cuda_rng.append(state.clone()))
    params = {
        "lm_model.test.lora_A.default.weight": torch.nn.Parameter(torch.randn(2, 4)),
        "side_adapters.15.query_down.weight": torch.nn.Parameter(torch.randn(3, 4)),
        "side_adapters.27.out.weight": torch.nn.Parameter(torch.randn(4, 9)),
    }
    groups = train.parameter_groups(params)
    assert set(groups["lora"]) | set(groups["temporal"]) == set(params)
    assert not (set(groups["lora"]) & set(groups["temporal"]))
    assert len(groups["lora"]) == 1 and len(groups["temporal"]) == 2

    class Peft:
        def save_pretrained(self, directory, safe_serialization=True):
            assert safe_serialization
            directory.mkdir()
            (directory / "adapter_config.json").write_text("{}")
            save_file({name: p.detach().clone() for name, p in groups["lora"].items()},
                      directory / "adapter_model.safetensors")

    optimizer = torch.optim.AdamW([
        {"params": list(groups["lora"].values()), "lr": 2e-5, "lr_multiplier": 1.},
        {"params": list(groups["temporal"].values()), "lr": 2e-4, "lr_multiplier": 10.}],
        weight_decay=0.)
    for parameter in params.values():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    digest = train.tensor_digest(params)
    metrics = [{"update": 1, "side_attention": "pair"}]
    train.save_checkpoint(tmp_path, 1, "t2-run", SimpleNamespace(peft=Peft()),
                          params, optimizer, 0, 1, metrics)
    folder = tmp_path / "checkpoint-000001"
    record = train.checked_checkpoint(folder, "t2-run")
    assert record["adapter_sha256"] == digest
    peft = load_file(folder / "adapter/adapter_model.safetensors")
    assert set(peft) == set(groups["lora"])
    saved = torch.load(folder / "training.pt", weights_only=True)
    assert set(saved["parameters"]) == set(params)
    with torch.no_grad():
        for parameter in params.values():
            parameter.zero_()
    optimizer.param_groups[1]["lr"] = 99.
    optimizer.param_groups[1]["lr_multiplier"] = 99.
    update, restored_metrics = train.restore_checkpoint(folder, "t2-run", params,
                                                       optimizer, 0, 1)
    assert update == 1 and restored_metrics == metrics
    assert train.tensor_digest(params) == digest
    assert optimizer.param_groups[1]["lr"] == 2e-4
    assert optimizer.param_groups[1]["lr_multiplier"] == 10.
    assert len(restored_cuda_rng) == 1
    assert torch.equal(restored_cuda_rng[0], torch.tensor([4, 5, 6], dtype=torch.uint8))
