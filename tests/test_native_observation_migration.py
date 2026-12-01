"""Explicit Plain128-to-native128 observation/interface migration admission."""
from types import SimpleNamespace

import pytest
from test_t2_train import arguments, parent_run

from trace_vl.core_vlm import train


def native_arguments(checkpoint, prefix="all", allow=True):
    args = arguments(checkpoint, "none")
    args.native_prefix = prefix
    args.allow_native_observation_migration = allow
    args.temporal = "none"
    args.preservation_teacher = False
    return args


@pytest.mark.parametrize("prefix", ["all", "recent"])
def test_both_native_arms_require_explicit_authenticated_migration(tmp_path, monkeypatch, prefix):
    checkpoint = parent_run(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="steps"):
        train.initial_checkpoint(native_arguments(checkpoint, prefix, allow=False))
    result = train.initial_checkpoint(native_arguments(checkpoint, prefix))
    proof = result["native_observation_migration"]
    assert proof == {"authorized": True, "from_steps": 16, "to_steps": 64,
        "from_native_prefix": "all", "to_native_prefix": prefix,
        "parent_update": 128, "optimizer_reused": False, "trainable_scope": "LM LoRA only"}
    assert result["parent_run"] == "audited-parent"
    assert result["parent_configuration"]["steps"] == 16
    assert "fresh optimizer" in result["interface_migration"]


@pytest.mark.parametrize("field,value", [
    ("rank", 16), ("pool_grid", [4, 5]), ("mode", "full"), ("pixels", 32768),
    ("timestamp_policy", "strict"), ("recent_dense_steps", 1),
    ("temporal", "causal-memory"), ("side_attention", "unary"),
    ("native_prefix", "recent"), ("steps", 32),
])
def test_migration_flag_cannot_bypass_other_parent_contracts(tmp_path, monkeypatch, field, value):
    checkpoint = parent_run(tmp_path, monkeypatch, **{field: value})
    with pytest.raises(ValueError):
        train.initial_checkpoint(native_arguments(checkpoint))


@pytest.mark.parametrize("field,value", [
    ("steps", 128), ("rank", 16), ("pool_grid", [4, 5]), ("mode", "full"),
    ("side_attention", "pair"), ("temporal", "causal"), ("preservation_teacher", True),
])
def test_target_migration_cannot_change_arbitrary_architecture_or_objective(tmp_path, monkeypatch, field, value):
    checkpoint = parent_run(tmp_path, monkeypatch)
    args = native_arguments(checkpoint, "recent")
    setattr(args, field, value)
    with pytest.raises(ValueError):
        train.initial_checkpoint(args)


def test_native_migration_requires_parent_update128_and_same_base(tmp_path, monkeypatch):
    checkpoint = parent_run(tmp_path, monkeypatch)
    monkeypatch.setattr(train, "checked_checkpoint", lambda *_: {"update": 127})
    with pytest.raises(ValueError, match="Plain128"):
        train.initial_checkpoint(native_arguments(checkpoint))
    monkeypatch.setattr(train, "checkpoint_identity", lambda _: {"weights": "different-base"})
    with pytest.raises(ValueError, match="base weights differ"):
        train.initial_checkpoint(native_arguments(checkpoint))


def test_native_migration_requires_parent_and_rejects_implicit_prefix_switch(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="authenticated initial checkpoint"):
        train.initial_checkpoint(SimpleNamespace(init_checkpoint=None, allow_native_observation_migration=True))
    checkpoint = parent_run(tmp_path, monkeypatch)
    args = native_arguments(checkpoint, "recent", allow=False)
    args.steps = 16
    with pytest.raises(ValueError, match="allow-native-observation-migration"):
        train.initial_checkpoint(args)
    args.native_prefix = "all"
    result = train.initial_checkpoint(args)
    assert "native_observation_migration" not in result
