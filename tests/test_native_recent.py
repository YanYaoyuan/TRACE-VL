"""Native-path controls on the real tiny hybrid backbone, no extra modules."""
import pytest
import torch
from test_t2_native import example

from trace_vl.core_vlm.native import NativeVideoQALoss
from trace_vl.core_vlm.native_recent import (
    NativePathVideoQALoss,
    NativeRecentVideoQALoss,
    generate_native,
    make_native_qa,
    validate_native_path,
)
from trace_vl.core_vlm.t2_native import T2NativeVideoQALoss, recent_native_record


def factory(bb, prefix):
    return make_native_qa(bb, native_prefix=prefix, mode="grid", pool_grid=(1, 1),
                          recent_dense_steps=2, answer_end_token_id=2)


def test_factory_adds_no_parameters_readers_context_or_forward_wrappers(monkeypatch):
    bb, steps, row = example(encode=False, lora=True)
    original = dict(bb.model.named_parameters())
    rng = torch.get_rng_state().clone()

    def forbidden(*args, **kwargs):
        raise AssertionError("native controls must not construct a T2 side reader")

    monkeypatch.setattr(T2NativeVideoQALoss, "__init__", forbidden)
    for prefix, cls in (("all", NativePathVideoQALoss), ("recent", NativeRecentVideoQALoss)):
        net = factory(bb, prefix)
        assert isinstance(net, cls)
        assert not hasattr(net, "side_adapters") and not hasattr(net, "temporal")
        assert all(getattr(layer, "_trace_t2_owner", None) is None for layer in bb.language_model.layers)
        assert torch.equal(torch.get_rng_state(), rng)
        assert set(dict(net.named_parameters())) == {"lm_model." + name for name in original}
        assert all("lora_" in name for name, p in net.named_parameters() if p.requires_grad)
        assert net.architecture_config()["added_parameters"] == 0
        assert net.architecture_config()["side_readers"] is False
        net.prefix(steps, row)
        net.close()


def test_recent_exactly_preserves_corrected_t2_native_packing_and_all_observation_audit():
    bb, steps, row = example(encode=False)
    net = factory(bb, "recent")
    recent, recent_row = recent_native_record(bb, steps, row)
    reference = NativeVideoQALoss(bb, mode="full", answer_end_token_id=2)
    actual = net.prefix(steps, row)
    expected = reference.prefix(recent, recent_row)
    assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])
    assert actual[2].pos == expected[2].pos and actual[3] == expected[3]
    info = actual[4]
    assert info["observed_frame_count"] == 2 * len(steps) and info["prefix_frame_count"] == 4
    assert info["observed_frame_times"] == [t for step in steps for t in step.frame_times]
    assert info["lm_prefix_frame_times"] == [t for step in steps[-2:] for t in step.frame_times]
    assert info["prefix_step_indices"] == [len(steps) - 2, len(steps) - 1]
    assert info["visual_tokens_total"] == info["dense_visual_tokens"] == 8
    assert info["historical_visual_tokens"] == 0 and not info["side_readers"]
    actual_logits, actual_targets, metadata = net.answer_logits(steps, row)
    expected_logits, expected_targets, _ = reference.answer_logits(recent, recent_row)
    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    assert torch.equal(actual_targets, expected_targets)
    assert actual_targets[-1] == 2 and metadata["answer_tokens"] == len(bb.ids("run")) + 1


def test_all_prefix_is_existing_native_grid_layout_including_history_positions():
    bb, steps, row = example(encode=False)
    actual = factory(bb, "all").prefix(steps, row)
    reference = NativeVideoQALoss(bb, mode="grid", pool_grid=(1, 1), recent_dense_steps=2)
    expected = reference.prefix(steps, row)
    assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])
    assert actual[2].pos == expected[2].pos and actual[3] == expected[3]
    assert actual[4]["visual_tokens_total"] == len(steps) - 2 + 8
    assert actual[4]["historical_visual_tokens"] == len(steps) - 2
    assert actual[4]["prefix_frame_count"] == actual[4]["observed_frame_count"]


def test_recent_qa_trains_only_existing_lora_and_recent_visual_features():
    bb, steps, row = example(encode=False, lora=True)
    for step in steps:
        step.tokens = step.tokens.detach().requires_grad_()
    net = factory(bb, "recent")
    loss, _ = net(steps, row)
    loss.backward()
    assert all(step.tokens.grad is None for step in steps[:-2])
    assert all(step.tokens.grad is not None and step.tokens.grad.abs().sum() > 0 for step in steps[-2:])
    lora = [p.grad for name, p in net.named_parameters() if "lora_" in name]
    assert any(grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in lora)


@pytest.mark.parametrize("prefix", ["all", "recent"])
def test_native_cache_generation_uses_same_control_execution_and_never_gold(prefix):
    bb, steps, row = example(encode=False)
    net = factory(bb, prefix)
    if prefix == "recent":
        control_steps, control_row = recent_native_record(bb, steps, row)
        control = NativeVideoQALoss(bb, mode="full", answer_end_token_id=2)
    else:
        control_steps, control_row = steps, row
        control = NativeVideoQALoss(bb, mode="grid", pool_grid=(1, 1),
                                    recent_dense_steps=2, answer_end_token_id=2)
    actual, logits = net.generate_native(steps, row, max_new_tokens=3, eos_ids=2, return_first_logits=True)
    expected, expected_logits = generate_native(control, control_steps, control_row,
        max_new_tokens=3, eos_ids=2, return_first_logits=True)
    assert actual == expected
    torch.testing.assert_close(logits, expected_logits, atol=0, rtol=0)
    changed = net.generate_native(steps, {**row, "answer_text": "different reference"},
                                 max_new_tokens=3, eos_ids=2)
    assert actual == changed


@pytest.mark.parametrize("prefix", ["all", "recent"])
def test_native_check_compares_matched_paths_and_restores_mixed_training_flags(prefix):
    bb, steps, row = example(encode=False)
    net = factory(bb, prefix)
    net.train()
    bb.visual.eval()
    bb.language_model.layers[-1].eval()
    flags = [(module, module.training) for module in net.modules()]
    proof = validate_native_path(net, steps, row)
    assert proof["passed"] and proof["native_prefix"] == prefix
    assert proof["added_parameters"] == 0 and not proof["side_readers"]
    assert proof["teacher_forced_max_all_vocab_logit_gap"] <= proof["tolerance"]
    assert proof["cached_max_all_vocab_logit_gap"] <= proof["tolerance"]
    assert all(module.training is original for module, original in flags)


def test_recent_cannot_hide_bad_physical_history_behind_removed_wrappers():
    bb, steps, row = example(encode=False)
    steps[0].frame_times = (0., row["query_time"] + 1.)
    with pytest.raises(ValueError, match="causal decoded frame times"):
        factory(bb, "recent").prefix(steps, row)


@pytest.mark.parametrize("kwargs", [
    {"native_prefix": "unknown"},
    {"native_prefix": "recent", "mode": "full"},
    {"native_prefix": "recent", "recent_dense_steps": 1},
])
def test_factory_refuses_unsupported_prefix_contracts(kwargs):
    bb, _, _ = example(encode=False)
    arguments = {"native_prefix": "all", "mode": "grid", "pool_grid": (1, 1),
                 "recent_dense_steps": 2, **kwargs}
    with pytest.raises(ValueError):
        make_native_qa(bb, **arguments)
