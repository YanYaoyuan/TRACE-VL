"""Mixed-prefix training controls. Execute on the A100 host or in CI."""
import copy
import sys
from types import SimpleNamespace

import pytest
import torch
from test_core_vlm_native import tiny_example

from trace_vl.core_vlm.native import NativeVideoQALoss, encode_native
from trace_vl.core_vlm.qa import VisualStep
from trace_vl.core_vlm.temporal import attach_temporal
from trace_vl.core_vlm.train import gradient_norm, parameter_delta_norm, parameter_groups


def five_step_example():
    bb, layout, row = tiny_example()
    ids = torch.tensor([[5, *([1, 3, 3, 3, 3, 2, 8] * 5), 6, 7]])
    layout.inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                         mm_token_type_ids=torch.where(ids == 3, 2, 0),
                         video_grid_thw=torch.tensor([[5, 4, 4]]))
    layout.frame_times = [[float(i), i + .5] for i in range(5)]
    row["query_time"] = 4.5
    steps = [VisualStep(torch.randn(4, bb.hidden), (2, 2), pair[-1], tuple(pair))
             for pair in layout.frame_times]
    return bb, layout, row, steps


def test_native_frozen_vision_later_block_cannot_change_earlier_features():
    bb, layout, _ = tiny_example()
    original = encode_native(bb, layout)
    changed = copy.deepcopy(layout)
    pixels = changed.inputs["pixel_values_videos"]
    # Two 4x4 unmerged temporal grids: modify only the second two-frame block.
    pixels[16:] += 10
    modified = encode_native(bb, changed)
    torch.testing.assert_close(original[0].tokens, modified[0].tokens, atol=0, rtol=0)
    assert not torch.equal(original[1].tokens, modified[1].tokens)


def test_mixed_prefix_keeps_recent_dense_tokens_and_all_native_coordinates():
    bb, layout, row, steps = five_step_example()
    full, positions, *_ = NativeVideoQALoss(bb).prefix(steps, row)
    net = NativeVideoQALoss(bb, mode="grid", pool_grid=(1, 1), recent_dense_steps=2)
    actual, actual_positions, counter, _, meta = net.prefix(steps, row)
    spans = (layout.inputs["input_ids"][0] == 3).nonzero().flatten().split(4)
    removed = {int(i) for span in spans[:3] for i in span[1:]}
    kept = [i for i in range(full.shape[1]) if i not in removed]
    torch.testing.assert_close(actual_positions, positions[:, kept], atol=0, rtol=0)
    dense_native = {int(i) for span in spans[3:] for i in span}
    for packed_index, native_index in enumerate(kept):
        if native_index in dense_native or layout.inputs["input_ids"][0, native_index] != 3:
            torch.testing.assert_close(actual[:, packed_index], full[:, native_index], atol=0, rtol=0)
    assert meta["visual_tokens_per_step"] == [1, 1, 1, 4, 4]
    assert meta["visual_tokens_total"] == 11
    assert meta["historical_visual_tokens"] == 3 and meta["dense_visual_tokens"] == 8
    assert meta["recent_dense_steps"] == 2 and meta["historical_pooled_steps"] == 3
    # Compression must not renumber the native answer continuation.
    assert counter.state() == int(positions.max()) + 1


def test_causal_memory_mixed_prefix_starts_exact_and_recent_content_cannot_change_history():
    bb, _, row, steps = five_step_example()
    net = NativeVideoQALoss(bb, mode="grid", pool_grid=(1, 1), recent_dense_steps=2)
    expected, expected_positions, *_ = net.prefix(steps, row)
    attach_temporal(net, "causal-memory")
    actual, positions, *_ = net.prefix(steps, row)
    assert torch.equal(actual, expected) and torch.equal(positions, expected_positions)
    with torch.no_grad():
        net.temporal.up.weight.normal_(0, .02)
    before, *_ = net.prefix(steps, row)
    changed_steps = copy.copy(steps)
    changed_steps[-1] = copy.copy(steps[-1])
    changed_steps[-1].tokens = steps[-1].tokens + 10
    after, *_ = net.prefix(changed_steps, row)
    # The first two historical spans and their intervening text precede index 9.
    assert torch.equal(before[:, :9], after[:, :9])
    assert not torch.equal(before, after)


def test_answer_loss_jointly_updates_lora_and_memory_through_historical_features():
    bb, _, row, steps = five_step_example()
    bb.add_lora(2, 4, 0.)
    for step in steps:
        step.tokens.requires_grad_()
    net = NativeVideoQALoss(bb, mode="grid", pool_grid=(1, 1), recent_dense_steps=2,
                            answer_end_token_id=2)
    attach_temporal(net, "causal-memory")
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    groups = parameter_groups(params)
    optimizer = torch.optim.AdamW(params.values(), lr=1e-2, weight_decay=0.)
    for _ in range(2):
        net.zero_grad(set_to_none=True)
        loss, meta = net(steps, row)
        loss.backward()
        assert gradient_norm(groups["lora"]) > 0
        assert gradient_norm(groups["temporal"]) > 0
        assert all(p.grad is not None for p in groups["temporal"].values())
        assert steps[0].tokens.grad.abs().sum() > 0
        assert steps[-1].tokens.grad.abs().sum() > 0
        previous = {n: p.detach().clone() for n, p in params.items()}
        optimizer.step()
        assert parameter_delta_norm(groups["lora"], previous) > 0
        assert parameter_delta_norm(groups["temporal"], previous) > 0
        assert meta["visual_tokens_total"] == 11


def test_teacher_copies_mixed_layout_and_batch_metadata_counts_actual_tokens(monkeypatch):
    from trace_vl.core_vlm.preservation import original_answer_logits

    bb, _, row, steps = five_step_example()
    bb.add_lora(2, 4, 0.)
    net = NativeVideoQALoss(bb, mode="grid", pool_grid=(1, 1), recent_dense_steps=2)
    _, batched_meta = net([steps, steps], [row, row])
    assert batched_meta["visual_tokens_total"] == 22
    assert batched_meta["dense_visual_tokens"] == 16
    assert batched_meta["historical_visual_tokens"] == 6
    seen = []

    def capture(self, *_args):
        seen.append(self.recent_dense_steps)
        return torch.zeros(1, 1, 64), torch.zeros(1, dtype=torch.long), {}

    monkeypatch.setattr(NativeVideoQALoss, "answer_logits", capture)
    teacher = original_answer_logits(net, steps, row)
    assert seen == [2] and not teacher.requires_grad


def test_cli_and_old_checkpoint_compression_defaults(monkeypatch):
    from trace_vl.core_vlm import evaluate, train
    from trace_vl.core_vlm.experiment import shared_args

    basic = ["--model", "base", "--manifest", "manifest", "--out", "out"]
    captured = []
    monkeypatch.setattr(train, "run", captured.append)
    monkeypatch.setattr(sys, "argv", ["train", *basic])
    train.main()
    assert captured[-1].recent_dense_steps == 0 and captured[-1].temporal == "none"
    monkeypatch.setattr(sys, "argv", ["train", *basic, "--temporal", "causal-memory",
                                      "--recent-dense-steps", "2"])
    train.main()
    assert captured[-1].recent_dense_steps == 2 and captured[-1].temporal == "causal-memory"
    monkeypatch.setattr(evaluate, "run", captured.append)
    monkeypatch.setattr(sys, "argv", ["evaluate", *basic, "--recent-dense-steps", "2"])
    evaluate.main()
    assert captured[-1].recent_dense_steps == 2
    args = SimpleNamespace(mode="grid", pool_grid=[4, 4])
    evaluate.check_compression_config({"mode": "grid", "pool_grid": [4, 4]}, args)
    args.recent_dense_steps = 2
    with pytest.raises(ValueError, match="compression differs"):
        evaluate.check_compression_config({"mode": "grid", "pool_grid": [4, 4]}, args)
    cfg = dict(model="base", steps=16, pixels=65536, pool_grid=[4, 4],
               timestamp_policy="native-index-fps")
    assert "--recent-dense-steps" not in shared_args(cfg, "manifest")
    assert shared_args({**cfg, "recent_dense_steps": 2}, "manifest")[-2:] == ["--recent-dense-steps", "2"]


def test_frozen_dense_feature_cache_is_shared_across_packing_choices(tmp_path):
    from trace_vl.core_vlm.feature_cache import SharedVisionSamples

    bb = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
    args = SimpleNamespace(feature_cache=str(tmp_path), native_check=False)
    run = dict(config=dict(steps=16, pixels=65536, timestamp_policy="native-index-fps"),
               manifest_sha256="manifest", ids=["q"], videos={"video": "hash"}, model="base",
               torch="fixed", transformers="fixed", code={name: "hash" for name in (
                   "native.py", "data.py", "feature_cache.py", "../v3/backbone.py")})
    row = dict(id="q", video="video")
    pooled = SharedVisionSamples(bb, args, [row], run)
    mixed = SharedVisionSamples(bb, args, [row], {**run, "config": {**run["config"], "recent_dense_steps": 2}})
    assert pooled.root == mixed.root


def test_mixed_layout_rejects_unused_trainable_memory():
    bb, _, row, steps = five_step_example()
    net = NativeVideoQALoss(bb, mode="grid", pool_grid=(1, 1), recent_dense_steps=3)
    attach_temporal(net, "causal-memory")
    with pytest.raises(ValueError, match="three pooled historical blocks"):
        net.prefix(steps, row)
