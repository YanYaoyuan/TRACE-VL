"""Real tiny Qwen hybrid integration, not a video-understanding benchmark."""
from types import SimpleNamespace

import pytest
import torch

from trace_vl.core_vlm.native import NativeLayout, NativeVideoQALoss, encode_native
from trace_vl.core_vlm.qa import VisualStep
from trace_vl.core_vlm.t2_native import (
    T2NativeVideoQALoss,
    choose_adapter_layers,
    recent_native_record,
)
from trace_vl.v3.backbone import Backbone


def example(blocks=5, *, encode=True, lora=False):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"]),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
            patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
            out_hidden_size=32, num_position_embeddings=64),
        image_token_id=4, video_token_id=3, vision_start_token_id=1, vision_end_token_id=2)
    torch.manual_seed(12)
    bb = Backbone.__new__(Backbone)
    bb.model = Qwen3_5ForConditionalGeneration(config).eval()
    bb.model.requires_grad_(False)
    bb.model.generation_config.eos_token_id = 2
    bb.device, bb.dtype, bb.hidden = torch.device("cpu"), torch.float32, 32
    bb.video_token, bb.vision_start, bb.vision_end = 3, 1, 2
    bb.ids = lambda text: [9 + ord(c) % 50 for c in text]
    bb.tokenizer = SimpleNamespace(decode=lambda ids, **_: " ".join(map(str, ids)))
    bb.text_config = config.text_config
    bb.layer_types = list(config.text_config.layer_types)
    bb.full_layers, bb.linear_layers = [1, 3], [0, 2]
    bb.peft = None
    times = [[float(i) + .2, float(i) + .8] for i in range(blocks)]
    seconds = [sum(pair) / 2 for pair in times]
    token_ids = [5]
    for timestamp in seconds:
        token_ids += bb.ids(f"<{timestamp:.1f} seconds>") + [1] + [3] * 4 + [2]
    token_ids += [6, 7]
    ids = torch.tensor([token_ids])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
              "mm_token_type_ids": torch.where(ids == 3, 2, 0),
              "video_grid_thw": torch.tensor([[blocks, 4, 4]]),
              "pixel_values_videos": torch.randn(blocks * 16, 3 * 2 * 16 * 16)}
    layout = NativeLayout(inputs, times, "Action?", {"timestamp_text_seconds": seconds})
    row = {"question": "Action?", "answer_text": "run", "query_time": times[-1][-1],
           "video": "fixture-video", "native_layout": layout}
    if encode:
        steps = encode_native(bb, layout)
    else:
        steps = [VisualStep(torch.randn(4, 32), (2, 2), pair[-1], tuple(pair)) for pair in times]
    if lora:
        bb.add_lora(2, 4, dropout=0.)
    return bb, steps, row


def net_for(bb, **kwargs):
    return T2NativeVideoQALoss(bb, width=8, pool_grid=(1, 1),
                             answer_end_token_id=2, **kwargs)


def test_real_4b_layer_selection_is_15_27_and_parameter_paths_are_preserved():
    kinds = ["linear_attention"] * 32
    for index in range(3, 32, 4):
        kinds[index] = "full_attention"
    fake = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(
        text_config=SimpleNamespace(layer_types=kinds))))
    assert choose_adapter_layers(fake) == (15, 27)
    bb, _, _ = example(encode=False, lora=True)
    original = set(dict(bb.model.named_parameters()))
    net = net_for(bb)
    assert set(dict(bb.model.named_parameters())) == original
    trainable = {name for name, value in net.named_parameters() if value.requires_grad}
    assert any("lora_" in name for name in trainable)
    assert any(name.startswith("side_adapters.") for name in trainable)
    assert all("lora_" in name or name.startswith("side_adapters.") for name in trainable)
    net.close()


def test_recent_prefix_removes_complete_old_wrappers_and_matches_native_hf_logits():
    bb, steps, row = example()
    recent, recent_row = recent_native_record(bb, steps, row)
    net = net_for(bb)
    embeds, positions, _, _, info = net.prefix(steps, row)
    control = NativeVideoQALoss(bb, answer_end_token_id=2)
    expected, expected_positions, *_ = control.prefix(recent, recent_row)
    assert torch.equal(embeds, expected) and torch.equal(positions, expected_positions)
    assert info["visual_tokens_total"] == 8 and info["historical_visual_tokens"] == 0
    assert info["bank_blocks"] == len(steps) and info["bank_historical_blocks"] == 3
    reduced = recent_row["native_layout"].inputs
    expected_ids = [5]
    for seconds in row["native_layout"].audit["timestamp_text_seconds"][-2:]:
        expected_ids += bb.ids(f"<{seconds:.1f} seconds>") + [1] + [3] * 4 + [2]
    expected_ids += [6, 7]
    assert reduced["input_ids"][0].tolist() == expected_ids
    assert reduced["video_grid_thw"][0].tolist() == [2, 4, 4]
    actual, targets, _ = net.answer_logits(steps, row)
    native = {**reduced,
              "pixel_values_videos": row["native_layout"].inputs["pixel_values_videos"][-32:]}
    native["input_ids"] = torch.cat([native["input_ids"], targets[:-1][None]], 1)
    native["attention_mask"] = torch.ones_like(native["input_ids"])
    native["mm_token_type_ids"] = torch.cat([
        native["mm_token_type_ids"], torch.zeros(1, len(targets) - 1, dtype=torch.long)], 1)
    reference = bb.model(**native, use_cache=False).logits[:, -len(targets):].float()
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
    # Existing recent-only layouts are accepted without reparsing or resampling.
    assert recent_native_record(bb, steps, recent_row)[1] is recent_row
    net.close()


def test_bank_is_capped_question_blind_chronological_and_keeps_actual_midpoints():
    bb, steps, row = example(blocks=74, encode=False)
    net = net_for(bb)
    bank, times, selected = net.memory_bank(steps, row)
    other = {**row, "question": "Unrelated question?", "answer_text": "different", "id": "other-qa"}
    second, second_times, second_selected = net.memory_bank(steps, other)
    assert len(selected) == 66 and selected[-2:] == [72, 73]
    assert selected == sorted(set(selected)) == second_selected
    assert torch.equal(bank, second) and torch.equal(times, second_times)
    assert times.tolist() == [sum(steps[i].frame_times) / 2 for i in selected]
    assert bank.shape == (66, 1, 32)
    with pytest.raises(ValueError, match="end before the query"):
        net.memory_bank(steps, {**row, "query_time": steps[-1].end - .01})
    net.close()


def test_inner_reader_and_lora_receive_real_qa_gradients_after_output_warmup():
    bb, steps, row = example(encode=False, lora=True)
    net = net_for(bb)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.002)
    first, _ = net.forward_features(steps, row)
    first.backward()
    for adapter in net.side_adapters.values():
        assert adapter.out.weight.grad is not None and adapter.out.weight.grad.abs().sum() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    second, _ = net(steps, row)
    second.backward()
    for adapter in net.side_adapters.values():
        for name in ("query_down.weight", "bank_down.weight", "relation_a.weight", "interaction_a.weight"):
            grad = dict(adapter.named_parameters())[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    lora = [p.grad for name, p in net.named_parameters() if "lora_" in name]
    assert any(g is not None and g.abs().sum() > 0 for g in lora)
    net.close()


def test_checkpoint_recompute_uses_each_forward_own_memory_without_context_leak():
    bb, steps, row = example(encode=False, lora=True)
    net = net_for(bb)
    bb.enable_checkpointing()
    with torch.no_grad():
        for adapter in net.side_adapters.values():
            adapter.out.weight.normal_(std=.005)
    altered = [VisualStep(s.tokens + .03 * torch.randn_like(s.tokens), s.grid, s.end, s.frame_times)
               for s in steps]
    parameters = {n: p for n, p in net.named_parameters() if p.requires_grad}
    for visual in (steps, altered):
        loss, _ = net(visual, row)
        loss.backward()
    expected = {n: p.grad.detach().clone() for n, p in parameters.items()}
    net.zero_grad(set_to_none=True)
    first, _ = net(steps, row)
    second, _ = net(altered, row)
    (first + second).backward()
    for name, parameter in parameters.items():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        torch.testing.assert_close(parameter.grad, expected[name], atol=2e-6, rtol=2e-4)
    net.close()


def test_zero_adapter_cached_generation_matches_native_recent_recomputation_and_ignores_gold():
    bb, steps, row = example(encode=False)
    net = net_for(bb)
    recent, recent_row = recent_native_record(bb, steps, row)
    control = NativeVideoQALoss(bb, answer_end_token_id=2)
    expected = control.generate(recent, recent_row, max_new_tokens=3)
    actual, logits = net.generate_native(steps, row, max_new_tokens=3,
        eos_ids=2, return_first_logits=True)
    assert actual["token_ids"] == expected and logits.shape == (64,)
    changed = net.generate_native(steps, {**row, "answer_text": "completely different gold"},
                                 max_new_tokens=3, eos_ids=2)
    assert changed == actual
    net.close()


def test_reader_checkpoint_roundtrip_and_architecture_mismatch_fail_closed(tmp_path):
    bb, steps, row = example(encode=False)
    net = net_for(bb)
    with torch.no_grad():
        for adapter in net.side_adapters.values():
            adapter.out.weight.normal_(std=.01)
    expected, _, _ = net.answer_logits(steps, row)
    path = tmp_path / "side-adapters.pt"
    net.save_side_adapters(path)
    with torch.no_grad():
        for adapter in net.side_adapters.values():
            adapter.out.weight.zero_()
    net.load_side_adapters(path)
    actual, _, _ = net.answer_logits(steps, row)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    saved = torch.load(path, weights_only=True)
    saved["config"]["writer_seed"] += 1
    torch.save(saved, path)
    with pytest.raises(ValueError, match="architecture identity"):
        net.load_side_adapters(path)
    net.close()


def test_corrupted_timestamp_wrapper_is_rejected_instead_of_retaining_old_text():
    bb, steps, row = example(encode=False)
    row["native_layout"].inputs["input_ids"][0, 1] = 63
    with pytest.raises(ValueError, match="unrecognized native"):
        recent_native_record(bb, steps, row)


def display_wrapper_example(seconds, display):
    """Reversible local character tokenizer; no model files or downloads."""
    def encode(text):
        return [ord(char) + 100 for char in text]

    audited = [1., 2., seconds, seconds + 10.]
    displays = ["1.0", "2.0", display, f"{seconds + 10.:.1f}"]
    bb = SimpleNamespace(ids=encode, video_token=3, vision_start=1, vision_end=2,
        tokenizer=SimpleNamespace(decode=lambda ids, **_: "".join(
            chr(value - 100) for value in ids if value >= 100)))
    token_ids = [5]
    for value in displays:
        token_ids += encode(f"<{value} seconds>") + [1] + [3] * 16 + [2]
    token_ids += [6, 7]
    ids = torch.tensor([token_ids])
    times = [[value - .2, value + .2] for value in audited]
    steps = [VisualStep(torch.zeros(16, 8), (4, 4), pair[-1], tuple(pair)) for pair in times]
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
              "mm_token_type_ids": torch.where(ids == 3, 2, 0),
              "video_grid_thw": torch.tensor([[4, 8, 8]])}
    layout = NativeLayout(inputs, times, "Action?", {"timestamp_text_seconds": audited})
    row = {"native_layout": layout, "query_time": times[-1][-1],
           "question": "Action?", "answer_text": "run"}
    return bb, steps, row, displays


@pytest.mark.parametrize("seconds,display", [
    (50.050000000000004, "50.0"),
    (50.049999999999997, "50.1"),
    (9.950000000000001, "9.9"),
    (9.949999999999999, "10.0"),
])
def test_timestamp_display_half_ties_preserve_actual_tokens_and_native_clock(seconds, display):
    bb, steps, row, displays = display_wrapper_example(seconds, display)
    original_ids = row["native_layout"].inputs["input_ids"].clone()
    physical_times = [tuple(step.frame_times) for step in steps]
    recent, record = recent_native_record(bb, steps, row)
    expected = [5]
    for value in displays[-2:]:
        expected += bb.ids(f"<{value} seconds>") + [1] + [3] * 16 + [2]
    expected += [6, 7]
    actual = record["native_layout"]
    assert actual.inputs["input_ids"][0].tolist() == expected
    assert actual.audit["timestamp_text_seconds"] == [seconds, seconds + 10.]
    assert actual.audit["t2_timestamp_display_seconds"] == [float(value) for value in displays[-2:]]
    assert actual.audit["t2_timestamp_display_tolerance_seconds"] == .050001
    assert torch.equal(row["native_layout"].inputs["input_ids"], original_ids)
    assert [tuple(step.frame_times) for step in steps] == physical_times
    assert recent == steps[-2:] and record["query_time"] == row["query_time"]


@pytest.mark.parametrize("display", [
    "50.2", "500.0", "-50.0", "nan", "50.00", "50.0 seconds><50.0",
])
def test_timestamp_display_fix_does_not_accept_far_malformed_or_duplicate_wrappers(display):
    bb, steps, row, _ = display_wrapper_example(50.050000000000004, display)
    with pytest.raises(ValueError, match="unrecognized native"):
        recent_native_record(bb, steps, row)
