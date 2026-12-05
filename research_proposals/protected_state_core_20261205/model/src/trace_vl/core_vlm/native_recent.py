"""Parameter-free native recent/all-prefix QA controls on shared observations.

Only LM LoRA trains. Importing the corrected T2 layout helper does not construct
any side reader, hook, bank, projection or carried language-model state.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .native import NativeVideoQALoss
from .native_generate import greedy_from_cache
from .qa import validate_steps
from .t2_native import recent_native_record


@torch.no_grad()
def generate_native(net, steps, record, *, max_new_tokens=16, eos_ids=None,
                    return_first_logits=False):
    """Fresh native cached decoding for either prefix, without gold embeddings."""
    embeds, positions, counter, _, _ = net.prefix(steps, record)
    if (embeds.shape[1] < 2 or not bool((positions[:, -1] == positions[0, -1]).all())
            or int(positions[0, -1]) + 1 != counter.pos):
        raise ValueError("native generation must finish at one text continuation position")
    bb = net.bb
    cache = bb.new_cache()
    bb.lm(embeds[:, :-1], positions[:, :-1], cache=cache, use_cache=True)
    tail = [int(record["native_layout"].inputs["input_ids"][0, -1])]
    return greedy_from_cache(bb, cache, int(positions[0, -1]), tail,
        max_new_tokens=max_new_tokens, eos_ids=eos_ids, return_first_logits=return_first_logits)


class NativePathVideoQALoss(NativeVideoQALoss):
    """Existing native all-prefix packing plus a portable cached decoder."""

    native_prefix = "all"

    def architecture_config(self):
        return {"architecture": "native-prefix-control-v1", "native_prefix": self.native_prefix,
                "mode": self.mode, "pool_grid": list(self.pool_grid),
                "recent_dense_steps": self.recent_dense_steps,
                "trainable_scope": "LM LoRA only", "added_parameters": 0,
                "side_readers": False, "carried_lm_state": False}

    def prefix(self, steps, record):
        embeds, positions, counter, answer, info = super().prefix(steps, record)
        return embeds, positions, counter, answer, {
            **info, "native_prefix": self.native_prefix, "observed_blocks": len(steps),
            "observed_frame_count": 2 * len(steps), "prefix_frame_count": 2 * len(steps),
            "observed_frame_times": [time for step in steps for time in step.frame_times],
            "observed_dense_visual_tokens": sum(len(step.tokens) for step in steps),
            "lm_prefix_frame_times": info["frame_times"],
            "lm_prefix_step_ends": info["step_ends"],
            "source_native_input_ids_sha256": record["native_layout"].audit.get("input_ids_sha256"),
            "side_readers": False, "carried_lm_state": False}

    def generate_native(self, steps, record, **kwargs):
        return generate_native(self, steps, record, **kwargs)

    def close(self):
        """Compatibility with evaluator lifecycle; no wrappers were installed."""


class NativeRecentVideoQALoss(NativePathVideoQALoss):
    """The exact T2 recent-only native input, with no side-memory machinery."""

    native_prefix = "recent"

    def __init__(self, backbone, *, recent_dense_steps=2, pool_grid=(4, 4),
                 answer_end_token_id=None):
        if type(recent_dense_steps) is not int or recent_dense_steps != 2:
            raise ValueError("native recent control protects exactly two dense blocks")
        super().__init__(backbone, mode="full", pool_grid=pool_grid,
                         answer_end_token_id=answer_end_token_id)
        self.recent_dense_steps = recent_dense_steps

    def prefix(self, steps, record):
        validate_steps(steps, record["query_time"], self.bb.hidden)
        recent, recent_record = recent_native_record(self.bb, steps, record, self.recent_dense_steps)
        packer = SimpleNamespace(bb=self.bb, mode="full", pool_grid=self.pool_grid,
                                 recent_dense_steps=0)
        embeds, positions, counter, answer, info = NativeVideoQALoss.prefix(packer, recent, recent_record)
        info = {**info, "protocol": "native-recent-prefix-qa-v1", "native_prefix": "recent",
                "recent_dense_steps": self.recent_dense_steps, "observed_blocks": len(steps),
                "observed_frame_count": 2 * len(steps), "prefix_frame_count": 2 * len(recent),
                "observed_frame_times": [time for step in steps for time in step.frame_times],
                "observed_dense_visual_tokens": sum(len(step.tokens) for step in steps),
                "historical_pooled_steps": 0, "historical_visual_tokens": 0,
                "dense_visual_tokens": info["visual_tokens_total"],
                "lm_prefix_frame_times": info["frame_times"],
                "lm_prefix_step_ends": info["step_ends"],
                "frame_times": [time for step in steps for time in step.frame_times],
                "step_ends": [step.end for step in steps],
                "prefix_step_indices": list(range(len(steps) - self.recent_dense_steps, len(steps))),
                "removed_historical_wrappers": len(steps) - self.recent_dense_steps,
                "source_native_input_ids_sha256": record["native_layout"].audit.get("input_ids_sha256"),
                "native_input_ids_sha256": recent_record["native_layout"].audit.get("input_ids_sha256"),
                "timestamp_text_seconds": recent_record["native_layout"].audit.get("timestamp_text_seconds"),
                "side_readers": False, "carried_lm_state": False}
        return embeds, positions, counter, answer, info


def make_native_qa(backbone, *, native_prefix="all", mode="grid", pool_grid=(4, 4),
                   recent_dense_steps=2, answer_end_token_id=None):
    """Construct matched native controls; never allocate trainable modules."""
    if native_prefix == "recent":
        if mode != "grid":
            raise ValueError("native recent control requires declared grid observation mode")
        return NativeRecentVideoQALoss(backbone, pool_grid=pool_grid,
            recent_dense_steps=recent_dense_steps, answer_end_token_id=answer_end_token_id)
    if native_prefix != "all":
        raise ValueError("native_prefix must be all or recent")
    return NativePathVideoQALoss(backbone, mode=mode, pool_grid=pool_grid,
        recent_dense_steps=recent_dense_steps, answer_end_token_id=answer_end_token_id)


@torch.no_grad()
def validate_native_path(net, steps, record):
    """Matched teacher-forced/cache parity; restore every mixed training flag."""
    if hasattr(net, "side_adapters") or hasattr(net, "temporal"):
        raise ValueError("native path validation requires no added reader/compressor")
    bb = net.bb
    if bb.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("native path parity is declared for FP32 or BF16")
    tolerance = 1e-5 if bb.dtype == torch.float32 else .05
    modules = [(module, module.training) for module in net.modules()]
    try:
        net.eval()
        if net.native_prefix == "recent":
            control_steps, control_record = recent_native_record(bb, steps, record, net.recent_dense_steps)
            control = NativeVideoQALoss(bb, mode="full", answer_end_token_id=net.answer_end_token_id)
        else:
            control_steps, control_record = steps, record
            control = NativeVideoQALoss(bb, mode=net.mode, pool_grid=net.pool_grid,
                recent_dense_steps=net.recent_dense_steps, answer_end_token_id=net.answer_end_token_id)
        actual_prefix = net.prefix(steps, record)
        native_prefix = control.prefix(control_steps, control_record)
        if (not torch.equal(actual_prefix[0], native_prefix[0])
                or not torch.equal(actual_prefix[1], native_prefix[1])
                or actual_prefix[2].pos != native_prefix[2].pos):
            raise RuntimeError("native prefix embeddings/positions differ")
        actual, targets, _ = net.answer_logits(steps, record)
        expected, expected_targets, _ = control.answer_logits(control_steps, control_record)

        def check(left, right, label):
            if (left.shape != right.shape or left.numel() < 1
                    or not bool(torch.isfinite(left).all() & torch.isfinite(right).all())):
                raise RuntimeError(f"{label}: finite matching logits required")
            gap = float((left.float() - right.float()).abs().max())
            if gap > tolerance or not torch.equal(left.argmax(-1), right.argmax(-1)):
                raise RuntimeError(f"{label}: native parity failed at gap {gap}")
            return gap

        if not torch.equal(targets, expected_targets):
            raise RuntimeError("native answer/EOS targets differ")
        full_gap = check(actual, expected, "teacher-forced")
        generated, first = generate_native(net, steps, record, max_new_tokens=1,
            eos_ids=net.answer_end_token_id, return_first_logits=True)
        reference, reference_first = generate_native(control, control_steps, control_record,
            max_new_tokens=1, eos_ids=net.answer_end_token_id, return_first_logits=True)
        cached_gap = check(first, reference_first, "cached")
        if generated != reference:
            raise RuntimeError("native cached generation differs")
        return {"passed": True, "protocol": "native-prefix-matched-parity-v1",
                "native_prefix": net.native_prefix, "dtype": str(bb.dtype), "tolerance": tolerance,
                "teacher_forced_max_all_vocab_logit_gap": full_gap,
                "cached_max_all_vocab_logit_gap": cached_gap,
                "target_ids": targets.tolist(), "cached_generation": generated,
                "observed_blocks": len(steps), "prefix_tokens": actual_prefix[0].shape[1],
                "prefix_visual_tokens": actual_prefix[4]["visual_tokens_total"],
                "added_parameters": 0, "side_readers": False, "carried_lm_state": False}
    finally:
        for module, training in modules:
            module.training = training
