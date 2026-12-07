"""Native F plus two explicitly scoped temporal-attention calibrators."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .conditional_calibration import LAYERS, CalibrationContext, HistoricalCalibration, install_calibration
from .native_generate import greedy_from_cache
from .native_recent import NativePathVideoQALoss

HF_SOURCE_SHA256 = "b4b17fe08d8d54da34a0fce78639666279ae7fd0a9e4ec06fce6602774707ca3"


def load_calibration_parameters(net, checkpoint):
    """Exact future evaluator load, after the parent authenticates complete.json."""
    state = torch.load(Path(checkpoint) / "training.pt", map_location="cpu", weights_only=True)
    prefix = "calibrators."
    saved = {name[len(prefix):]: value for name, value in state["parameters"].items() if name.startswith(prefix)}
    expected = net.calibrators.state_dict()
    if not saved or saved.keys() != expected.keys():
        raise ValueError("calibration checkpoint parameter names differ")
    for name, value in saved.items():
        target = expected[name]
        if (not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype
                or not bool(torch.isfinite(value).all())):
            raise ValueError("calibration checkpoint shape/dtype/finite contract differs")
    net.calibrators.load_state_dict(saved, strict=True)
    if any(not torch.equal(value.detach().cpu(), saved[name]) for name, value in net.calibrators.state_dict().items()):
        raise ValueError("calibration checkpoint copy was not exact")


def build_native_context(backbone, steps, record, info, prefix_tokens, sequence_tokens):
    """Map F's actual pooled sequence slots back to immutable source intervals.

    Question tokenization must match a unique exact tail subsequence. Unknown
    processor/tokenizer boundaries fail closed instead of guessing a mask. No
    reference answer, option correctness or future answer positions enter this
    source-address construction.
    """
    layout = record["native_layout"]
    ids = layout.inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or len(steps) < 2:
        raise ValueError("factory supports one unpadded native example with recent2")
    tokens = ids[0].tolist()
    visual_indices = [index for index, token in enumerate(tokens) if token == backbone.video_token]
    native_counts = [step.grid[0] * step.grid[1] for step in steps]
    counts = info["visual_tokens_per_step"]
    if len(visual_indices) != sum(native_counts) or len(counts) != len(steps):
        raise ValueError("native source visual placeholders differ")
    history = len(steps) - 2
    if counts[:history] != [16] * history or counts[history:] != native_counts[history:]:
        raise ValueError("requires exact F fixed4x4 history plus native dense recent2")
    labels, text_positions = [], {}
    cursor = offset = 0
    final_visual_end = 0
    for index, (native_count, emitted) in enumerate(zip(native_counts, counts, strict=True)):
        chunk = visual_indices[offset:offset + native_count]
        lo, hi = chunk[0], chunk[-1] + 1
        if hi - lo != len(chunk):
            raise ValueError("native visual block must be contiguous")
        for original in range(cursor, lo):
            text_positions[original] = len(labels)
            labels.append(-1)
        labels.extend([index if index < history else -1] * emitted)
        cursor, offset, final_visual_end = hi, offset + native_count, hi
    for original in range(cursor, len(tokens)):
        text_positions[original] = len(labels)
        labels.append(-1)
    if len(labels) != prefix_tokens:
        raise ValueError("pooled native sequence length differs from source-slot map")
    question = backbone.ids(layout.question)
    if not question:
        raise ValueError("empty native question tokenization")
    starts = [index for index in range(final_visual_end, len(tokens) - len(question) + 1)
              if tokens[index:index + len(question)] == question]
    if len(starts) != 1 or starts[0] not in text_positions:
        raise ValueError("exact unique native question boundary is unavailable; no fallback mask")
    question_start = text_positions[starts[0]]
    if sequence_tokens < question_start + 1:
        raise ValueError("sequence ends before the native question")
    intervals = tuple(tuple(float(time) for time in step.frame_times) for step in steps[:history])
    active = tuple(index >= question_start for index in range(sequence_tokens))
    return CalibrationContext((tuple(labels),), (intervals,), (float(record["query_time"]),), (active,))


class CalibratedNativeVideoQALoss(NativePathVideoQALoss):
    """Full F input, common native LM LoRA and two small temporal calibrators."""

    def __init__(self, backbone, *, mode="conserved", answer_end_token_id=None, strict_hf=True):
        super().__init__(backbone, mode="grid", pool_grid=(4, 4), recent_dense_steps=2,
                         answer_end_token_id=answer_end_token_id)
        config = backbone.model.config.text_config
        self.calibrators = nn.ModuleDict({str(index): HistoricalCalibration(
            config.num_attention_heads, config.head_dim, mode).to(backbone.device) for index in LAYERS})
        self.patch = install_calibration(backbone, self.calibrators, strict_hf=strict_hf)
        if strict_hf and self.patch.identity["native_attention_source_sha256"] != HF_SOURCE_SHA256:
            self.patch.close()
            raise ValueError("native attention source differs from the authenticated F256 baseline")

    def close(self):
        self.patch.close()

    def architecture_config(self):
        return {**super().architecture_config(), "architecture": "conditional-native-history-calibration-prototype-v1",
                "calibration": self.patch.identity, "trainable_scope": "same native LM LoRA plus calibrators",
                "added_parameters": sum(value.numel() for value in self.calibrators.parameters()),
                "novelty": "unestablished; conditional-softmax calibration experimental hypothesis"}

    def _lm(self, embeds, positions, context, *, cache=None, use_cache=False):
        if positions.ndim == 2:
            positions = positions[:, None]
        if positions.shape != (3, embeds.shape[0], embeds.shape[1]):
            raise ValueError("native M-RoPE coordinates must match the current call")
        result = self.bb.language_model(inputs_embeds=embeds, position_ids=positions,
            past_key_values=cache, use_cache=use_cache, calibration_context=context)
        return result.last_hidden_state

    def answer_logits(self, steps, record):
        embeds, positions, counter, answer, info = self.prefix(steps, record)
        prefix_tokens = embeds.shape[1]
        target = self.bb.ids(answer)
        if not target:
            raise ValueError("empty answer tokenization")
        if self.answer_end_token_id is not None:
            target = target + [self.answer_end_token_id]
        if len(target) > 1:
            embeds = torch.cat((embeds, self.bb.embed_ids(target[:-1])), 1)
            positions = torch.cat((positions, counter.text(len(target) - 1, self.bb.device)), 1)
        context = build_native_context(self.bb, steps, record, info, prefix_tokens, embeds.shape[1])
        hidden = self._lm(embeds, positions, context)
        logits = self.bb.logits(hidden[:, prefix_tokens - 1:]).float()
        targets = torch.tensor(target, dtype=torch.long, device=logits.device)
        return logits, targets, {**info, "answer_tokens": len(target), "sequence_tokens": embeds.shape[1]}

    def answer_logits_batch(self, steps, records):
        if not records or len(steps) != len(records):
            raise ValueError("nonempty matching independent examples required")
        values = [self.answer_logits(visual, record) for visual, record in zip(steps, records, strict=True)]
        return tuple([value[index] for value in values] for index in range(3))

    @torch.no_grad()
    def generate_native(self, steps, record, *, max_new_tokens=8, eos_ids=None, return_first_logits=False,
                        return_context_audit=False):
        embeds, positions, _, _, info = self.prefix(steps, record)
        if embeds.shape[1] < 2 or not bool((positions[:, -1] == positions[0, -1]).all()):
            raise ValueError("generation must end at one native text continuation position")
        context = build_native_context(self.bb, steps, record, info, embeds.shape[1], embeds.shape[1] - 1)
        cache = self.bb.new_cache()
        self._lm(embeds[:, :-1], positions[:, :-1], context, cache=cache, use_cache=True)
        view = _DecodeView(self, context.with_active_queries(((True,),)))
        tail = [int(record["native_layout"].inputs["input_ids"][0, -1])]
        generated = greedy_from_cache(view, cache, int(positions[0, -1]), tail,
            max_new_tokens=max_new_tokens, eos_ids=eos_ids, return_first_logits=return_first_logits)
        if not return_context_audit:
            return generated
        from .calibration_generation import generation_context_proof
        proof = generation_context_proof(context,
            question_token_ids=self.bb.ids(record["native_layout"].question),
            prefix_tokens=embeds.shape[1], prefill_tokens=embeds.shape[1] - 1)
        if return_first_logits:
            result, first = generated
            return {**result, "calibration_context": proof}, first
        return {**generated, "calibration_context": proof}

    @torch.no_grad()
    def generate(self, steps, record, max_new_tokens=8, *, return_choice=False):
        result, logits = self.generate_native(steps, record, max_new_tokens=max_new_tokens,
            eos_ids=self.answer_end_token_id, return_first_logits=True)
        if not return_choice:
            return result["token_ids"]
        letters = [self.bb.ids(chr(65 + i)) for i in range(len(record["options"]))]
        if any(len(value) != 1 for value in letters):
            raise ValueError("option scores require single-token letters")
        return result["token_ids"], int(logits[[value[0] for value in letters]].argmax())


class _DecodeView:
    def __init__(self, net, context):
        self.net, self.context = net, context
        self.model, self.tokenizer, self.device = net.bb.model, net.bb.tokenizer, net.bb.device

    def embed_ids(self, ids):
        return self.net.bb.embed_ids(ids)

    def logits(self, hidden):
        return self.net.bb.logits(hidden)

    def lm(self, embeds, positions, cache):
        if embeds.shape[1] != 1:
            raise ValueError("only exact last-prefix-token and one-token autoregressive cache calls are admitted")
        return self.net._lm(embeds, positions, self.context, cache=cache, use_cache=True)
