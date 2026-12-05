"""Native grid QA with explicit, checkpoint-safe protected-state phase context.

Frozen visual producers and their cache identities are unchanged. The only new
LM behavior is installed by the separately authenticated protected-state
operator, and every call carries its immutable boundary and sequence offset.
"""
from __future__ import annotations

from types import MethodType

import torch

from trace_vl.v3.positions import PositionCounter

from .native_generate import _eos_ids
from .native_recent import NativePathVideoQALoss
from .protected_state_torchops import ProtectedStateContext


def visual_boundary(backbone, steps, record, metadata, prefix_tokens):
    """Count through the final native vision_end after actual grid pooling."""
    ids = record["native_layout"].inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("protected state requires one unpadded native prefix")
    visual = (ids[0] == backbone.video_token).nonzero().flatten()
    dense = [step.grid[0] * step.grid[1] for step in steps]
    emitted = metadata["visual_tokens_per_step"]
    if len(visual) != sum(dense) or len(emitted) != len(dense):
        raise ValueError("actual dense/native pooled visual spans differ")
    raw_end = int(visual[-1]) + 1
    if raw_end >= ids.shape[1] or int(ids[0, raw_end]) != backbone.vision_end:
        raise ValueError("final visual span must end at the native vision_end token")
    removed = sum(dense) - sum(emitted)
    boundary = raw_end + 1 - removed
    if removed < 0 or not 0 < boundary < prefix_tokens:
        raise ValueError("actual post-pooling native visual boundary is invalid")
    return {"native_visual_end_boundary": boundary,
            "native_visual_end_raw_boundary": raw_end + 1,
            "native_visual_removed_placeholders": removed,
            "protected_context_boundary_policy": "count_after_final_native_vision_end_in_actual_pooled_prefix"}


class ProtectedNativeVideoQALoss(NativePathVideoQALoss):
    """Train the new QA-only post-norm head gates and LM LoRA together."""

    def __init__(self, backbone, *, arm, backend_contract, answer_end_token_id=None):
        super().__init__(backbone, mode="grid", pool_grid=(4, 4), recent_dense_steps=2,
                         answer_end_token_id=answer_end_token_id)
        if arm not in ("protected", "capacity"):
            raise ValueError("explicit protected/capacity architecture arm required")
        layers = backend_contract.get("selected_layer_indices")
        if layers != [24, 25, 26] or any(backbone.layer_types[index] != "linear_attention" for index in layers):
            raise ValueError("the fixed three native GDN layers are required")
        self.arm, self.backend_contract = arm, backend_contract
        self.selected_layer_indices = tuple(layers)
        self._original_lm = backbone.lm
        if getattr(backbone, "_trace_protected_lm_owner", None) is not None:
            raise ValueError("backbone already has a protected LM owner")
        owner = id(self)
        original = self._original_lm

        def contextual_lm(bb, embeds, positions, cache=None, use_cache=True,
                          attention_mask=None, protected_state_context=None):
            if protected_state_context is None:
                return original(embeds, positions, cache=cache, use_cache=use_cache,
                                attention_mask=attention_mask)
            if not isinstance(protected_state_context, ProtectedStateContext):
                raise ValueError("explicit immutable protected-state context required")
            protected_state_context.validate(int(embeds.shape[1]))
            if positions.ndim == 2:
                positions = positions.view(3, 1, -1)
            if embeds.shape[0] != 1 or positions.shape != (3, 1, embeds.shape[1]):
                raise ValueError("protected native QA requires one unpadded sequence")
            if attention_mask is not None and not bool(attention_mask.all()):
                raise ValueError("protected native QA does not admit padded phase boundaries")
            if use_cache and cache is None:
                raise ValueError("cached protected generation requires a caller-owned fresh cache")
            out = bb.language_model(inputs_embeds=embeds, position_ids=positions.to(bb.device),
                attention_mask=attention_mask, past_key_values=cache, use_cache=use_cache,
                protected_state_context=protected_state_context)
            return out.last_hidden_state

        backbone.lm = MethodType(contextual_lm, backbone)
        backbone._trace_protected_lm_owner = owner
        try:
            from .protected_state import attach_protected_state
            controller = attach_protected_state(self, arm=arm, selected_layer_indices=layers,
                                                backend_contract=backend_contract)
            object.__setattr__(self, "_protected_controller", controller)
        except BaseException:
            self._restore_lm()
            raise

    def _restore_lm(self):
        if getattr(self.bb, "_trace_protected_lm_owner", None) == id(self):
            self.bb.lm = self._original_lm
            del self.bb._trace_protected_lm_owner

    def close(self):
        try:
            controller = getattr(self, "_protected_controller", None)
            if controller is not None:
                controller.close()
        finally:
            self._restore_lm()

    def architecture_config(self):
        return {**super().architecture_config(),
                "architecture": "native-qa-protected-GDN-readout-v1", "protected_state_arm": self.arm,
                "selected_layer_indices": list(self.selected_layer_indices),
                "trainable_scope": "LM LoRA plus matched QA-only post-norm per-head gates",
                "operator": self._protected_controller.architecture_config(),
                "added_parameters": sum(parameter.numel() for parameter in self.protected_adapters.parameters()),
                "extra_visual_tokens": 0, "carried_lm_state": False,
                "phase_context": "immutable boundary/sequence-token offset; explicit LM/text/decoder/GDN kwargs",
                "QA_cache_scope": "one disposable native cache per question; private E/Q slots per selected layer"}

    def prefix(self, steps, record):
        embeds, positions, counter, answer, info = super().prefix(steps, record)
        boundary = visual_boundary(self.bb, steps, record, info, int(embeds.shape[1]))
        return embeds, positions, counter, answer, {**info, **boundary,
            "protected_state_arm": self.arm, "extra_visual_tokens": 0}

    def answer_logits(self, steps, record):
        embeds, positions, counter, answer, metadata = self.prefix(steps, record)
        answer_ids = self.bb.ids(answer)
        if not answer_ids:
            raise ValueError("tokenizer produced an empty answer")
        if self.answer_end_token_id is not None:
            answer_ids = answer_ids + [self.answer_end_token_id]
        start = embeds.shape[1] - 1
        if len(answer_ids) > 1:
            embeds = torch.cat([embeds, self.bb.embed_ids(answer_ids[:-1])], 1)
            positions = torch.cat([positions, counter.text(len(answer_ids) - 1, self.bb.device)], 1)
        context = ProtectedStateContext(boundary=metadata["native_visual_end_boundary"], token_offset=0)
        hidden = self.bb.lm(embeds, positions, cache=None, use_cache=False,
                            protected_state_context=context)
        logits = self.bb.logits(hidden[:, start:]).float()
        targets = torch.tensor(answer_ids, dtype=torch.long, device=logits.device)
        return logits, targets, {**metadata, "answer_tokens": len(answer_ids), "sequence_tokens": int(embeds.shape[1])}

    def answer_logits_batch(self, steps, records):
        if len(records) != 1 or len(steps) != 1:
            raise ValueError("the protected-state contract fixes microbatch one")
        logits, targets, metadata = self.answer_logits(steps[0], records[0])
        return [logits], [targets], [metadata]

    @torch.no_grad()
    def generate_native(self, steps, record, *, max_new_tokens=16, eos_ids=None,
                        return_first_logits=False):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("positive raw greedy generation budget required")
        embeds, positions, counter, _, info = self.prefix(steps, record)
        if (embeds.shape[1] < 2 or not bool((positions[:, -1] == positions[0, -1]).all())
                or int(positions[0, -1]) + 1 != counter.pos):
            raise ValueError("native generation must end at one text continuation position")
        boundary = info["native_visual_end_boundary"]
        cache = self.bb.new_cache()
        self.bb.lm(embeds[:, :-1], positions[:, :-1], cache=cache, use_cache=True,
            protected_state_context=ProtectedStateContext(boundary, 0))
        offset = int(embeds.shape[1]) - 1
        inputs = [int(record["native_layout"].inputs["input_ids"][0, -1])]
        cursor = PositionCounter(int(positions[0, -1]))
        stops = _eos_ids(self.bb, eos_ids)
        generated, stop_token, first_logits = [], None, None
        for index in range(max_new_tokens):
            hidden = self.bb.lm(self.bb.embed_ids(inputs), cursor.text(len(inputs), self.bb.device),
                cache=cache, use_cache=True, protected_state_context=ProtectedStateContext(boundary, offset))
            offset += len(inputs)
            logits = self.bb.logits(hidden[:, -1:])
            if logits.ndim != 3 or logits.shape[:2] != (1, 1) or not bool(torch.isfinite(logits).all()):
                raise ValueError("one finite full-vocabulary logit vector is required")
            values = logits[0, 0].float()
            if any(token >= len(values) for token in stops):
                raise ValueError("EOS ID is outside the model vocabulary")
            if index == 0 and return_first_logits:
                first_logits = values.detach().clone()
            token = int(values.argmax().item())
            if token in stops:
                stop_token = token
                break
            generated.append(token)
            inputs = [token]
        stopped = stop_token is not None
        result = {"token_ids": generated, "response": self.bb.tokenizer.decode(generated, skip_special_tokens=True),
            "eos": stopped, "truncated": not stopped, "stop_reason": "eos" if stopped else "max_new_tokens",
            "stop_token_id": stop_token, "predicted_tokens": len(generated) + int(stopped),
            "max_new_tokens": max_new_tokens}
        return (result, first_logits) if return_first_logits else result


def make_protected_state_qa(backbone, arm, backend_contract, *, answer_end_token_id=None):
    return ProtectedNativeVideoQALoss(backbone, arm=arm, backend_contract=backend_contract,
                                     answer_end_token_id=answer_end_token_id)
