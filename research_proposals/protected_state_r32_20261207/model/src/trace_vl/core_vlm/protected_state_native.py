"""Native grid QA with explicit, checkpoint-safe protected-state phase context.

Frozen visual producers and their cache identities are unchanged. The only new
LM behavior is installed by the separately authenticated protected-state
operator, and every call carries its immutable boundary and sequence offset.
"""
from __future__ import annotations

from types import MethodType

import torch
from torch.nn import functional as F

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
            batch, length = embeds.shape[:2]
            boundaries = protected_state_context.boundaries(batch)
            if positions.shape != (3, batch, length):
                raise ValueError("protected native QA requires per-row three-axis native positions")
            if attention_mask is not None:
                if (attention_mask.shape != (batch, length)
                        or not bool(attention_mask[:, 0].all())
                        or bool((attention_mask[:, 1:].bool() & ~attention_mask[:, :-1].bool()).any())):
                    raise ValueError("protected teacher batch requires right padding only")
                if any(boundary >= int(size) for boundary, size in
                       zip(boundaries, attention_mask.sum(-1).tolist(), strict=True)):
                    raise ValueError("each native QA boundary must precede its real final token")
            if use_cache and (batch != 1 or attention_mask is not None and not bool(attention_mask.all())):
                raise ValueError("cached protected generation requires one unpadded sequence")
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

    def _teacher_batch(self, steps, records):
        """Pack actual independent examples, retaining every native coordinate."""
        if not records or len(steps) != len(records):
            raise ValueError("nonempty matching visual/record batches required")
        inputs, coordinates, targets, metadata, starts, boundaries = [], [], [], [], [], []
        for visual, record in zip(steps, records, strict=True):
            embeds, positions, counter, answer, info = self.prefix(visual, record)
            ids = self.bb.ids(answer)
            if not ids:
                raise ValueError("tokenizer produced an empty answer")
            if self.answer_end_token_id is not None:
                ids = ids + [self.answer_end_token_id]
            starts.append(embeds.shape[1] - 1)
            boundaries.append(info["native_visual_end_boundary"])
            if len(ids) > 1:
                embeds = torch.cat([embeds, self.bb.embed_ids(ids[:-1])], 1)
                positions = torch.cat([positions, counter.text(len(ids) - 1, self.bb.device)], 1)
            inputs.append(embeds[0])
            coordinates.append(positions)
            targets.append(torch.tensor(ids, device=embeds.device, dtype=torch.long))
            metadata.append({**info, "answer_tokens": len(ids), "sequence_tokens": embeds.shape[1],
                             "real_lm_batch_size": len(records), "padding_policy": "right-only-native-MRoPE"})
        length = max(value.shape[0] for value in inputs)
        embeds = torch.stack([F.pad(value, (0, 0, 0, length - len(value))) for value in inputs])
        positions = torch.stack([F.pad(value, (0, length - value.shape[1])) for value in coordinates], dim=1)
        attention = torch.arange(length, device=embeds.device)[None] < torch.tensor(
            [len(value) for value in inputs], device=embeds.device)[:, None]
        for info in metadata:
            info["right_padding_tokens"] = length - info["sequence_tokens"]
        context = ProtectedStateContext(tuple(boundaries), 0)
        return embeds, positions, attention, context, targets, metadata, starts

    def answer_logits_batch(self, steps, records):
        if not records or len(records) != len(steps):
            raise ValueError("nonempty matching visual/record batches required")
        if len(records) == 1:
            # Keep the prior unpadded path byte-for-byte for native/cached proofs.
            logits, targets, metadata = self.answer_logits(steps[0], records[0])
            return [logits[0]], [targets], [metadata]
        embeds, positions, attention, context, targets, metadata, starts = self._teacher_batch(steps, records)
        hidden = self.bb.lm(embeds, positions, cache=None, use_cache=False,
                            attention_mask=attention, protected_state_context=context)
        # The LM forward remains truly batched. Keep each tiny answer-only
        # vocabulary projection at exactly its independent B=1 matrix shape:
        # BF16 lm_head kernels can accumulate differently when answers from
        # unrelated rows are concatenated into a larger M dimension.
        logits = [self.bb.logits(hidden[index:index + 1, start:start + len(target)]).float()[0]
                  for index, (start, target) in enumerate(zip(starts, targets, strict=True))]
        return logits, targets, metadata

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


@torch.no_grad()
def validate_batch_native(net, steps, records):
    """Check sample isolation at the actual B/L shape and exact native zero gate.

    The strict independent-row reference keeps batch size, padded length, native
    positions, original mask and all QA boundaries fixed. Only OTHER rows'
    embeddings are zeroed. This avoids conflating sample isolation with BF16
    GEMM or SDPA shape/path changes. Unpadded B=1 comparisons remain descriptive.
    """
    if len(records) < 2 or len(records) != len(steps):
        raise ValueError("batch parity requires two or more actual QA examples")
    modes = [(module, module.training) for module in net.modules()]
    tolerance = 1e-5 if net.bb.dtype == torch.float32 else .25
    ce_tolerance = 1e-5 if net.bb.dtype == torch.float32 else .025
    try:
        net.eval()
        packed, positions, mask, context, target_rows, info, starts = net._teacher_batch(steps, records)
        native_exact = True
        for index, (visual, record) in enumerate(zip(steps, records, strict=True)):
            embeds, coordinates, counter, answer, _ = net.prefix(visual, record)
            ids = net.bb.ids(answer)
            if net.answer_end_token_id is not None:
                ids = ids + [net.answer_end_token_id]
            if len(ids) > 1:
                embeds = torch.cat([embeds, net.bb.embed_ids(ids[:-1])], 1)
                coordinates = torch.cat([coordinates, counter.text(len(ids) - 1, net.bb.device)], 1)
            length = embeds.shape[1]
            native_exact &= bool(torch.equal(packed[index, :length], embeds[0])
                and torch.equal(positions[:, index, :length], coordinates)
                and bool(mask[index, :length].all()) and not bool(mask[index, length:].any())
                and torch.equal(target_rows[index], torch.tensor(ids, device=packed.device)))
        if not native_exact:
            raise RuntimeError("batched prefix embeddings, targets or native MRoPE differ")
        actual, targets, _ = net.answer_logits_batch(steps, records)
        zero_applicable = all(bool((parameter == 0).all())
                              for parameter in net.protected_adapters.parameters())
        zero_exact, zero_gap = None, None
        if zero_applicable:
            native_hidden = net.bb.lm(packed, positions, cache=None, use_cache=False,
                                      attention_mask=mask)
            native_rows = [net.bb.logits(native_hidden[index:index + 1, start:start + len(target)]).float()[0]
                          for index, (start, target) in enumerate(zip(starts, targets, strict=True))]
            zero_exact = all(torch.equal(value, native) for value, native in zip(actual, native_rows, strict=True))
            zero_gap = max(float((value - native).abs().max())
                           for value, native in zip(actual, native_rows, strict=True))
            del native_hidden, native_rows
        worst = ce_gap = 0.
        actual_ce, reference_ce, row_gaps = [], [], []
        argmax_equal = True
        for index, (value, target, start) in enumerate(zip(actual, targets, starts, strict=True)):
            isolated = torch.zeros_like(packed)
            isolated[index:index + 1] = packed[index:index + 1]
            hidden = net.bb.lm(isolated, positions, cache=None, use_cache=False,
                attention_mask=mask, protected_state_context=context)
            reference = net.bb.logits(hidden[index:index + 1, start:start + len(target)]).float()[0]
            if not torch.equal(target, target_rows[index]) or value.shape != reference.shape:
                raise RuntimeError("batched answer/EOS positions differ")
            if not bool(torch.isfinite(value).all() & torch.isfinite(reference).all()):
                raise RuntimeError("nonfinite batched parity logits")
            row_gap = float((value - reference).abs().max())
            worst = max(worst, row_gap)
            actual_ce.append(F.cross_entropy(value, target))
            reference_ce.append(F.cross_entropy(reference, target))
            row_ce_gap = float((actual_ce[-1] - reference_ce[-1]).abs())
            ce_gap = max(ce_gap, row_ce_gap)
            row_gaps.append({"max_logit_gap": row_gap, "CE_gap": row_ce_gap,
                             "sequence_tokens": info[index]["sequence_tokens"]})
            argmax_equal &= bool(torch.equal(value.argmax(-1), reference.argmax(-1)))
            del hidden, isolated, reference
        reverse, reverse_targets, _ = net.answer_logits_batch(list(reversed(steps)), list(reversed(records)))
        permutation_gap = 0.
        for value, target, swapped, swapped_target in zip(actual, targets,
                reversed(reverse), reversed(reverse_targets), strict=True):
            if not torch.equal(target, swapped_target):
                raise RuntimeError("batch permutation moved target identities")
            permutation_gap = max(permutation_gap, float((value - swapped).abs().max()))
        # Different B/L GEMM shapes are diagnostic, not the strict independence
        # test above. Keep all measured discrepancies visible in the receipt.
        unpadded_rows, unpadded_max, unpadded_ce_max = [], 0., 0.
        unpadded_argmax = True
        for value, target, visual, record in zip(actual, targets, steps, records, strict=True):
            reference, expected, _ = net.answer_logits(visual, record)
            reference = reference[0]
            if not torch.equal(target, expected):
                raise RuntimeError("unpadded answer/EOS targets differ")
            gap = float((value - reference).abs().max())
            ce = float((F.cross_entropy(value, target) - F.cross_entropy(reference, expected)).abs())
            unpadded_max, unpadded_ce_max = max(unpadded_max, gap), max(unpadded_ce_max, ce)
            unpadded_argmax &= bool(torch.equal(value.argmax(-1), reference.argmax(-1)))
            unpadded_rows.append({"max_logit_gap": gap, "CE_gap": ce})
        if (worst > tolerance or permutation_gap > tolerance or ce_gap > ce_tolerance
                or zero_applicable and not zero_exact):
            raise RuntimeError("batched fixed-shape sample-isolation/native-zero parity failed: "
                f"worst={worst}, CE_gap={ce_gap}, permutation_gap={permutation_gap}, "
                f"argmax_equal={argmax_equal}, zero_gate_native_exact={zero_exact}, "
                f"zero_gate_native_gap={zero_gap}, logit_tolerance={tolerance}, "
                f"CE_tolerance={ce_tolerance}, rows={row_gaps}, "
                f"unpadded_B1_descriptive_max={unpadded_max}, "
                f"unpadded_B1_descriptive_CE_gap={unpadded_ce_max}")
        return {"passed": True, "engineering_only": True, "batch_size": len(records),
            "real_native_LM_batch": True, "targets_exact": True,
            "native_prefix_MRoPE_exact": native_exact, "padding_right_only": True,
            "independent_row_parity": True, "permutation_isolation": True,
            "same_shape_independent_reference": True,
            "independent_reference_policy": "retain_row_i_zero_other_embeddings_keep_original_B_L_MRoPE_mask_boundaries",
            "native_zero_batch_check_applicable": zero_applicable,
            "zero_gate_native_batch_exact": zero_exact,
            "native_zero_batch_exact": zero_exact,
            "zero_gate_native_batch_max_gap": zero_gap,
            "full_vocab_max_gap": worst, "permutation_full_vocab_max_gap": permutation_gap,
            "tolerance": tolerance, "max_question_CE_gap": ce_gap,
            "mean_CE_gap": float((torch.stack(actual_ce).mean() - torch.stack(reference_ce).mean()).abs()),
            "CE_tolerance": ce_tolerance, "answer_argmax_equal": argmax_equal,
            "unpadded_B1_descriptive": {"max_logit_gap": unpadded_max,
                "max_question_CE_gap": unpadded_ce_max, "answer_argmax_equal": unpadded_argmax,
                "rows": unpadded_rows, "strict_gate": False,
                "reason": "different_B_L_GEMM_shapes; fixed_shape_isolation_and_exact_native_zero_are_strict_gates"},
            "zero_gate_B1_exact_proof_separate": True,
            "sequence_tokens_by_row": [value["sequence_tokens"] for value in info],
            "QA_boundaries": list(context.boundaries(len(records))),
            "batched_LM_calls": 2 + len(records) + int(zero_applicable),
            "independent_LM_calls": len(records)}
    finally:
        for module, training in modes:
            module.training = training
