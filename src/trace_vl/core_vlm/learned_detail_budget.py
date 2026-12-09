"""Connect an explicitly supervised, frozen visual writer to native QA packing.

Historical blocks keep four coverage means plus twelve ORIGINAL native patches,
with at most one detail per grid4 cell. Selection uses learned signed utility,
never residual saliency, question/answer text, timestamps or age. Hard indices
are not differentiable: this module makes NO writer-through-QA gradient claim.

The writer is an owned, frozen EXTERNAL inference component, not a submodule of
the native QA net. DDP/QA optimizers still see the unchanged native parameters.
Later writer joint training would need a different, explicitly registered path.
The existing reversible packer is reused through its pool_fn callback. Its
'residual' constructor flag is a compatibility selector only; a second local
handle replaces EVERY returned public policy/audit with 'learned_utility'.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
from types import MethodType
import weakref

import torch

POLICY = "learned_utility"


def _need(value, message):
    if not value:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def _state_sha(state):
    """Same tensor fingerprint as the supervised writer checkpoint producer."""
    value = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        value.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        value.update(tensor.view(-1).view(torch.uint8).numpy().tobytes())
    return value.hexdigest()


def load_frozen_detail_writer(checkpoint, *, device="cpu", writer_factory=None):
    """Load a COMPLETE supervised-writer checkpoint, never a QA/model teacher.

    Full optimizer/RNG remains authenticated in training.pt, but only writer
    tensors are loaded for inference. Incomplete engineering checkpoints fail.
    Returns (writer, proof); pass both to attach_learned_detail_budget.
    """
    checkpoint = Path(checkpoint).resolve()
    run = json.loads((checkpoint.parent / "run.json").read_bytes())
    receipt = json.loads((checkpoint / "complete.json").read_bytes())
    _need(run.get("schema") == "trace-detail-writer-supervised-run-v1"
          and run.get("id") == _digest({k: v for k, v in run.items() if k != "id"})
          and run.get("arm") in ("mean", "upper_tail")
          and receipt.get("complete") is True and receipt.get("run") == run["id"]
          and type(receipt.get("update")) is int
          and receipt["update"] == run["recipe"]["updates"]
          and checkpoint.name == f"checkpoint-{receipt['update']:06d}"
          and _sha(checkpoint / "training.pt") == receipt.get("training_sha256"),
          "complete_authenticated_supervised_writer_checkpoint_required")
    trainer = Path(__file__).resolve().parents[3] / "scripts/train_detail_writer.py"
    _need(run.get("trainer_sha256") == _sha(trainer)
          and run["recipe"].get("projection_size") == 128
          and run["recipe"].get("optimizer") == "Adam"
          and run.get("hard_topk_QA_gradient_claim") is False,
          "writer_checkpoint_requires_the_actual_explicit_utility_trainer")
    _need(run.get("label_manifest_sha256") == _sha(run["label_manifest"]),
          "writer_training_label_manifest_changed")
    labels = json.loads(Path(run["label_manifest"]).read_bytes())
    _need(labels.get("schema") == "trace-detail-writer-label-manifest-v1"
          and labels.get("complete") is True and labels.get("split") == "train",
          "completed_TRAIN_label_manifest_required_for_learned_writer")
    if writer_factory is None:
        from .detail_writer import QueryBlindDetailWriter
        writer_factory = QueryBlindDetailWriter
    _need(_sha(inspect.getfile(writer_factory)) == run.get("writer_sha256"),
          "writer_factory_source_differs_from_supervised_checkpoint")
    saved = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
    state = saved.get("model", {})
    _need(saved.get("run") == run["id"] and saved.get("update") == receipt["update"]
          and state and _state_sha(state) == receipt.get("parameter_sha256")
          and "optimizer" in saved and "torch_rng" in saved and "python_rng" in saved,
          "actual_supervised_writer_tensors_and_full_checkpoint_required")
    hidden = state["feature_norm.weight"].numel()
    writer = writer_factory(hidden, run["recipe"]["projection_size"])
    writer.load_state_dict(state, strict=True)
    writer.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    proof = {"schema": "trace-learned-detail-writer-checkpoint-v1", "complete": True,
        "writer_run": run["id"], "writer_arm": run["arm"], "writer_update": receipt["update"],
        "parameter_sha256": receipt["parameter_sha256"], "writer_source_sha256": run["writer_sha256"],
        "label_manifest_sha256": run["label_manifest_sha256"], "supervised_writer_only": True,
        "QA_or_benchmark_gain_claimed": False}
    return writer, proof


@dataclass
class LearnedDetailSelection:
    tokens: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    is_detail: torch.Tensor
    source_indices: torch.Tensor


def learned_detail_budget_pool(tokens, grid, native_scores, *, anchor_pool_fn=None):
    """Consume learned [H*W] scores, keeping the native coordinate convention."""
    _need(isinstance(grid, (tuple, list)) and len(grid) == 2
          and all(type(n) is int and n >= 4 for n in grid), "native_grid_at_least4x4_required")
    h, w = grid
    _need(tokens.ndim == 2 and tokens.shape[0] == h*w and tokens.is_floating_point()
          and bool(torch.isfinite(tokens).all())
          and native_scores.ndim == 1 and native_scores.shape == (h*w,)
          and native_scores.is_floating_point() and native_scores.device == tokens.device
          and bool(torch.isfinite(native_scores).all()), "finite_aligned_native_features_and_learned_scores_required")
    if h*w == 16:
        indices = torch.arange(16, device=tokens.device)
        return LearnedDetailSelection(tokens, indices//w, indices%w,
            torch.ones(16, dtype=torch.bool, device=tokens.device), indices)
    if anchor_pool_fn is None:
        from .qa import grid_pool
        anchor_pool_fn = grid_pool
    anchors, rows, cols = anchor_pool_fn(tokens, tuple(grid), (2, 2))
    anchor_indices = rows*w+cols
    _need(anchors.shape == (4, tokens.shape[1]) and anchor_indices.shape == (4,)
          and anchor_indices.dtype == torch.long and anchor_indices.device == tokens.device
          and anchors.dtype == tokens.dtype and anchors.device == tokens.device
          and len(torch.unique(anchor_indices)) == 4
          and bool(((anchor_indices >= 0) & (anchor_indices < h*w)).all()), "four_native_coverage_anchor_coordinates_required")
    # Scores determine indices only. QA feature gradients still flow through
    # the selected ORIGINAL values and coverage means, never into these scores.
    learned = native_scores.detach().float().reshape(h, w)
    candidates = torch.full((h*w,), -torch.inf, device=tokens.device)
    for row in range(4):
        r0, r1 = row*h//4, (row+1)*h//4
        for col in range(4):
            c0, c1 = col*w//4, (col+1)*w//4
            indices = (torch.arange(r0, r1, device=tokens.device)[:, None]*w
                       + torch.arange(c0, c1, device=tokens.device)[None, :])
            values = learned[r0:r1, c0:c1].masked_fill(torch.isin(indices, anchor_indices), -torch.inf)
            best = values.flatten().argmax()
            index = indices.flatten()[best]
            candidates[index] = values.flatten()[best]
    detail_indices = torch.argsort(candidates, descending=True, stable=True)[:12]
    _need(bool(torch.isfinite(candidates[detail_indices]).all()), "twelve_distinct_nonanchor_cells_required")
    all_indices = torch.cat((anchor_indices, detail_indices))
    order = torch.argsort(all_indices, stable=True)
    all_indices = all_indices[order]
    packed = torch.cat((anchors, tokens[detail_indices]), dim=0)[order]
    flags = torch.cat((torch.zeros(4, dtype=torch.bool, device=tokens.device),
                       torch.ones(12, dtype=torch.bool, device=tokens.device)))[order]
    return LearnedDetailSelection(packed, all_indices//w, all_indices%w, flags, all_indices)


class FrozenLearnedDetailPool:
    """Owned frozen copy: safe to share reader weights without registering writer."""

    def __init__(self, writer, *, proof=None, anchor_pool_fn=None):
        _need(tuple(inspect.signature(writer.forward).parameters) == ("tokens", "grid"),
              "writer_API_must_be_visual_tokens_and_grid_only")
        self.writer = copy.deepcopy(writer).to(dtype=torch.float32).eval().requires_grad_(False)
        self.parameter_sha256 = _state_sha(self.writer.state_dict())
        _need(proof is None or proof.get("schema") == "trace-learned-detail-writer-checkpoint-v1"
              and proof.get("complete") is True and proof.get("parameter_sha256") == self.parameter_sha256,
              "supplied_learned_writer_checkpoint_proof_must_match_actual_weights")
        self.proof = None if proof is None else dict(proof)
        self.anchor_pool_fn = anchor_pool_fn
        self.last_scores = []

    def __call__(self, tokens, grid, *, policy="residual", seed=17):
        # Existing packing's policy/seed are NOT model features or selector logic.
        _need(policy == "residual", "learned_pool_compatibility_flag_is_not_a_public_policy")
        self.writer.to(device=tokens.device, dtype=torch.float32).eval()
        # Reader AMP must not change a frozen writer's selection arithmetic.
        with torch.no_grad(), torch.autocast(device_type=tokens.device.type, enabled=False):
            scores = self.writer(tokens.detach(), grid)
        selection = learned_detail_budget_pool(tokens, grid, scores, anchor_pool_fn=self.anchor_pool_fn)
        self.last_scores.append({"native_tokens": len(tokens), "scored_with": POLICY,
            "identity_fallback": len(tokens) == 16,
            "selected_detail_scores": scores[selection.source_indices[selection.is_detail]].detach().float().cpu().tolist()})
        return selection


def _learned_prefix(net, steps, record):
    return net._trace_learned_detail_budget_attachment.prefix(steps, record)


def _learned_architecture(net):
    return net._trace_learned_detail_budget_attachment.architecture_config()


class LearnedDetailBudgetAttachment:
    """Explicit learned policy layered over the unchanged native-coordinate packer."""

    def __init__(self, net, writer, *, writer_proof=None, anchor_pool_fn=None,
                 attach_fn=None, full_prefix_factory=None):
        _need(not hasattr(net, "_trace_learned_detail_budget_attachment")
              and not hasattr(net, "_trace_detail_budget_attachment")
              and not hasattr(net, "_trace_region_ablation_attachment"), "another_prefix_owner_is_already_attached")
        if attach_fn is None:
            from .detail_budget_native import attach_detail_budget
            attach_fn = attach_detail_budget
        self._net_ref = weakref.ref(net)
        self.pool = FrozenLearnedDetailPool(writer, proof=writer_proof, anchor_pool_fn=anchor_pool_fn)
        self.base = attach_fn(net, policy="residual", pool_fn=self.pool, base_seed=17,
                             recent_dense_steps=2, full_prefix_factory=full_prefix_factory)
        self._base_instance_prefix = net.prefix
        self._base_instance_architecture = net.architecture_config
        self.last_audit, self.closed = None, False
        net._trace_learned_detail_budget_attachment = self
        net.prefix = MethodType(_learned_prefix, net)
        net.architecture_config = MethodType(_learned_architecture, net)

    @property
    def net(self):
        net = self._net_ref()
        if net is None:
            raise RuntimeError("the_attached_native_network_no_longer_exists")
        return net

    def __getattr__(self, name):
        return getattr(self.net, name)

    def _writer_audit(self):
        return {"policy": POLICY, "writer_parameter_sha256": self.pool.parameter_sha256,
            "writer_checkpoint_verified": self.pool.proof is not None,
            "trained_writer_claim": self.pool.proof is not None,
            "writer_checkpoint": self.pool.proof, "writer_frozen_external_component": True,
            "writer_registered_for_QA_training": False, "writer_QA_hardtopk_gradient": False,
            "question_conditioned_selection": False, "age_conditioned_selection": False,
            "residual_saliency_used": False, "public_selection_policy": POLICY}

    def prefix(self, steps, record):
        _need(not self.closed, "learned_detail_attachment_is_closed")
        self.pool.last_scores = []
        embeds, positions, counter, answer, info = self.base.prefix(steps, record)
        audit = {**self.base.last_audit, **self._writer_audit(), "learned_step_scores": list(self.pool.last_scores)}
        # The inherited packer returns no-history output exactly; still label
        # this attached model's policy honestly rather than leaving grid/residual.
        info = {**info, "detail_budget": audit, "spatial_compression_policy": POLICY,
                "trained_compressor_claim": self.pool.proof is not None}
        self.last_audit = audit
        return embeds, positions, counter, answer, info

    def architecture_config(self):
        _need(not self.closed, "learned_detail_attachment_is_closed")
        value = dict(self._base_instance_architecture())
        value.update(self._writer_audit())
        external_parameters = sum(p.numel() for p in self.pool.writer.parameters())
        value.update(spatial_compression_policy=POLICY, trained_compressor_claim=self.pool.proof is not None,
            extra_compressor_parameters=external_parameters, extra_QA_trainable_compressor_parameters=0,
            external_frozen_writer_parameters=external_parameters,
            historical_token_budget_per_block=16, coverage_anchor_tokens=4, native_detail_tokens=12,
            detail_grid4_cell_limit=1, original_native_MRoPE_indices=True,
            constant_memory_streaming_claim=False)
        return value

    def close(self):
        if self.closed:
            return
        net = self.net
        _need(getattr(net, "_trace_learned_detail_budget_attachment", None) is self
              and getattr(net.prefix, "__func__", None) is _learned_prefix
              and getattr(net.architecture_config, "__func__", None) is _learned_architecture,
              "learned_attachment_owner_or_methods_were_replaced")
        # Let the underlying handle see exactly the methods it installed so its
        # ownership guard can restore the original native instance correctly.
        net.prefix = self._base_instance_prefix
        net.architecture_config = self._base_instance_architecture
        delattr(net, "_trace_learned_detail_budget_attachment")
        self.base.close()
        self._base_instance_prefix = self._base_instance_architecture = None
        self.base = self.pool = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def attach_learned_detail_budget(net, writer, *, writer_proof=None,
                                anchor_pool_fn=None, attach_fn=None, full_prefix_factory=None):
    return LearnedDetailBudgetAttachment(net, writer, writer_proof=writer_proof,
        anchor_pool_fn=anchor_pool_fn, attach_fn=attach_fn, full_prefix_factory=full_prefix_factory)
