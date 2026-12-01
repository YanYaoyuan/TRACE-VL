"""Draft factory: call only in a newly authenticated native source release."""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

from ordered_visual_adapter import build_adapter


def make_candidate(backbone, arm, *, native_source_sha256, answer_end_token_id=None):
    from trace_vl.core_vlm import native
    from trace_vl.core_vlm.native_recent import make_native_qa

    if arm not in ("F", "T", "S"):
        raise ValueError("fixed pilot arms are F/T/S")
    actual = hashlib.sha256(Path(inspect.getsourcefile(native)).read_bytes()).hexdigest()
    if actual != native_source_sha256:
        raise ValueError("native source release pin differs")
    if arm != "F" and "allow_empty_history" not in inspect.getsource(native.NativeVideoQALoss.prefix):
        raise ValueError("new native release with explicit allow_empty_history opt-in required")
    net = make_native_qa(backbone, native_prefix="all", mode="grid", pool_grid=(4, 4),
                         recent_dense_steps=2, answer_end_token_id=answer_end_token_id)
    descriptor = {**net.architecture_config(), "pilot_arm": arm,
                  "native_source_sha256": actual, "candidate_status": "unvalidated draft",
                  "candidate_source_sha256": {
                      "factory.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "ordered_visual_adapter.py": hashlib.sha256(Path(inspect.getsourcefile(build_adapter)).read_bytes()).hexdigest(),
                      "pilot.json": hashlib.sha256(Path(__file__).with_name("pilot.json").read_bytes()).hexdigest()}}
    if arm != "F":
        net.temporal = build_adapter(backbone.hidden, "ordered" if arm == "T" else "symmetric", device=backbone.device)
        descriptor.update(net.temporal.architecture_config())
        descriptor["trainable_scope"] = "same LM LoRA plus temporal.down/up FP32"
    # The future trainer MUST record this descriptor, not net's inherited
    # baseline architecture_config(), which intentionally remains unmodified.
    return net, descriptor


def checkpoint_candidate(net, descriptor):
    """Metadata+parameter candidate; parent checkpoint handles LM/optimizer/RNG."""
    return {"architecture": descriptor, "temporal_state": None if not hasattr(net, "temporal") else {
        name: value.detach().cpu().clone() for name, value in net.temporal.state_dict().items()}}


def load_candidate(net, descriptor, saved):
    import torch
    if saved.get("architecture") != descriptor:
        raise ValueError("candidate checkpoint architecture differs")
    expected = None if not hasattr(net, "temporal") else net.temporal.state_dict()
    state = saved.get("temporal_state")
    if expected is None:
        if state is not None:
            raise ValueError("F checkpoint must not contain temporal parameters")
        return
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("candidate checkpoint parameter names differ")
    for name, value in state.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape
                or value.dtype != torch.float32 or expected[name].dtype != torch.float32
                or not bool(torch.isfinite(value).all())):
            raise ValueError("candidate checkpoint tensor contract differs")
    net.temporal.load_state_dict(state, strict=True)
    if any(not torch.equal(value.detach().cpu(), state[name].detach().cpu())
           for name, value in net.temporal.state_dict().items()):
        raise ValueError("candidate checkpoint parameter copy was not exact")
