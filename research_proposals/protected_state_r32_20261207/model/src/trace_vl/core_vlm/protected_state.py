"""Pinned native-GDN attachment for one QA-trained protected-state prototype.

The installed vendor files are read and authenticated, never edited. Only a
derived per-instance GDN forward receives two explicit additions: compute a
private E/Q read before flattening, then mix AFTER the same native head norm.
The native convolution, native recurrence/cache and output projection survive
unchanged. Phase descriptors travel as immutable decoder kwargs, including
nonreentrant checkpoint recomputation; no global question context is installed.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import importlib
import inspect
from pathlib import Path
import textwrap
from types import MethodType

import torch
from torch import nn

from .protected_state_torchops import (
    ProtectedHeadGate, ProtectedLayerState, ProtectedStateContext,
    protected_raw_readout,
)

POLICY = "native-gdn-protected-qa-readout-v1"
HF_MODULE = "transformers.models.qwen3_5.modeling_qwen3_5"
HF_SHA = "b4b17fe08d8d54da34a0fce78639666279ae7fd0a9e4ec06fce6602774707ca3"
SELECTED_LAYERS = (24, 25, 26)


def _need(value, code):
    if not value:
        raise ValueError(code)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source(value):
    return textwrap.dedent(inspect.getsource(inspect.unwrap(value)))


def _check_backend(value):
    _need(isinstance(value, dict) and value.get("policy") == "hf-torch-reference-v1"
          and value.get("requested") == "torch" and value.get("hf_source_sha256") == HF_SHA
          and value.get("hub_kernels") is False, "protected_state_requires_authenticated_torch_backend")
    providers = value.get("providers", {})
    _need(set(providers) == {"chunk", "recurrent", "conv", "conv_update"}
          and all(p.get("source_sha256") == HF_SHA and p.get("optimized_vendor") is False
                  for p in providers.values()), "protected_state_native_provider_identity_differs")


def _private_state(module, cache, context):
    if cache is None:
        _need(context.token_offset == 0, "teacher_forced_protected_context_must_start_at_zero")
        return None
    owner = module._trace_protected_owner
    actual = getattr(cache, "_trace_protected_state_owner", None)
    if actual is None:
        _need(context.token_offset == 0, "new_protected_cache_must_start_at_zero")
        cache._trace_protected_state_owner = owner
        cache._trace_protected_state_slots = {}
    _need(cache._trace_protected_state_owner is owner, "protected_cache_belongs_to_another_model")
    slots = cache._trace_protected_state_slots
    _need(isinstance(slots, dict), "private_protected_cache_slot_type_differs")
    result = slots.get(module.layer_idx)
    _need(result is None or isinstance(result, ProtectedLayerState), "private_protected_cache_state_type_differs")
    return result


def _prepare_read(module, query, key, value, decay, beta, native, context, cache):
    if context is None:
        return None
    _need(isinstance(context, ProtectedStateContext), "immutable_protected_context_required")
    context.validate(native.shape[1])
    if module._trace_protected_adapter.arm == "capacity":
        return None
    state = _private_state(module, cache, context)
    # Use the actual authenticated Torch chunk implementation for both E and Q.
    # It supports autograd for final/initial states and uses the same conv-derived
    # features, decay, beta and query/key normalization as the base recurrence.
    raw, updated = protected_raw_readout(query, key, value, decay, beta, native,
        context=context, state=state, rule=module._trace_protected_rule,
        normalizer=module._trace_protected_normalizer)
    if cache is not None:
        cache._trace_protected_state_slots[module.layer_idx] = updated
    return raw


def _mix_after_norm(module, hidden, native_normalized, z_flat, protected_raw,
                    context, batch, length):
    if context is None:
        return native_normalized
    _need(isinstance(context, ProtectedStateContext), "immutable_protected_context_required")
    base = native_normalized.reshape(batch, length, module.num_v_heads, module.head_v_dim)
    protected = None
    if module._trace_protected_adapter.arm == "protected":
        _need(protected_raw is not None, "protected_readout_was_not_computed")
        # Use the same native RMSNormGated and z, then mix the per-head results.
        protected = module.norm(protected_raw.reshape(-1, module.head_v_dim), z_flat)
        protected = protected.reshape_as(base)
    result = module._trace_protected_adapter(hidden, base, protected, context)
    return result.reshape(-1, module.head_v_dim)


class _ForwardDerivation(ast.NodeTransformer):
    def __init__(self):
        self.before = self.after = 0

    def visit_FunctionDef(self, node):
        if node.name != "forward":
            return node
        _need(node.args.kwarg is not None and node.args.kwarg.arg == "kwargs",
              "native_GDN_forward_kwargs_contract_changed")
        node.args.kwonlyargs.append(ast.arg(arg="protected_state_context", annotation=None))
        node.args.kw_defaults.append(ast.Constant(None))
        body = []
        for statement in node.body:
            before = (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == "core_attn_out"
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and isinstance(statement.value.func.value, ast.Name)
                and statement.value.func.value.id == "core_attn_out"
                and statement.value.func.attr == "reshape"
                and len(statement.value.args) == 2)
            after = (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == "core_attn_out"
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and isinstance(statement.value.func.value, ast.Name)
                and statement.value.func.value.id == "self"
                and statement.value.func.attr == "norm")
            if before:
                self.before += 1
                body.extend(ast.parse("""
_trace_protected_raw = _trace_prepare_read(self, query, key, value, g, beta,
    core_attn_out, protected_state_context, cache_params)
""").body)
            body.append(statement)
            if after:
                self.after += 1
                body.extend(ast.parse("""
core_attn_out = _trace_mix_after_norm(self, hidden_states, core_attn_out, z,
    _trace_protected_raw, protected_state_context, batch_size, seq_len)
""").body)
        node.body = body
        return node


def _derived_gdn_forward(hf):
    original = inspect.unwrap(hf.Qwen3_5GatedDeltaNet.forward)
    text = _source(original)
    tree = ast.parse(text)
    _need(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef),
          "native_GDN_forward_source_structure_changed")
    edit = _ForwardDerivation()
    tree = edit.visit(tree)
    _need(edit.before == edit.after == 1, "native_GDN_norm_insertion_points_changed")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace.update(_trace_prepare_read=_prepare_read, _trace_mix_after_norm=_mix_after_norm)
    # Retain the original force_accelerate_hooks decorator. Inherited global
    # symbols are the authenticated vendor namespace, with only our two helpers.
    exec(compile(tree, "<trace-protected-GDN-forward>", "exec"), namespace)
    return namespace["forward"], {
        "vendor_forward_source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "derived_forward_ast_sha256": hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
        "raw_read_insertions": edit.before, "post_norm_insertions": edit.after,
        "native_conv_recurrence_and_output_projection_body_preserved": True,
        "original_accelerate_decorator_retained": True}


def _decoder_forward(original, selected):
    @functools.wraps(original)
    def forward(self, *args, protected_state_context=None, **kwargs):
        if protected_state_context is not None:
            _need(isinstance(protected_state_context, ProtectedStateContext),
                  "immutable_protected_context_required")
            if selected:
                kwargs["protected_state_context"] = protected_state_context
        # Every decoder consumes the phase kwarg. Only selected linear mixers
        # receive it, so native attention/convolution providers never see it.
        return original(*args, **kwargs)
    return forward


class ProtectedStateAttachment:
    def __init__(self, net, arm, selected, proof):
        self.net, self.arm, self.selected = net, arm, tuple(selected)
        self.proof = proof
        self._restores = []
        self.closed = False

    def architecture_config(self):
        return {"architecture": POLICY, "arm": self.arm,
            "selected_linear_layers": list(self.selected),
            "reader_full_attention_layer": self.proof["reader_full_attention_layer"],
            "gate": "zero-initialized dynamic Linear(hidden,value_heads)+bias; tanh",
            "gate_location": "after_same_native_RMSNormGated_before_out_proj",
            "gate_scope": "question_answer_only_at_or_after_native_visual_boundary",
            "added_parameters": self.proof["added_parameters"],
            "trainable_scope": "LM LoRA plus protected_adapters gates",
            "protected_evidence_autograd_connected": self.arm == "protected",
            "scratch_state_initialization": "zero_at_QA_boundary" if self.arm == "protected" else None,
            "native_convolution_state": "shared_native_not_protected",
            "native_recurrence_and_cache_unchanged": True,
            "question_state_scope": "fresh_per_question_private_cache_or_pure_teacher_forward",
            "teacher_batch": "one_native_batched_LM_call_with_per_row_QA_boundary_and_right_padding",
            "cached_generation_batch": 1,
            "persistent_stream_memory_claim": False, "novelty_established": False}

    def close(self):
        if self.closed:
            return
        for module, original in reversed(self._restores):
            module.forward = original
        for index in self.selected:
            module = self.net.bb.language_model.layers[index].linear_attn
            for name in ("_trace_protected_adapter", "_trace_protected_owner",
                         "_trace_protected_rule", "_trace_protected_normalizer"):
                if hasattr(module, name):
                    object.__delattr__(module, name)
        self.closed = True


def attach_protected_state(net, arm, selected_layer_indices=SELECTED_LAYERS,
                           backend_contract=None):
    """Install one source-authenticated per-instance operator and return owner."""
    _need(arm in ("protected", "capacity"), "explicit_protected_or_capacity_arm_required")
    _check_backend(backend_contract)
    _need(not hasattr(net, "protected_adapters"), "protected_operator_already_attached")
    hf = importlib.import_module(HF_MODULE)
    _need(_sha(hf.__file__) == HF_SHA, "protected_state_installed_vendor_source_changed")
    bb = net.bb
    layers = bb.language_model.layers
    types = list(bb.layer_types)
    full = [i for i, value in enumerate(types) if value == "full_attention"]
    _need(len(full) >= 2, "protected_state_requires_native_full_attention_reader")
    reader = full[-2]
    selected = tuple(selected_layer_indices)
    derived = tuple(i for i in range(full[-3] + 1 if len(full) >= 3 else 0, reader)
                    if types[i] == "linear_attention")[-3:]
    _need(selected == SELECTED_LAYERS == derived and reader == 27,
          "protected_state_actual_layer_topology_changed")
    _need(len(layers) == len(types) == 32 and bb.hidden == 2560,
          "protected_state_actual_backbone_geometry_changed")
    for index in selected:
        module = layers[index].linear_attn
        _need(type(module).__name__ == "Qwen3_5GatedDeltaNet"
              and (module.num_v_heads, module.head_k_dim, module.head_v_dim) == (32, 128, 128)
              and not hasattr(module, "_trace_protected_owner"),
              "protected_state_selected_native_GDN_geometry_changed")
    forward, derivation = _derived_gdn_forward(hf)
    adapters = nn.ModuleDict()
    for index in selected:
        module = layers[index].linear_attn
        gate = ProtectedHeadGate(bb.hidden, module.num_v_heads, arm)
        gate.to(device=module.out_proj.weight.device, dtype=module.out_proj.weight.dtype)
        adapters[str(index)] = gate
    net.protected_adapters = adapters
    proof = {"policy": POLICY, "arm": arm, "hf_source_sha256": HF_SHA,
        "selected_linear_layers": list(selected), "reader_full_attention_layer": reader,
        "actual_layer_types": types, "hidden_size": bb.hidden,
        "value_heads": 32, "key_head_dim": 128, "value_head_dim": 128,
        "added_parameters": sum(p.numel() for p in adapters.parameters()),
        "all_gate_parameters_initially_zero": all(bool((p == 0).all()) for p in adapters.parameters()),
        "phase_context": "immutable_ProtectedStateContext_explicit_decoder_kwarg",
        "teacher_forcing_state": "pure_local_functional_autograd_connected",
        "teacher_batch": "per_row_immutable_boundaries; batched_native_LM; independent_E_Q",
        "generation_state": "separate_private_DynamicCache_slots_per_selected_layer",
        "native_conv_state_shared": True, "native_recurrent_state_unmodified": True,
        "no_vendor_files_or_global_phase_context_mutated": True,
        "native_textmodel_kwargs_forwarding_preserved": True, **derivation}
    owner = ProtectedStateAttachment(net, arm, selected, proof)
    try:
        for index, layer in enumerate(layers):
            original = layer.forward
            owner._restores.append((layer, original))
            layer.forward = MethodType(_decoder_forward(original, index in selected), layer)
        for index in selected:
            module = layers[index].linear_attn
            owner._restores.append((module, module.forward))
            object.__setattr__(module, "_trace_protected_adapter", adapters[str(index)])
            object.__setattr__(module, "_trace_protected_owner", owner)
            object.__setattr__(module, "_trace_protected_rule", hf.torch_chunk_gated_delta_rule)
            object.__setattr__(module, "_trace_protected_normalizer", hf.l2norm)
            module.forward = MethodType(forward, module)
        return owner
    except BaseException:
        owner.close()
        del net.protected_adapters
        raise
