"""Operator-aware contract for paired protected-state/QA-capacity training."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys

PROTOCOL = "protected-state-joint-qa-v1"
BASE_RELEASE = "bdad40bea6c3a86033bee8c4a594a8549c0d89acda446dd55c62bdc0e6c97e25"
PARENT_CHECKPOINT = "/data/yyy/tracevl-runs/full-history-training-20261202-001/train/grid/checkpoint-000256"
PARENT_PARAMETER_SHA = "26929bda17061d8a9bdaad7784aadc5f1c5ad40e43087005d1fae76444321117"
PARENT_COMPLETE_SHA = "f74c0d4f5fbcc5cf81a0c47327c2de833e2ec33bbdb10e668c1a290f9c30bbd9"
TRAIN_MANIFEST = "242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4"
TRAIN_MEDIA = "82ca359beadc901f6fa9510a9ec03a9e3bb98e78bb8841ccb64b6f05aa9c1eef"
POLICY = "native-uniform-causal-cap128-min4-v1"
OLD_CACHE_POLICY = "full-history-continuation-common-dense-features-v1"
FEATURE_CACHE = "/data/yyy/tracevl-runs/full-history-training-20261202-001/train-features"
LAYERS = [24, 25, 26]
LORA_PARAMETERS = 6193152
GATE_PARAMETERS = 3 * 32 * (2560 + 1)
PARENT = {"update": 256, "adapter_sha256": PARENT_PARAMETER_SHA, "complete_sha256": PARENT_COMPLETE_SHA}
PARENT_RUN = "61a5e8756f6375915aae38efde1a73b05e9e5456faa64ccbda658baf024911b8"


def require(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def authenticate_release():
    root = Path(__file__).resolve().parents[3]
    release = read(root / "protected-state-release.json")
    require(release.get("id") == digest({key: value for key, value in release.items() if key != "id"})
            and release.get("protocol") == PROTOCOL and release.get("base_release_id") == BASE_RELEASE
            and release.get("common_parent") == PARENT, "protected_state_release_identity_differs")
    files = release.get("source_files", {})
    require(set(files) == {str(path.relative_to(root)) for path in (root / "src").rglob("*.py")},
            "protected_state_release_source_coverage_differs")
    for name, expected in files.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts and sha(root / relative) == expected,
                "protected_state_executed_source_changed")
    for name, module in tuple(sys.modules.items()):
        if name == "trace_vl" or name.startswith("trace_vl."):
            origin = getattr(module, "__file__", None)
            require(origin is not None and Path(origin).resolve().is_relative_to(root / "src"),
                    "protected_state_import_escaped_source_release")
            require(files.get(str(Path(origin).resolve().relative_to(root))) == sha(origin),
                    "protected_state_imported_source_changed")
    return release


def validate_recipe(training):
    fixed = {"updates": 256, "global_batch": 16, "accumulation": 4, "microbatch_size": 1,
             "seed": 17, "lr": 2e-5, "gate_lr": 2e-4, "save_every": 32,
             "memory_cap_gib": 13}
    require(all(training.get(key) == value for key, value in fixed.items()),
            "protected_state_frozen_paired_recipe_differs")
    require(type(training.get("activation_cpu_offload")) is bool,
            "protected_state_activation_offload_must_be_explicit_and_shared")
    require(training.get("init_checkpoint") == PARENT_CHECKPOINT
            and training.get("feature_cache") == FEATURE_CACHE,
            "protected_state_exact_parent_and_existing_visual_cache_required")
    require(all(isinstance(training.get(key), str) and training[key] for key in ("manifest", "media_index")),
            "protected_state_prepared_TRAIN_paths_required")


def load_protocol(path):
    protocol = read(path)
    require(isinstance(protocol.get("model"), str) and isinstance(protocol.get("backend_contract"), str),
            "protected_state_model_and_backend_contract_required")
    validate_recipe(protocol.get("training", {}))
    training = protocol["training"]
    require(sha(training["manifest"]) == TRAIN_MANIFEST and sha(training["media_index"]) == TRAIN_MEDIA,
            "protected_state_prepared_TRAIN_assets_changed")
    backend = read(protocol["backend_contract"])
    require(backend.get("selected_layers") == LAYERS, "protected_state_fixed_GDN_layers_required")
    expected_backend_sha = protocol.get("backend_contract_sha256")
    require(isinstance(expected_backend_sha, str) and sha(protocol["backend_contract"]) == expected_backend_sha,
            "protected_state_bound_backend_contract_bytes_changed")
    return protocol, backend


def prepare_model_backend(external):
    """Verify external pins, then obtain an ACTUAL before-backbone provider proof."""
    require(external.get("schema") == "protected-state-backend-v1"
            and external.get("selected_layers") == LAYERS
            and all(external.get(key) == value for key, value in {
                "hidden_size": 2560, "num_value_heads": 32, "key_head_dim": 128,
                "value_head_dim": 128, "per_rank_PyTorch_cap_GiB": 13.0}.items()),
            "protected_state_external_backend_geometry_differs")
    modules = {"modeling_qwen3_5": "transformers.models.qwen3_5.modeling_qwen3_5",
               "cache_utils": "transformers.cache_utils", "modeling_layers": "transformers.modeling_layers"}
    from .native_backend import prepare_backend
    proof = prepare_backend("torch")
    for name, module_name in modules.items():
        module = importlib.import_module(module_name)
        pin = external["sources"][name]
        require(Path(module.__file__).resolve() == Path(pin["path"]).resolve()
                and sha(module.__file__) == pin["sha256"], "protected_state_installed_vendor_source_changed")
    return {**proof, "selected_layer_indices": LAYERS,
            "external_backend_contract_object_digest": digest(external)}


def resolved_config(protocol, arm):
    require(arm in ("protected", "capacity"), "protected_state_explicit_architecture_arm_required")
    t = protocol["training"]
    return {"model": protocol["model"], "arm": arm, "manifest": t["manifest"],
            "training_media_index": t["media_index"], "feature_cache": t["feature_cache"],
            "init_checkpoint": t["init_checkpoint"], "updates": 256, "global_batch": 16,
            "accumulation": 4, "microbatch_size": 1, "seed": 17, "lr": 2e-5,
            "gate_lr": 2e-4, "save_every": 32, "memory_cap_gib": 13,
            "activation_cpu_offload": t["activation_cpu_offload"], "rank": 8, "steps": 64,
            "pixels": 65536, "mode": "grid", "pool_grid": [4, 4], "recent_dense_steps": 2,
            "native_prefix": "all", "timestamp_policy": "native-index-fps",
            "native_observation_policy": POLICY, "native_check": True,
            "decode_workers": 4, "selected_layer_indices": LAYERS}


def validate_curriculum(rows, world):
    require(world == 4 and len(rows) == len({row["id"] for row in rows}) == 4096
            and Counter(row.get("mixture_family") for row in rows) == {"general": 2048, "temporal": 2048},
            "protected_state_balanced4096_four_rank_contract_required")


def parent_training(model=None):
    from .control import checkpoint_identity
    from .train import checked_checkpoint
    path = Path(PARENT_CHECKPOINT)
    require(sha(path / "complete.json") == PARENT_COMPLETE_SHA, "protected_state_parent_complete_changed")
    run = read(path.parent / "run.json")
    require(run.get("id") == PARENT_RUN == digest({key: value for key, value in run.items() if key != "id"})
            and run.get("full_history_release", {}).get("id") == BASE_RELEASE
            and run.get("full_history_arm") == "grid", "protected_state_parent_run_identity_differs")
    receipt = checked_checkpoint(path, run["id"])
    require(receipt.get("update") == 256 and receipt.get("adapter_sha256") == PARENT_PARAMETER_SHA,
            "protected_state_exact_grid256_parent_required")
    expected = {"mode": "grid", "pool_grid": [4, 4], "recent_dense_steps": 2,
                "native_prefix": "all", "steps": 64, "pixels": 65536, "rank": 8}
    require(all(run["config"].get(key) == value for key, value in expected.items()),
            "protected_state_parent_native_geometry_changed")
    if model is not None:
        require(run["model"] == checkpoint_identity(model), "protected_state_parent_base_weights_changed")
    return run, receipt


def parameter_schema(net):
    from .train import parameter_groups
    parameters = {name: value for name, value in net.named_parameters() if value.requires_grad}
    require(parameters and len(parameters) == len({id(value) for value in parameters.values()})
            and all("lora_" in name or name.startswith("protected_adapters.") for name in parameters),
            "only_unique_LM_LoRA_and_protected_gates_may_train")
    groups = parameter_groups(parameters)
    require(sum(value.numel() for value in groups["lora"].values()) == LORA_PARAMETERS
            and sum(value.numel() for value in groups["protected_state"].values()) == GATE_PARAMETERS
            and not groups["temporal"] and not groups["calibration"],
            "protected_state_joint_parameter_capacity_differs")
    return parameters, groups


def verify_initialization(net, parent_run):
    import torch
    from .train import tensor_digest
    parameters, groups = parameter_schema(net)
    saved = torch.load(Path(PARENT_CHECKPOINT) / "training.pt", map_location="cpu", weights_only=True)
    old = saved.get("parameters", {})
    require(saved.get("run") == parent_run["id"] and saved.get("update") == 256
            and set(old) == set(groups["lora"]) and tensor_digest(old) == PARENT_PARAMETER_SHA,
            "protected_state_parent_LoRA_schema_changed")
    require(all(old[name].shape == value.shape and old[name].dtype == value.dtype
                and torch.equal(old[name], value.detach().cpu()) for name, value in groups["lora"].items()),
            "protected_state_parent_LoRA_not_exactly_loaded")
    require(all(bool(torch.isfinite(value).all()) and int(torch.count_nonzero(value)) == 0
                for value in groups["protected_state"].values()), "protected_state_fresh_gates_must_all_be_zero")
    return {"parent_lora_exact": True, "gates_zero": True, "fresh_optimizer": True,
            "parent_optimizer_reused": False, "parent_run": parent_run["id"],
            "parent_lora_sha256": PARENT_PARAMETER_SHA, "gate_sha256": tensor_digest(groups["protected_state"]),
            "lora_parameters": LORA_PARAMETERS, "gate_parameters": GATE_PARAMETERS,
            "trainable_parameters": sum(value.numel() for value in parameters.values())}


def observation_binding(run):
    parent, _ = parent_training()
    old = parent["native_observation_binding"]
    require(old.get("policy") == OLD_CACHE_POLICY and old.get("new_release_id") == BASE_RELEASE
            and old.get("sampling_policy") == POLICY, "protected_state_parent_visual_cache_binding_changed")
    for name, expected in old["frozen_visual_producers"].items():
        require(sha(Path(__file__).parent / name) == expected and run["code"].get(name) == expected,
                "protected_state_visual_producer_must_remain_byte_unchanged")
    return {"policy": "protected-state-consumes-authenticated-existing-dense-features-v1",
            "sampling_policy": POLICY, "parent_visual_cache_binding": old,
            "parent_visual_cache_binding_sha256": digest(old), "trainable_outputs_cached": False,
            "frozen_visual_producer_bytes_unchanged": True, "consumer_release_id": run["protected_state_release"]["id"]}


def training_samples(backbone, config, rows, run):
    from .t2_evaluate import CappedEvaluationSamples, EvaluationMedia
    binding = observation_binding(run)
    require(run["native_observation_binding"] == binding, "protected_state_run_visual_binding_differs")
    old = binding["parent_visual_cache_binding"]
    args = argparse.Namespace(**config)
    args.feature_cache = str(Path(config["feature_cache"]) / OLD_CACHE_POLICY / digest(old))
    return CappedEvaluationSamples(backbone, args, rows, run,
                                   EvaluationMedia(config["training_media_index"], args.feature_cache))


def load_checkpoint_parameters(net, checkpoint, receipt):
    import torch
    from .train import tensor_digest, parameter_groups
    parameters = {name: value for name, value in net.named_parameters()
                  if "lora_" in name or name.startswith("protected_adapters.")}
    saved = torch.load(Path(checkpoint) / "training.pt", map_location="cpu", weights_only=True)
    require(saved.get("run") == receipt["run"] and saved.get("update") == receipt["update"]
            and set(saved.get("parameters", {})) == set(parameters)
            and tensor_digest(saved["parameters"]) == receipt["adapter_sha256"],
            "protected_state_checkpoint_parameter_schema_or_identity_differs")
    with torch.no_grad():
        for name, value in parameters.items():
            old = saved["parameters"][name]
            require(value.shape == old.shape and value.dtype == old.dtype and bool(torch.isfinite(old).all()),
                    "protected_state_checkpoint_parameter_shape_dtype_differs")
            value.copy_(old)
    require(tensor_digest(parameters) == receipt["adapter_sha256"], "protected_state_checkpoint_copy_not_exact")
    groups = {name: {"sha256": tensor_digest(values), "parameters": sum(value.numel() for value in values.values())}
              for name, values in parameter_groups(parameters).items()}
    require(groups == receipt["parameter_groups"], "protected_state_checkpoint_groups_differ")
    return {"exact_checkpoint_copy": True, "parameter_sha256": receipt["adapter_sha256"],
            "lora_parameters": LORA_PARAMETERS, "gate_parameters": GATE_PARAMETERS,
            "checkpoint_update": receipt["update"]}


def load_trained_model(checkpoint, backend_contract, device="cuda:0"):
    from trace_vl.v3.backbone import Backbone
    from trace_vl.v3.config import BackboneConfig, StreamConfig
    from .protected_state_native import make_protected_state_qa
    from .train import checked_checkpoint
    from .control import checkpoint_identity
    release = authenticate_release()
    run = read(Path(checkpoint).parent / "run.json")
    require(run.get("protocol") == PROTOCOL and run.get("protected_state_release") == release
            and run.get("id") == digest({key: value for key, value in run.items() if key != "id"}),
            "new_protected_state_checkpoint_run_required")
    require(run.get("backend_contract") == backend_contract
            and checkpoint_identity(run["config"]["model"]) == run["model"],
            "protected_state_evaluation_base_or_backend_changed")
    receipt = checked_checkpoint(checkpoint, run["id"])
    actual_backend = prepare_model_backend(backend_contract)
    bb = Backbone(BackboneConfig(name=run["config"]["model"], dtype="bfloat16", local_files_only=True),
                  StreamConfig(pixels_per_frame=65536), device=device)
    bb.add_lora(8, 16, dropout=0., adapter=str(Path(checkpoint) / "adapter"))
    net = make_protected_state_qa(bb, run["protected_state_arm"], actual_backend,
                                answer_end_token_id=bb.tokenizer.eos_token_id)
    loaded = load_checkpoint_parameters(net, checkpoint, receipt)
    net.eval()
    net.requires_grad_(False)
    return bb, net, run, receipt, loaded
