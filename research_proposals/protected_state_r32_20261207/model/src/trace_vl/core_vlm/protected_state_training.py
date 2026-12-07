"""Operator-aware contract for paired protected-state/QA-capacity training."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys

PROTOCOL = "protected-state-r32-paired-joint-QA-v1"
BASE_RELEASE = "bdad40bea6c3a86033bee8c4a594a8549c0d89acda446dd55c62bdc0e6c97e25"
PARENT_CHECKPOINT = "/data/yyy/tracevl-runs/full-history-training-20261202-001/train/grid/checkpoint-000256"
PARENT_PARAMETER_SHA = "26929bda17061d8a9bdaad7784aadc5f1c5ad40e43087005d1fae76444321117"
PARENT_COMPLETE_SHA = "f74c0d4f5fbcc5cf81a0c47327c2de833e2ec33bbdb10e668c1a290f9c30bbd9"
POLICY = "native-uniform-causal-cap128-min4-v1"
OLD_CACHE_POLICY = "full-history-continuation-common-dense-features-v1"
FEATURE_CACHE = "/data/yyy/tracevl-runs/full-history-training-20261202-001/train-features"
LAYERS = [24, 25, 26]
LORA_PARAMETERS = 60948480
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
    fixed = {"global_batch": 16, "lora_rank": 32, "lora_alpha": 64,
             "seed": 17, "lr": 2e-5, "gate_lr": 2e-4, "memory_cap_gib": 39,
             "feature_cache_max_gib": 64, "feature_cache_reserve_gib": 40,
             "legacy_feature_cache_reuse": False}
    require(all(training.get(key) == value for key, value in fixed.items())
            and training.get("microbatch_size") in (2, 4)
            and training.get("accumulation") * training["microbatch_size"] == 4
            and training.get("updates") == 1024
            and training.get("qualified_TRAIN_examples") == training["updates"] * 16
            and training.get("save_every") in (32, 64),
            "protected_state_frozen_scaled_paired_recipe_differs")
    require(type(training.get("activation_cpu_offload")) is bool,
            "protected_state_activation_offload_must_be_explicit_and_shared")
    require(training.get("init_checkpoint") == PARENT_CHECKPOINT
            and training.get("legacy_feature_cache", FEATURE_CACHE) == FEATURE_CACHE,
            "protected_state_exact_parent_and_authenticated_legacy_cache_required")
    require(all(isinstance(training.get(key), str) and training[key]
                for key in ("manifest", "media_index", "dev_manifest", "dev_media_index",
                            "data_complete", "data_complete_sha256", "feature_cache"))
            and Path(training["feature_cache"]).resolve() != Path(FEATURE_CACHE).resolve(),
            "protected_state_frozen_TRAIN_dev_paths_and_separate_new_cache_required")


def validate_data_receipt(training):
    require(sha(training["data_complete"]) == training["data_complete_sha256"],
            "protected_state_data_receipt_bytes_changed")
    receipt = read(training["data_complete"])
    expected_count = training["qualified_TRAIN_examples"]
    require(receipt.get("complete") is True and receipt.get("source_split_disjoint") is True
            and receipt.get("protocol_policy") == POLICY
            and receipt.get("train_examples") == expected_count
            and receipt.get("train_unique_ids") == expected_count
            and receipt.get("selected_target") == expected_count,
            "protected_state_qualified_unique_source_disjoint_scale_required")
    counts = receipt.get("mixture_counts", {})
    require(set(counts) == {"general", "temporal"}
            and all(type(value) is int and value > 0 for value in counts.values())
            and sum(counts.values()) == expected_count
            and training.get("general_QA") == counts["general"]
            and training.get("temporal_QA") == counts["temporal"],
            "protected_state_frozen_curriculum_counts_differ")
    for key, receipt_key in (("manifest", "train_manifest_sha256"),
                             ("media_index", "train_media_index_sha256"),
                             ("dev_manifest", "dev_manifest_sha256"),
                             ("dev_media_index", "dev_media_index_sha256")):
        actual = sha(training[key])
        require(actual == receipt.get(receipt_key) == training.get(key + "_sha256"),
                "protected_state_frozen_TRAIN_or_dev_asset_changed")
    return receipt


def load_protocol(path):
    protocol = read(path)
    require(protocol.get("protocol") == PROTOCOL
            and isinstance(protocol.get("model"), str)
            and isinstance(protocol.get("backend_contract"), str),
            "protected_state_scaled_model_protocol_and_backend_required")
    training = protocol.get("training", {})
    validate_recipe(training)
    validate_data_receipt(training)
    require(protocol.get("data_receipt_sha256") == training["data_complete_sha256"],
            "protected_state_runtime_protocol_data_binding_differs")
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
                "value_head_dim": 128, "per_rank_PyTorch_cap_GiB": 39.0}.items()),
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
            "legacy_feature_cache": t.get("legacy_feature_cache", FEATURE_CACHE),
            "legacy_feature_cache_reuse": t["legacy_feature_cache_reuse"],
            "feature_cache_max_gib": t["feature_cache_max_gib"],
            "feature_cache_reserve_gib": t["feature_cache_reserve_gib"],
            "data_complete": t["data_complete"], "data_complete_sha256": t["data_complete_sha256"],
            "qualified_TRAIN_examples": t["qualified_TRAIN_examples"],
            "general_QA": t["general_QA"], "temporal_QA": t["temporal_QA"],
            "init_checkpoint": t["init_checkpoint"], "updates": t["updates"], "global_batch": 16,
            "accumulation": t["accumulation"], "microbatch_size": t["microbatch_size"], "seed": 17, "lr": 2e-5,
            "gate_lr": 2e-4, "save_every": t["save_every"], "memory_cap_gib": 39,
            "activation_cpu_offload": t["activation_cpu_offload"], "rank": 32, "alpha": 64, "steps": 64,
            "pixels": 65536, "mode": "grid", "pool_grid": [4, 4], "recent_dense_steps": 2,
            "native_prefix": "all", "timestamp_policy": "native-index-fps",
            "native_observation_policy": POLICY, "native_check": True,
            "decode_workers": 4, "selected_layer_indices": LAYERS}


def validate_curriculum(rows, world, training):
    require(world == 4
            and len(rows) == len({row["id"] for row in rows}) == training["qualified_TRAIN_examples"]
            and len(rows) == training["updates"] * training["global_batch"]
            and Counter(row.get("mixture_family") for row in rows)
                == {"general": training["general_QA"], "temporal": training["temporal_QA"]},
            "protected_state_unique_single_epoch_scaled_four_rank_contract_required")


def training_video_hashes(rows, media_index):
    payload = read(media_index)
    videos = payload.get("videos", payload)
    result = {}
    for row in rows:
        video = row["video"]
        item = videos.get(str(Path(video).resolve()), {})
        require(isinstance(item.get("sha256"), str) and len(item["sha256"]) == 64
                and (row.get("media_sha256") is None or row["media_sha256"] == item["sha256"]),
                "protected_state_qualified_TRAIN_media_binding_missing")
        result[video] = item["sha256"]
    return result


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
    migration = getattr(net.bb, "_r32_lora_migration", None)
    require(isinstance(migration, dict) and migration.get("passed") is True
            and migration.get("parent_subblocks_exact") is True
            and migration.get("parent_lora_sha256") == PARENT_PARAMETER_SHA
            and migration.get("migrated_lora_sha256") == tensor_digest(groups["lora"]),
            "authenticated_common_parent_r32_MLP_migration_required")
    require(all(bool(torch.isfinite(value).all()) and int(torch.count_nonzero(value)) == 0
                for value in groups["protected_state"].values()), "protected_state_fresh_gates_must_all_be_zero")
    return {"parent_subblocks_exact": True, "parent_lora_migration": migration,
            "gates_zero": True, "fresh_optimizer": True, "parent_optimizer_reused": False,
            "parent_run": parent_run["id"], "parent_lora_sha256": PARENT_PARAMETER_SHA,
            "gate_sha256": tensor_digest(groups["protected_state"]),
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
    return {"policy": "protected-state-current-runtime-frozen-dense-features-v2",
            "cache_numerical_policy": "fresh-current-runtime-no-legacy-numerics-v1",
            "legacy_feature_cache_reuse": False,
            "sampling_policy": POLICY, "parent_visual_cache_binding": old,
            "parent_visual_cache_binding_sha256": digest(old), "trainable_outputs_cached": False,
            "frozen_visual_producer_bytes_unchanged": True, "consumer_release_id": run["protected_state_release"]["id"]}


def training_samples(backbone, config, rows, run):
    from .protected_state_cache import ScaleTrainingSamples
    binding = observation_binding(run)
    require(run["native_observation_binding"] == binding, "protected_state_run_visual_binding_differs")
    return ScaleTrainingSamples(backbone, config, rows, run, binding)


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


def load_trained_model(checkpoint, backend_contract, device="cuda:0", expected_update=None):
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
    require(expected_update is None or receipt["update"] == expected_update,
            "protected_state_evaluation_checkpoint_update_differs")
    require(run["config"].get("updates") in (1024, 1280)
            and receipt["update"] <= run["config"]["updates"],
            "protected_state_scaled_checkpoint_target_invalid")
    actual_backend = prepare_model_backend(backend_contract)
    bb = Backbone(BackboneConfig(name=run["config"]["model"], dtype="bfloat16", local_files_only=True),
                  StreamConfig(pixels_per_frame=65536), device=device)
    bb.add_lora(32, 64, dropout=0., adapter=str(Path(checkpoint) / "adapter"))
    from .protected_state_migration import install_rank_preserving_forwards
    install_rank_preserving_forwards(bb)
    net = make_protected_state_qa(bb, run["protected_state_arm"], actual_backend,
                                answer_end_token_id=bb.tokenizer.eos_token_id)
    loaded = load_checkpoint_parameters(net, checkpoint, receipt)
    net.eval()
    net.requires_grad_(False)
    return bb, net, run, receipt, loaded
