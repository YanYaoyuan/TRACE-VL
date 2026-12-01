"""Bounded actual-TRAIN engineering probe; never a full pilot or quality run.

Stdlib preflight authenticates source/parent/TRAIN inputs before project imports.
Only main() executes work. All detailed TRAIN observations remain A100-private.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

PROTOCOL = "ordered-actual-train-single-gpu-engineering-v3"
PARENT = {"run": "3477cca32c47e39843209ac793173044ce2a6f6788b7ee53e7a269e0fb62cde6", "update": 256,
          "adapter_sha256": "0472d53a3e710e5c8e50f4d8ed64f730d33b28e2e8f6a52316006b9df14e9b95"}
PARENT_FILES = {"training.pt": "af61cb5c8b8ba915b59c48a0ee56da057a9314fec8022f2dc71a737e6c342fa1",
                "adapter/adapter_config.json": "da662b4e70865dec4af717796ba896f0e8726858b255aebda6cbfe0573f124bf",
                "adapter/adapter_model.safetensors": "23b1d18dff334f5c2c404c89dd0cf1161407ffa111a0142119bdf45c3f04c7dd"}
TRAIN_SHA = "242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4"
MEDIA_SHA = "82ca359beadc901f6fa9510a9ec03a9e3bb98e78bb8841ccb64b6f05aa9c1eef"
POLICY = "ordered-engineering-new-frozen-native-cap128-v1"


def require(condition, code):
    if not condition:
        raise ValueError(code)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def authenticate_manifest(directory, expected_sha):
    manifest = directory / "source-manifest.json"
    require(sha(manifest) == expected_sha, "engineering_source_manifest_sha_differs")
    proof = read(manifest)
    require(set(proof["files"]) == {path.name for path in directory.iterdir()
            if path.is_file() and path.name != "source-manifest.json"}, "engineering_source_coverage_differs")
    for name, expected in proof["files"].items():
        require(Path(name).name == name and sha(directory / name) == expected,
                "engineering_source_file_differs")
    return proof


def cpu_preflight(args):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
            and int(os.environ.get("WORLD_SIZE", "1")) == 1
            and int(os.environ.get("RANK", "0")) == 0, "single_GPU0_process_required")
    require(not args.private_root.exists() and not args.receipt.exists(), "fresh_engineering_outputs_required")
    require(not args.receipt.resolve().is_relative_to(args.private_root.resolve()), "anonymous_receipt_must_be_separate")
    authenticate_manifest(Path(__file__).resolve().parent, args.engineering_manifest_sha256)
    release = read(args.source_root / "ordered-release.json")
    payload = {key: value for key, value in release.items() if key != "id"}
    require(release.get("id") == digest(payload) == args.expected_release_id,
            "new_ordered_source_release_identity_differs")
    require(release.get("common_parent") == PARENT, "new_release_parent_differs")
    files = release["source_files"]
    actual = {str(path.relative_to(args.source_root)) for path in (args.source_root / "src").rglob("*.py")}
    require(set(files) == actual, "new_release_python_coverage_differs")
    for name, expected in files.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
                and sha(args.source_root / relative) == expected, "new_release_source_bytes_differ")
    require(sha(args.manifest) == TRAIN_SHA and sha(args.media_index) == MEDIA_SHA,
            "fixed_TRAIN_manifest_or_media_index_differs")
    previous = read(args.parent.parent / "run.json")
    require(previous.get("id") == digest({key: value for key, value in previous.items() if key != "id"})
            == PARENT["run"], "actual_continued_F_parent_run_differs")
    complete = read(args.parent / "complete.json")
    require(all(complete.get(key) == value for key, value in PARENT.items()), "actual_parent_checkpoint_differs")
    require(all(complete["files"].get(key) == value and sha(args.parent / key) == value
                for key, value in PARENT_FILES.items()), "actual_parent_checkpoint_bytes_differ")
    for name, expected in previous["model"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts and sha(args.model / relative) == expected,
                "actual_base_model_bytes_differ_from_parent")
    return release, previous, complete


def free_gpu_guard():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,name",
        "--format=csv,noheader,nounits"], text=True, timeout=20)
    rows = list(csv.reader(text.splitlines()))
    require(len(rows) == 4 and {int(row[0]) for row in rows} == {0, 1, 2, 3}
            and all("A100" in row[2] and int(row[1]) >= 30 * 1024 for row in rows),
            "four_free_A100_devices_required")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name",
        "--format=csv,noheader"], text=True, timeout=20)
    require(not apps.strip(), "hold_unrelated_GPU_compute_active")
    return {"four_A100_free_before_probe": True, "owned_GPU": 0, "world_size": 1}


def select_first_long(rows, media, capped_blocks):
    require(len(rows) == len({row["id"] for row in rows}) == 4096
            and Counter(row.get("mixture_family") for row in rows) == {"general": 2048, "temporal": 2048}
            and all(row.get("split") == "train" for row in rows), "fixed_complete_TRAIN_population_required")
    # Technical selection only: no answer/options/question quality is consulted.
    for ordinal, row in enumerate(sorted(rows, key=lambda item: item["id"])[:64]):
        item = media.get(row["video"])
        blocks, available = capped_blocks(row, item["metadata"], 64)
        if blocks == 64:
            require(sha(row["video"]) == item["sha256"], "selected_TRAIN_source_bytes_differ")
            return row, item, {"selection": "first_id_sorted_TRAIN_with_64_actual_capped_blocks",
                               "candidates_inspected": ordinal + 1, "actual_blocks": blocks,
                               "eligible_source_frames": available, "selected_source_sha256": item["sha256"]}
    raise ValueError("no_64_block_TRAIN_candidate_in_fixed_first64")


def tree_signature(value, tensor_digest, is_tensor):
    if is_tensor(value):
        return {"tensor_sha256": tensor_digest({"tensor": value.reshape(-1)}),
                "tensor_shape": list(value.shape), "tensor_dtype": str(value.dtype)}
    if isinstance(value, dict):
        return [[str(type(key)), str(key), tree_signature(item, tensor_digest, is_tensor)]
                for key, item in sorted(value.items(), key=lambda pair: (str(type(pair[0])), str(pair[0])))]
    if isinstance(value, (tuple, list)):
        return [tree_signature(item, tensor_digest, is_tensor) for item in value]
    require(value is None or isinstance(value, (str, int, float, bool)), "unsupported_optimizer_state_type")
    return value


def verify_update_summary(arm, updates):
    require(arm in ("F", "T", "S") and len(updates) == 2
            and [item["update"] for item in updates] == [1, 2], "exactly_two_engineering_updates_required")
    require(all(item["all_gradients_finite"] and item["lora_gradient_norm"] > 0
                and item["lora_delta_norm"] > 0 for item in updates), "actual_LoRA_QA_updates_required")
    require(all(math.isfinite(item[key]) for item in updates
                for key in ("lora_gradient_norm", "lora_delta_norm")), "nonfinite_update_norm")
    require(all(math.isfinite(value) and value >= 0 for item in updates
                for value in item["temporal_delta_norms"].values()), "nonfinite_temporal_movement")
    if arm != "F":
        require(updates[0]["temporal_delta_norms"]["temporal.up.weight"] > 0
                and updates[1]["temporal_delta_norms"]["temporal.down.weight"] > 0,
                "two_step_up_then_down_movement_required")


def runtime_probe(args, release, previous, complete, gpu_proof):
    # Source bytes and the complete parent/TRAIN pins have passed stdlib gates.
    sys.path.insert(0, str(args.source_root / "src"))
    import torch
    import transformers
    from trace_vl.v3.backbone import Backbone
    from trace_vl.v3.config import BackboneConfig, StreamConfig
    from trace_vl.core_vlm import ordered_training as ot
    from trace_vl.core_vlm.control import checkpoint_identity
    from trace_vl.core_vlm.data import read_split
    from trace_vl.core_vlm.native_backend import prepare_backend
    from trace_vl.core_vlm.ordered_native import make_ordered_qa
    from trace_vl.core_vlm.t2_evaluate import CappedEvaluationSamples, EvaluationMedia, capped_blocks
    from trace_vl.core_vlm.train import (checked_checkpoint, parameter_groups, parameter_delta_norm,
        tensor_digest, save_checkpoint, restore_checkpoint)

    require(ot.authenticate_release() == release and ot.COMMON_PARENT == PARENT and ot.PARENT_FILES == PARENT_FILES,
            "executed_release_or_parent_constants_differ")
    require(checked_checkpoint(args.parent, PARENT["run"]) == complete,
            "executed_parent_checkpoint_validation_differs")
    require(checkpoint_identity(args.model) == previous["model"], "executed_model_identity_differs")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    backend = prepare_backend("torch")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(0)
    require(torch.cuda.device_count() == 1, "exactly_one_visible_GPU_required")
    rows = read_split(args.manifest, "train")
    media = EvaluationMedia(args.media_index, args.private_root / "media-index-cache")
    row, _item, selection = select_first_long(rows, media, capped_blocks)
    write_new(args.private_root / "selected-TRAIN.private.json", {"row": row, "selection": selection})
    bb = Backbone(BackboneConfig(name=str(args.model), dtype="bfloat16", local_files_only=True),
                  StreamConfig(pixels_per_frame=65536), device="cuda:0")
    bb.add_lora(8, 16, dropout=0., adapter=str(args.parent / "adapter"))
    bb.enable_checkpointing()
    require(bb.tokenizer.eos_token_id is not None, "real_answer_EOS_required")
    package = Path(ot.__file__).parent
    code = {name: sha(package / name) for name in ("native.py", "data.py", "feature_cache.py", "t2_evaluate.py", "../v3/backbone.py")}
    cache_binding = {"policy": POLICY, "release_id": release["id"], "common_parent": PARENT,
                     "manifest_sha256": TRAIN_SHA, "media_index_sha256": MEDIA_SHA, "code": code,
                     "selected_id": row["id"], "selected_video_sha256": selection["selected_source_sha256"]}
    sample_args = SimpleNamespace(steps=64, pixels=65536, timestamp_policy="native-index-fps",
        native_check=True, decode_workers=1, feature_cache=str(args.private_root / "new-frozen-features" / digest(cache_binding)))
    cache_run = {"protocol": PROTOCOL, "manifest_sha256": TRAIN_SHA, "ids": [row["id"]],
                 "videos": {row["video"]: selection["selected_source_sha256"]}, "model": previous["model"],
                 "torch": str(torch.__version__), "transformers": transformers.__version__,
                 "config": vars(sample_args), "code": code}
    samples = CappedEvaluationSamples(bb, sample_args, [row], cache_run, media)
    steps, record = samples.batch([row])[0]
    require(len(steps) == 64 and all(not step.tokens.requires_grad for step in steps),
            "actual_frozen_128_frame_TRAIN_observation_required")
    write_new(args.private_root / "cache-binding.private.json", {**cache_binding, "producer": cache_run,
              "actual_frame_audit": record["native_layout"].audit})
    parent_state = torch.load(args.parent / "training.pt", map_location="cpu", weights_only=True)
    outputs, paired_init = {}, None
    for arm in ("F", "T", "S"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(17)
        torch.cuda.manual_seed_all(17)
        net = make_ordered_qa(bb, arm, answer_end_token_id=bb.tokenizer.eos_token_id,
            expected_native_sha256=release["source_files"][ot.SOURCE_KEY])
        params = {name: value for name, value in net.named_parameters() if value.requires_grad}
        with torch.no_grad():
            for name, value in params.items():
                if name.startswith("lm_model."):
                    old = parent_state["parameters"][name]
                    require(old.dtype == value.dtype and old.shape == value.shape, "parent_reset_tensor_contract_differs")
                    value.copy_(old)
        temporal = ot.parameter_schema(net, arm)
        initialization = ot.verify_loaded_initialization(SimpleNamespace(init_checkpoint=args.parent, ordered_arm=arm), params)
        if temporal:
            initial_digest = tensor_digest(temporal)
            if paired_init is None:
                paired_init = initial_digest
            require(initial_digest == paired_init, "T_S_initial_adapter_parameters_differ")
        parity = ot.validate_initial_native(net, steps, record)
        groups = parameter_groups(params)
        optimizer = ot.make_optimizer(groups, SimpleNamespace(ordered_arm=arm, lr=2e-5, ordered_adapter_lr_factor=50.))
        torch.manual_seed(100017)
        torch.cuda.manual_seed_all(100017)
        updates = []
        folder = args.private_root / arm
        folder.mkdir()
        identity = {"protocol": PROTOCOL, "scope": "engineering_only", "ordered_arm": arm,
                    "world_size": 1, "optimizer_updates": 2, "QA_presentations": 2,
                    "release_id": release["id"], "common_parent": PARENT,
                    "source_sha256": sha(__file__), "cache_binding_sha256": digest(cache_binding),
                    "architecture": net.architecture_config(), "full_pilot_eligible": False}
        run_id = digest(identity)
        write_new(folder / "engineering-run.private.json", {**identity, "id": run_id})
        for update in range(2):
            net.train()
            bb.visual.eval()
            optimizer.zero_grad(set_to_none=True)
            before = {name: value.detach().clone() for name, value in params.items()}
            start = time.monotonic()
            loss, info = net(steps, record)
            require(bool(torch.isfinite(loss)), "nonfinite_actual_QA_loss")
            loss.backward()
            lora_gradients = ot.gradient_audit(groups["lora"], 1)
            temporal_gradients = ot.gradient_audit(temporal, max(len(steps) - 3, 0))
            optimizer.step()
            torch.cuda.synchronize()
            temporal_delta = {name: parameter_delta_norm({name: value}, {name: before[name]})
                              for name, value in temporal.items()}
            result = {"update": update + 1, "all_gradients_finite": True,
                      "lora_gradient_norm": sum(value * value for value in lora_gradients.values()) ** .5,
                      "temporal_gradient_norms": temporal_gradients,
                      "lora_delta_norm": parameter_delta_norm(groups["lora"], before),
                      "temporal_delta_norms": temporal_delta, "seconds": time.monotonic() - start,
                      "active_historical_pairs": max(len(steps) - 3, 0),
                      "sequence_tokens": info["sequence_tokens"], "answer_tokens": info["answer_tokens"]}
            updates.append(result)
        verify_update_summary(arm, updates)
        net.eval()
        with torch.no_grad():
            expected_logits, expected_targets, _ = net.answer_logits(steps, record)
            expected_logits, expected_targets = expected_logits.cpu(), expected_targets.cpu()
        saved_digest = tensor_digest(params)
        optimizer_digest = digest(tree_signature(optimizer.state_dict(), tensor_digest, torch.is_tensor))
        save_checkpoint(folder, 2, run_id, bb, params, optimizer, 0, 1, updates)
        checkpoint = folder / "checkpoint-000002"
        receipt = checked_checkpoint(checkpoint, run_id)
        require(receipt["update"] == 2, "engineering_checkpoint_update_must_be_two")
        saved_state = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
        with torch.no_grad():
            for value in params.values():
                value.zero_()
            for state in optimizer.state.values():
                for value in state.values():
                    if torch.is_tensor(value):
                        value.zero_()
            for group in optimizer.param_groups:
                group["lr"] = 0.
        torch.manual_seed(999)
        torch.cuda.manual_seed_all(999)
        restored_update, restored_metrics = restore_checkpoint(checkpoint, run_id, params, optimizer, 0, 1)
        load_proof = ot.load_ordered_parameters(net, checkpoint, receipt, arm)
        require(restored_update == 2 and restored_metrics == updates and tensor_digest(params) == saved_digest
                and digest(tree_signature(optimizer.state_dict(), tensor_digest, torch.is_tensor)) == optimizer_digest,
                "engineering_full_state_roundtrip_differs")
        require(torch.equal(torch.get_rng_state(), saved_state["rng"][0]["cpu"])
                and torch.equal(torch.cuda.get_rng_state(), saved_state["rng"][0]["cuda"]),
                "engineering_RNG_roundtrip_differs")
        with torch.no_grad():
            actual_logits, actual_targets, _ = net.answer_logits(steps, record)
        require(torch.equal(actual_logits.cpu(), expected_logits) and torch.equal(actual_targets.cpu(), expected_targets),
                "engineering_teacher_forced_roundtrip_not_exact")
        outputs[arm] = {"initialization": initialization, "zero_parity": parity, "updates": updates,
                        "checkpoint_update": 2, "checkpoint_sha256": sha(checkpoint / "complete.json"),
                        "roundtrip": {**load_proof, "parameters_exact": True, "optimizer_exact": True, "RNG_exact": True,
                                      "teacher_full_vocabulary_exact": True, "targets_EOS_exact": True},
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3}
        write_new(folder / "engineering-proof.private.json", outputs[arm])
        del optimizer, net, params, temporal, groups, before
        torch.cuda.empty_cache()
    require(ot.authenticate_release() == release, "executed_source_changed_during_engineering")
    return {"protocol": PROTOCOL, "complete": True, "passed": True, "anonymous": True,
            "engineering_only": True, "full_pilot_completed": False, "full_pilot_eligible": False,
            "official_quality_score": False, "benchmark_questions_read": 0,
            "release_id": release["id"], "probe_sha256": sha(__file__),
            "parent_parameter_sha256": PARENT["adapter_sha256"], "TRAIN_manifest_sha256": TRAIN_SHA,
            "TRAIN_media_index_sha256": MEDIA_SHA, "GPU_guard": gpu_proof, "model_backend": backend,
            "runtime_flags": {"manual_seed": 17, "post_factory_seed": 100017,
                "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "global_deterministic_algorithms_forced": False,
                "global_deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32},
            "actual_frames": 128, "active_historical_pairs": 61, "technical_candidates_inspected": selection["candidates_inspected"],
            "same_T_S_initial_parameters": True, "arms": outputs,
            "private_identifiers_questions_answers_outputs_or_PTS_exported": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-root", "parent", "model", "manifest", "media-index", "private-root", "receipt"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--expected-release-id", required=True)
    parser.add_argument("--engineering-manifest-sha256", required=True)
    parser.add_argument("--wall-seconds", type=int, default=900, choices=range(60, 901))
    args = parser.parse_args()
    def timeout(_signal, _frame):
        raise TimeoutError("engineering_finite_wall_budget_exhausted")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.wall_seconds)
    started = time.monotonic()
    release, previous, complete = cpu_preflight(args)
    gpu = free_gpu_guard()
    args.private_root.mkdir(parents=True, mode=0o700)
    os.chmod(args.private_root, 0o700)
    write_new(args.private_root / "preflight.private.json", {"release": release, "parent": complete,
              "parent_run_sha256": sha(args.parent.parent / "run.json"), "GPU_guard": gpu})
    result = runtime_probe(args, release, previous, complete, gpu)
    result["wall_seconds"] = time.monotonic() - started
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.receipt, result)
    signal.alarm(0)
    print(json.dumps({"engineering_only": True, "passed": True, "actual_optimizer_updates_per_arm": 2,
                      "full_pilot_eligible": False, "receipt_sha256": sha(args.receipt)}))


if __name__ == "__main__":
    main()
