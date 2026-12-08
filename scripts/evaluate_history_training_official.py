#!/usr/bin/env python3
"""New restricted-QA checkpoint consumer of the frozen official OVO protocol.

Preparation/entry only: this file starts work only when invoked explicitly.
Original Stage004 source/data/descriptors/prompts/decoder/vision bytes stay
frozen. Formal inference is read-only over the COMPLETE existing canonical OVO
features; no legacy model/checkpoint loader is called. New TRAIN smoke fixtures
use an isolated cache and the trained default drop_old_visual generation path.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ARMS = ("capacity", "protected")
POLICY = "trace-history-channel-trained-official-OVO-v1"
MODEL_PROTOCOL = "trace-history-channel-joint-QA-v1"
RAW_GENERATION_FIELDS = {"token_ids", "response", "eos", "truncated", "stop_reason", "stop_token_id", "predicted_tokens", "max_new_tokens"}
TIMING_SCOPE = ("Synchronized shared-GPU warm request: clip hashes/metadata/cached features/"
    "native prefix/operator/greedy generation; excludes initialization, queue and descriptor precheck")


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists():
        need(path.read_text() == raw, "immutable_new_official_output_changed")
        return
    temporary = path.with_name(path.name + ".pending-" + str(os.getpid()))
    try:
        with temporary.open("x") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            need(path.read_text() == raw, "immutable_new_official_output_race_differs")
    finally:
        temporary.unlink(missing_ok=True)


def authenticate(config_path, run_root):
    """CPU-only frozen public assets + NEW final paired-training authentication."""
    config_path, run_root = Path(config_path), Path(run_root).resolve()
    config = read(config_path)
    need(config["protocol"] == MODEL_PROTOCOL and config["schema"] == "trace-history-channel-training-v1"
         and Path(config["run_root"]).resolve() == run_root
         and config["attention_policy"] == "drop_old_visual" and config["recent_steps"] == 2,
         "new_restricted_QA_consumer_training_identity_required")
    stage = Path(config["original_stage"])
    binding = read(stage / "stage-binding.json")
    need(binding["git_commit"] == config["original_training_source_commit"]
         and binding["bundle_sha256"] == config["original_stage_bundle_sha256"], "original_stage_binding_changed")
    base = module_at("trace_history_official_frozen_public_protocol", stage / "evaluation/evaluate_official.py")
    base.verify_package(stage, config["original_stage_bundle_sha256"])
    original_root = Path(read(stage / "orchestration/protocol.json")["training_root"])
    original_path = original_root / "private/protocol.frozen.json"
    original, package = base.authenticate(original_path)
    original["_path"] = str(original_path)
    need(package == config["original_stage_bundle_sha256"]
         and original["official_evaluation"]["feature_cache"] == str(original_root / "official-features")
         and Path(config["source_root"]).resolve() == stage / "model",
         "exact_current_complete_original_r32_canonical_feature_namespace_required")
    paired_path = run_root / "paired-update1024-audit.json"
    paired = read(paired_path)
    need(paired.get("complete") is True and paired.get("passed") is True
         and paired.get("target_update") == 1024 and paired.get("same_actual_ID_order") is True
         and paired.get("unique_TRAIN_questions") == 16384
         and paired.get("config_sha256") == sha(config_path), "both_new_final_matched_training_arms_required")
    base_models = []
    for arm in ARMS:
        cp = run_root / "train" / arm / "checkpoint-001024"
        run, receipt = checkpoint_metadata(config_path, config, cp, arm)
        need(paired["arms"][arm]["run"] == run["id"]
             and paired["arms"][arm]["complete_sha256"] == sha(cp / "complete.json")
             and paired["arms"][arm]["schedule_sha256"] == run["protected_state_schedule_sha256"],
             "new_paired_final_audit_checkpoint_binding_changed")
        base_models.append(run["model"])
    model_root = Path(config["model"])
    files = sorted(path for path in model_root.rglob("*") if path.is_file()
        and path.suffix in {".safetensors", ".json", ".jinja", ".txt", ".model"}
        and ".cache" not in path.relative_to(model_root).parts)
    need(files and any(path.suffix == ".safetensors" for path in files), "actual_local_base_safetensors_required")
    actual_model = {str(path.relative_to(model_root)): sha(path) for path in files}
    need(base_models[0] == base_models[1] == actual_model, "both_new_consumers_must_load_exact_original_base_model_bytes")
    return config, original, base


def checkpoint_metadata(config_path, config, checkpoint, arm):
    checkpoint = Path(checkpoint)
    expected = Path(config["run_root"]) / "train" / arm / "checkpoint-001024"
    need(arm in ARMS and checkpoint.resolve() == expected.resolve(), "new_final1024_arm_checkpoint_required")
    run, receipt = read(checkpoint.parent / "run.json"), read(checkpoint / "complete.json")
    repo = Path(__file__).resolve().parents[1]
    need(run.get("protocol") == MODEL_PROTOCOL and run.get("protected_state_arm") == arm
         and run.get("protocol_sha256") == sha(config_path)
         and run.get("trainer_sha256") == sha(repo / "scripts/train_history_channel.py")
         and run.get("external_history_core_sha256") == config["history_core"]["sha256"]
         and run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
         and receipt.get("run") == run["id"] and receipt.get("update") == 1024,
         "new_consumer_checkpoint_run_config_source_binding_required")
    required = {"training.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"}
    need(required.issubset(receipt.get("files", {})), "complete_NEW_adapter_optimizer_RNG_checkpoint_required")
    for name, expected_sha in receipt["files"].items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts
             and sha(checkpoint / relative) == expected_sha, "new_final_checkpoint_bytes_changed")
    groups = receipt["parameter_groups"]
    need(groups["lora"]["parameters"] == 60948480 and groups["protected_state"]["parameters"] == 245856,
         "new_matched_LoRA_and_operator_parameter_capacity_required")
    return run, receipt


def smoke_path(config, arm):
    return Path(config["run_root"]) / "engineering/official-TRAIN-smoke" / arm / "smoke-ok.json"


def require_smoke(config_path, config, original, base, checkpoint, arm):
    path = smoke_path(config, arm)
    value = read(path)
    need(value.get("complete") is True and value.get("passed") is True
         and value.get("engineering_only") is True and value.get("benchmark_questions_read") == 0
         and value.get("quality_scored") is False and value.get("arm") == arm
         and value.get("config_sha256") == sha(config_path)
         and value.get("original_protocol_sha256") == sha(original["_path"])
         and value.get("original_package_sha256") == config["original_stage_bundle_sha256"]
         and value.get("adapter_source_sha256") == sha(__file__)
         and value.get("checkpoint_complete_sha256") == sha(Path(checkpoint) / "complete.json")
         and value.get("fresh_cache_events") == 13 and value.get("A_B_A_isolation_exact") is True
         and value.get("trained_history_FA_policy") == "drop_old_visual"
         and [case.get("case") for case in value.get("cases", [])] == ["mc", "number", "yesno", "free64"]
         and all(all(case.get(key) is True for key in ("passed", "raw_tokens_EOS_exact", "first_all_vocab_exact",
                 "actual_drop_old_visual_policy", "cold_write_warm_hit", "native_inputs_exact", "actual_frames_exact",
                 "visual_features_exact", "prefix_embeddings_exact", "MRoPE_exact")) for case in value["cases"]),
         "new_consumer_default_drop_TRAIN_direct_cold_warm_smoke_required")
    proof_path = Path(value["runtime_proof_path"]).resolve()
    need(proof_path.is_relative_to(path.parent.resolve() / "private")
         and sha(proof_path) == value["runtime_proof_sha256"], "new_TRAIN_smoke_runtime_proof_bytes_required")
    proof = read(proof_path)
    old_visual = read(original["official_evaluation"]["old_runtime_config"])
    run, receipt = checkpoint_metadata(config_path, config, checkpoint, arm)
    need(proof.get("new_history_training_consumer") is True and proof.get("history_training_protocol") == MODEL_PROTOCOL
         and proof.get("arm") == arm and proof.get("config_sha256") == sha(config_path)
         and proof.get("adapter_source_sha256") == sha(__file__)
         and proof.get("history_core_sha256") == config["history_core"]["sha256"]
         and proof.get("checkpoint_complete_sha256") == sha(Path(checkpoint) / "complete.json")
         and proof.get("loaded_parameters", {}).get("exact_checkpoint_copy") is True
         and proof.get("loaded_parameters", {}).get("parameter_sha256") == receipt["adapter_sha256"]
         and proof.get("model_base") == run["model"]
         and proof.get("default_generation_history_FA_policy") == "drop_old_visual"
         and proof.get("inference_geometry", {}).get("default_generation_history_FA_policy") == "drop_old_visual"
         and proof.get("source_runtime_sampling_unbound_only") is True
         and proof.get("old_Runtime_constructor_called") is False and proof.get("old_load_trained_model_called") is False
         and proof.get("visual_producer_model_release_sha256") == old_visual["model_release_sha256"]
         and proof.get("resource_decode_timeout_seconds") == 1800
         and value.get("TRAIN_descriptor_sha256") == original["official_evaluation"]["TRAIN_descriptor_sha256"],
         "new_TRAIN_smoke_full_runtime_consumer_and_frozen_producer_proof_required")
    return sha(path)


def run_identity(config_path, config, original, base, checkpoint, arm, dataset, admission_sha):
    run, receipt = checkpoint_metadata(config_path, config, checkpoint, arm)
    value = {"policy": POLICY, "arm": arm, "config_sha256": sha(config_path),
        "original_protocol_sha256": sha(original["_path"]),
        "original_package_sha256": config["original_stage_bundle_sha256"],
        "adapter_source_sha256": sha(__file__), "trainer_sha256": run["trainer_sha256"],
        "history_core_sha256": config["history_core"]["sha256"],
        "model_release_sha256": sha(original["model_release"]),
        "checkpoint_complete_sha256": sha(Path(checkpoint) / "complete.json"),
        "checkpoint_parameter_sha256": receipt["adapter_sha256"], "training_run": run["id"],
        "admission_sha256": admission_sha, "ids": [d.decision_id for d in dataset.decisions],
        "input_manifest_sha256": original["official_evaluation"]["input_manifest_sha256"],
        "annotation_sha256": original["official_evaluation"]["annotation_sha256"],
        "generation": "unchanged official prompt; full-vocabulary raw greedy8; no forced options or response cleanup",
        "new_history_training_consumer": True, "trained_history_FA_policy": "drop_old_visual",
        "default_generation_history_FA_policy": "drop_old_visual",
        "canonical_feature_cache_reused": True, "feature_cache_read_only": True,
        "canonical_feature_cache_source_root": original["official_evaluation"]["feature_cache"],
        "paired_final_training_audit_sha256": sha(Path(config["run_root"]) / "paired-update1024-audit.json"),
        "development_exposed": True, "both_complete_before_quality": True,
        "shared_GPU_resource_mode": True, "constant_memory_streaming_claim": False}
    value["id"] = digest(value)
    return value


def runtime_class(base, trainer):
    class HistoryOfficialRuntime(base.OperatorOfficialRuntime):
        def __init__(self, config_path, config, original, checkpoint, arm, feature_cache, device, *, engineering=False):
            self.history_config, self.config, self.arm, self.engineering = config, original, arm, engineering
            self.frozen = base.frozen_modules(original)
            self.frozen["common"].preimport_environment()
            self.bb, self.net, run, receipt, loaded = trainer.load_history_model(config_path, checkpoint, device)
            self.torch = importlib.import_module("torch")
            need(receipt["update"] == 1024 and run["protected_state_arm"] == arm
                 and loaded["exact_checkpoint_copy"] is True
                 and loaded["default_generation_history_FA_policy"] == "drop_old_visual",
                 "new_protocol_checkpoint_loader_and_default_drop_required")
            self.protocol = read(original["official_evaluation"]["old_runtime_config"])
            self.feature_cache = Path(feature_cache)
            self.modules = {name: importlib.import_module("trace_vl." + name) for name in
                ("core_vlm.data", "core_vlm.native", "core_vlm.feature_cache")}
            source, old_source = Path(config["source_root"]), Path(self.protocol["source_root"])
            self.visual_code = {}
            for name in ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py"):
                actual = source / "src/trace_vl/core_vlm" / name
                old = old_source / "src/trace_vl/core_vlm" / name
                need(sha(actual) == sha(old), "current_canonical_frozen_visual_producer_bytes_changed")
                self.visual_code[name] = sha(actual)
            need(sha(old_source / "full-history-release.json") == self.protocol["model_release_sha256"],
                 "canonical_visual_producer_release_changed")
            decoder = self.modules["core_vlm.data"].decode_observation
            need(inspect.signature(decoder).parameters["timeout"].default == 180,
                 "original_decoder_source_default_must_stay180")
            self._sample = self.frozen["resource"].runtime_class(self.frozen["runtime"].Runtime).sample
            self.proof = {"arm": arm, "model_base": run["model"], "checkpoint": receipt,
                "checkpoint_complete_sha256": sha(Path(checkpoint) / "complete.json"),
                "model_release_sha256": sha(original["model_release"]), "loaded_parameters": loaded,
                "operator": self.net._protected_controller.proof,
                "inference_geometry": self.net.architecture_config(),
                "source_runtime_sampling_unbound_only": True, "old_Runtime_constructor_called": False,
                "old_load_trained_model_called": False, "new_operator_aware_checkpoint_loader": True,
                "new_history_training_consumer": True, "history_training_protocol": MODEL_PROTOCOL,
                "trained_history_FA_policy": "drop_old_visual", "default_generation_history_FA_policy": "drop_old_visual",
                "config_sha256": sha(config_path), "original_protocol_sha256": sha(original["_path"]),
                "adapter_source_sha256": sha(__file__), "history_core_sha256": config["history_core"]["sha256"],
                "visual_producer_model_release_sha256": self.protocol["model_release_sha256"],
                "canonical_feature_cache_reused": not engineering, "feature_cache_read_only": not engineering,
                "canonical_feature_cache_source_root": original["official_evaluation"]["feature_cache"],
                "resource_decode_timeout_seconds": 1800, "shared_GPU_memory_cap_GiB": 39,
                "constant_memory_streaming_claim": False}
            if not engineering:
                cache_module = self.modules["core_vlm.feature_cache"]
                class ReadOnlyCanonical(cache_module.SharedVisionSamples):
                    def _read_or_decode(samples, key):
                        need(samples._path(key).is_file(), "complete_canonical_OVO_feature_missing_no_new_numerics_written")
                        return super()._read_or_decode(key)
                    def _publish(samples, key, entry):
                        raise RuntimeError("formal_OVO_cache_is_read_only")
                class PerRuntimeCacheFacade:
                    SharedVisionSamples = ReadOnlyCanonical
                    def __getattr__(_self, key):
                        return getattr(cache_module, key)
                self.modules["core_vlm.feature_cache"] = PerRuntimeCacheFacade()

        def generate(self, request, *, capture=False):
            # The frozen raw-generation validator has an EXACT eight-field
            # schema. Validate that unchanged projection, then retain the
            # additional FA audit separately AND in the new consumer envelope.
            # Calling the old generate method directly would reject the new
            # audit field despite identical raw token/response semantics.
            frozen, torch = self.frozen, self.torch
            frozen["runtime"].public_request(request)
            descriptor, metadata, plan, clocks = frozen["descriptor"].load_descriptor(
                request["qualified_clip"], self.protocol)
            need((self.engineering and descriptor["purpose"] == "TRAIN-engineering-only")
                 or (not self.engineering and descriptor["purpose"] == "benchmark"
                     and descriptor["decision_id"] == request["request_id"]), "new_official_request_purpose_differs")
            torch.cuda.reset_peak_memory_stats(self.bb.device)
            with torch.no_grad():
                steps, record, cache = self.sample(request, descriptor, metadata, plan)
                need(record["question"] == request["prompt"]
                     and record["native_layout"].question == request["prompt"]
                     and "options" not in record and "answer" not in record, "gold_free_public_prompt_must_remain_exact")
                frozen["runtime"].validate_audit(record["native_layout"].audit, descriptor, plan)
                if not self.engineering:
                    need(cache["hit"] == 1 and cache["write"] == 0, "complete_existing_canonical_features_must_hit")
                embeds, _positions, _counter, _answer, info = self.net.prefix(steps, record)
                expected = [16] * (len(steps) - 2) + [step.grid[0] * step.grid[1] for step in steps[-2:]]
                need(info["mode"] == "grid" and info["recent_dense_steps"] == 2
                     and info["visual_tokens_per_step"] == expected
                     and info["visual_tokens_total"] == sum(expected), "unchanged_grid4_history_recent2_geometry_required")
                budget = self.protocol["short_max_new_tokens"] if request["role"] == "short" else self.protocol["free_max_new_tokens"]
                generated = self.net.generate_native(steps, record, max_new_tokens=budget,
                    eos_ids=self.bb.tokenizer.eos_token_id, return_first_logits=capture)
                first = None
                if capture:
                    generated, first = generated
                    first = first.detach().cpu().float().clone()
                need(set(generated) == RAW_GENERATION_FIELDS | {"history_attention"},
                     "new_generation_may_add_only_declared_history_attention_audit")
                frozen["common"].validate_generation({key: generated[key] for key in RAW_GENERATION_FIELDS}, budget)
                audit = generated["history_attention"]
                need(audit.get("history_FA_policy") == "drop_old_visual"
                     and audit.get("pruned_before_any_question_token") is True
                     and audit.get("native_linear_and_protected_states_unchanged") is True
                     and audit.get("original_MRoPE_retained") is True
                     and audit.get("historical_text_KV_retained") is True,
                     "official_new_trained_default_must_restrict_old_visual_FA")
                result = {"request_id": request["request_id"], "raw_response": generated["response"],
                    "generation": generated, "descriptor_sha256": sha(request["qualified_clip"]),
                    "encoded_clocks": clocks, "observation": record["native_layout"].audit,
                    "architecture": {**info, "prefix_tokens": int(embeds.shape[1]),
                        "trained_history_FA_policy": "drop_old_visual",
                        "default_generation_history_FA_policy": "drop_old_visual",
                        "actual_greedy_LM_input_tokens": int(embeds.shape[1]) + max(0, generated["predicted_tokens"] - 1)},
                    "checkpoint_runtime": self.proof, "feature_cache": cache, "role": request["role"],
                    "generation_policy": {"max_new_tokens": budget, "full_vocabulary_greedy": True,
                        "forced_options": False, "response_cleanup": False},
                    "original_source_affine_mapping_claimed": False, "engineering_only": self.engineering,
                    "new_history_training_consumer": True, "history_attention": audit,
                    "resources": {"peak_allocated_GiB": torch.cuda.max_memory_allocated(self.bb.device) / (1 << 30),
                        "peak_reserved_GiB": torch.cuda.max_memory_reserved(self.bb.device) / (1 << 30),
                        "KV_bytes_before_question_before_pruning": audit["KV_bytes_before_question_before_pruning"],
                        "KV_bytes_before_question_after_pruning": audit["KV_bytes_before_question_after_pruning"]}}
                self.last_sample = (steps, record, cache)
                return (result, first) if capture else result

    return HistoryOfficialRuntime


def train_smoke(args, config, original, base, Runtime):
    target = smoke_path(config, args.arm)
    need(args.out.resolve() == target.parent.resolve() and args.shards == 1 and args.shard == 0,
         "new_correct_unsharded_TRAIN_smoke_output_path_required")
    if target.exists():
        require_smoke(args.config, config, original, base, args.checkpoint, args.arm)
        return
    ev = original["official_evaluation"]
    descriptor_path = ev["TRAIN_descriptor"]
    need(sha(descriptor_path) == ev["TRAIN_descriptor_sha256"], "fixed_public_TRAIN_descriptor_changed")
    args.out.mkdir(parents=True, exist_ok=True)
    attempt = args.out / "private" / ("smoke-attempt-" + str(os.getpid()))
    need(not attempt.exists(), "fresh_new_TRAIN_smoke_attempt_required")
    runtime = Runtime(args.config, config, original, args.checkpoint, args.arm,
        attempt / "features", args.device, engineering=True)
    frozen, torch = runtime.frozen, runtime.torch
    descriptor, metadata, plan, _ = frozen["descriptor"].load_descriptor(descriptor_path, runtime.protocol)
    need(descriptor["purpose"] == "TRAIN-engineering-only", "official_smoke_reads_TRAIN_only")
    fixed = frozen["admit"].prompts(ev["constants"], ev["constants_git_blob"])
    original_new_cache, previous, events = runtime.bb.new_cache, [None], []
    def fresh_cache():
        cache = original_new_cache()
        need(cache is not previous[0] and int(cache.get_seq_length()) == 0
             and not getattr(cache, "_trace_protected_state_slots", {}), "fresh_new_consumer_QA_cache_required")
        previous[0] = cache
        events.append(True)
        return cache
    runtime.bb.new_cache = fresh_cache
    cases, first_request, first_generation = [], None, None
    try:
        for name, prompt, role in fixed:
            request = {"request_id": "TRAIN-history-" + name, "prompt": prompt,
                "qualified_clip": descriptor_path, "role": role}
            budget = runtime.protocol["short_max_new_tokens"] if role == "short" else runtime.protocol["free_max_new_tokens"]
            with torch.no_grad():
                direct = runtime.sample(request, descriptor, metadata, plan, direct=True)
                generated, first = runtime.net.generate_native(direct[0], direct[1], max_new_tokens=budget,
                    eos_ids=runtime.bb.tokenizer.eos_token_id, return_first_logits=True)
                first = first.detach().cpu().float().clone()
            cold, cold_first = runtime.generate(request, capture=True)
            parity = frozen["admit"].compare(runtime, direct, runtime.last_sample)
            warm, warm_first = runtime.generate(request, capture=True)
            need(cold["generation"] == warm["generation"] == generated
                 and torch.equal(first, cold_first) and torch.equal(first, warm_first)
                 and cold["feature_cache"]["hit"] == 0 and cold["feature_cache"]["write"] == 1
                 and warm["feature_cache"]["hit"] == 1 and warm["feature_cache"]["write"] == 0,
                 "new_drop_direct_cold_warm_all_vocab_raw_tokens_EOS_must_match")
            need(generated["history_attention"]["history_FA_policy"] == "drop_old_visual",
                 "direct_new_generation_must_use_trained_default_drop")
            cases.append({"case": name, "passed": True, "raw_tokens_EOS_exact": True,
                "first_all_vocab_exact": True, "cold_write_warm_hit": True,
                "actual_drop_old_visual_policy": True, **parity})
            if first_request is None:
                first_request, first_generation = request, generated
        repeated = runtime.generate(first_request)
        need(repeated["generation"] == first_generation and len(events) == 13,
             "new_drop_A_B_A_fresh_cache_isolation_required")
        write_new(attempt / "runtime-proof.json", runtime.proof)
        write_new(target, {"complete": True, "passed": True, "engineering_only": True,
            "benchmark_questions_read": 0, "quality_scored": False, "arm": args.arm,
            "config_sha256": sha(args.config), "original_protocol_sha256": sha(original["_path"]),
            "original_package_sha256": config["original_stage_bundle_sha256"],
            "adapter_source_sha256": sha(__file__),
            "checkpoint_complete_sha256": sha(Path(args.checkpoint) / "complete.json"),
            "trained_history_FA_policy": "drop_old_visual", "cases": cases,
            "fresh_cache_events": len(events), "A_B_A_isolation_exact": True,
            "TRAIN_descriptor_sha256": sha(descriptor_path),
            "runtime_proof_path": str(attempt / "runtime-proof.json"),
            "runtime_proof_sha256": sha(attempt / "runtime-proof.json")})
    finally:
        runtime.bb.new_cache = original_new_cache
        runtime.close()


def validate_unit(value, run, decision, descriptor_sha):
    proof = value.get("checkpoint_runtime", {})
    need(value.get("run") == run["id"] and value.get("request_id") == decision.decision_id
         and value.get("descriptor_sha256") == descriptor_sha
         and proof.get("checkpoint_complete_sha256") == run["checkpoint_complete_sha256"]
         and proof.get("checkpoint", {}).get("adapter_sha256") == run["checkpoint_parameter_sha256"]
         and proof.get("arm") == run["arm"] and proof.get("new_history_training_consumer") is True
         and proof.get("history_training_protocol") == MODEL_PROTOCOL
         and proof.get("old_Runtime_constructor_called") is False
         and proof.get("old_load_trained_model_called") is False
         and proof.get("config_sha256") == run["config_sha256"]
         and proof.get("adapter_source_sha256") == run["adapter_source_sha256"]
         and proof.get("default_generation_history_FA_policy") == "drop_old_visual"
         and proof.get("canonical_feature_cache_reused") is True and proof.get("feature_cache_read_only") is True
         and proof.get("canonical_feature_cache_source_root") == run["canonical_feature_cache_source_root"]
         and value.get("architecture", {}).get("protected_state_arm") == run["arm"]
         and value.get("raw_response") == value.get("generation", {}).get("response")
         and value.get("engineering_only") is False and value.get("role") == "short",
         "new_trained_consumer_public_prediction_identity_differs")
    need(value.get("feature_cache", {}).get("hit") == 1 and value["feature_cache"].get("write") == 0,
         "new_formal_features_must_be_existing_canonical_hits_without_any_write")
    audit = value.get("history_attention", {})
    need(audit == value["generation"].get("history_attention")
         and audit.get("history_FA_policy") == "drop_old_visual"
         and audit.get("pruned_before_any_question_token") is True
         and audit.get("original_MRoPE_retained") is True
         and audit.get("native_linear_and_protected_states_unchanged") is True
         and audit.get("historical_text_KV_retained") is True
         and audit.get("constant_memory_streaming_claim") is False,
         "actual_trained_restricted_QA_FA_generation_audit_required")
    seconds = value.get("timing", {}).get("warm_request_end_to_end_seconds")
    need(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0,
         "finite_warm_public_request_timing_required")


def source_bindings(args, config):
    repo = Path(__file__).resolve().parents[1]
    names = (str(Path(__file__).resolve().relative_to(repo)), "scripts/train_history_channel.py",
             config["history_core"]["path"])
    if args.source_commit:
        need(re.fullmatch(r"[0-9a-f]{40}", args.source_commit), "full_public_adapter_source_commit_required")
        for name in names:
            raw = subprocess.check_output(["git", "-C", str(repo), "show", args.source_commit + ":" + name], timeout=60)
            need((repo / name).read_bytes() == raw, "actual_public_consumer_source_must_match_commit")
    return {name: sha(repo / name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "run-root", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--publish-only", action="store_true")
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    os.umask(0o077)
    sys.dont_write_bytecode = True
    config, original, base = authenticate(args.config, args.run_root)
    source_bindings(args, config)
    checkpoint_metadata(args.config, config, args.checkpoint, args.arm)
    repo = Path(__file__).resolve().parents[1]
    trainer = module_at("trace_history_official_new_checkpoint_loader", repo / "scripts/train_history_channel.py")
    Runtime = runtime_class(base, trainer)
    if args.smoke:
        need(not args.publish_only, "new_TRAIN_smoke_and_CPU_publication_are_distinct")
        train_smoke(args, config, original, base, Runtime)
        return
    need(args.shards == 4 and 0 <= args.shard < 4, "four_fixed_official_public_shards_required")
    need(args.out.resolve() == Path(config["run_root"]).resolve() / "official" / args.arm,
         "new_consumer_owned_official_arm_output_required")
    frozen = base.frozen_modules(original)
    _adapter, dataset = base.population(original, frozen)
    mapping = base.descriptors(original, dataset.decisions, frozen)
    admitted = require_smoke(args.config, config, original, base, args.checkpoint, args.arm)
    identity = run_identity(args.config, config, original, base, args.checkpoint, args.arm, dataset, admitted)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.publish_only:
        write_new(args.out / "run.json", identity)
        return
    need(read(args.out / "run.json") == identity, "CPU_published_new_official_run_identity_required")
    units = args.out / "questions"
    units.mkdir(exist_ok=True)
    with (args.out / f".shard-{args.shard}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for decision in dataset.decisions[args.shard::4]:
            path = units / (hashlib.sha256(decision.decision_id.encode()).hexdigest() + ".json")
            if path.exists():
                validate_unit(read(path), identity, decision, mapping[decision.decision_id]["sha256"])
            else:
                pending.append((decision, path))
        if not pending:
            return
        runtime = Runtime(args.config, config, original, args.checkpoint, args.arm,
            original["official_evaluation"]["feature_cache"], args.device)
        try:
            for decision, path in pending:
                entry = mapping[decision.decision_id]
                descriptor, metadata, plan, clocks = frozen["descriptor"].load_descriptor(entry["path"], runtime.protocol)
                need(descriptor["decision_id"] == decision.decision_id and descriptor["purpose"] == "benchmark"
                     and clocks["annotation_time"] == decision.annotation_time
                     and clocks["requested_ceil_seconds"] == decision.requested_clip_end,
                     "unchanged_official_encoded_decision_endpoint_required")
                request = {"request_id": decision.decision_id, "prompt": decision.prompt,
                    "qualified_clip": entry["path"], "role": "short"}
                prep_at = time.monotonic()
                with runtime.torch.no_grad():
                    steps, record, cache = runtime.sample(request, descriptor, metadata, plan)
                runtime.torch.cuda.synchronize()
                need(cache["hit"] == 1 and cache["write"] == 0, "existing_current_r32_canonical_features_only")
                preparation = {"seconds": time.monotonic() - prep_at, "hit": 1, "write": 0,
                    "scope": "read-only current canonical frozen vision lookup before matched warm LM timing"}
                del steps, record
                at = time.monotonic()
                result = runtime.generate(request)
                runtime.torch.cuda.synchronize()
                result["canonical_feature_preparation"] = preparation
                result["timing"] = {"warm_request_end_to_end_seconds": time.monotonic() - at,
                    "scope": TIMING_SCOPE, "shared_GPU": True, "dedicated_hardware_benchmark": False}
                value = {"run": identity["id"], **result}
                validate_unit(value, identity, decision, entry["sha256"])
                write_new(path, value)
                print(json.dumps({"policy": POLICY, "arm": args.arm, "shard": args.shard,
                    "completed_one": True, "partial_quality_read": False}), flush=True)
        finally:
            runtime.close()


if __name__ == "__main__":
    main()
