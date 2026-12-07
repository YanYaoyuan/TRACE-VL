"""Operator-aware full OVO inference; CPU publication and TRAIN-only smoke.

No model is imported at module load. The frozen encoded-observation sampler is
called unbound on the ONE newly loaded operator-aware backbone; its old model
constructor and old checkpoint loaders are never called.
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
import sys
import time

ARMS = ("capacity", "protected")
POLICY = "protected-state-scale20k-native-grid128-official-OVO-v1"
MODEL_PROTOCOL = "protected-state-scale20k-paired-joint-QA-v1"
TIMING_SCOPE = ("Synchronized shared-GPU warm request: clip hashes/metadata/cached features/"
                "native prefix/operator/greedy generation; excludes initialization, queue and descriptor precheck")


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    """Publish immutable complete JSON without exposing a partial saved unit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists():
        need(path.read_text() == raw, "immutable_operator_evaluation_output_changed")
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
            need(path.read_text() == raw, "immutable_operator_evaluation_output_race_differs")
    finally:
        temporary.unlink(missing_ok=True)


def verify_package(root, expected=None):
    root = Path(root).resolve()
    path = root / "bundle-manifest.json"
    need(expected is None or sha(path) == expected, "operator_evaluation_source_manifest_changed")
    value = read(path)
    files = value.get("files", {})
    need(files and isinstance(files, dict), "complete_operator_source_manifest_required")
    for name, expected_sha in files.items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts
             and sha(root / relative) == expected_sha, "operator_evaluation_source_bytes_changed")
    return sha(path)


def authenticate(path):
    package = Path(__file__).resolve().parents[1]
    package_sha = verify_package(package)
    source_path = package / "orchestration/protocol.json"
    source, value = read(source_path), read(path)
    training = source["training"]
    receipt_path = Path(training["data_complete"])
    receipt = read(receipt_path)
    prepared = source["data_preparation"]
    need(receipt.get("identity") == {"config_sha256": sha(package / prepared["config"]),
         "producer_sha256": sha(package / prepared["entry"]), "policy": training["observation_policy"]},
         "frozen_prepared_data_producer_or_config_differs")
    need(receipt.get("updates_per_arm") == training["updates"]
         and receipt.get("repeated_question_padding") == 0 and receipt.get("exact_byte_split_disjoint") is True
         and receipt.get("dev_excludes_declared_prior_training_sources") is True,
         "unique_source_disjoint_prepared_data_required")
    need(receipt.get("complete") is True and receipt.get("source_split_disjoint") is True
         and receipt.get("protocol_policy") == training["observation_policy"]
         and receipt.get("train_examples") == training["qualified_TRAIN_examples"]
         and receipt.get("train_unique_ids") == training["qualified_TRAIN_examples"],
         "complete_unique_TRAIN_data_receipt_required")
    expected = json.loads(json.dumps(source))
    expected["training"].update(manifest_sha256=receipt["train_manifest_sha256"],
        media_index_sha256=receipt["train_media_index_sha256"], data_complete_sha256=sha(receipt_path),
        dev_manifest_sha256=receipt["dev_manifest_sha256"], dev_media_index_sha256=receipt["dev_media_index_sha256"],
        general_QA=receipt["mixture_counts"]["general"], temporal_QA=receipt["mixture_counts"]["temporal"])
    expected["data_receipt_sha256"] = sha(receipt_path)
    expected["data_binding"] = {"source_protocol_sha256": sha(source_path),
        "data_receipt_sha256": sha(receipt_path),
        "preparation_config_sha256": sha(package / source["data_preparation"]["config"]),
        "dev_manifest_sha256": receipt["dev_manifest_sha256"], "dev_media_index_sha256": receipt["dev_media_index_sha256"],
        "source_split_disjoint": True, "frozen_before_training": True}
    need(value == expected, "frozen_source_and_data_bound_operator_protocol_required")
    for key in ("manifest", "media_index", "dev_manifest", "dev_media_index"):
        need(sha(value["training"][key]) == value["training"][key + "_sha256"], "frozen_prepared_data_changed")
    ev = value["evaluation"]
    need(value.get("protocol") == "protected-state-scale20k-paired-joint-QA-v1"
         and value.get("arms") == list(ARMS) and ev.get("decisions_per_arm") == 3035
         and ev.get("raw_max_new_tokens") == 8 and ev.get("pixels") == 65536
         and ev.get("minimum_frames") == 4 and ev.get("maximum_frames") == 128
         and ev.get("both_complete_before_quality") is True, "fixed_operator_public_QA_contract_required")
    need(sha(value["backend_contract"]) == value["backend_contract_sha256"], "bound_operator_backend_contract_changed")
    return value, package_sha


def _fixed_package(root, expected):
    root = Path(root)
    need(sha(root / "source-manifest.json") == expected, "frozen_visual_runtime_manifest_changed")
    files = read(root / "source-manifest.json")["files"]
    for name, expected_sha in files.items():
        need(Path(name).name == name and sha(root / name) == expected_sha, "frozen_visual_runtime_source_changed")


def frozen_modules(protocol):
    ev = protocol["official_evaluation"]
    runtime_dir = Path(ev["old_runtime_dir"]).resolve()
    resource_dir = Path(ev["resource_adapter_dir"]).resolve()
    _fixed_package(runtime_dir, ev["old_runtime_manifest_sha256"])
    _fixed_package(resource_dir, ev["resource_adapter_manifest_sha256"])
    need(sha(ev["old_runtime_config"]) == ev["old_runtime_config_sha256"], "frozen_visual_runtime_config_changed")
    for name in ("common", "descriptor", "runtime"):
        current = sys.modules.get(name)
        need(current is None or (getattr(current, "__file__", None)
             and Path(current.__file__).resolve() == runtime_dir / (name + ".py")),
             "foreign_frozen_runtime_module_forbidden")
    sys.path.insert(0, str(runtime_dir))
    modules = {name: importlib.import_module(name) for name in ("common", "descriptor", "runtime")}
    for name in ("run_benchmark", "admit"):
        spec = importlib.util.spec_from_file_location("protected_state_frozen_" + name, runtime_dir / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    spec = importlib.util.spec_from_file_location("protected_state_deadline_visual_sampler", resource_dir / "deadline_adapter.py")
    resource = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = resource
    spec.loader.exec_module(resource)
    modules["resource"] = resource
    return modules


def checkpoint_metadata(path, arm, protocol):
    path = Path(path)
    run, receipt = read(path.parent / "run.json"), read(path / "complete.json")
    release = read(protocol["model_release"])
    need(run.get("id") == digest({key: value for key, value in run.items() if key != "id"})
         and run.get("protocol") == MODEL_PROTOCOL and run.get("protected_state_arm") == arm
         and run.get("protected_state_release") == release and receipt.get("run") == run["id"]
         and run.get("protocol_sha256") == sha(protocol["_path"])
         and run.get("manifest_sha256") == protocol["training"]["manifest_sha256"]
         and run.get("config", {}).get("data_complete_sha256") == protocol["training"]["data_complete_sha256"]
         and receipt.get("update") == protocol["training"]["updates"]
         and run.get("config", {}).get("updates") == protocol["training"]["updates"]
         and run.get("config", {}).get("arm") == arm,
         "new_operator_frozen_final_checkpoint_identity_required")
    files = receipt.get("files", {})
    need("training.pt" in files and any(name.startswith("adapter/") for name in files),
         "complete_operator_adapter_and_training_state_required")
    for name, expected in files.items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts
             and sha(path / relative) == expected, "new_operator_checkpoint_bytes_changed")
    groups = receipt.get("parameter_groups", {})
    need(groups.get("lora", {}).get("parameters") == 6193152
         and groups.get("protected_state", {}).get("parameters") == 245856,
         "joint_LM_and_operator_checkpoint_groups_required")
    return run, receipt


def population(protocol, modules=None):
    modules = frozen_modules(protocol) if modules is None else modules
    ev = protocol["official_evaluation"]
    old = read(ev["old_runtime_config"])
    need(old["annotation_sha256"] == ev["annotation_sha256"], "official_annotation_binding_differs")
    adapter, dataset = modules["run_benchmark"].population(ev["adapter_dir"], ev["annotation"], old)
    need(len(dataset.decisions) == 3035, "all_original_3035_decisions_required")
    return adapter, dataset


def descriptors(protocol, decisions, modules):
    ev = protocol["official_evaluation"]
    return modules["run_benchmark"].input_descriptors(ev["input_manifest"], ev["input_manifest_sha256"],
        decisions, read(ev["old_runtime_config"]))


def smoke_path(protocol, arm):
    return Path(protocol["training_root"]) / "engineering/official-TRAIN-smoke" / arm / "smoke-ok.json"


def require_smoke(protocol, arm, checkpoint):
    path = smoke_path(protocol, arm)
    value = read(path)
    need(value.get("complete") is True and value.get("passed") is True
         and value.get("engineering_only") is True and value.get("benchmark_questions_read") == 0
         and value.get("arm") == arm and value.get("protocol_sha256") == sha(protocol["_path"])
         and value.get("checkpoint_complete_sha256") == sha(Path(checkpoint) / "complete.json")
         and value.get("package_sha256") == verify_package(Path(__file__).resolve().parents[1])
         and value.get("fresh_cache_events") == 13, "new_operator_public_prompt_TRAIN_smoke_required")
    return sha(path)


def run_identity(protocol, package_sha, checkpoint, arm, dataset, admission_sha):
    run, receipt = checkpoint_metadata(checkpoint, arm, protocol)
    value = {"policy": POLICY, "arm": arm, "package_sha256": package_sha,
        "protocol_sha256": sha(protocol["_path"]), "model_release_sha256": sha(protocol["model_release"]),
        "checkpoint_complete_sha256": sha(Path(checkpoint) / "complete.json"),
        "checkpoint_parameter_sha256": receipt["adapter_sha256"], "training_run": run["id"],
        "admission_sha256": admission_sha, "ids": [d.decision_id for d in dataset.decisions],
        "input_manifest_sha256": protocol["official_evaluation"]["input_manifest_sha256"],
        "generation": "unchanged official prompt; full-vocabulary raw greedy8; no options forcing/cleanup",
        "development_exposed": True, "both_complete_before_quality": True,
        "new_operator_aware_factory": True, "shared_GPU_resource_mode": True}
    value["id"] = digest(value)
    return value


class OperatorOfficialRuntime:
    def __init__(self, protocol, checkpoint, arm, feature_cache, device, *, engineering=False):
        self.config, self.arm, self.engineering = protocol, arm, engineering
        self.frozen = frozen_modules(protocol)
        self.frozen["common"].preimport_environment()
        source = Path(protocol["source_root"]).resolve()
        for name, module in tuple(sys.modules.items()):
            if name == "trace_vl" or name.startswith("trace_vl."):
                need(getattr(module, "__file__", None)
                     and Path(module.__file__).resolve().is_relative_to(source / "src"), "foreign_operator_model_source_imported")
        sys.path.insert(0, str(source / "src"))
        self.torch = importlib.import_module("torch")
        torch = self.torch
        torch.cuda.set_device(torch.device(device))
        capacity = torch.cuda.get_device_properties(torch.device(device)).total_memory
        limit = int(protocol["training"]["memory_cap_gib"]) * (1 << 30)
        torch.cuda.set_per_process_memory_fraction(limit / capacity, torch.device(device))
        helper = importlib.import_module("trace_vl.core_vlm.protected_state_training")
        release = helper.authenticate_release()
        self.bb, self.net, run, receipt, loaded = helper.load_trained_model(
            checkpoint, read(protocol["backend_contract"]), device=device, expected_update=protocol["training"]["updates"])
        need(run["protected_state_arm"] == arm and receipt["update"] == protocol["training"]["updates"],
             "operator_aware_loader_arm_or_update_differs")
        self.protocol = read(protocol["official_evaluation"]["old_runtime_config"])
        self.feature_cache = Path(feature_cache)
        self.modules = {name: importlib.import_module("trace_vl." + name) for name in
            ("core_vlm.data", "core_vlm.native", "core_vlm.feature_cache")}
        old_source = Path(self.protocol["source_root"])
        old_release = read(old_source / "full-history-release.json")
        self.visual_code = {}
        for name in ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py"):
            actual = source / "src/trace_vl/core_vlm" / name
            original = old_source / "src/trace_vl/core_vlm" / name
            need(sha(actual) == sha(original), "new_model_changed_frozen_visual_producer")
            self.visual_code[name] = sha(actual)
        need(sha(old_source / "full-history-release.json") == self.protocol["model_release_sha256"]
             and old_release["id"] == self.protocol["model_release_id"], "old_visual_producer_release_changed")
        decoder = self.modules["core_vlm.data"].decode_observation
        need(inspect.signature(decoder).parameters["timeout"].default == 180,
             "frozen_decoder_default_must_remain_180")
        # Derive only the two180->1800 decode deadlines. No old Runtime object
        # is constructed, and the new source remains the consumer model.
        self._sample = self.frozen["resource"].runtime_class(self.frozen["runtime"].Runtime).sample
        self.proof = {"arm": arm, "model_base": run["model"], "release_id": release["id"],
            "model_release_sha256": sha(protocol["model_release"]), "checkpoint": receipt,
            "checkpoint_complete_sha256": sha(Path(checkpoint) / "complete.json"),
            "loaded_parameters": loaded, "operator": self.net._protected_controller.proof,
            "inference_geometry": self.net.architecture_config(),
            "source_runtime_sampling_unbound_only": True, "old_Runtime_constructor_called": False,
            "visual_producer_model_release_sha256": self.protocol["model_release_sha256"],
            "new_operator_aware_checkpoint_loader": True, "resource_decode_timeout_seconds": 1800,
            "shared_GPU_memory_cap_GiB": protocol["training"]["memory_cap_gib"]}

    def sample(self, *args, **kwargs):
        return self._sample(self, *args, **kwargs)

    def generate(self, request, *, capture=False):
        frozen = self.frozen
        frozen["runtime"].public_request(request)
        descriptor, metadata, plan, clocks = frozen["descriptor"].load_descriptor(request["qualified_clip"], self.protocol)
        need((self.engineering and descriptor["purpose"] == "TRAIN-engineering-only")
             or (not self.engineering and descriptor["purpose"] == "benchmark"
                 and descriptor["decision_id"] == request["request_id"]), "operator_request_purpose_differs")
        with self.torch.no_grad():
            steps, record, cache = self.sample(request, descriptor, metadata, plan)
            need(record["question"] == request["prompt"] and record["native_layout"].question == request["prompt"]
                 and "options" not in record and "answer" not in record, "public_gold_free_native_prompt_changed")
            frozen["runtime"].validate_audit(record["native_layout"].audit, descriptor, plan)
            if not self.engineering:
                need(cache.get("hit") == 1 and cache.get("write") == 0, "existing_complete_dense_features_must_hit")
            embeds, _positions, _counter, _answer, info = self.net.prefix(steps, record)
            expected = [16] * (len(steps) - 2) + [s.grid[0] * s.grid[1] for s in steps[-2:]]
            need(info["mode"] == "grid" and info["recent_dense_steps"] == 2
                 and info["visual_tokens_per_step"] == expected and info["visual_tokens_total"] == sum(expected),
                 "actual_grid4_history_recent2_native_token_geometry_required")
            budget = self.protocol["short_max_new_tokens"] if request["role"] == "short" else self.protocol["free_max_new_tokens"]
            generated = self.net.generate_native(steps, record, max_new_tokens=budget,
                eos_ids=self.bb.tokenizer.eos_token_id, return_first_logits=capture)
            first = None
            if capture:
                generated, first = generated
                first = first.detach().cpu().float().clone()
            frozen["common"].validate_generation(generated, budget)
            result = {"request_id": request["request_id"], "raw_response": generated["response"], "generation": generated,
                "descriptor_sha256": sha(request["qualified_clip"]), "encoded_clocks": clocks,
                "observation": record["native_layout"].audit, "architecture": {**info, "prefix_tokens": int(embeds.shape[1])},
                "checkpoint_runtime": self.proof, "feature_cache": cache, "role": request["role"],
                "generation_policy": {"max_new_tokens": budget, "full_vocabulary_greedy": True,
                                      "forced_options": False, "response_cleanup": False},
                "original_source_affine_mapping_claimed": False, "engineering_only": self.engineering}
            self.last_sample = (steps, record, cache)
            return (result, first) if capture else result

    def close(self):
        self.net.close()


def train_smoke(args, protocol, package_sha):
    need(args.shards == 1 and args.shard == 0, "TRAIN_smoke_is_one_unsharded_fixture")
    ev = protocol["official_evaluation"]
    descriptor_path = ev["TRAIN_descriptor"]
    need(sha(descriptor_path) == ev["TRAIN_descriptor_sha256"], "fixed_public_prompt_TRAIN_descriptor_changed")
    run, receipt = checkpoint_metadata(args.checkpoint, args.arm, protocol)
    target = args.out / "smoke-ok.json"
    if target.exists():
        value = read(target)
        need(value.get("complete") is True and value.get("passed") is True
             and value.get("checkpoint_complete_sha256") == sha(Path(args.checkpoint) / "complete.json")
             and value.get("package_sha256") == package_sha and value.get("arm") == args.arm,
             "saved_operator_TRAIN_smoke_identity_differs")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    runtime = OperatorOfficialRuntime(protocol, args.checkpoint, args.arm, args.out / "private/features", args.device,
                                      engineering=True)
    frozen, torch = runtime.frozen, runtime.torch
    descriptor, metadata, plan, _clocks = frozen["descriptor"].load_descriptor(descriptor_path, runtime.protocol)
    need(descriptor["purpose"] == "TRAIN-engineering-only", "benchmark_inputs_forbidden_in_TRAIN_smoke")
    fixed = frozen["admit"].prompts(ev["constants"], ev["constants_git_blob"])
    original_new_cache, previous, events = runtime.bb.new_cache, [None], []

    def fresh_cache():
        value = original_new_cache()
        need(value is not previous[0] and int(value.get_seq_length()) == 0
             and not getattr(value, "_trace_protected_state_slots", {}), "fresh_operator_question_cache_required")
        previous[0] = value
        events.append(True)
        return value

    runtime.bb.new_cache = fresh_cache
    cases, first_request, first_generation = [], None, None
    try:
        for name, prompt, role in fixed:
            request = {"request_id": "TRAIN-operator-" + name, "prompt": prompt,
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
                 "operator_direct_cold_warm_first_all_vocab_or_raw_EOS_differs")
            cases.append({"case": name, "passed": True, "raw_tokens_EOS_exact": True,
                          "first_all_vocab_exact": True, "cold_write_warm_hit": True, **parity})
            if first_request is None:
                first_request, first_generation = request, generated
        repeated = runtime.generate(first_request)
        need(repeated["generation"] == first_generation and len(events) == 13,
             "operator_A_B_A_question_cache_isolation_differs")
        write_new(args.out / "runtime-proof.json", runtime.proof)
        value = {"complete": True, "passed": True, "engineering_only": True,
            "benchmark_questions_read": 0, "quality_scored": False, "arm": args.arm,
            "package_sha256": package_sha, "protocol_sha256": sha(args.protocol),
            "checkpoint_complete_sha256": sha(Path(args.checkpoint) / "complete.json"),
            "checkpoint_parameter_sha256": receipt["adapter_sha256"], "training_run": run["id"],
            "TRAIN_descriptor_sha256": sha(descriptor_path), "cases": cases,
            "fresh_cache_events": len(events), "A_B_A_isolation_exact": True,
            "runtime_proof_sha256": sha(args.out / "runtime-proof.json")}
        write_new(target, value)
    finally:
        try:
            runtime.close()
        finally:
            runtime.bb.new_cache = original_new_cache


def validate_unit(value, run, decision, descriptor_sha):
    need(value.get("run") == run["id"] and value.get("request_id") == decision.decision_id
         and value.get("descriptor_sha256") == descriptor_sha
         and value.get("checkpoint_runtime", {}).get("checkpoint_complete_sha256") == run["checkpoint_complete_sha256"]
         and value.get("checkpoint_runtime", {}).get("checkpoint", {}).get("adapter_sha256") == run["checkpoint_parameter_sha256"]
         and value.get("checkpoint_runtime", {}).get("arm") == run["arm"]
         and value["checkpoint_runtime"].get("model_release_sha256") == run["model_release_sha256"]
         and value["checkpoint_runtime"].get("new_operator_aware_checkpoint_loader") is True
         and value["checkpoint_runtime"].get("old_Runtime_constructor_called") is False
         and value.get("architecture", {}).get("protected_state_arm") == run["arm"]
         and value.get("raw_response") == value.get("generation", {}).get("response")
         and value.get("engineering_only") is False and value.get("role") == "short",
         "saved_operator_public_prediction_identity_differs")
    need(value.get("feature_cache", {}).get("hit") == 1 and value["feature_cache"].get("write") == 0,
         "formal_operator_features_must_all_hit_without_write")
    seconds = value.get("timing", {}).get("warm_request_end_to_end_seconds")
    need(type(seconds) in (float, int) and math.isfinite(seconds) and seconds >= 0,
         "finite_shared_GPU_request_timing_required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--publish-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    protocol, package_sha = authenticate(args.protocol)
    protocol["_path"] = str(args.protocol)
    if args.smoke:
        need(not args.publish_only, "smoke_and_CPU_publication_are_separate")
        train_smoke(args, protocol, package_sha)
        return
    need(args.shards == 4 and 0 <= args.shard < 4, "four_fixed_public_shards_required")
    frozen = frozen_modules(protocol)
    _adapter, dataset = population(protocol, frozen)
    mapping = descriptors(protocol, dataset.decisions, frozen)
    admission_sha = require_smoke(protocol, args.arm, args.checkpoint)
    identity = run_identity(protocol, package_sha, args.checkpoint, args.arm, dataset, admission_sha)
    args.out.mkdir(parents=True, exist_ok=True)
    run_path = args.out / "run.json"
    if args.publish_only:
        write_new(run_path, identity)
        return
    need(read(run_path) == identity, "CPU_published_operator_run_identity_required_before_workers")
    units = args.out / "questions"
    units.mkdir(exist_ok=True)
    with (args.out / (".shard-" + str(args.shard) + ".lock")).open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for decision in dataset.decisions[args.shard::4]:
            filename = hashlib.sha256(decision.decision_id.encode()).hexdigest() + ".json"
            path = units / filename
            if path.exists():
                validate_unit(read(path), identity, decision, mapping[decision.decision_id]["sha256"])
            else:
                pending.append((decision, path))
        if not pending:
            return
        runtime = OperatorOfficialRuntime(protocol, args.checkpoint, args.arm,
                                          protocol["official_evaluation"]["feature_cache"], args.device)
        try:
            for decision, path in pending:
                entry = mapping[decision.decision_id]
                descriptor, _metadata, _plan, clocks = frozen["descriptor"].load_descriptor(entry["path"], runtime.protocol)
                need(descriptor["decision_id"] == decision.decision_id and descriptor["purpose"] == "benchmark"
                     and clocks["annotation_time"] == decision.annotation_time
                     and clocks["requested_ceil_seconds"] == decision.requested_clip_end,
                     "operator_public_encoded_decision_endpoint_differs")
                request = {"request_id": decision.decision_id, "prompt": decision.prompt,
                           "qualified_clip": entry["path"], "role": "short"}
                runtime.torch.cuda.synchronize()
                started = time.monotonic()
                result = runtime.generate(request)
                runtime.torch.cuda.synchronize()
                result["timing"] = {"warm_request_end_to_end_seconds": time.monotonic() - started,
                    "scope": TIMING_SCOPE, "shared_GPU": True, "dedicated_hardware_benchmark": False}
                value = {"run": identity["id"], **result}
                validate_unit(value, identity, decision, entry["sha256"])
                write_new(path, value)
                print(json.dumps({"arm": args.arm, "shard": args.shard, "completed_one": True}), flush=True)
        finally:
            runtime.close()


if __name__ == "__main__":
    main()
