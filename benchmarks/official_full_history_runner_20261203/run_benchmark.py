"""Full3035 raw OVO inference; waits for complete sealed descriptor inputs."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from common import SUBJECTS, authenticate, digest, need, read, sha, write_new
from descriptor import load_descriptor
from runtime import Runtime

ADAPTER_SHA = "3a5d0d6a3ec3a74a054873a3983bb94531fe2bc726e7ea27735cc43d1bae266f"
INPUT_SCHEMA = "official-ovo-encoded-input-manifest-v1"


def population(adapter_dir, annotation, protocol):
    path = Path(adapter_dir) / "protocol.py"
    need(sha(path) == ADAPTER_SHA and sha(annotation) == protocol["annotation_sha256"], "pinned_OVO_adapter_or_annotation_changed")
    spec = importlib.util.spec_from_file_location("official_full_history_pinned_OVO_protocol", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # The old inference_record source-clock seam is deliberately NOT called.
    return module, module.OVOProtocol(Path(adapter_dir) / "upstream").load_pinned_population(annotation)


def input_descriptors(path, expected_sha, decisions, protocol):
    need(sha(path) == expected_sha, "complete_input_manifest_bytes_changed")
    value = read(path)
    need(value.get("schema") == INPUT_SCHEMA and value.get("complete") is True
         and value.get("annotation_sha256") == protocol["annotation_sha256"]
         and value.get("id") == digest({key: item for key, item in value.items() if key != "id"})
         and len(value.get("descriptors", [])) == 3035, "complete3035_encoded_inputs_required")
    entries = value["descriptors"]
    mapping = {entry["decision_id"]: entry for entry in entries}
    need(len(mapping) == 3035 and set(mapping) == {decision.decision_id for decision in decisions},
         "input_decisions_missing_or_duplicate")
    for entry in entries:
        need(set(entry) == {"decision_id", "path", "sha256"} and sha(entry["path"]) == entry["sha256"],
             "immutable_encoded_descriptor_changed")
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "admission", "admission-sha256", "input-manifest", "input-manifest-sha256",
                 "adapter-dir", "annotation", "subject", "out", "feature-cache"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    protocol, package_sha = authenticate(args.protocol)
    need(args.subject in SUBJECTS and args.shards == 4 and 0 <= args.shard < 4, "fixed_subject_four_shards_required")
    admission = read(args.admission)
    need(sha(args.admission) == args.admission_sha256 and admission.get("complete") is True
         and admission.get("passed") is True and admission.get("engineering_only") is True
         and admission.get("package_sha256") == package_sha
         and admission.get("protocol_sha256") == sha(args.protocol)
         and set(admission.get("subjects", {})) == set(SUBJECTS)
         and all(value.get("passed") is True for value in admission["subjects"].values()),
         "new_exact_three_subject_TRAIN_admission_required")
    _adapter, dataset = population(args.adapter_dir, args.annotation, protocol)
    need(len(dataset.decisions) == 3035, "full_released_population_required")
    descriptors = input_descriptors(args.input_manifest, args.input_manifest_sha256, dataset.decisions, protocol)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    identity = {"policy": protocol["policy"], "subject": args.subject, "package_sha256": package_sha,
        "protocol_sha256": sha(args.protocol), "admission_sha256": sha(args.admission),
        "input_manifest_sha256": sha(args.input_manifest), "annotation_sha256": protocol["annotation_sha256"],
        "adapter_sha256": ADAPTER_SHA, "ids": [decision.decision_id for decision in dataset.decisions],
        "generation": "unchanged official prompt; raw full-vocabulary greedy8; no response cleanup; no gold in request",
        "trained_study_development_reused": True, "public_benchmark_quality_read_before_completion": False}
    identity["id"] = digest(identity)
    write_new(out / "run.json", identity)
    units = out / "questions"
    units.mkdir(exist_ok=True)
    with (out / f".shard-{args.shard}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for decision in dataset.decisions[args.shard::4]:
            path = units / (hashlib.sha256(decision.decision_id.encode()).hexdigest() + ".json")
            if path.exists():
                saved = read(path)
                need(saved.get("run") == identity["id"] and saved.get("request_id") == decision.decision_id
                     and saved.get("descriptor_sha256") == descriptors[decision.decision_id]["sha256"],
                     "saved_raw_prediction_binding_differs")
            else:
                pending.append((decision, path))
        if not pending:
            return
        runtime = Runtime(protocol, args.subject, args.feature_cache, args.device)
        try:
            for decision, path in pending:
                entry = descriptors[decision.decision_id]
                descriptor, _meta, _plan, clocks = load_descriptor(entry["path"], protocol)
                need(descriptor["purpose"] == "benchmark" and descriptor["decision_id"] == decision.decision_id
                     and clocks["annotation_time"] == decision.annotation_time
                     and clocks["requested_ceil_seconds"] == decision.requested_clip_end,
                     "actual_encoded_prefix_decision_cutoff_differs")
                request = {"request_id": decision.decision_id, "prompt": decision.prompt,
                           "qualified_clip": entry["path"], "role": "short"}
                result = runtime.generate(request)
                write_new(path, {"run": identity["id"], **result})
                print(json.dumps({"subject": args.subject, "shard": args.shard, "completed_one": True}), flush=True)
        finally:
            runtime.close()


if __name__ == "__main__":
    main()
