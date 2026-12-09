"""Bounded real TRAIN counterfactual labels; never trains or fabricates utilities.

Freeze32 exact metadata groups by SHA(seed17), keep ALL2--3 original questions,
and label two uniformly spaced old steps x16regions against full-native NLL.
Scalar units resume independently; a writer manifest appears only after every
group is complete. --smoke uses one group/reference/one region, not a dataset.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
POLICY = "native-uniform-causal-cap128-min4-v1"


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def pin(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def publish(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        need(path.read_text() == raw, "immutable_teacher_label_or_binding_changed")
        return
    fd, name = tempfile.mkstemp(prefix=".label-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            need(path.read_text() == raw, "teacher_label_publication_race_changed")
    finally:
        Path(name).unlink(missing_ok=True)


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def metadata_observation(row, media):
    """No question, answer, response or outcome enters this selection key."""
    video = str(Path(row["video"]).resolve())
    item = media[video]
    source = item["sha256"]
    need(row.get("media_sha256", source) == source, "TRAIN_row_media_SHA_changed")
    frames = item["metadata"]["frames"]
    origin = float(frames[0]["best_effort_timestamp_time"])
    end_video = float(frames[-1]["best_effort_timestamp_time"]) - origin
    observation = row.get("observation", {})
    start = float(observation.get("start", 0.))
    end = observation.get("end", "video_end")
    end = end_video if end == "video_end" else float(end)
    query = end if row.get("query_time") is None and row["protocol"] == "offline" else float(row["query_time"])
    need(all(math.isfinite(value) for value in (start, end, query)) and 0 <= start <= min(end, query), "invalid_saved_observation_bounds")
    eligible = sum(start <= float(frame["best_effort_timestamp_time"]) - origin <= min(end, query) for frame in frames)
    return {"source_sha256": source, "start_seconds": start, "end_seconds": end,
        "cutoff_seconds": query, "protocol": row["protocol"], "pixels": 65536,
        "sampling_policy": POLICY, "maximum_steps": 64}, min(64, eligible // 2)


def choose_groups(rows, media, dev_sources, count=32):
    grouped = defaultdict(list); metadata = {}; sources = set(); ids = set()
    for row in rows:
        need(row.get("split") == "train" and isinstance(row.get("id"), str) and row["id"] not in ids,
             "unique_original_TRAIN_questions_required")
        ids.add(row["id"])
        observation, steps = metadata_observation(row, media)
        need(observation["source_sha256"] not in dev_sources, "TRAIN_and_dev_raw_source_bytes_overlap")
        sources.add(observation["source_sha256"])
        if steps < 4:
            continue
        key = digest(observation)
        grouped[key].append(row); metadata[key] = observation
    eligible = [key for key, group in grouped.items() if 2 <= len(group) <= 3]
    eligible.sort(key=lambda key: digest([17, metadata[key]]))
    need(len(eligible) >= count, "insufficient_natural_exact_observation_groups_with_all2_to3_questions")
    result = [{"metadata_group_id": key, "observation": metadata[key],
        "question_ids": sorted(row["id"] for row in grouped[key])} for key in eligible[:count]]
    return result, {"TRAIN_questions": len(rows), "TRAIN_source_bytes": len(sources),
                    "eligible_exact_groups": len(eligible), "selected_groups": count,
                    "selection_uses_labels_or_correctness": False}


def actual_observation(steps, record, producer_sha):
    audit = record["native_layout"].audit
    need(4 <= len(steps) <= 64, "two_old_native_steps_and128frame_cap_required")
    result = {"source_sha256": audit["video_sha256"], "cutoff_seconds": float(record["query_time"]),
        "frame_indices": list(audit["frame_indices"]),
        "frame_times": [float(time) for step in steps for time in step.frame_times], "pixels": 65536,
        "grids": [list(step.grid) for step in steps], "producer_sha256": producer_sha, "sampling_policy": POLICY}
    need(len(result["frame_indices"]) == len(result["frame_times"]) == 2 * len(steps)
         and all(a < b for a, b in zip(result["frame_indices"], result["frame_indices"][1:]))
         and all(math.isfinite(t) and 0 <= t <= result["cutoff_seconds"] for t in result["frame_times"])
         and all(a <= b for a, b in zip(result["frame_times"], result["frame_times"][1:]))
         and all(len(grid) == 2 and min(grid) >= 4 for grid in result["grids"]),
         "actual_native_prefix_frame_grid_or_causal_binding_invalid")
    return result


def same_payload(left, right, torch):
    """Exact semantic check for a shard published before its JSON receipt."""
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_payload(left[key], right[key], torch) for key in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(same_payload(a, b, torch) for a, b in zip(left, right))
    return left == right


def write_shard(path, group, torch):
    path = Path(path)
    payload = {"schema": "trace-detail-writer-label-shard-v1", "complete": True,
               "split": "train", "groups": [group]}
    if path.exists():
        existing = torch.load(path, map_location="cpu", weights_only=True)
        need(same_payload(existing, payload, torch), "existing_complete_group_shard_differs_from_real_labels")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".group-", dir=path.parent)
    try:
        # Passing a binary handle avoids PyTorch's filename restrictions for
        # hidden temporary basenames and ensures bytes reach disk before link.
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush(); os.fsync(stream.fileno())
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def run(args):
    os.umask(0o077); sys.dont_write_bytecode = True
    config = read(args.config)
    evaluator_path = args.teacher_evaluator.resolve()
    need(sha(evaluator_path) == config["source_sha256"]["scripts/evaluate_detail_budget.py"], "immutable_teacher_evaluator_source_changed")
    need(sha(config["cache_factory_script"]) == config["cache_factory_script_sha256"], "immutable_cache_factory_source_changed")
    evaluator = module_at("detail_writer_pinned_teacher_evaluator", evaluator_path)
    _path, checked, producer_repo = evaluator.configuration(args.config)
    need(config == checked and config["parent_parameter_sha256"] == "26929bda17061d8a9bdaad7784aadc5f1c5ad40e43087005d1fae76444321117",
         "same_grid256_teacher_reference_required")
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    with (out / ".labels.lock").open("a") as owner:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        train_rows = [json.loads(line) for line in Path(config["train_manifest"]).read_text().splitlines() if line.strip()]
        dev_rows = [json.loads(line) for line in Path(config["dev_manifest"]).read_text().splitlines() if line.strip()]
        train_media = read(config["train_media_index"])["videos"]
        dev_media = read(config["dev_media_index"])["videos"]
        dev_paths = sorted({str(Path(row["video"]).resolve()) for row in dev_rows})
        dev_sources = {dev_media[path]["sha256"] for path in dev_paths}
        groups, counts = choose_groups(train_rows, train_media, dev_sources)
        loader_config = read(config["loader_config"])
        wrapper_path = ROOT / "src/trace_vl/core_vlm/detail_counterfactual.py"
        producer_pin = pin(Path(loader_config["original_stage"]) / "stage-binding.json")
        source_pins = {"label_generator": pin(__file__), "region_ablation": pin(wrapper_path),
            "visual_producer_release": producer_pin, "teacher_runtime": pin(evaluator_path),
            "detail_writer": pin(ROOT / "src/trace_vl/core_vlm/detail_writer.py"),
            "teacher_loader": pin(config["loader_script"]), "teacher_loader_config": pin(config["loader_config"]),
            "screen_config": pin(args.config), "cache_factory": pin(config["cache_factory_script"])}
        binding = {"schema": "trace-detail-writer-label-run-v1", "source_pins": source_pins,
            "groups": groups, "selection": counts, "groups_requested": 32, "selection_seed": 17,
            "parent": {"checkpoint": config["parent_checkpoint"], "complete_sha256": config["parent_complete_sha256"],
                       "parameter_sha256": config["parent_parameter_sha256"]},
            "training_manifest": pin(config["train_manifest"]), "training_media_index": pin(config["train_media_index"]),
            "teacher_reference": "full-native-all-prefix-v1", "E_Q_enabled": False,
            "label_sampling": {"rule": "uniform-old-step-indices-floor-v1", "steps_per_observation": 2,
                               "selection_uses_labels_or_correctness": False}}
        binding["id"] = digest(binding)
        publish(out / "run.json", binding)
        heldout = {"schema": "trace-detail-writer-heldout-sources-v1", "complete": True, "split": "val",
                   "sources": [{"path": path, "sha256": dev_media[path]["sha256"]} for path in dev_paths]}
        publish(out / "heldout-sources.json", heldout)
        if (out / "manifest.json").exists() and not args.smoke:
            need(read(out / "manifest.json")["label_run"] == binding["id"], "completed_label_manifest_identity_changed")
            print(json.dumps({"complete": True, "already_complete": True, "groups": 32}), flush=True); return
        if not args.smoke:
            screen_root = Path(config["run_root"])
            need(read(screen_root / "status.json").get("phase") == "complete"
                 and read(screen_root / "report.json").get("complete") is True
                 and read(screen_root / "report.json").get("config_sha256") == sha(args.config),
                 "full_label_job_waits_for_complete_frozen_controls_without_reading_scores")
        gpu = str(config["gpu"])
        free = float(subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
            "--format=csv,noheader,nounits"], text=True, timeout=30).strip())
        need(free >= args.minimum_free_mib, "teacher_GPU_not_free_no_other_job_will_be_stopped")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        runtime = evaluator.load_runtime(config, producer_repo)
        torch = runtime.torch
        ablation = evaluator.module_at("trace_detail_new.detail_counterfactual", wrapper_path)
        rows = importlib.import_module("trace_vl.core_vlm.data").read_split(Path(config["train_manifest"]), "train")
        wanted = {qid for group in groups for qid in group["question_ids"]}
        selected_rows = sorted([row for row in rows if row["id"] in wanted], key=lambda row: row["id"])
        normalized = {row["id"]: row for row in selected_rows}
        old_run = read(config["cache_template_run"])
        factory = evaluator.module_at("detail_writer_frozen_cache_factory", config["cache_factory_script"])
        cache_config, cache_run = factory.static_cache_run(runtime.helper, old_run, selected_rows,
            config["train_media_index"], config["train_manifest_sha256"], out / "private/features",
            {"manifest": config["train_manifest"]})
        samples = runtime.helper.training_samples(runtime.bb, cache_config, selected_rows, cache_run)
        publish(out / "teacher-initialization-proof.json", {"parent_proof": runtime.parent_proof,
            "construction": runtime.construction, "no_new_model_training": True, "full_FA_explicit": True})
        versions = [parameter._version for parameter in runtime.net.parameters()]
        completed, smoke_checks = [], []
        try:
            for chosen in groups[:1] if args.smoke else groups:
                receipt_path = out / "private/group-completion" / (chosen["metadata_group_id"] + ".json")
                if receipt_path.exists() and not args.smoke:
                    receipt = read(receipt_path)
                    need(receipt["run"] == binding["id"] and sha(receipt["path"]) == receipt["sha256"], "completed_teacher_group_changed")
                    completed.append(receipt); continue
                observation, stored_steps, references, removals, feature_sha = None, None, [], [], None
                actual_id, label_steps = None, None
                for qid in chosen["question_ids"]:
                    steps, record = samples.batch([normalized[qid]])[0]
                    observed = actual_observation(steps, record, producer_pin["sha256"])
                    need(observed["source_sha256"] == chosen["observation"]["source_sha256"], "actual_TRAIN_source_changed")
                    need(abs(observed["cutoff_seconds"] - chosen["observation"]["cutoff_seconds"]) <= 1e-6,
                         "actual_TRAIN_observation_cutoff_changed")
                    dense_sha = digest([sha_tensor(step.tokens, torch) for step in steps])
                    if observation is None:
                        observation, actual_id, feature_sha = observed, digest(observed), dense_sha
                        historical = len(steps) - 2; label_steps = [0, historical - 1]
                        stored_steps = [{"step_index": i, "grid": list(steps[i].grid), "tokens": steps[i].tokens.detach().cpu().clone()} for i in label_steps]
                    need(observed == observation and dense_sha == feature_sha, "TRAIN_questions_do_not_share_one_EXACT_visual_observation")
                    scalar_root = out / ("engineering/smoke-scalars" if args.smoke else "private/scalars") / chosen["metadata_group_id"] / digest(qid)

                    def measure(step=None, cell=None):
                        path = scalar_root / ("reference.json" if cell is None else "step%03d-cell%02d.json" % (step, cell))
                        expected = {"run": binding["id"], "exact_observation_id": actual_id,
                            "question_id": qid, "step_index": step, "region_index": cell,
                            "reference": "full-native-all-prefix-v1", "complete": True}
                        if path.exists():
                            value = read(path)
                            need(all(value.get(k) == v for k, v in expected.items()) and type(value.get("nll")) in (int, float)
                                 and math.isfinite(value["nll"]) and value["nll"] >= 0
                                 and isinstance(value.get("target_sha256"), str) and len(value["target_sha256"]) == 64
                                 and type(value.get("target_tokens")) is int and value["target_tokens"] >= 2,
                                 "existing_scalar_teacher_label_identity_changed")
                            return value
                        began = time.monotonic()
                        with ablation.attach_region_ablation(runtime.net, () if cell is None else (step,), cell) as handle:
                            with torch.no_grad():
                                logits, targets, meta = runtime.core.history_answer_logits(runtime.net, steps, record, "full", recent_steps=2)
                                need(logits.ndim == 3 and logits.shape[0] == 1 and targets.ndim == 1
                                     and logits.shape[1] == targets.numel() and int(targets[-1]) == runtime.net.answer_end_token_id,
                                     "actual_gold_answer_plus_EOS_teacher_targets_required")
                                nll = float(torch.nn.functional.cross_entropy(logits[0].float(), targets))
                            torch.cuda.synchronize(runtime.bb.device)
                            audit = handle.last_audit
                            need(meta["history_FA_policy"] == "full" and meta["dropped_visual_tokens"] == 0
                                 and (audit["removed_visual_tokens"] == 0 if cell is None else audit["removed_visual_tokens"] > 0),
                                 "actual_full_reference_or_nonempty_old_region_intervention_required")
                            value = {**expected, "nll": nll, "target_sha256": digest(targets.detach().cpu().tolist()),
                                "target_tokens": int(targets.numel()), "ablation_audit": audit, "seconds": time.monotonic() - began}
                        need(math.isfinite(nll) and nll >= 0, "nonfinite_real_teacher_NLL")
                        publish(path, value); return value

                    reference = measure(); references.append(reference["nll"])
                    removed_row = []
                    conditions = [(label_steps[0], 0)] if args.smoke else [(step, cell) for step in label_steps for cell in range(16)]
                    for step, cell in conditions:
                        value = measure(step, cell)
                        need(value["target_sha256"] == reference["target_sha256"], "reference_and_removed_gold_targets_differ")
                        removed_row.append(value["nll"])
                    removals.append(removed_row)
                    need(versions == [p._version for p in runtime.net.parameters()], "frozen_teacher_parameter_version_changed")
                    print(json.dumps({"phase": "TRAIN-teacher-labels", "smoke": args.smoke,
                        "completed_question_sha256": digest(qid), "region_conditions": len(conditions), "quality_summary_emitted": False}), flush=True)
                    del steps, record
                if args.smoke:
                    smoke_checks.append({"exact_observation_id": actual_id, "questions": len(references),
                        "reference_and_one_region_finite": True, "actual_observation_shared": True,
                        "label_step_indices": label_steps, "training_manifest_published": False}); continue
                group = {"complete": True, "split": "train", "exact_observation_id": actual_id,
                    "observation": observation, "question_ids": chosen["question_ids"], "label_step_indices": label_steps,
                    "steps": stored_steps, "reference_nll": torch.tensor(references, dtype=torch.float32),
                    "removed_nll": torch.tensor(removals, dtype=torch.float32), "frozen_dense_features_sha256": feature_sha}
                shard = out / "shards" / (actual_id + ".pt")
                write_shard(shard, group, torch)
                receipt = {**pin(shard), "group_ids": [actual_id], "run": binding["id"], "hidden_size": stored_steps[0]["tokens"].shape[1]}
                publish(receipt_path, receipt); completed.append(receipt)
            if args.smoke:
                publish(out / "engineering/smoke-ok.json", {"passed": True, "complete": True, "engineering_only": True,
                    "run": binding["id"], "checks": smoke_checks, "real_teacher_only": True, "training_manifest_published": False})
            else:
                need(len(completed) == 32 and len({r["hidden_size"] for r in completed}) == 1
                     and len({group_id for receipt in completed for group_id in receipt["group_ids"]}) == 32,
                     "all32_unique_complete_teacher_groups_required")
                source_paths = sorted({str(Path(normalized[qid]["video"]).resolve()) for chosen in groups for qid in chosen["question_ids"]})
                manifest = {"schema": "trace-detail-writer-label-manifest-v1", "complete": True, "split": "train",
                    "hidden_size": completed[0]["hidden_size"], "teacher_reference": "full-native-all-prefix-v1", "E_Q_enabled": False,
                    "parent": binding["parent"], "source_pins": source_pins, "training_manifest": binding["training_manifest"],
                    "training_media_index": binding["training_media_index"],
                    "train_sources": [{"path": p, "sha256": train_media[p]["sha256"]} for p in source_paths],
                    "heldout_source_binding": pin(out / "heldout-sources.json"),
                    "selection": {"uses_response_correctness": False, "rule": "SHA256(seed17,normalized exact observation metadata); all natural2-3TRAINquestions"},
                    "label_sampling": binding["label_sampling"], "shards": [{k: r[k] for k in ("path", "sha256", "group_ids")} for r in completed],
                    "label_run": binding["id"], "actual_teacher_labels": True, "no_QA_model_training": True}
                publish(out / "manifest.json", manifest)
            print(json.dumps({"complete": True, "smoke": args.smoke, "groups": 1 if args.smoke else 32,
                              "training_started": False}), flush=True)
        finally:
            runtime.net.close()


def sha_tensor(value, torch):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--teacher-evaluator", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--minimum-free-mib", type=int, default=39936)
    run(parser.parse_args())
