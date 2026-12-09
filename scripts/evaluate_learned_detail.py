#!/usr/bin/env python3
"""Complete512 evaluation of two frozen TRAIN-supervised detail writers.

The original screen's authenticated runtime and grid4 units are read unchanged.
Both learned arms are external frozen inference components, never QA optimizers.
Only a complete paired population may produce a quality report.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types

ARMS = ("grid4", "mean", "upper_tail")
LEARNED = ARMS[1:]
METRICS = ("option_normalized_gold_nll", "raw_accuracy", "parser_valid", "teacher_answer_eos_nll")
TIMING = ("raw_greedy_seconds", "teacher_answer_eos_seconds", "cell_seconds",
          "peak_allocated_GiB", "peak_reserved_GiB")
CONTRASTS = {"mean_minus_grid4": (-1, 1, 0), "upper_tail_minus_grid4": (-1, 0, 1),
             "upper_tail_minus_mean": (0, -1, 1)}
SOURCE_FILES = ("scripts/evaluate_learned_detail.py", "scripts/train_detail_writer.py",
                "src/trace_vl/core_vlm/learned_detail_budget.py", "src/trace_vl/core_vlm/detail_writer.py")


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_tree(v) for v in value)
    return type(value) is not float or math.isfinite(value)


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def raw_letter(response, count):
    need(isinstance(response, str) and type(count) is int and 2 <= count <= 5,
         "valid_raw_response_and_options_required")
    text = response.strip()
    return ord(text)-65 if len(text) == 1 and text in "ABCDE" and ord(text)-65 < count else None


def atomic(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n"
    if immutable and path.exists():
        need(path.read_text() == raw, "immutable_learned_detail_artifact_changed")
        return
    fd, name = tempfile.mkstemp(prefix=".learned-detail-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                need(path.read_text() == raw, "immutable_learned_detail_artifact_race")
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def writer_identity(reference, arm, screen, repo):
    """Authenticate receipts without importing torch or scoring predictions."""
    checkpoint = Path(reference["checkpoint"]).resolve()
    need(sha(checkpoint/"complete.json") == reference["complete_sha256"], "writer_complete_receipt_changed")
    run, receipt = read(checkpoint.parent/"run.json"), read(checkpoint/"complete.json")
    need(run.get("schema") == "trace-detail-writer-supervised-run-v1"
         and run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
         and run.get("arm") == arm and receipt.get("complete") is True
         and receipt.get("run") == run["id"] and receipt.get("update") == 256
         and run.get("recipe", {}).get("updates") == 256
         and checkpoint.name == "checkpoint-000256", "actual_complete256_writer_required")
    need(sha(checkpoint/"training.pt") == receipt.get("training_sha256")
         and sha(repo/"scripts/train_detail_writer.py") == run.get("trainer_sha256")
         and sha(repo/"src/trace_vl/core_vlm/detail_writer.py") == run.get("writer_sha256")
         and sha(run["label_manifest"]) == run.get("label_manifest_sha256"),
         "writer_training_weights_sources_or_labels_changed")
    parent = run.get("parent", {})
    need(Path(parent.get("checkpoint", "")).resolve() == Path(screen["parent_checkpoint"]).resolve()
         and parent.get("complete_sha256") == screen["parent_complete_sha256"]
         and parent.get("parameter_sha256") == screen["parent_parameter_sha256"],
         "writer_and_evaluator_must_share_original_grid256_parent")
    completion = read(checkpoint.parent/"completion.json")
    need(completion.get("complete") is True and completion.get("run") == run["id"]
         and completion.get("update") == 256
         and completion.get("parameter_sha256") == receipt.get("parameter_sha256")
         and completion.get("matched_recipe_sha256") == run.get("matched_recipe_sha256"),
         "writer_training_completion_changed")
    return {"checkpoint": str(checkpoint), "complete_sha256": reference["complete_sha256"],
            "writer_run": run["id"], "writer_arm": arm, "writer_update": 256,
            "parameter_sha256": receipt["parameter_sha256"],
            "writer_source_sha256": run["writer_sha256"], "trainer_sha256": run["trainer_sha256"],
            "label_manifest_sha256": run["label_manifest_sha256"],
            "matched_recipe_sha256": run["matched_recipe_sha256"],
            "initial_parameter_sha256": run["initial_parameter_sha256"],
            "actual_order_sha256": completion["actual_order_sha256"]}


def baseline_population_hashes(root, ids, report):
    """Bind unchanged grid4 files to the already frozen five-population report."""
    all_hashes, grid_hashes = {}, {}
    for policy, seeds in (("grid4", (17,)), ("random", (17, 23, 41)), ("residual", (17,))):
        for seed in seeds:
            folder = Path(root)/"private/questions"/policy/f"seed{seed}"
            expected = {hashlib.sha256(q.encode()).hexdigest()+".json" for q in ids}
            need(folder.is_dir() and {p.name for p in folder.glob("*.json")} == expected,
                 "frozen_original_five_complete_populations_required")
            for name in sorted(expected):
                path = folder/name
                pin = sha(path)
                all_hashes[str(path.relative_to(root))] = pin
                if policy == "grid4":
                    grid_hashes[name] = pin
    need(digest(all_hashes) == report.get("units_sha256"), "original_baseline_units_differ_from_frozen_report")
    return digest(grid_hashes)


def configuration(path):
    path, repo = Path(path).resolve(), Path(__file__).resolve().parents[1]
    config = read(path)
    need(config.get("schema") == "trace-learned-detail-evaluation-v1"
         and set(config.get("writers", {})) == set(LEARNED), "fixed_two_learned_writer_evaluation_required")
    need(set(SOURCE_FILES) <= set(config.get("source_sha256", {})), "all_actual_learned_consumer_source_pins_required")
    for relative, pin in config["source_sha256"].items():
        name = Path(relative)
        need(not name.is_absolute() and ".." not in name.parts and sha(repo/name) == pin,
             "learned_consumer_source_changed_"+relative)
    for key in ("screen_config", "screen_evaluator"):
        need(sha(config[key]) == config[key+"_sha256"], "original_screen_pin_changed_"+key)
    old = module_at("trace_learned_original_screen", config["screen_evaluator"])
    screen_path, screen, old_repo = old.configuration(config["screen_config"])
    need(sha(screen["cache_factory_script"]) == screen["cache_factory_script_sha256"],
         "frozen_cache_factory_source_changed")
    baseline = Path(config["baseline_root"]).resolve()
    need(baseline == Path(screen["run_root"]).resolve()
         and Path(config["run_root"]).resolve() != baseline, "separate_new_run_original_baseline_required")
    need(sha(baseline/"run.json") == config["baseline_run_sha256"]
         and sha(baseline/"report.json") == config["baseline_report_sha256"], "frozen_baseline_identity_changed")
    rows, baseline_run = old.rows_and_identity(screen_path, screen)
    need(read(baseline/"run.json") == baseline_run, "baseline_identity_differs_from_original512_screen")
    report = read(baseline/"report.json")
    need(report.get("complete") is True and report.get("run") == baseline_run["id"]
         and report.get("config_sha256") == baseline_run["config_sha256"]
         and report.get("checkpoint_sha256") == baseline_run["checkpoint_sha256"], "completed_original_baseline_required")
    grid_hash = baseline_population_hashes(baseline, baseline_run["expected_ids"], report)
    writers = {arm: writer_identity(config["writers"][arm], arm, screen, repo) for arm in LEARNED}
    matched = ("matched_recipe_sha256", "initial_parameter_sha256", "actual_order_sha256", "label_manifest_sha256")
    need(all(writers["mean"][k] == writers["upper_tail"][k] for k in matched),
         "matched_writer_recipe_initialization_order_and_labels_required")
    identity = {"schema": "trace-learned-detail-evaluation-run-v1", "expected_ids": baseline_run["expected_ids"],
        "arms": list(ARMS), "learned_public_policy": "learned_utility", "seed": 17,
        "config_sha256": sha(path), "checkpoint_sha256": screen["parent_complete_sha256"],
        "parent_parameter_sha256": screen["parent_parameter_sha256"], "writers": writers,
        "source_sha256": config["source_sha256"], "baseline_root": str(baseline),
        "baseline_run_sha256": config["baseline_run_sha256"],
        "baseline_report_sha256": config["baseline_report_sha256"], "baseline_run": baseline_run,
        "baseline_grid4_units_sha256": grid_hash,
        "full_history_FA": True, "recent_dense_steps": 2, "reader_trainable": False,
        "new_optimizer_training_started": False, "constant_memory_streaming_claim": False}
    for field in ("source_group_by_id", "gold_by_id", "options_count_by_id", "observation_id_by_id"):
        identity[field] = baseline_run[field]
    identity["id"] = digest(identity)
    return types.SimpleNamespace(path=path, config=config, repo=repo, old=old, screen=screen,
        old_repo=old_repo, rows=rows, identity=identity, root=Path(config["run_root"]).resolve())


def path_for(root, qid, arm):
    return Path(root)/"private/questions"/arm/(hashlib.sha256(qid.encode()).hexdigest()+".json")


def baseline_path(identity, qid):
    return Path(identity["baseline_root"])/"private/questions/grid4/seed17"/(hashlib.sha256(qid.encode()).hexdigest()+".json")


def audit_signature(unit):
    audit = unit.get("prefix_audit", {})
    steps, total = audit.get("visual_tokens_per_step"), audit.get("visual_tokens_total")
    need(isinstance(steps, list) and len(steps) >= 2 and all(type(v) is int and v > 0 for v in steps)
         and type(total) is int and total == sum(steps)
         and audit.get("recent_dense_steps") == 2 and audit.get("full_FA") is True
         and audit.get("native_MRoPE_preserved") is True,
         "actual_full_FA_native_coordinate_matched_budget_required")
    times = audit.get("observed_frame_times")
    need(isinstance(times, list) and len(times) == len(steps)
         and all(isinstance(v, list) and v and all(number(t) for t in v) for v in times)
         and number(audit.get("actual_query_time")), "actual_observed_prefix_times_required")
    return total, steps, times, audit["actual_query_time"]


def validate_unit(unit, run, qid, arm, *, quality=True):
    original = run["baseline_run"] if arm == "grid4" else run
    need(isinstance(unit, dict) and finite_tree(unit), "nonfinite_learned_unit")
    need(unit.get("run") == original["id"] and unit.get("id") == qid
         and unit.get("source_group") == run["source_group_by_id"][qid]
         and unit.get("gold") == run["gold_by_id"][qid]
         and type(unit.get("gold")) is int
         and unit.get("options_count") == run["options_count_by_id"][qid]
         and type(unit.get("options_count")) is int
         and unit.get("seed") == 17 and type(unit.get("seed")) is int
         and unit.get("config_sha256") == original["config_sha256"]
         and unit.get("checkpoint_sha256") == run["checkpoint_sha256"]
         and unit.get("observation_id") == run["observation_id_by_id"][qid]
         and unit.get("engineering_only", False) is False and unit.get("complete", True) is True,
         "learned_unit_identity_changed")
    if arm == "grid4":
        need(unit.get("policy") == "grid4", "frozen_baseline_policy_changed")
    else:
        reference = run["writers"][arm]
        need(unit.get("policy") == "learned_utility" and unit.get("writer_arm") == arm
             and unit.get("writer_identity") == reference, "actual_learned_writer_arm_or_weights_changed")
        detail = unit.get("prefix_audit", {}).get("detail_selection", {})
        proof = detail.get("writer_checkpoint", {})
        need(detail.get("policy") == "learned_utility"
             and detail.get("writer_parameter_sha256") == reference["parameter_sha256"]
             and detail.get("writer_checkpoint_verified") is True
             and detail.get("writer_frozen_external_component") is True
             and detail.get("writer_registered_for_QA_training") is False
             and proof.get("writer_run") == reference["writer_run"]
             and proof.get("writer_arm") == arm
             and proof.get("parameter_sha256") == reference["parameter_sha256"]
             and proof.get("label_manifest_sha256") == reference["label_manifest_sha256"],
             "prefix_must_use_the_authenticated_frozen_learned_writer")
    signature = audit_signature(unit)
    if quality:
        pred = raw_letter(unit.get("raw_response"), unit["options_count"])
        need((unit.get("raw_prediction") is None or type(unit.get("raw_prediction")) is int)
             and unit.get("raw_prediction") == pred and type(unit.get("raw_accuracy")) is bool
             and unit["raw_accuracy"] == (pred is not None and pred == unit["gold"])
             and type(unit.get("parser_valid")) is bool and unit["parser_valid"] == (pred is not None),
             "strict_raw_greedy_parser_or_accuracy_changed")
        need(all(number(unit.get(k)) for k in (METRICS[0], METRICS[3])), "finite_nonnegative_distinct_NLLs_required")
        need(isinstance(unit.get("timing"), dict) and set(TIMING) <= set(unit["timing"])
             and all(number(v) for v in unit["timing"].values()), "actual_finite_cost_measurements_required")
    return signature


def runtime_and_adapter(context):
    runtime = context.old.load_runtime(context.screen, context.old_repo)
    package = types.ModuleType("trace_learned_external")
    package.__path__ = [str(context.repo/"src/trace_vl/core_vlm")]
    sys.modules[package.__name__] = package
    writer_module = module_at(package.__name__+".detail_writer", context.repo/"src/trace_vl/core_vlm/detail_writer.py")
    adapter = module_at(package.__name__+".learned_detail_budget", context.repo/"src/trace_vl/core_vlm/learned_detail_budget.py")
    return runtime, adapter, writer_module.QueryBlindDetailWriter


def load_writer(context, runtime, adapter, factory, arm):
    reference = context.identity["writers"][arm]
    writer, proof = adapter.load_frozen_detail_writer(reference["checkpoint"], device=runtime.bb.device, writer_factory=factory)
    need(all(proof.get(k) == reference[k] for k in ("writer_run", "writer_arm", "writer_update", "parameter_sha256",
                                                  "writer_source_sha256", "label_manifest_sha256"))
         and proof.get("complete") is True, "actual_loaded_writer_differs_from_pinned_arm")
    return writer, proof


def attach(runtime, adapter, writer, proof):
    return adapter.attach_learned_detail_budget(runtime.net, writer, writer_proof=proof,
        anchor_pool_fn=sys.modules["trace_detail_new.qa"].grid_pool,
        attach_fn=runtime.wrapper.attach_detail_budget)


def cell(context, runtime, adapter, writer, proof, arm, row, steps, record):
    torch, bb, net = runtime.torch, runtime.bb, runtime.net
    handle = attach(runtime, adapter, writer, proof)
    try:
        torch.cuda.synchronize(bb.device)
        torch.cuda.reset_peak_memory_stats(bb.device)
        began = time.monotonic()
        with torch.no_grad():
            generated, first = runtime.core.generate_history_answer(net, steps, record, "full",
                recent_steps=2, max_new_tokens=8, return_first_logits=True)
        torch.cuda.synchronize(bb.device)
        raw_seconds = time.monotonic()-began
        ids = [bb.ids(chr(65+i)) for i in range(len(row["options"]))]
        need(all(len(v) == 1 for v in ids) and len({v[0] for v in ids}) == len(ids),
             "distinct_single_token_option_letters_required")
        ids = [v[0] for v in ids]
        option_nll = float(-first[ids].float().log_softmax(-1)[row["answer"]])
        teacher_at = time.monotonic()
        with torch.no_grad():
            logits, targets, meta = runtime.core.history_answer_logits(net, steps, record, "full", recent_steps=2)
            need(tuple(targets.shape) == (2,) and int(targets[0]) == ids[row["answer"]]
                 and int(targets[1]) == net.answer_end_token_id, "actual_gold_letter_plus_EOS_required")
            teacher_nll = float(torch.nn.functional.cross_entropy(logits[0], targets))
        torch.cuda.synchronize(bb.device)
        need(meta["history_FA_policy"] == "full" and meta["dropped_visual_tokens"] == 0,
             "unchanged_full_history_FA_required")
        response = generated["response"]
        prediction = raw_letter(response, len(ids))
        return {"run": context.identity["id"], "id": row["id"], "source_group": row["source_group"],
            "policy": "learned_utility", "writer_arm": arm, "writer_identity": context.identity["writers"][arm],
            "seed": 17, "gold": row["answer"], "options_count": len(ids), "raw_response": response,
            "raw_prediction": prediction, "raw_accuracy": prediction is not None and prediction == row["answer"],
            "parser_valid": prediction is not None, "option_normalized_gold_nll": option_nll,
            "teacher_answer_eos_nll": teacher_nll,
            "observation_id": context.identity["observation_id_by_id"][row["id"]],
            "config_sha256": context.identity["config_sha256"], "checkpoint_sha256": context.identity["checkpoint_sha256"],
            "prefix_audit": {"visual_tokens_total": meta["visual_tokens_total"],
                "visual_tokens_per_step": meta["visual_tokens_per_step"], "recent_dense_steps": 2,
                "full_FA": True, "native_MRoPE_preserved": True, "detail_selection": handle.last_audit,
                "observed_frame_times": [list(s.frame_times) for s in steps], "actual_query_time": record["query_time"]},
            "timing": {"raw_greedy_seconds": raw_seconds, "teacher_answer_eos_seconds": time.monotonic()-teacher_at,
                "cell_seconds": time.monotonic()-began,
                "peak_allocated_GiB": torch.cuda.max_memory_allocated(bb.device)/2**30,
                "peak_reserved_GiB": torch.cuda.max_memory_reserved(bb.device)/2**30}}
    finally:
        handle.close()


def smoke(context):
    receipt_path = context.root/"engineering/smoke-ok.json"
    if receipt_path.exists():
        existing = read(receipt_path)
        need(existing.get("passed") is True and existing.get("run") == context.identity["id"], "smoke_identity_changed")
        return
    runtime, adapter, factory = runtime_and_adapter(context)
    try:
        cfg = dict(context.screen, run_root=str(context.root))
        rows, samples = context.old.make_samples(runtime, cfg, engineering=True)
        need(len(rows) == 2, "two_real_TRAIN_smoke_examples_required")
        versions = [p._version for p in runtime.net.parameters()]
        writers = {arm: load_writer(context, runtime, adapter, factory, arm) for arm in LEARNED}
        checks = []
        smoke_values = dict(vars(context))
        smoke_values["identity"] = {**context.identity,
            "observation_id_by_id": {**context.identity["observation_id_by_id"],
                **{r["id"]: context.old.exact_observation_id(r) for r in rows}}}
        smoke_context = types.SimpleNamespace(**smoke_values)
        for row in rows:
            steps, record = samples.batch([row])[0]
            original = runtime.net.prefix(steps, record)
            with runtime.wrapper.attach_detail_budget(runtime.net, policy="grid4", pool_fn=runtime.pool.detail_budget_pool):
                packed = runtime.net.prefix(steps, record)
            need(runtime.torch.equal(original[0], packed[0]) and runtime.torch.equal(original[1], packed[1])
                 and original[4] == packed[4], "real_original_grid4_exact_prefix_parity_failed")
            for arm in LEARNED:
                writer, proof = writers[arm]
                with attach(runtime, adapter, writer, proof) as handle:
                    learned = runtime.net.prefix(steps, record)
                    need(tuple(learned[0].shape) == tuple(original[0].shape)
                         and tuple(learned[1].shape) == tuple(original[1].shape), "learned_prefix_budget_changed")
                    need(handle.last_audit["writer_parameter_sha256"] == proof["parameter_sha256"]
                         and handle.last_audit["policy"] == "learned_utility", "smoke_must_use_actual_learned_writer")
                # Real TRAIN-only QA forwards catch LM/packing integration before
                # opening a development cell. Responses and NLL values are not
                # persisted or summarized as a quality measurement.
                unit = cell(smoke_context, runtime, adapter, writer, proof, arm, row, steps, record)
                need(number(unit[METRICS[0]]) and number(unit[METRICS[3]]), "real_TRAIN_QA_NLL_must_be_finite")
                signature = audit_signature(unit)
                need(unit["prefix_audit"]["visual_tokens_total"] == original[4]["visual_tokens_total"]
                     and unit["prefix_audit"]["visual_tokens_per_step"] == original[4]["visual_tokens_per_step"],
                     "real_TRAIN_QA_must_match_original_grid4_budget")
                checks.append({"id_sha256": digest(row["id"]), "writer_arm": arm,
                    "writer_parameter_sha256": proof["parameter_sha256"],
                    "prefix_shape": list(learned[0].shape), "grid4_exact_parity_checked": True,
                    "real_QA_option_NLL_finite": True, "real_QA_teacher_NLL_finite": True,
                    "visual_tokens_total": signature[0], "visual_tokens_per_step": signature[1],
                    "timing": unit["timing"]})
        need(versions == [p._version for p in runtime.net.parameters()], "smoke_changed_frozen_parent_parameters")
        atomic(receipt_path, {"passed": True, "run": context.identity["id"], "actual_TRAIN_examples": 2,
            "quality_summary_emitted": False, "new_optimizer_training_started": False,
            "full_FA": True, "original_grid4_prefix_exact": True, "checks": checks,
            "parent_proof": runtime.parent_proof}, immutable=True)
        print(json.dumps({"phase": "real-TRAIN-smoke-passed", "examples": 2, "learned_arms": list(LEARNED)}), flush=True)
    finally:
        runtime.net.close()


def evaluate(context, arm):
    root, run = context.root, context.identity
    (root/"private").mkdir(parents=True, exist_ok=True)
    lock = (root/"private"/("."+arm+".lock")).open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    need(read(root/"engineering/smoke-ok.json").get("run") == run["id"], "current_real_TRAIN_smoke_required")
    pending = []
    for row in context.rows:
        path = path_for(root, row["id"], arm)
        base = read(baseline_path(run, row["id"]))
        signature = validate_unit(base, run, row["id"], "grid4")
        if path.exists():
            need(validate_unit(read(path), run, row["id"], arm) == signature, "resumed_unit_prefix_differs_from_frozen_baseline")
        else:
            pending.append(row)
    if pending:
        runtime, adapter, factory = runtime_and_adapter(context)
        try:
            versions = [p._version for p in runtime.net.parameters()]
            writer, proof = load_writer(context, runtime, adapter, factory, arm)
            all_rows, samples = context.old.make_samples(runtime, context.screen)
            normalized = {r["id"]: r for r in all_rows}
            need(set(normalized) == set(run["expected_ids"]), "exact_original512_sample_population_required")
            completed = 512-len(pending)
            for row in pending:
                at = time.monotonic()
                steps, record = samples.batch([normalized[row["id"]]])[0]
                feature_seconds = time.monotonic()-at
                unit = cell(context, runtime, adapter, writer, proof, arm, row, steps, record)
                unit["sample_features_seconds"] = feature_seconds
                need(validate_unit(unit, run, row["id"], arm)
                     == validate_unit(read(baseline_path(run, row["id"])), run, row["id"], "grid4"),
                     "learned_and_baseline_actual_observation_or_budget_differ")
                need(versions == [p._version for p in runtime.net.parameters()], "frozen_parent_parameter_versions_changed")
                atomic(path_for(root, row["id"], arm), unit, immutable=True)
                completed += 1
                atomic(root/"private"/(arm+"-status.json"), {"phase": "evaluating", "writer_arm": arm,
                    "completed_units": completed, "total_units": 512, "run": run["id"], "pid": os.getpid(), "unix": time.time()})
        finally:
            runtime.net.close()
    atomic(root/"private"/(arm+"-completion.json"), {"complete": True, "units": 512,
        "run": run["id"], "writer_arm": arm, "writer_identity": run["writers"][arm],
        "new_optimizer_training_started": False}, immutable=True)


def require_coverage(root, run):
    ids = run.get("expected_ids", [])
    need(isinstance(ids, list) and len(ids) == len(set(ids)) == 512
         and all(isinstance(v, str) and v for v in ids), "exact512_unique_expected_IDs_required")
    expected = {hashlib.sha256(q.encode()).hexdigest()+".json" for q in ids}
    paths = {}
    for arm in ARMS:
        folder = (Path(run["baseline_root"])/"private/questions/grid4/seed17" if arm == "grid4"
                  else Path(root)/"private/questions"/arm)
        need(folder.is_dir() and {p.name for p in folder.glob("*.json")} == expected,
             "all_three_complete512_populations_required_before_quality_read")
        paths[arm] = {qid: folder/(hashlib.sha256(qid.encode()).hexdigest()+".json") for qid in ids}
    return paths


def load_complete(root):
    root = Path(root)
    run = read(root/"run.json")
    need(finite_tree(run) and run.get("schema") == "trace-learned-detail-evaluation-run-v1"
         and run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
         and run.get("arms") == list(ARMS) and run.get("learned_public_policy") == "learned_utility"
         and run.get("reader_trainable") is False and run.get("full_history_FA") is True
         and run.get("recent_dense_steps") == 2, "canonical_learned_evaluation_identity_required")
    paths = require_coverage(root, run)
    # No prediction unit is read until all three full512 populations exist.
    need(sha(Path(run["baseline_root"])/"run.json") == run["baseline_run_sha256"]
         and sha(Path(run["baseline_root"])/"report.json") == run["baseline_report_sha256"]
         and read(Path(run["baseline_root"])/"run.json") == run["baseline_run"], "baseline_provenance_changed_before_scoring")
    need(digest({p.name: sha(p) for p in paths["grid4"].values()}) == run["baseline_grid4_units_sha256"],
         "baseline_grid4_units_changed_after_frozen_report")
    rows, hashes = [], {}
    for qid in run["expected_ids"]:
        row = {"id": qid, "source_group": run["source_group_by_id"][qid], "units": {}}
        signatures = []
        for arm in ARMS:
            path = paths[arm][qid]
            unit = read(path)
            signatures.append(validate_unit(unit, run, qid, arm))
            row["units"][arm] = unit
            hashes[arm+"/"+path.name] = sha(path)
        need(all(s == signatures[0] for s in signatures), "paired_actual_prefix_or_budget_changed")
        rows.append(row)
    return run, rows, digest(hashes)


def source_matrix(rows, fields=METRICS, *, timing=False):
    import numpy as np
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_group"]].append(row)
    sources = sorted(groups)
    need(len(sources) >= 2, "at_least_two_independent_sources_required")
    matrix = np.empty((len(sources), len(ARMS), len(fields)), dtype=np.float64)
    for i, source in enumerate(sources):
        for j, arm in enumerate(ARMS):
            for k, field in enumerate(fields):
                values = [r["units"][arm]["timing"][field] if timing else r["units"][arm][field] for r in groups[source]]
                scale = 100. if not timing and field in ("raw_accuracy", "parser_valid") else 1.
                matrix[i, j, k] = scale*sum(values)/len(values)
    return sources, matrix


def paired_statistics(rows):
    import numpy as np
    sources, matrix = source_matrix(rows)
    point, rng = matrix.mean(0), np.random.default_rng(23)
    draws = []
    for offset in range(0, 4000, 128):
        indices = rng.integers(0, len(sources), size=(min(128, 4000-offset), len(sources)))
        draws.append(matrix[indices].mean(1))
    draws = np.concatenate(draws, axis=0)
    contrasts = {}
    for name, weights in CONTRASTS.items():
        w = np.asarray(weights)
        contrasts[name] = {}
        for k, metric in enumerate(METRICS):
            sign = -1. if "nll" in metric else 1.
            low, high = map(float, np.quantile(sign*(draws[:, :, k]@w), [.025, .975]))
            contrasts[name][metric] = {"estimate": float(sign*(point[:, k]@w)),
                "source_paired95_interval": [low, high],
                "direction": "positive" if low > 0 else "negative" if high < 0 else "unresolved"}
    return {"questions": len(rows), "source_groups": len(sources), "arm_order": list(ARMS),
        "estimand": "Questions averaged within each source, then equal source weights; one frozen writer per arm",
        "arm_source_means": {a: {m: float(point[j, k]) for k, m in enumerate(METRICS)} for j, a in enumerate(ARMS)},
        "metric_units": {m: "nats" if "nll" in m else "percent" for m in METRICS},
        "higher_is_better_contrasts": contrasts,
        "bootstrap": {"replicates": 4000, "seed": 23, "generator": "numpy.default_rng/PCG64",
            "shared_source_draws_all_arms_and_metrics": True, "interval": "paired source percentile95",
            "multiplicity_adjusted": False, "primary_metric": METRICS[0]}, "zero_crossing_is_not_equivalence": True}


def resource_summary(rows):
    import numpy as np
    _, matrix = source_matrix(rows, TIMING, timing=True)
    result = {}
    for j, arm in enumerate(ARMS):
        units = [r["units"][arm] for r in rows]
        measurements = {}
        for k, field in enumerate(TIMING):
            values = [u["timing"][field] for u in units]
            measurements[field] = {"equal_source_mean": float(matrix[:, j, k].mean()),
                "question_P50": float(np.quantile(values, .5)), "question_P95": float(np.quantile(values, .95)),
                "maximum_observed_unit": max(values)}
            if field.endswith("seconds"):
                measurements[field]["sum_over_actual_units"] = sum(values)
        tokens = [u["prefix_audit"]["visual_tokens_total"] for u in units]
        result[arm] = {"units": len(units), "timing": measurements,
            "visual_tokens_total": {"question_mean": float(np.mean(tokens)), "minimum": min(tokens), "maximum": max(tokens)},
            "baseline_compute_reused": arm == "grid4"}
    return {"arms": result, "matched_token_counts_and_actual_prefixes_checked_per_question": True,
            "baseline_and_learned_timings_measured_in_separate_jobs": True,
            "sample_feature_preparation_not_summed_as_extra_compute": True}


def score(root):
    run, rows, unit_sha = load_complete(root)
    return {"schema": "trace-learned-detail-complete512-report-v1", "complete": True, "quality_scored": True,
        "run": run["id"], "run_sha256": sha(Path(root)/"run.json"), "config_sha256": run["config_sha256"],
        "checkpoint_sha256": run["checkpoint_sha256"], "scorer_sha256": sha(__file__), "units_sha256": unit_sha,
        "provenance": {"writers": run["writers"], "baseline_run_sha256": run["baseline_run_sha256"],
            "baseline_report_sha256": run["baseline_report_sha256"], "baseline_recomputed": False},
        "coverage": {"expected_questions": 512, "questions_per_arm": 512, "arms": list(ARMS),
            "unit_populations": 3, "total_units": 1536, "new_learned_units": 1024,
            "all_complete_before_prediction_values_read": True},
        "overall": paired_statistics(rows), "resources": resource_summary(rows),
        "scope": "Reused frozen512 development screen of two frozen TRAIN-supervised spatial writers, not official benchmark or novelty evidence.",
        "interpretation": ["Positive NLL contrasts mean lower candidate error; raw accuracy uses strict unforced greedy responses.",
            "Option-normalized gold NLL and teacher-answer/EOS NLL are separate diagnostics, never greedy accuracy.",
            "Both learned arms use public policy learned_utility but distinct authenticated writer checkpoints.",
            "A single matched writer-training seed does not establish training-seed robustness.",
            "Historical full-FA access and token equality do not establish constant-memory streaming or equal latency."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--arm", choices=LEARNED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    need(sum((args.smoke, args.score, args.arm is not None)) == 1, "exactly_one_smoke_arm_or_score_action_required")
    os.umask(0o077)
    sys.dont_write_bytecode = True
    context = configuration(args.config)
    atomic(context.root/"run.json", context.identity, immutable=True)
    if args.smoke:
        smoke(context)
    elif args.arm:
        evaluate(context, args.arm)
    else:
        need(args.out is not None, "explicit_complete_report_output_required")
        atomic(args.out, score(context.root), immutable=True)


if __name__ == "__main__":
    main()
