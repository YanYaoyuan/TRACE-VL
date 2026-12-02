"""Versioned frozen-F inference-geometry stress. Root runs only on A100.

The unchanged c255 release supplies the actual model, native packing, decoder,
sampling and cache. This module adds experiment identity and geometry selection.
"""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

from contract import authenticate_package, digest, read, require, sha, validate_binding, write


def model_record(row):
    keys = ("id", "video", "protocol", "question", "options", "query_time", "observation", "media_sha256")
    return {**{key: row[key] for key in keys if key in row}, "answer": 0}


def publish_smoke_receipt(out, identity, item, geometry, package_sha):
    """Seal a completed TRAIN unit, including after a pre-seal interruption."""
    proof = item.get("engineering", {})
    loaded = item.get("loaded_parameters", {})
    architecture = item.get("inference_architecture", {})
    require(read(out / "run.json") == identity and identity.get("smoke") is True
            and identity.get("package_sha256") == package_sha
            and item.get("run") == identity["id"] and item.get("arm") == identity["arm"]
            and item.get("scope") == "TRAIN engineering only"
            and item.get("architecture", {}).get("actual_frame_count") == 2 * geometry["steps"]
            and proof.get("passed") is True and proof.get("protocol") == "native-prefix-matched-parity-v1"
            and proof.get("dtype") == "torch.bfloat16" and proof.get("tolerance") == .05
            and proof.get("observed_blocks") == geometry["steps"]
            and proof.get("exact_F_checkpoint_load") is True and proof.get("additional_parameters") == 0
            and loaded.get("exact_checkpoint_copy") is True
            and loaded.get("parameter_sha256") == identity["checkpoint"]["adapter_sha256"]
            and loaded.get("lora_parameters") == 6193152 and loaded.get("added_parameters") == 0
            and all(architecture.get(key) == geometry[key] for key in ("mode", "pool_grid", "recent_dense_steps"))
            and item["generation"]["response"] == item["answer"]
            and item["generation"]["token_ids"] == item["token_ids"], "complete_bound_TRAIN_engineering_proof_required")
    for key in ("teacher_forced_max_all_vocab_logit_gap", "cached_max_all_vocab_logit_gap"):
        value = proof.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= .05,
                "stored_native_parity_proof_missing_or_failed")
    if identity["arm"] == "A128_grid4":
        require(proof.get("exact_standard_F_prefix_positions") is True
                and proof.get("exact_standard_F_raw8_all_vocab") is True,
                "stored_standard_F_exact_parity_required")
    write(out / "smoke-ok.json", {"passed": True, "complete": True, "engineering_only": True,
        "quality_summary_emitted": False, "run": identity["id"], "arm": identity["arm"],
        "package_sha256": package_sha, "actual_frames": item["architecture"]["actual_frame_count"],
        "prefix_tokens": item["architecture"]["prefix_tokens"], "parity": proof,
        "memory": item["memory"], "timing": item["timing"], "model_rerun_is_TRAIN_only": True})


def run(args):
    import torch
    import transformers
    import peft
    from trace_vl.v3.backbone import Backbone
    from trace_vl.v3.config import BackboneConfig, StreamConfig
    from trace_vl.v3.run_io import ensure_run_manifest
    from trace_vl.core_vlm.control import checkpoint_identity, score_answer
    from trace_vl.core_vlm.data import read_split
    from trace_vl.core_vlm.native_calibration_evaluate import load_training, runtime_backend_proof
    from trace_vl.core_vlm.native_recent import make_native_qa, validate_native_path
    from trace_vl.core_vlm.ordered_evaluate import validate_generation
    from trace_vl.core_vlm.ordered_native import make_ordered_qa
    from trace_vl.core_vlm.ordered_training import authenticate_release, load_ordered_parameters
    from trace_vl.core_vlm.t2_evaluate import CappedEvaluationSamples, EvaluationMedia, _validated_prediction, option_scores
    from trace_vl.core_vlm.train import tensor_digest

    package, protocol, package_sha = authenticate_package()
    require(args.arm in protocol["arms"] and args.shards in (1, 4)
            and 0 <= args.shard < args.shards and (not args.smoke or args.shards == 1), "invalid_fixed_arm_or_shard")
    binding = validate_binding(args.binding, args.manifest, args.media_index, smoke=args.smoke)
    release = authenticate_release()
    require(release["id"] == protocol["source_release"]
            and Path(protocol["source_root"]).resolve() == Path(__import__("trace_vl").__file__).resolve().parents[2],
            "unchanged_c255_import_root_required")
    training, receipt = load_training(protocol["checkpoint"])
    require(training["id"] == receipt["run"] == protocol["checkpoint_run"]
            and receipt["update"] == 256 and receipt["adapter_sha256"] == protocol["checkpoint_parameters_sha256"]
            and sha(Path(protocol["checkpoint"]) / "complete.json") == protocol["checkpoint_complete_sha256"]
            and training["config"]["ordered_arm"] == "F" and training["ordered_release"] == release,
            "authenticated_latest_F256_required")
    original = checkpoint_identity(protocol["model"])
    require(original == training["model"], "actual_original_model_bytes_differ")
    backend_args = argparse.Namespace(backend="torch", backend_installation=None, backend_admission=None)
    backend = runtime_backend_proof(backend_args)
    rows = sorted(read_split(Path(args.manifest), binding["split"]), key=lambda row: row["id"])
    require(len(rows) == binding["questions"] and len({r.get("source_group") or r["video"] for r in rows})
            == binding["source_clusters"] and all("options" in r for r in rows), "bound_full_MC_cohort_required")
    geometry = protocol["arms"][args.arm]
    media = EvaluationMedia(args.media_index, args.feature_cache)
    videos = {video: media.get(video)["sha256"] for video in sorted({r["video"] for r in rows})}
    source = Path(protocol["source_root"]) / "src/trace_vl/core_vlm"
    code = {name: sha(source / name) for name in ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py", "t2_evaluate.py")}
    # Geometry is deliberately absent: full/grid consume the identical dense
    # cache at a given cap. Sampling caps are deliberately separate namespaces.
    cache_run = {"manifest_sha256": sha(args.manifest), "ids": [r["id"] for r in rows], "videos": videos,
        "model": original, "torch": str(torch.__version__), "transformers": transformers.__version__, "code": code,
        "config": {"steps": geometry["steps"], "pixels": protocol["pixels"], "timestamp_policy": protocol["timestamp_policy"]}}
    producer = {"policy": "fresh-c255-f-input-budget-v1", "package_sha256": package_sha,
        "release_id": release["id"], "binding_sha256": digest(cache_run), "media_index_sha256": sha(args.media_index),
        "old_cache_entries_imported": False, "shared_only_with_same_cap": True}
    cache_root = Path(args.feature_cache) / producer["policy"] / digest(cache_run)
    identity = {"protocol": protocol["protocol"], "arm": args.arm, "geometry": geometry,
        "package_sha256": package_sha, "protocol_sha256": sha(package / "protocol.json"),
        "data_binding_sha256": sha(args.binding), "manifest_sha256": sha(args.manifest),
        "media_index_sha256": sha(args.media_index), "ids": [r["id"] for r in rows], "videos": videos,
        "model": original, "checkpoint": receipt, "training_run": training["id"], "backend": backend,
        "producer": producer, "smoke": args.smoke, "peft": peft.__version__,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "scope": "TRAIN engineering only" if args.smoke else protocol["scope"], "inference_only": True}
    identity["id"] = digest(identity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ensure_run_manifest(out / "run.json", identity)
    units = out / "questions"
    units.mkdir(exist_ok=True)
    path_for = lambda row: units / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
    with (out / f".shard-{args.shard}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for row in rows[args.shard::args.shards]:
            if path_for(row).exists():
                existing = read(path_for(row))
                require(existing.get("arm") == args.arm and existing.get("run") == identity["id"], "resumed_question_identity_differs")
                _validated_prediction(row, existing, identity["id"])
                validate_generation(existing["generation"], 8)
            else:
                pending.append(row)
        if not pending:
            if args.smoke:
                publish_smoke_receipt(out, identity, read(path_for(rows[0])), geometry, package_sha)
            return
        torch.manual_seed(7)
        bb = Backbone(BackboneConfig(name=protocol["model"], dtype="bfloat16", local_files_only=True),
            StreamConfig(pixels_per_frame=protocol["pixels"]), device=args.device)
        bb.add_lora(8, 16, dropout=0., adapter=str(Path(protocol["checkpoint"]) / "adapter"))
        require(bb.tokenizer.eos_token_id is not None, "EOS_required")
        trained = make_ordered_qa(bb, "F", answer_end_token_id=bb.tokenizer.eos_token_id,
            expected_native_sha256=release["source_files"]["src/trace_vl/core_vlm/native.py"])
        loaded = load_ordered_parameters(trained, protocol["checkpoint"], receipt, "F")
        net = make_native_qa(bb, native_prefix="all", mode=geometry["mode"], pool_grid=tuple(geometry["pool_grid"]),
            recent_dense_steps=geometry["recent_dense_steps"], answer_end_token_id=bb.tokenizer.eos_token_id)
        current = {name: value for name, value in net.named_parameters() if value.requires_grad}
        require(net.lm_model is trained.lm_model and loaded["added_parameters"] == 0
                and sum(v.numel() for v in current.values()) == 6193152
                and tensor_digest(current) == receipt["adapter_sha256"]
                and all(name.startswith("lm_model.") and "lora_" in name for name in current),
                "native_geometry_migration_changed_weights_or_parameters")
        training_architecture = trained.architecture_config()
        net.eval()
        net.requires_grad_(False)
        cache_args = argparse.Namespace(steps=geometry["steps"], pixels=protocol["pixels"],
            timestamp_policy=protocol["timestamp_policy"], feature_cache=str(cache_root),
            decode_workers=2, native_check=args.smoke)
        inputs = [model_record(row) for row in rows]
        by_id = {row["id"]: row for row in inputs}
        samples = CappedEvaluationSamples(bb, cache_args, inputs, cache_run, media)
        try:
            for number, row in enumerate(pending):
                torch.cuda.synchronize(bb.device)
                torch.cuda.reset_peak_memory_stats(bb.device)
                began = time.monotonic()
                hits, writes = samples.hits, samples.writes
                steps, record = samples.batch([by_id[row["id"]]])[0]
                audit = record["native_layout"].audit
                require(len(steps) >= 2 and len(set(audit["frame_indices"])) == 2 * len(steps)
                        and max(t for s in steps for t in s.frame_times) <= record["query_time"], "actual_causal_distinct_frames_required")
                require(len(steps) == geometry["steps"], "every_bound_row_must_reach_full_sampling_cap")
                if geometry["mode"] == "grid":
                    require(all(min(s.grid) >= 4 for s in steps), "grid4_must_fit_without_row_exclusion")
                embeds, positions, _, _, info = net.prefix(steps, record)
                prefix_tokens = int(embeds.shape[1])
                require(prefix_tokens <= protocol["maximum_prefix_tokens"], "declared_prefix_budget_exceeded")
                engineering = None
                if args.smoke:
                    parity = validate_native_path(net, steps, record)
                    engineering = {key: value for key, value in parity.items()
                        if key not in ("target_ids", "cached_generation")}
                    engineering["exact_F_checkpoint_load"] = True
                    engineering["additional_parameters"] = 0
                    if args.arm == "A128_grid4":
                        baseline = trained.prefix(steps, record)
                        require(torch.equal(embeds, baseline[0]) and torch.equal(positions, baseline[1]),
                                "standard_F_prefix_or_MRoPE_changed")
                        engineering["exact_standard_F_prefix_positions"] = True
                del embeds, positions
                torch.cuda.synchronize(bb.device)
                prepared = time.monotonic()
                generated, logits = net.generate_native(steps, record, max_new_tokens=8,
                    eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
                validate_generation(generated, 8)
                if args.smoke and args.arm == "A128_grid4":
                    reference, reference_logits = trained.generate_native(steps, record, max_new_tokens=8,
                        eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
                    require(generated == reference and torch.equal(logits, reference_logits), "standard_F_raw8_all_vocab_parity_failed")
                    engineering["exact_standard_F_raw8_all_vocab"] = True
                torch.cuda.synchronize(bb.device)
                finished = time.monotonic()
                letters = [bb.ids(chr(65 + i)) for i in range(len(row["options"]))]
                require(all(len(value) == 1 for value in letters), "single_token_options_required")
                scores = option_scores(logits, [value[0] for value in letters], row["answer"])
                item = {"run": identity["id"], "id": row["id"], "video": row["video"],
                    "source_group": row.get("source_group", row["video"]), "task": row.get("task"),
                    "arm": args.arm, "answer": generated["response"], "token_ids": generated["token_ids"],
                    "generation": generated, **scores, **score_answer(generated["response"], row),
                    "observation": audit, "architecture": {**info, "prefix_tokens": prefix_tokens,
                        "observed_dense_visual_tokens": sum(len(s.tokens) for s in steps),
                        "actual_frame_count": 2 * len(steps), "actual_grid_per_block": [list(s.grid) for s in steps]},
                    "trained_architecture": training_architecture, "inference_architecture": net.architecture_config(),
                    "loaded_parameters": loaded, "inference_geometry_migration": True,
                    "engineering": engineering, "scope": identity["scope"],
                    "timing": {"sample_preparation_seconds": prepared - began, "generation_seconds": finished - prepared,
                        "total_seconds": finished - began, "vision_cache_hit": samples.hits - hits,
                        "vision_cache_write": samples.writes - writes},
                    "memory": {"peak_allocated_bytes": torch.cuda.max_memory_allocated(bb.device),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(bb.device)}}
                _validated_prediction(row, item, identity["id"])
                write(path_for(row), item)
                print(json.dumps({"arm": args.arm, "completed_this_process": number + 1,
                    "actual_frames": 2 * len(steps), "prefix_tokens": prefix_tokens,
                    "seconds": finished - began}), flush=True)
            if args.smoke:
                publish_smoke_receipt(out, identity, read(path_for(rows[0])), geometry, package_sha)
        finally:
            net.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arm", "binding", "manifest", "media-index", "out", "feature-cache"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
