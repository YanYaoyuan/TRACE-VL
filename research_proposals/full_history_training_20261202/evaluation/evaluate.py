"""Paired trained-grid/full native evaluation; A100 execution only."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

from contract import (EVAL_PROTOCOL, authenticate_package, configuration, digest, geometry, read, require, sha,
                      validate_checkpoint_metadata, validate_data, validate_generation, validate_geometry, write)


def model_record(row):
    keys = ("id", "video", "protocol", "question", "options", "query_time", "observation", "media_sha256")
    return {**{key: row[key] for key in keys if key in row}, "answer": 0}


def ovo_reference(protocol, rows, model, videos):
    item = protocol["evaluation"]["datasets"]["ovo"]
    root = Path(item.get("reference_root", "/data/yyy/tracevl-runs/t2-quick-20261130-002"))
    run_path = root / "eval/ovo/pair/run.json"
    reference = read(run_path)
    require(reference.get("id") == digest({k: v for k, v in reference.items() if k != "id"})
            and reference.get("protocol") == "t2-capped-uniform-prefix-eval-v1"
            and reference.get("manifest_sha256") == item["manifest_sha256"]
            and reference.get("media_index_sha256") == item["media_index_sha256"]
            and len(reference.get("ids", [])) == len(set(reference.get("ids", []))) == len(rows)
            and set(reference["ids"]) == {row["id"] for row in rows}
            and reference.get("videos") == videos and reference.get("model") == model
            and reference.get("config", {}).get("steps") == 64, "frozen_OVO_observation_reference_changed")
    predictions = run_path.with_name("predictions.jsonl")
    observations = {}
    for line in predictions.read_text().splitlines():
        value = json.loads(line)
        require(value.get("run") == reference["id"] and value["id"] not in observations,
                "OVO_reference_observation_identity_differs")
        observations[value["id"]] = {"video": value["video"], "observation": value["observation"]}
    require(set(observations) == {row["id"] for row in rows}, "full_OVO_observation_reference_required")
    return observations, {"run_sha256": sha(run_path), "predictions_sha256": sha(predictions),
                           "reference_scope": "observations only; no cached scores reused"}


def run(args):
    import torch
    import transformers
    import peft
    from trace_vl.v3.backbone import Backbone
    from trace_vl.v3.config import BackboneConfig, StreamConfig
    from trace_vl.v3.run_io import ensure_run_manifest
    from trace_vl.core_vlm.control import checkpoint_identity, score_answer
    from trace_vl.core_vlm.data import read_split
    from trace_vl.core_vlm.full_history_training import authenticate_release, load_parameters
    from trace_vl.core_vlm.native_calibration_evaluate import load_training, runtime_backend_proof
    from trace_vl.core_vlm.native_recent import make_native_qa, validate_native_path
    from trace_vl.core_vlm.t2_evaluate import CappedEvaluationSamples, EvaluationMedia, _validated_prediction, option_scores
    from trace_vl.core_vlm.train import tensor_digest

    _package, protocol, package_sha = authenticate_package(args.protocol)
    args.read_mode = args.read_mode or args.arm
    config_name = configuration(args.arm, args.read_mode)
    require(args.arm in ("grid", "full") and args.dataset in ("nextqa", "ovo")
            and args.shards in (1, 4) and 0 <= args.shard < args.shards
            and (not args.smoke or args.shards == 1), "fixed_dataset_arm_shard_required")
    source = Path(protocol["source_root"])
    require(Path(__import__("trace_vl").__file__).resolve().parents[2] == source.resolve(),
            "exact_new_model_source_root_required")
    release = authenticate_release()
    checkpoint = Path(args.checkpoint).resolve()
    checkpoint_map = protocol["smoke_checkpoints"] if args.smoke else protocol["checkpoints"]
    require(checkpoint == Path(checkpoint_map[args.arm]).resolve(), "fixed_trained_checkpoint_required")
    training, receipt = load_training(checkpoint)
    validate_checkpoint_metadata(training, receipt, args.arm, release, smoke=args.smoke)
    manifest, media_index, data, data_identity = validate_data(protocol, args.dataset,
        binding=args.binding, manifest=args.manifest, media=args.media_index, smoke=args.smoke)
    rows = sorted(read_split(manifest, data["split"]), key=lambda row: row["id"])
    require(len(rows) == len({row["id"] for row in rows}) == data["questions"]
            and all("options" in row for row in rows), "full_fixed_MC_population_required")
    if args.dataset == "nextqa" and not args.smoke:
        require(len({row.get("source_group") or row["video"] for row in rows}) == 300, "fixed300_sources_required")
    original = checkpoint_identity(protocol["model"])
    require(original == training["model"], "actual_base_model_bytes_changed")
    backend = runtime_backend_proof(argparse.Namespace(backend="torch", backend_installation=None, backend_admission=None))
    media = EvaluationMedia(media_index, args.feature_cache)
    videos = {video: media.get(video)["sha256"] for video in sorted({row["video"] for row in rows})}
    expected, reference = (None, None) if args.smoke or args.dataset != "ovo" else ovo_reference(protocol, rows, original, videos)
    native_source = source / "src/trace_vl/core_vlm"
    code = {name: sha(native_source / name) for name in ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py", "t2_evaluate.py")}
    cache_run = {"manifest_sha256": sha(manifest), "ids": [row["id"] for row in rows], "videos": videos,
        "model": original, "torch": str(torch.__version__), "transformers": transformers.__version__, "code": code,
        "config": {"steps": 64, "pixels": 65536, "timestamp_policy": "native-index-fps"}}
    producer = {"policy": "full-history-matched-dense-cap128-development-v1", "package_sha256": package_sha,
        "model_release_sha256": protocol["model_release_sha256"], "binding_sha256": digest(cache_run),
        "media_index_sha256": sha(media_index), "old_cache_entries_imported": False,
        "same_dense_observations_for_both_trained_arms": True}
    cache_root = Path(args.feature_cache) / producer["policy"] / digest(cache_run)
    initial_path = checkpoint.parent / "initialization.json"
    initial = read(initial_path)
    require(initial.get("id") == initial.get("run") == training["id"], "trained_initialization_binding_differs")
    descriptor = initial["native_path"]
    require(all(descriptor.get(key) == value for key, value in geometry(args.arm).items())
            and descriptor.get("added_parameters") == 0, "trained_native_descriptor_differs")
    identity = {"protocol": EVAL_PROTOCOL, "arm": args.arm, "read_mode": args.read_mode,
        "configuration": config_name, "dataset": args.dataset, "smoke": args.smoke,
        "package_sha256": package_sha, "protocol_sha256": sha(args.protocol), "data": data_identity,
        "ids": [row["id"] for row in rows], "videos": videos, "model": original, "checkpoint": receipt,
        "checkpoint_path": str(checkpoint), "checkpoint_complete_sha256": sha(checkpoint / "complete.json"),
        "training_run": training["id"], "training_schedule_sha256": training["full_history_schedule_sha256"],
        "trained_architecture": descriptor, "model_release": release, "initialization_sha256": sha(initial_path),
        "backend": backend, "producer": producer, "reference_observations": reference,
        "torch": str(torch.__version__), "transformers": transformers.__version__, "peft": peft.__version__,
        "scope": "TRAIN-engineering-only" if args.smoke else "reused-diagnostic-development",
        "inference_geometry_migration": args.arm != args.read_mode,
        "inference_geometry": geometry(args.read_mode), "new_trainable_module": False, "official_score": False}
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
            if path_for(row).is_file():
                saved = read(path_for(row))
                _validated_prediction(row, saved, identity["id"])
                validate_generation(saved["generation"])
                validate_geometry(saved["architecture"], args.read_mode, exact_cap=args.smoke or args.dataset == "nextqa")
            else:
                pending.append(row)
        if pending:
            torch.manual_seed(7)
            bb = Backbone(BackboneConfig(name=protocol["model"], dtype="bfloat16", local_files_only=True),
                StreamConfig(pixels_per_frame=65536), device=args.device)
            bb.add_lora(8, 16, dropout=0., adapter=str(checkpoint / "adapter"))
            require(bb.tokenizer.eos_token_id is not None, "answer_EOS_required")
            g = geometry(args.arm)
            trained = make_native_qa(bb, native_prefix=g["native_prefix"], mode=g["mode"], pool_grid=tuple(g["pool_grid"]),
                recent_dense_steps=g["recent_dense_steps"], answer_end_token_id=bb.tokenizer.eos_token_id)
            loaded = load_parameters(trained, checkpoint, receipt)
            require(trained.architecture_config() == descriptor and loaded.get("exact_checkpoint_copy") is True
                    and loaded.get("parameter_sha256") == receipt["adapter_sha256"] and loaded.get("added_parameters") == 0,
                    "actual_trained_native_geometry_or_loaded_parameters_differs")
            g = geometry(args.read_mode)
            net = trained if args.arm == args.read_mode else make_native_qa(bb, native_prefix=g["native_prefix"],
                mode=g["mode"], pool_grid=tuple(g["pool_grid"]), recent_dense_steps=g["recent_dense_steps"],
                answer_end_token_id=bb.tokenizer.eos_token_id)
            require(net.lm_model is trained.lm_model
                    and tensor_digest({name: value for name, value in net.named_parameters() if value.requires_grad})
                        == receipt["adapter_sha256"], "explicit_read_geometry_migration_changed_loaded_parameters")
            net.eval()
            net.requires_grad_(False)
            inputs = [model_record(row) for row in rows]
            by_id = {row["id"]: row for row in inputs}
            samples = CappedEvaluationSamples(bb, argparse.Namespace(steps=64, pixels=65536,
                timestamp_policy="native-index-fps", feature_cache=str(cache_root), decode_workers=2,
                native_check=args.smoke), inputs, cache_run, media)
            try:
                for row in pending:
                    torch.cuda.synchronize(bb.device)
                    torch.cuda.reset_peak_memory_stats(bb.device)
                    began = time.monotonic()
                    hits, writes = samples.hits, samples.writes
                    steps, record = samples.batch([by_id[row["id"]]])[0]
                    observation = record["native_layout"].audit
                    require(len(set(observation["frame_indices"])) == 2 * len(steps)
                            and max(t for step in steps for t in step.frame_times) <= record["query_time"],
                            "distinct_causal_observations_required")
                    if expected is not None:
                        require(observation == expected[row["id"]]["observation"]
                                and row["video"] == expected[row["id"]]["video"], "frozen_OVO_observation_changed")
                    embeds, positions, _, _, info = net.prefix(steps, record)
                    proof = {**info, "prefix_tokens": int(embeds.shape[1]), "actual_frame_count": 2 * len(steps),
                             "actual_grid_per_block": [list(step.grid) for step in steps]}
                    validate_geometry(proof, args.read_mode, exact_cap=args.smoke or args.dataset == "nextqa")
                    require(proof["prefix_tokens"] <= 16384, "declared_prefix_budget_exceeded")
                    del embeds, positions
                    engineering = None
                    if args.smoke:
                        parity = validate_native_path(net, steps, record)
                        engineering = {key: value for key, value in parity.items() if key not in ("target_ids", "cached_generation")}
                        trained_parity = parity if net is trained else validate_native_path(trained, steps, record)
                        engineering["trained_geometry_parity"] = {key: value for key, value in trained_parity.items()
                                                                  if key not in ("target_ids", "cached_generation")}
                        require(parity.get("passed") is True and parity.get("added_parameters") == 0,
                                "matched_teacher_and_cached_native_parity_required")
                    torch.cuda.synchronize(bb.device)
                    prepared = time.monotonic()
                    generated, first = net.generate_native(steps, record, max_new_tokens=8,
                        eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
                    validate_generation(generated)
                    torch.cuda.synchronize(bb.device)
                    finished = time.monotonic()
                    letters = [bb.ids(chr(65 + index)) for index in range(len(row["options"]))]
                    require(all(len(value) == 1 for value in letters), "single_token_options_required")
                    scores = option_scores(first, [value[0] for value in letters], row["answer"])
                    result = {"run": identity["id"], "id": row["id"], "video": row["video"], "arm": args.arm,
                        "dataset": args.dataset, "read_mode": args.read_mode, "configuration": config_name,
                        "source_group": row.get("source_group") or row["video"], "task": row.get("task"),
                        "answer": generated["response"], "token_ids": generated["token_ids"], "generation": generated,
                        **scores, **score_answer(generated["response"], row), "observation": observation,
                        "architecture": proof, "trained_architecture": descriptor, "inference_architecture": net.architecture_config(),
                        "inference_geometry_migration": args.arm != args.read_mode, "loaded_parameters": loaded, "engineering": engineering,
                        "timing": {"sample_preparation_seconds": prepared - began, "generation_seconds": finished - prepared,
                            "total_seconds": finished - began, "vision_cache_hit": samples.hits - hits, "vision_cache_write": samples.writes - writes},
                        "memory": {"peak_allocated_bytes": torch.cuda.max_memory_allocated(bb.device),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(bb.device)}}
                    _validated_prediction(row, result, identity["id"])
                    write(path_for(row), result)
                    print(json.dumps({"arm": args.arm, "dataset": args.dataset, "completed_unit": True,
                        "actual_frames": 2 * len(steps), "prefix_tokens": proof["prefix_tokens"], "seconds": finished - began}), flush=True)
            finally:
                net.close()
        if args.smoke:
            value = read(path_for(rows[0]))
            require(value.get("run") == identity["id"] and value.get("engineering", {}).get("passed") is True
                    and value.get("trained_architecture") == descriptor
                    and value.get("inference_geometry_migration") is (args.arm != args.read_mode)
                    and value.get("engineering", {}).get("trained_geometry_parity", {}).get("passed") is True,
                    "complete_bound_TRAIN_checkpoint_geometry_proof_required")
            validate_geometry(value["architecture"], args.read_mode, exact_cap=True)
            write(out / "smoke-ok.json", {"complete": True, "passed": True, "engineering_only": True,
                "run": identity["id"], "arm": args.arm, "dataset": args.dataset, "package_sha256": package_sha,
                "read_mode": args.read_mode, "configuration": config_name,
                "checkpoint_complete_sha256": identity["checkpoint_complete_sha256"],
                "architecture": value["architecture"], "parity": value["engineering"], "quality_summary_emitted": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "arm", "dataset", "checkpoint", "out", "feature-cache"):
        parser.add_argument("--" + name, required=True)
    for name in ("binding", "manifest", "media-index"):
        parser.add_argument("--" + name)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--read-mode", choices=("grid", "full"))
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
