"""Ordered F/T/S evaluation on complete, reused development cohorts only.

New authenticated model and visual-cache producer; no calibration context,
official-protocol claim, borrowed cache writes, or candidate-selected rows.
Generation sees label-free records. MC scores are calculated afterwards.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import torch

from trace_vl.v3.backbone import Backbone
from trace_vl.v3.config import BackboneConfig, StreamConfig
from trace_vl.v3.run_io import atomic_text, ensure_run_manifest

from .control import checkpoint_identity, score_answer, select_records
from .data import read_split, sha256
from .native_calibration_evaluate import load_training, runtime_backend_proof
from .native_path_evaluate import validate_native_prefix, validate_observation
from .ordered_native import make_ordered_qa
from .ordered_training import authenticate_release, load_ordered_parameters, validate_subject
from .prepare import digest
from .t2_evaluate import CappedEvaluationSamples, EvaluationMedia, _validated_prediction, option_scores, summarize

PROTOCOL = "ordered-visual-capped-development-eval-v1"
VISUAL_POLICY = "ordered-release-frozen-native-cap128-development-v1"
COHORTS = {"nextqa": 1744, "ovo": 674}
COMMON_CHECKPOINT = "/data/yyy/tracevl-runs/native-calibration-20261201-001/train/none/checkpoint-000256"
CACHE_CODE = ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py")
REFERENCE_PROTOCOL = "t2-capped-uniform-prefix-eval-v1"
GENERATION_FIELDS = {"token_ids", "response", "eos", "truncated", "stop_reason", "stop_token_id",
                     "predicted_tokens", "max_new_tokens"}


def model_record(row):
    """Whitelist observation/prompt fields; dummy zero is never a gold label."""
    keys = ("id", "video", "protocol", "question", "options", "query_time", "observation", "media_sha256")
    return {**{key: row[key] for key in keys if key in row}, "answer": 0}


def validate_architecture(descriptor, arm, release):
    kind = {"F": "none", "T": "ordered", "S": "symmetric"}.get(arm)
    pins = release["source_files"]
    expected = {"architecture": "native-ordered-visual-continuation-v1", "ordered_arm": arm,
        "native_prefix": "all", "temporal_kind": kind, "pool_grid": [4, 4], "recent_dense_steps": 2,
        "side_readers": False, "carried_lm_state": False, "calibration_context": None,
        "native_source_sha256": pins["src/trace_vl/core_vlm/native.py"],
        "adapter_source_sha256": pins["src/trace_vl/core_vlm/ordered_visual_adapter.py"],
        "factory_source_sha256": pins["src/trace_vl/core_vlm/ordered_native.py"]}
    if kind is None or not isinstance(descriptor, dict) or any(descriptor.get(key) != value for key, value in expected.items()):
        raise ValueError("actual ordered factory descriptor differs from release/arm")
    module = descriptor.get("ordered_module")
    if arm == "F":
        if module is not None or descriptor.get("added_parameters") != 0:
            raise ValueError("F architecture must allocate no ordered adapter")
    elif (not isinstance(module, dict) or module.get("kind") != kind or module.get("rank") != 32
          or module.get("parameter_dtype") != "float32" or module.get("allow_empty_history") is not True
          or type(module.get("hidden")) is not int or module["hidden"] < 1
          or module.get("added_parameters") != 64 * module["hidden"]
          or descriptor.get("added_parameters") != module["added_parameters"]):
        raise ValueError("ordered module kind/rank/capacity/FP32 descriptor differs")


def load_architecture(checkpoint, training, arm, release):
    path = Path(checkpoint).parent / "initialization.json"
    initial = json.loads(path.read_text())
    if initial.get("id") != training["id"] or initial.get("run") != training["id"]:
        raise ValueError("child initialization identity differs")
    descriptor = initial.get("native_path")
    validate_architecture(descriptor, arm, release)
    return descriptor, sha256(path)


def validate_arguments(args):
    if (args.ordered_arm not in ("F", "T", "S") or args.split != "val"
            or args.steps != 64 or args.pixels != 65536 or args.timestamp_policy != "native-index-fps"
            or args.shards != 4 or not 0 <= args.shard < 4 or args.max_new_tokens != 8
            or args.decode_workers < 1 or args.limit or args.expected_count not in COHORTS.values()
            or args.question_limit_per_shard < 0 or not args.media_index or args.backend != "torch"
            or args.backend_installation or args.backend_admission):
        raise ValueError("ordered evaluation requires final F/T/S, complete reused1744/674 development, cap128, four shards and Torch rawgreedy8")
    if Path(args.feature_cache).resolve().is_relative_to(Path(args.shared_eval_root).resolve()):
        raise ValueError("new ordered cache must be outside the frozen reference study")


def feature_binding(args, rows, model, release, versions, videos):
    """Authenticate original observations, create a distinct arm-free producer.

    The old reference supplies population and measured observations only. No old
    feature entry is read or relabeled. Changed native.py is authenticated by
    the new release; unchanged capping/decoder/cache/backbone must match source.
    """
    root = Path(args.shared_eval_root).resolve()
    protocol = json.loads((root / "protocol.json").read_text())
    manifest_hash, ids = sha256(args.manifest), [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate development IDs")
    datasets = [name for name, value in protocol["evaluation"].items()
                if name in COHORTS and isinstance(value, dict) and value.get("sha256") == manifest_hash]
    if len(datasets) != 1 or len(rows) != COHORTS[datasets[0]]:
        raise ValueError("one complete frozen development cohort is required")
    dataset = datasets[0]
    reference_path = root / "eval" / dataset / "pair" / "run.json"
    reference = json.loads(reference_path.read_text())
    if (reference.get("id") != digest({key: value for key, value in reference.items() if key != "id"})
            or reference.get("protocol") != REFERENCE_PROTOCOL
            or reference.get("manifest_sha256") != manifest_hash or reference.get("ids") != ids
            or reference.get("model") != model or reference.get("videos") != videos
            or any(reference.get(key) != value for key, value in versions.items())):
        raise ValueError("frozen development reference identity/media/runtime differs")
    index_hash = sha256(args.media_index)
    if index_hash != reference.get("media_index_sha256") or index_hash != sha256(root / "eval-media-index.json"):
        raise ValueError("development media index differs from reference")
    package = Path(__file__).parent
    old_source = root / "source" / "src" / "trace_vl" / "core_vlm"
    code = {name: sha256(package / name) for name in (*CACHE_CODE, "t2_evaluate.py")}
    for name in (*CACHE_CODE, "t2_evaluate.py"):
        if sha256(old_source / name) != reference["code"].get(name):
            raise ValueError("original development reference producer differs")
        if name != "native.py" and code[name] != reference["code"].get(name):
            raise ValueError("capping/decoder/cache/backbone changed outside ordered native hook")
    native_pin = release["source_files"]["src/trace_vl/core_vlm/native.py"]
    if code["native.py"] != native_pin:
        raise ValueError("new native producer is not release-authenticated")
    for key in ("steps", "pixels", "timestamp_policy", "split"):
        if reference["config"][key] != getattr(args, key):
            raise ValueError("development observation configuration differs")
    observations = {}
    with (reference_path.parent / "predictions.jsonl").open() as handle:
        for line in handle:
            item = json.loads(line)
            key = item["id"]
            if (key in observations or item.get("run") != reference["id"]
                    or item["observation"].get("video_sha256") != videos.get(item["video"])):
                raise ValueError("reference observation identity differs")
            observations[key] = {"video": item["video"], "observation": item["observation"]}
    if set(observations) != set(ids) or any(observations[row["id"]]["video"] != row["video"] for row in rows):
        raise ValueError("complete development observation coverage is required")
    binding = {"policy": VISUAL_POLICY, "release_id": release["id"], "code": code,
               "model": model, **versions, "manifest_sha256": manifest_hash, "ids": ids,
               "videos": videos, "media_index_sha256": index_hash,
               "config": {key: getattr(args, key) for key in ("steps", "pixels", "timestamp_policy", "split")}}
    cache_root = str(Path(args.feature_cache) / VISUAL_POLICY / digest(binding))
    # SharedVisionSamples consumes these legacy field names, but this is a NEW
    # producer with an explicit new outer namespace and current source hashes.
    cache_run = {**binding, "manifest_sha256": manifest_hash}
    proof = {"policy": VISUAL_POLICY, "cache_root": cache_root, "binding_sha256": digest(binding),
             "reference_run_sha256": sha256(reference_path),
             "reference_predictions_sha256": sha256(reference_path.parent / "predictions.jsonl"),
             "protocol_sha256": sha256(root / "protocol.json"), "dataset": dataset,
             "media_index_sha256": index_hash, "old_cache_entries_imported": False,
             "new_decodes_under_new_producer": True, "same_for_all_arms": True}
    return cache_run, observations, proof


def validate_generation(generated, budget):
    if (not isinstance(generated, dict) or set(generated) != GENERATION_FIELDS
            or not isinstance(generated["response"], str) or generated["max_new_tokens"] != budget
            or not isinstance(generated["token_ids"], list)
            or any(type(token) is not int or token < 0 for token in generated["token_ids"])
            or type(generated["eos"]) is not bool or type(generated["truncated"]) is not bool
            or generated["truncated"] == generated["eos"]
            or type(generated["predicted_tokens"]) is not int
            or generated["predicted_tokens"] != len(generated["token_ids"]) + int(generated["eos"])
            or not 1 <= generated["predicted_tokens"] <= budget):
        raise ValueError("raw native greedy generation contract differs")
    if generated["eos"]:
        if (generated["stop_reason"] != "eos" or type(generated["stop_token_id"]) is not int
                or generated["stop_token_id"] < 0):
            raise ValueError("EOS metadata differs")
    elif (generated["stop_reason"] != "max_new_tokens" or generated["stop_token_id"] is not None
          or len(generated["token_ids"]) != budget):
        raise ValueError("truncation metadata differs")


def validate_prediction(row, prediction, identity, observations):
    metrics = _validated_prediction(row, prediction, identity["id"])
    if prediction.get("ordered_arm") != identity["config"]["ordered_arm"]:
        raise ValueError("saved ordered arm differs")
    validate_observation(row, prediction["observation"], observations)
    validate_native_prefix(prediction["architecture"], prediction["observation"], "full")
    if prediction.get("ordered_architecture") != identity["ordered_architecture"]:
        raise ValueError("saved actual ordered architecture differs")
    loaded = prediction.get("loaded_parameters", {})
    if (loaded.get("exact_checkpoint_copy") is not True
            or loaded.get("parameter_sha256") != identity["checkpoint"]["adapter_sha256"]
            or loaded.get("added_parameters") != identity["ordered_architecture"]["added_parameters"]):
        raise ValueError("saved exact parameter proof differs")
    validate_generation(prediction["generation"], identity["config"]["max_new_tokens"])
    if (prediction["generation"]["response"] != prediction["answer"]
            or prediction["generation"]["token_ids"] != prediction["token_ids"]
            or prediction.get("scope") != "reused-development-only"):
        raise ValueError("saved raw output/scope differs")
    return metrics


def require_complete_comparison(out, release):
    """Check only completion/identity, before inspecting any sibling score."""
    out = Path(out).resolve()
    if out.name not in ("F", "T", "S") or out.parent.name not in COHORTS or out.parent.parent.name != "eval":
        raise ValueError("complete comparison reporting requires root/eval/dataset/arm layout")
    root = out.parent.parent.parent
    common_training, common_receipt = load_training(COMMON_CHECKPOINT)
    checkpoints, schedule = {}, None
    for arm in ("F", "T", "S"):
        training, receipt = load_training(root / "train" / arm / "checkpoint-000256")
        validate_subject(argparse.Namespace(ordered_arm=arm), training, receipt, common_training, common_receipt)
        current = training.get("ordered_schedule_sha256")
        if not current or (schedule is not None and current != schedule):
            raise ValueError("all three final models must share the frozen QA schedule")
        schedule, checkpoints[arm] = current, receipt
    for dataset, count in COHORTS.items():
        expected = None
        for arm in ("F", "T", "S"):
            folder = root / "eval" / dataset / arm
            run = json.loads((folder / "run.json").read_text())
            ids = run.get("ids", [])
            if (run.get("id") != digest({key: value for key, value in run.items() if key != "id"})
                    or run.get("protocol") != PROTOCOL or run.get("release") != release
                    or run.get("config", {}).get("ordered_arm") != arm
                    or run.get("checkpoint") != checkpoints[arm] or len(ids) != len(set(ids))
                    or len(ids) != count):
                raise ValueError("one complete ordered development run identity differs")
            names = {hashlib.sha256(qid.encode()).hexdigest() + ".json" for qid in ids}
            if {path.name for path in (folder / "questions").glob("*.json")} != names:
                raise ValueError("all six complete populations are required before quality reporting")
            shared = (ids, run["manifest_sha256"], run["videos"], run["feature_cache_producer"],
                      run["model"], run["backend"])
            if expected is not None and shared != expected:
                raise ValueError("ordered comparison observations/cache/backend differ")
            expected = shared


@torch.no_grad()
def run(args):
    import peft
    import transformers

    validate_arguments(args)
    release = authenticate_release()
    backend = runtime_backend_proof(args)
    rows = select_records(read_split(Path(args.manifest), args.split), 0)
    if len(rows) != args.expected_count or any("options" not in row for row in rows):
        raise ValueError("complete MC development cohort required")
    training, receipt = load_training(args.checkpoint)
    common_training, common_receipt = load_training(args.common_parent)
    original = checkpoint_identity(args.model)
    if training["model"] != original or common_training["model"] != original:
        raise ValueError("actual base weights differ from child/common parent")
    subject = validate_subject(args, training, receipt, common_training, common_receipt)
    architecture, initialization_sha = load_architecture(args.checkpoint, training, args.ordered_arm, release)
    media = EvaluationMedia(args.media_index, args.feature_cache)
    videos = {video: media.get(video)["sha256"] for video in sorted({row["video"] for row in rows})}
    versions = {"torch": str(torch.__version__), "transformers": transformers.__version__}
    cache_run, observations, producer = feature_binding(args, rows, original, release, versions, videos)
    config = {key: value for key, value in vars(args).items()
              if key not in ("out", "shard", "device", "report_only", "question_limit_per_shard")}
    identity = {"protocol": PROTOCOL, "config": config, "subject": subject, **versions,
                "peft": peft.__version__, "model": original, "checkpoint": receipt,
                "training_run": training["id"], "release": release, "backend": backend,
                "ordered_architecture": architecture, "initialization_sha256": initialization_sha,
                "manifest_sha256": sha256(args.manifest), "ids": [row["id"] for row in rows],
                "videos": videos, "feature_cache_producer": producer,
                "scope": "reused-development-only", "official_ready": False,
                "generation": "fresh native cache; gold-free raw full-vocabulary greedy8; NLL scored afterwards"}
    identity["id"] = digest(identity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ensure_run_manifest(out / "run.json", identity)
    units = out / "questions"
    units.mkdir(exist_ok=True)

    def path_for(row):
        return units / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")

    if args.report_only:
        require_complete_comparison(out, release)
        if any(not path_for(row).is_file() for row in rows):
            raise ValueError("complete development coverage required before reporting")
        predictions = [json.loads(path_for(row).read_text()) for row in rows]
        for row, prediction in zip(rows, predictions, strict=True):
            validate_prediction(row, prediction, identity, observations)
        report = {**summarize(rows, predictions, identity["id"]), "ordered_arm": args.ordered_arm,
                  "ordered_architecture": architecture, "feature_cache_producer": producer,
                  "scope": "reused-development-only", "official_ready": False, "carried_lm_state": False}
        atomic_text(out / "predictions.jsonl", "".join(json.dumps(item, allow_nan=False) + "\n" for item in predictions))
        atomic_text(out / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, allow_nan=False), flush=True)
        return report

    with (out / f".shard-{args.shard}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for row in rows[args.shard::args.shards]:
            if path_for(row).is_file():
                validate_prediction(row, json.loads(path_for(row).read_text()), identity, observations)
            else:
                pending.append(row)
        if args.question_limit_per_shard:
            pending = pending[:args.question_limit_per_shard]
        if not pending:
            return {"shard": args.shard, "pending": 0}
        torch.manual_seed(7)
        bb = Backbone(BackboneConfig(name=args.model, dtype="bfloat16", local_files_only=True),
                      StreamConfig(pixels_per_frame=args.pixels), device=args.device)
        bb.add_lora(8, 16, dropout=0., adapter=str(Path(args.checkpoint) / "adapter"))
        if bb.tokenizer.eos_token_id is None:
            raise ValueError("native tokenizer EOS is required")
        net = make_ordered_qa(bb, args.ordered_arm, answer_end_token_id=bb.tokenizer.eos_token_id,
            expected_native_sha256=release["source_files"]["src/trace_vl/core_vlm/native.py"])
        try:
            actual_architecture = net.architecture_config()
            validate_architecture(actual_architecture, args.ordered_arm, release)
            if actual_architecture != architecture:
                raise ValueError("actual ordered factory differs from saved child architecture")
            loaded = load_ordered_parameters(net, args.checkpoint, receipt, args.ordered_arm)
            net.eval()
            net.requires_grad_(False)
            inputs = [model_record(row) for row in rows]
            by_id = {row["id"]: row for row in inputs}
            cache_args = argparse.Namespace(**vars(args))
            cache_args.feature_cache = producer["cache_root"]
            samples = CappedEvaluationSamples(bb, cache_args, inputs, cache_run, media)
            for number, row in enumerate(pending):
                began = time.monotonic()
                hits, writes = samples.hits, samples.writes
                steps, record = samples.batch([by_id[row["id"]]])[0]
                observation = record["native_layout"].audit
                validate_observation(row, observation, observations)
                embeds, _, _, _, info = net.prefix(steps, record)
                proof = {**info, "prefix_tokens": int(embeds.shape[1])}
                del embeds
                validate_native_prefix(proof, observation, "full")
                prepared = time.monotonic()
                generated, logits = net.generate_native(steps, record, max_new_tokens=args.max_new_tokens,
                    eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
                validate_generation(generated, args.max_new_tokens)
                if bb.device.type == "cuda":
                    torch.cuda.synchronize(bb.device)
                finished = time.monotonic()
                letters = [bb.ids(chr(65 + index)) for index in range(len(row["options"]))]
                if any(len(value) != 1 for value in letters):
                    raise ValueError("option-normalized NLL requires single-token option letters")
                scores = option_scores(logits, [value[0] for value in letters], row["answer"])
                prediction = {"run": identity["id"], "ordered_arm": args.ordered_arm, "id": row["id"],
                    "video": row["video"], "source_group": row.get("source_group", row["video"]),
                    "task": row.get("task"), "answer": generated["response"], "token_ids": generated["token_ids"],
                    "generation": generated, **scores, **score_answer(generated["response"], row),
                    "observation": observation, "architecture": proof, "ordered_architecture": actual_architecture,
                    "loaded_parameters": loaded, "scope": "reused-development-only",
                    "timing": {"sample_preparation_seconds": prepared - began,
                               "generation_seconds": finished - prepared, "total_seconds": finished - began,
                               "vision_cache_hit": samples.hits - hits, "vision_cache_write": samples.writes - writes}}
                validate_prediction(row, prediction, identity, observations)
                atomic_text(path_for(row), json.dumps(prediction, allow_nan=False) + "\n")
                print(json.dumps({"ordered_arm": args.ordered_arm, "shard": args.shard,
                    "completed_this_invocation": number + 1, "id": row["id"],
                    "actual_frames": 2 * len(steps), "seconds": finished - began}), flush=True)
        finally:
            net.close()
    return {"shard": args.shard, "completed_this_invocation": len(pending)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordered-arm", choices=("F", "T", "S"), required=True)
    for key in ("model", "checkpoint", "manifest", "out", "feature-cache", "media-index", "shared-eval-root"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--common-parent", default=COMMON_CHECKPOINT)
    parser.add_argument("--split", default="val")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--pixels", type=int, default=65536)
    parser.add_argument("--timestamp-policy", default="native-index-fps")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--decode-workers", type=int, default=2)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--question-limit-per-shard", type=int, default=0)
    parser.add_argument("--native-check", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--backend", default="torch", choices=("torch",))
    parser.add_argument("--backend-installation")
    parser.add_argument("--backend-admission")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
