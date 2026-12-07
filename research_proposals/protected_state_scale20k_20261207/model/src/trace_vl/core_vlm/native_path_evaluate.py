"""Matched native recent/all-prefix evaluation on frozen T2 observations.

The feature producer remains the authenticated, frozen T2 release. This new
evaluator records its own executed source and model factory separately; it never
publishes newly decoded features into that producer's namespace. Generation is
gold-free raw greedy decoding; choice NLL is computed only afterwards.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from trace_vl.v3.backbone import Backbone
from trace_vl.v3.config import BackboneConfig, StreamConfig
from trace_vl.v3.run_io import atomic_text, ensure_run_manifest

from .control import checkpoint_identity, score_answer, select_records
from .data import read_split, sha256
from .native_recent import make_native_qa
from .prepare import digest
from .t2_evaluate import (
    CappedEvaluationSamples,
    EvaluationMedia,
    _validated_prediction,
    option_scores,
    summarize,
)
from .train import checked_checkpoint

PROTOCOL = "native-path-capped-uniform-prefix-eval-v1"
PRODUCER_PROTOCOL = "t2-capped-uniform-prefix-eval-v1"
CACHE_CODE = ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py")
EXECUTED_CODE = ("native_path_evaluate.py", "native_recent.py", "t2_evaluate.py",
                 "t2_native.py", "temporal_relation.py", "native.py", "data.py",
                 "qa.py", "feature_cache.py", "control.py", "prepare.py", "train.py",
                 "native_generate.py", "../v3/backbone.py", "../v3/positions.py",
                 "../v3/config.py", "../v3/run_io.py")


def model_record(row):
    """Remove labels before cache/model APIs; MC validation receives dummy zero."""
    hidden = {"answer", "answer_text", "gold", "gold_answer", "label", "correct"}
    return {**{key: value for key, value in row.items() if key not in hidden}, "answer": 0}


def shared_feature_binding(args, rows, original, code, videos):
    """Bind the original full-cohort cache, not a new evaluator-derived namespace."""
    root = Path(args.shared_eval_root).resolve()
    if Path(args.feature_cache).resolve() != root / "eval-features":
        raise ValueError("feature-cache must be the original shared eval-features root")
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    manifest_hash, ids = sha256(args.manifest), [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate evaluation IDs")
    datasets = [name for name, item in protocol["evaluation"].items()
                if isinstance(item, dict) and item.get("sha256") == manifest_hash]
    if len(datasets) != 1:
        raise ValueError("manifest is not one exact frozen T2 development cohort")
    dataset = datasets[0]
    if len(rows) != protocol["evaluation"][dataset]["questions"]:
        raise ValueError("full frozen cohort required; no row or early prefix may be dropped")
    reference_path = root / "eval" / dataset / "pair" / "run.json"
    reference = json.loads(reference_path.read_text())
    if (reference.get("id") != digest({key: value for key, value in reference.items() if key != "id"})
            or reference.get("protocol") != PRODUCER_PROTOCOL
            or reference.get("manifest_sha256") != manifest_hash or reference.get("ids") != ids
            or reference.get("model") != original or reference.get("videos") != videos):
        raise ValueError("frozen feature reference identity, IDs, media or base model differ")
    index_hash = sha256(args.media_index)
    if (index_hash != reference.get("media_index_sha256")
            or index_hash != sha256(root / "eval-media-index.json")):
        raise ValueError("qualified media index differs from the frozen cache producer")
    source = root / "source" / "src" / "trace_vl" / "core_vlm"
    for name in (*CACHE_CODE, "t2_evaluate.py"):
        if (sha256(source / name) != reference["code"].get(name)
                or code.get(name) != reference["code"].get(name)):
            raise ValueError(f"frozen visual/capping producer source differs: {name}")
    for name in ("steps", "pixels", "timestamp_policy", "split"):
        if reference["config"][name] != getattr(args, name):
            raise ValueError(f"frozen observation configuration differs: {name}")
    observations = {}
    with (reference_path.parent / "predictions.jsonl").open() as handle:
        for line in handle:
            item = json.loads(line)
            qid = item["id"]
            if (qid in observations or item.get("run") != reference["id"]
                    or item["observation"].get("video_sha256") != videos.get(item["video"])):
                raise ValueError("frozen observation prediction identity differs")
            observations[qid] = {"video": item["video"], "observation": item["observation"]}
    if set(observations) != set(ids) or any(observations[row["id"]]["video"] != row["video"] for row in rows):
        raise ValueError("frozen observation coverage differs")
    outer = digest({"capping_policy": PRODUCER_PROTOCOL,
                    "producer": reference["code"]["t2_evaluate.py"], "media_index": index_hash})
    receipt = {"root": str(root), "dataset": dataset,
               "reference_run": reference["id"], "reference_run_sha256": sha256(reference_path),
               "reference_predictions_sha256": sha256(reference_path.parent / "predictions.jsonl"),
               "protocol_sha256": sha256(protocol_path), "producer_protocol": PRODUCER_PROTOCOL,
               "producer_sha256": reference["code"]["t2_evaluate.py"],
               "producer_code": {name: reference["code"][name] for name in CACHE_CODE},
               "media_index_sha256": index_hash, "outer_namespace": outer,
               "cache_root": str(root / "eval-features" / outer),
               "preexisting_entries_only": True,
               "external_entry_provenance": "preserved verbatim when present; not relabeled as frozen decoder output"}
    return reference, observations, receipt, protocol


def check_subject(args, training, checkpoint, frozen_protocol):
    """Only final R/F checkpoints or the explicitly migrated common initializer."""
    config = training["config"]
    prefix = "all" if args.subject == "full" else "recent"
    if (config.get("side_attention", "none") != "none"
            or config.get("temporal", "none") != "none"
            or config.get("preservation_teacher", False)
            or config.get("mode") != "grid" or config.get("pool_grid") != [4, 4]
            or config.get("recent_dense_steps") != 2 or config.get("rank") != 8):
        raise ValueError("native-path subject must be plain grid/recent2 LM LoRA with no side or temporal module")
    for name in ("pixels", "timestamp_policy"):
        if config[name] != getattr(args, name):
            raise ValueError(f"evaluation/training observation differs: {name}")
    common = frozen_protocol["common_initialization"]
    if args.subject == "initial_recent":
        if (Path(args.checkpoint).resolve() != Path(common["checkpoint"]).resolve()
                or checkpoint.get("run") != common["run_id"]
                or checkpoint.get("adapter_sha256") != common["audited_parameter_digest"]
                or checkpoint.get("update") != 128 or config.get("steps") != 16
                or config.get("native_prefix", "all") != "all" or args.steps != 64):
            raise ValueError("initial_recent requires the exact authenticated Plain128/all/32-frame initializer")
        migration = {"read_only": True, "optimizer_loaded": False,
                     "from_observation_steps": 16, "to_maximum_observation_steps": 64,
                     "from_native_prefix": "all", "to_native_prefix": "recent",
                     "additional_training_updates": 0,
                     "note": "The old checkpoint is evaluated on EXACT new capped128 recent-only inputs; not its old32-frame score"}
    else:
        if (config.get("native_prefix", "all") != prefix or config.get("steps") != args.steps
                or config.get("updates") != 256 or checkpoint.get("update") != 256
                or training.get("initial_checkpoint", {}).get("adapter_sha256") != common["audited_parameter_digest"]
                or training.get("initial_checkpoint", {}).get("parent_run") != common["run_id"]):
            raise ValueError("trained subject prefix, final256 or common initialization differs")
        migration = None
    return {"subject": args.subject, "native_prefix": prefix, "interface_migration": migration,
            "added_parameters": 0, "side_readers": False, "carried_lm_state": False}


def validate_loaded_lora(net, checkpoint):
    """Authenticate what PEFT actually loaded; never copy unrelated state silently."""
    if hasattr(net, "side_adapters") or hasattr(net, "temporal"):
        raise ValueError("native-path factory allocated a side reader or temporal module")
    if any(not name.startswith("lm_model.") for name, _ in net.named_parameters()):
        raise ValueError("native-path factory allocated parameters outside the native LM, even if frozen")
    state = torch.load(Path(checkpoint) / "training.pt", map_location="cpu", weights_only=True)
    saved = state["parameters"]
    actual = {name: parameter for name, parameter in net.named_parameters() if parameter.requires_grad}
    if (not saved or actual.keys() != saved.keys()
            or any(not name.startswith("lm_model.") or "lora_" not in name for name in actual)):
        raise ValueError("checkpoint/runtime must have exactly LM LoRA parameters, no inactive allocator parameters")
    for name, parameter in actual.items():
        value = saved[name]
        if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape
                or value.dtype != parameter.dtype or not bool(torch.isfinite(value).all())
                or not torch.equal(parameter.detach().cpu(), value)):
            raise ValueError(f"loaded LoRA checkpoint tensor differs: {name}")
    return {"exact_checkpoint_copy": True, "parameter_tensors": len(actual),
            "lora_parameters": sum(value.numel() for value in actual.values()), "added_parameters": 0}


class FrozenEvaluationSamples(CappedEvaluationSamples):
    """Consume original T2 caches; no missing-entry decode under a borrowed name."""

    def __init__(self, *args, **kwargs):
        self.provenance = {}
        super().__init__(*args, **kwargs)

    def _read_or_decode(self, key):
        if not self._path(key).is_file():
            raise ValueError(f"frozen evaluation cache entry is absent; no relabeled decode: {key}")
        entry, decoded = super()._read_or_decode(key)
        if decoded is not None:
            raise ValueError("frozen evaluation cache unexpectedly requested decoding")
        self.provenance[key] = entry.get("external_decode_producer")
        return entry, decoded


def validate_observation(row, observation, expected):
    if observation != expected[row["id"]]["observation"]:
        raise ValueError("input observation differs from the original T2 cohort")
    frames, times = observation["frame_indices"], [x for pair in observation["frame_times"] for x in pair]
    if (not 4 <= len(frames) <= 128 or len(frames) % 2 or len(times) != len(frames)
            or any(type(value) is not int or value < 0 for value in frames)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in times)
            or not math.isfinite(observation["query_time"])
            or len(set(frames)) != len(frames) or frames != sorted(frames)
            or any(a >= b for a, b in zip(times, times[1:]))
            or times[-1] > observation["query_time"]):
        raise ValueError("observed prefix is not distinct, chronological, capped and causal")


def validate_native_prefix(proof, observation, subject):
    prefix = "all" if subject == "full" else "recent"
    times = [x for pair in observation["frame_times"] for x in pair]
    blocks = len(times) // 2
    visible = times if prefix == "all" else times[-4:]
    if (proof.get("native_prefix") != prefix or proof.get("side_readers") is not False
            or proof.get("carried_lm_state") is not False
            or proof.get("observed_blocks") != blocks or proof.get("frame_times") != times
            or proof.get("lm_prefix_frame_times") != visible
            or proof.get("source_native_input_ids_sha256") != observation.get("input_ids_sha256")
            or type(proof.get("prefix_tokens")) is not int or proof["prefix_tokens"] < 1):
        raise ValueError("native-prefix architecture proof differs from the subject/observations")
    counts = proof["visual_tokens_per_step"]
    if (len(counts) != (blocks if prefix == "all" else 2)
            or any(type(value) is not int or value < 1 for value in counts)
            or sum(counts) != proof["visual_tokens_total"]):
        raise ValueError("native-prefix observed token counts differ")
    if prefix == "recent":
        if (proof.get("historical_visual_tokens") != 0
                or proof.get("prefix_step_indices") != list(range(blocks - 2, blocks))):
            raise ValueError("recent prefix leaked historical visual tokens")
    elif counts[:-2] != [16] * (blocks - 2):
        raise ValueError("all prefix must use fixed4x4 history and the same dense recent2")


def validate_prediction(row, prediction, identity, expected):
    metrics = _validated_prediction(row, prediction, identity["id"])
    if prediction.get("subject") != identity["config"]["subject"]:
        raise ValueError("saved subject differs")
    validate_observation(row, prediction["observation"], expected)
    validate_native_prefix(prediction["architecture"], prediction["observation"], prediction["subject"])
    generation = prediction["generation"]
    if (generation["response"] != prediction["answer"] or generation["token_ids"] != prediction["token_ids"]
            or generation["max_new_tokens"] != identity["config"]["max_new_tokens"]
            or len(prediction["token_ids"]) > generation["max_new_tokens"]):
        raise ValueError("saved raw greedy generation receipt differs")
    return metrics


@torch.no_grad()
def run(args):
    import peft
    import transformers

    if (args.subject not in ("recent", "full", "initial_recent") or args.split != "val"
            or args.steps != 64 or args.shards != 4 or not 0 <= args.shard < args.shards
            or args.max_new_tokens != 8 or args.decode_workers < 1 or args.limit
            or args.expected_count not in (1744, 674) or args.question_limit_per_shard < 0
            or not args.media_index):
        raise ValueError("requires frozen full1744/674 cohorts, four shards, max128 actual frames and raw greedy max8")
    rows = select_records(read_split(Path(args.manifest), args.split), 0)
    if len(rows) != args.expected_count or any("options" not in row for row in rows):
        raise ValueError("complete multiple-choice cohort count differs")
    checkpoint = Path(args.checkpoint)
    training = json.loads((checkpoint.parent / "run.json").read_text())
    training_payload = {key: value for key, value in training.items() if key != "id"}
    if training.get("id") != hashlib.sha256(json.dumps(training_payload, sort_keys=True).encode()).hexdigest():
        raise ValueError("checkpoint training run manifest identity differs")
    original = checkpoint_identity(args.model)
    if training["model"] != original:
        raise ValueError("evaluation base weights differ from checkpoint training")
    checkpoint_receipt = checked_checkpoint(checkpoint, training["id"])
    code = {name: sha256(Path(__file__).parent / name) for name in EXECUTED_CODE}
    media = EvaluationMedia(args.media_index, args.feature_cache)
    videos = {video: media.get(video)["sha256"] for video in sorted({row["video"] for row in rows})}
    reference, observations, producer, frozen_protocol = shared_feature_binding(args, rows, original, code, videos)
    if reference["torch"] != str(torch.__version__) or reference["transformers"] != transformers.__version__:
        raise ValueError("frozen feature cache runtime differs")
    subject = check_subject(args, training, checkpoint_receipt, frozen_protocol)
    config = {key: value for key, value in vars(args).items()
              if key not in ("out", "shard", "device", "report_only", "question_limit_per_shard")}
    identity = {"protocol": PROTOCOL, "config": config, "subject": subject,
                "torch": str(torch.__version__), "transformers": transformers.__version__,
                "peft": peft.__version__, "model": original, "checkpoint": checkpoint_receipt,
                "training_run": training["id"], "manifest_sha256": sha256(args.manifest),
                "ids": [row["id"] for row in rows], "videos": videos, "code": code,
                "model_factory": {"module": "trace_vl.core_vlm.native_recent", "function": "make_native_qa",
                                  "sha256": code["native_recent.py"], "native_prefix": subject["native_prefix"]},
                "media_index_sha256": producer["media_index_sha256"], "feature_cache_producer": producer,
                "generation": "gold-free raw full-vocabulary greedy argmax; NLL scored afterwards",
                "scope": "Reused public development; capped uniform full-prefix observations, fresh LM per question"}
    identity["id"] = digest(identity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ensure_run_manifest(out / "run.json", identity)
    units = out / "questions"
    units.mkdir(exist_ok=True)

    def question_path(row):
        return units / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")

    if args.report_only:
        missing = [row["id"] for row in rows if not question_path(row).is_file()]
        if missing:
            raise ValueError(f"incomplete evaluation: {len(missing)} questions missing; examples {missing[:3]}")
        predictions = [json.loads(question_path(row).read_text()) for row in rows]
        for row, prediction in zip(rows, predictions, strict=True):
            validate_prediction(row, prediction, identity, observations)
        report = {**summarize(rows, predictions, identity["id"]), "subject": args.subject,
                  "native_prefix": subject["native_prefix"], "carried_lm_state": False,
                  "added_parameters": 0, "feature_cache_producer": producer}
        atomic_text(out / "predictions.jsonl", "".join(json.dumps(item, allow_nan=False) + "\n" for item in predictions))
        atomic_text(out / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, allow_nan=False), flush=True)
        return report

    with (out / f".shard-{args.shard}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for row in rows[args.shard::args.shards]:
            path = question_path(row)
            if path.is_file():
                validate_prediction(row, json.loads(path.read_text()), identity, observations)
            else:
                pending.append(row)
        if args.question_limit_per_shard:
            pending = pending[:args.question_limit_per_shard]
        if not pending:
            return {"shard": args.shard, "pending": 0}
        torch.manual_seed(7)
        bb = Backbone(BackboneConfig(name=args.model, dtype="bfloat16", local_files_only=True),
                      StreamConfig(pixels_per_frame=args.pixels), device=args.device)
        bb.add_lora(training["config"]["rank"], 2 * training["config"]["rank"], dropout=0.,
                    adapter=str(checkpoint / "adapter"))
        net = make_native_qa(bb, native_prefix=subject["native_prefix"], mode="grid", pool_grid=(4, 4),
                             recent_dense_steps=2, answer_end_token_id=bb.tokenizer.eos_token_id)
        try:
            loaded = validate_loaded_lora(net, checkpoint)
            net.eval()
            net.requires_grad_(False)
            inputs = [model_record(row) for row in rows]
            by_id = {row["id"]: row for row in inputs}
            cache_args = argparse.Namespace(**vars(args))
            cache_args.feature_cache = producer["cache_root"]
            samples = FrozenEvaluationSamples(bb, cache_args, inputs, reference, media)
            for number, row in enumerate(pending):
                began = time.monotonic()
                hits, writes = samples.hits, samples.writes
                steps, record = samples.batch([by_id[row["id"]]])[0]
                observation = record["native_layout"].audit
                validate_observation(row, observation, observations)
                embeds, _, _, _, proof = net.prefix(steps, record)
                proof = {**proof, "prefix_tokens": embeds.shape[1]}
                del embeds
                validate_native_prefix(proof, observation, args.subject)
                prepared = time.monotonic()
                generated, first_logits = net.generate_native(steps, record, max_new_tokens=8,
                    eos_ids=bb.tokenizer.eos_token_id, return_first_logits=True)
                if bb.device.type == "cuda":
                    torch.cuda.synchronize(bb.device)
                finished = time.monotonic()
                letters = [bb.ids(chr(65 + index)) for index in range(len(row["options"]))]
                if any(len(value) != 1 for value in letters):
                    raise ValueError("option-normalized NLL requires single-token option letters")
                scores = option_scores(first_logits, [value[0] for value in letters], row["answer"])
                prediction = {"run": identity["id"], "subject": args.subject, "id": row["id"],
                    "video": row["video"], "source_group": row.get("source_group", row["video"]),
                    "task": row.get("task"), "answer": generated["response"], "token_ids": generated["token_ids"],
                    "generation": generated, **scores, **score_answer(generated["response"], row),
                    "observation": observation, "architecture": proof, "loaded_lora": loaded,
                    "vision_cache_external_producer": samples.provenance[samples.key_by_id[row["id"]]],
                    "timing": {"sample_preparation_seconds": prepared - began,
                               "generation_seconds": finished - prepared, "total_seconds": finished - began,
                               "vision_cache_hit": samples.hits - hits, "vision_cache_write": samples.writes - writes}}
                validate_prediction(row, prediction, identity, observations)
                atomic_text(question_path(row), json.dumps(prediction, allow_nan=False) + "\n")
                print(json.dumps({"subject": args.subject, "shard": args.shard,
                    "completed_this_invocation": number + 1, "id": row["id"],
                    "actual_frames": 2 * len(steps), "seconds": finished - began}), flush=True)
        finally:
            net.close()
    return {"shard": args.shard, "completed_this_invocation": len(pending)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, choices=("recent", "full", "initial_recent"))
    for name in ("model", "checkpoint", "manifest", "out", "feature-cache", "media-index", "shared-eval-root"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--pixels", type=int, default=65536)
    parser.add_argument("--timestamp-policy", choices=("strict", "native-index-fps"), default="native-index-fps")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--decode-workers", type=int, default=2)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--question-limit-per-shard", type=int, default=0,
                        help="engineering stop after this many pending rows; never changes cohort identity or permits partial reports")
    parser.add_argument("--native-check", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
