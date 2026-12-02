"""Resume-safe, sharded T2 development evaluation on capped causal prefixes.

One process owns one GPU and one deterministic question shard. All arms share
frozen observations, while checkpoint-specific predictions have separate roots.
This is an internal sampled-prefix protocol, not an official benchmark adapter.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from trace_vl.v3.backbone import Backbone
from trace_vl.v3.config import BackboneConfig, StreamConfig
from trace_vl.v3.run_io import atomic_text, ensure_run_manifest

from .control import checkpoint_identity, score_answer, select_records
from .data import decode_observation, presentation_frames, probe_video, read_split, sha256
from .feature_cache import SharedVisionSamples
from .prepare import digest
from .t2_native import T2NativeVideoQALoss
from .train import checked_checkpoint


class EvaluationMedia:
    """Read a qualified media index, or probe each video once under a CPU lock."""

    def __init__(self, index_path, cache_root):
        self.root = Path(cache_root) / "media"
        self.root.mkdir(parents=True, exist_ok=True)
        payload = json.loads(Path(index_path).read_text()) if index_path else {}
        self.index = payload.get("videos", payload)
        if not isinstance(self.index, dict):
            raise ValueError("media index must map video paths to metadata and sha256")
        self.required = bool(index_path)
        self.loaded = {}

    def get(self, video):
        video = str(Path(video).resolve())
        if video in self.loaded:
            return self.loaded[video]
        stat = Path(video).stat()
        if self.required:
            if video not in self.index:
                raise ValueError(f"qualified media index is missing {video}")
            item = self.index[video]
        else:
            key = digest([video, stat.st_size, stat.st_mtime_ns])
            path = self.root / (key + ".json")
            with (self.root / (key + ".lock")).open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                if path.is_file():
                    item = json.loads(path.read_text())
                else:
                    item = {"metadata": probe_video(video, 180), "sha256": sha256(video),
                            "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
                    atomic_text(path, json.dumps(item, allow_nan=False) + "\n")
        if (not isinstance(item, dict) or not isinstance(item.get("metadata"), dict)
                or not isinstance(item.get("sha256"), str) or len(item["sha256"]) != 64
                or "frames" not in item["metadata"] or "streams" not in item["metadata"]):
            raise ValueError(f"invalid qualified media entry: {video}")
        if (("bytes" in item and item["bytes"] != stat.st_size)
                or ("mtime_ns" in item and item["mtime_ns"] != stat.st_mtime_ns)):
            raise ValueError(f"media changed since qualification: {video}")
        self.loaded[video] = item
        return item


def capped_blocks(row, metadata, maximum):
    """Count actual eligible PTS before choosing an even, nonrepeated prefix."""
    pts, keep = presentation_frames(metadata["frames"], drop_bad_pts=False)
    times = pts - pts[0]
    observation = row.get("observation", {})
    start = float(observation.get("start", 0.))
    end = observation.get("end", "video_end")
    end = float(times[np.flatnonzero(keep)[-1]]) if end == "video_end" else float(end)
    query = row.get("query_time")
    if query is None:
        if row.get("protocol") != "offline":
            raise ValueError("online evaluation requires the original query time")
        query = end
    query = float(query)
    if (not all(math.isfinite(x) for x in (start, end, query))
            or not 0 <= start <= end or query < start):
        raise ValueError("invalid evaluation observation bounds")
    count = int((keep & (times >= start) & (times <= min(end, query))).sum())
    blocks = min(maximum, count // 2)
    if blocks < 2:
        raise ValueError("T2 requires at least two completed causal visual blocks; no row was dropped")
    return blocks, count


class CappedEvaluationSamples(SharedVisionSamples):
    def __init__(self, backbone, args, rows, run, media):
        self.media = media
        super().__init__(backbone, args, rows, run)

    def _decode(self, row):
        item = self.media.get(row["video"])
        blocks, available = capped_blocks(row, item["metadata"], self.args.steps)
        images, times, record, audit = decode_observation(
            row, steps=blocks, pixels=self.args.pixels,
            media=(Path(row["video"]), item["metadata"], item["sha256"]))
        if len(images) != blocks or len(set(audit["frame_indices"])) != 2 * blocks:
            raise ValueError("capped decoding changed its actual distinct frame count")
        audit = {**audit, "t2_maximum_frames": 2 * self.args.steps,
                 "t2_actual_frames": 2 * blocks, "t2_available_causal_frames": available,
                 "t2_warmup_capped": blocks < self.args.steps}
        return images, times, record, audit

    def batch(self, rows):
        # A source's many questions can fall on different GPU shards. Hold a
        # per-observation lock through publication to encode its frozen vision once.
        result = []
        for row in rows:
            key = self.key_by_id[row["id"]]
            lock = self._path(key).with_suffix(".lock")
            lock.parent.mkdir(parents=True, exist_ok=True)
            with lock.open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                entry, decoded = self._read_or_decode(key)
                new = entry is None
                if new:
                    entry = self._make_entry(key, decoded)
                if self.check_pending:
                    self._verify(row, entry, decoded)
                if new:
                    self._publish(key, entry)
                    self.writes += 1
                else:
                    self.hits += 1
            result.append(self._sample(row, entry))
        return result


def load_side_parameters(net, checkpoint):
    """Require an exact side-adapter key/shape/dtype match to training.pt."""
    state = torch.load(Path(checkpoint) / "training.pt", map_location="cpu", weights_only=True)
    prefix = "side_adapters."
    saved = {name[len(prefix):]: value for name, value in state["parameters"].items()
             if name.startswith(prefix)}
    expected = net.side_adapters.state_dict()
    if not saved or saved.keys() != expected.keys():
        raise ValueError("checkpoint side-adapter parameter names differ")
    for name, value in saved.items():
        target = expected[name]
        if (not isinstance(value, torch.Tensor) or value.shape != target.shape
                or value.dtype != target.dtype or not bool(torch.isfinite(value).all())):
            raise ValueError(f"checkpoint side-adapter tensor differs: {name}")
    net.side_adapters.load_state_dict(saved, strict=True)
    if any(not torch.equal(value.detach().cpu(), saved[name])
           for name, value in net.side_adapters.state_dict().items()):
        raise ValueError("side-adapter checkpoint copy was not exact")


def option_scores(first_logits, token_ids, gold):
    """Compute gold NLL only after answer-independent model scoring is complete."""
    if (first_logits.ndim != 1 or not bool(torch.isfinite(first_logits).all())
            or type(gold) is not int or not 0 <= gold < len(token_ids)
            or len(set(token_ids)) != len(token_ids)):
        raise ValueError("finite full-vocabulary logits and valid distinct option IDs required")
    values = first_logits[token_ids].float()
    log_probs = values.log_softmax(-1)
    return {"choice": int(values.argmax()), "option_token_ids": list(token_ids),
            "option_logits": values.cpu().tolist(), "option_log_probs": log_probs.cpu().tolist(),
            "gold_option_nll": float(-log_probs[gold]),
            "first_vocab_argmax": int(first_logits.argmax())}


def _validated_prediction(row, result, run_id):
    if result.get("run") != run_id or result.get("id") != row["id"] or result.get("video") != row["video"]:
        raise ValueError("saved prediction identity differs")
    values = result.get("option_logits")
    if (not isinstance(values, list) or len(values) != len(row["options"])
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
        raise ValueError("saved prediction has invalid option logits")
    maximum = max(values)
    nll = math.log(math.fsum(math.exp(x - maximum) for x in values)) + maximum - values[row["answer"]]
    choice = max(range(len(values)), key=values.__getitem__)
    if (result.get("choice") != choice or not math.isclose(
            result.get("gold_option_nll", float("nan")), nll, rel_tol=1e-6, abs_tol=1e-6)):
        raise ValueError("saved option score does not reproduce from logits")
    score = score_answer(result["answer"], row)
    return {"strict_correct": int(score["correct"]), "choice_correct": int(choice == row["answer"]),
            "format_valid": int(score["parsed"] is not None), "gold_option_nll": nll}


def summarize(rows, predictions, run_id):
    if len(predictions) != len(rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("evaluation coverage differs")
    found = {p["id"]: p for p in predictions}
    if len(found) != len(predictions) or set(found) != {r["id"] for r in rows}:
        raise ValueError("evaluation IDs differ")
    by_task, totals, frames, spans = {}, [], {}, []
    for row in rows:
        result = found[row["id"]]
        metrics = _validated_prediction(row, result, run_id)
        totals.append(metrics)
        by_task.setdefault(row.get("task", "unspecified"), []).append(metrics)
        observation = result["observation"]
        count = len(observation["frame_indices"])
        frames[str(count)] = frames.get(str(count), 0) + 1
        times = np.array(observation["frame_times"]).reshape(-1)
        spans.append(float(times[-1] - times[0]))

    def aggregate(items):
        n = len(items)
        return {"n": n, "strict_accuracy": sum(x["strict_correct"] for x in items) / n,
                "option_accuracy": sum(x["choice_correct"] for x in items) / n,
                "format_valid_fraction": sum(x["format_valid"] for x in items) / n,
                "gold_option_nll": statistics.mean(x["gold_option_nll"] for x in items)}

    from .score_ovo import BACKWARD, REALTIME
    tasks = {name: aggregate(items) for name, items in sorted(by_task.items())}
    macros = {}
    for name, group in (("backward", BACKWARD), ("realtime", REALTIME)):
        available = [tasks[task] for task in group if task in tasks]
        if available:
            macros[name] = {key: statistics.mean(item[key] for item in available)
                            for key in ("strict_accuracy", "option_accuracy", "gold_option_nll")}
    return {"completed": True, "run": run_id, **aggregate(totals),
            "source_videos": len({r.get("source_group", r["video"]) for r in rows}),
            "by_task": tasks, "ovo_available_category_macros": macros,
            "actual_frame_count_histogram": frames,
            "observed_span_seconds": {"min": min(spans), "median": statistics.median(spans), "max": max(spans)},
            "sample_preparation_seconds_sum": sum(p["timing"]["sample_preparation_seconds"] for p in predictions),
            "generation_seconds_sum": sum(p["timing"]["generation_seconds"] for p in predictions),
            "scope": "Reused development cohort, internal capped uniform-prefix native protocol; not official scores"}


@torch.no_grad()
def run(args):
    import peft
    import transformers

    if (not 0 <= args.shard < args.shards or not 2 <= args.steps <= 64
            or args.max_new_tokens < 1 or args.decode_workers < 1 or args.split == "train"):
        raise ValueError("invalid shard, observation, generation or held-out split configuration")
    rows = select_records(read_split(Path(args.manifest), args.split), args.limit)
    if any("options" not in row for row in rows):
        raise ValueError("T2 development evaluator requires multiple-choice questions")
    if args.expected_count and len(rows) != args.expected_count:
        raise ValueError("complete frozen cohort count differs")
    checkpoint = Path(args.checkpoint)
    training = json.loads((checkpoint.parent / "run.json").read_text())
    config = training["config"]
    if config.get("side_attention") not in ("unary", "marginal", "pair"):
        raise ValueError("checkpoint is not a T2 side-attention model")
    for key in ("steps", "pixels", "timestamp_policy"):
        if config[key] != getattr(args, key):
            raise ValueError(f"evaluation observation differs from training: {key}")
    original = checkpoint_identity(args.model)
    if training["model"] != original:
        raise ValueError("evaluation base weights differ from training")
    receipt = checked_checkpoint(checkpoint, training["id"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    media = EvaluationMedia(args.media_index, args.feature_cache)
    videos = {video: media.get(video)["sha256"] for video in sorted({r["video"] for r in rows})}
    code_names = ("t2_evaluate.py", "t2_native.py", "temporal_relation.py", "native.py", "data.py",
                  "qa.py", "feature_cache.py", "control.py", "train.py", "../v3/backbone.py",
                  "../v3/positions.py", "native_generate.py")
    code = {name: sha256(Path(__file__).parent / name) for name in code_names}
    configuration = {key: value for key, value in vars(args).items()
                     if key not in ("out", "shard", "device", "report_only")}
    identity = {"protocol": "t2-capped-uniform-prefix-eval-v1", "config": configuration,
                "torch": str(torch.__version__), "transformers": transformers.__version__, "peft": peft.__version__,
                "model": original, "checkpoint": receipt, "training_run": training["id"],
                "manifest_sha256": sha256(args.manifest), "ids": [r["id"] for r in rows],
                "videos": videos, "code": code,
                "media_index_sha256": sha256(args.media_index) if args.media_index else None}
    identity["id"] = digest(identity)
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
        report = summarize(rows, predictions, identity["id"])
        atomic_text(out / "predictions.jsonl", "".join(json.dumps(p, allow_nan=False) + "\n" for p in predictions))
        atomic_text(out / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, allow_nan=False), flush=True)
        return report

    with (out / f".shard-{args.shard}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for row in rows[args.shard::args.shards]:
            path = question_path(row)
            if path.is_file():
                _validated_prediction(row, json.loads(path.read_text()), identity["id"])
            else:
                pending.append(row)
        if not pending:
            return {"shard": args.shard, "pending": 0}
        torch.manual_seed(7)
        bb = Backbone(BackboneConfig(name=args.model, dtype="bfloat16", local_files_only=True),
                      StreamConfig(pixels_per_frame=args.pixels), device=args.device)
        bb.add_lora(config["rank"], 2 * config["rank"], dropout=0., adapter=str(checkpoint / "adapter"))
        net = T2NativeVideoQALoss(bb, side_mode=config["side_attention"], width=config["side_width"],
            history_blocks=config["history_blocks"], recent_dense_steps=config.get("recent_dense_steps", 2),
            pool_grid=tuple(config["pool_grid"]), writer_seed=config["seed"],
            answer_end_token_id=bb.tokenizer.eos_token_id)
        try:
            load_side_parameters(net, checkpoint)
            net.eval()
            net.requires_grad_(False)
            # Labels are absent from the model-facing records; the dummy answer
            # only satisfies shared prompt validation and is never embedded.
            inputs = [{**row, "answer": 0} for row in rows]
            by_id = {row["id"]: row for row in inputs}
            cache_args = argparse.Namespace(**vars(args))
            cache_args.feature_cache = str(Path(args.feature_cache) / digest({
                "capping_policy": identity["protocol"], "producer": code["t2_evaluate.py"],
                "media_index": identity["media_index_sha256"]}))
            samples = CappedEvaluationSamples(bb, cache_args, inputs, identity, media)
            for index, row in enumerate(pending):
                began = time.monotonic()
                hits, writes = samples.hits, samples.writes
                steps, record = samples.batch([by_id[row["id"]]])[0]
                prepared = time.monotonic()
                proof = net.prefix(steps, record)[4]
                generated, first_logits = net.generate_native(steps, record,
                    max_new_tokens=args.max_new_tokens, eos_ids=bb.tokenizer.eos_token_id,
                    return_first_logits=True)
                torch.cuda.synchronize(bb.device)
                finished = time.monotonic()
                letters = [bb.ids(chr(65 + i)) for i in range(len(row["options"]))]
                if any(len(value) != 1 for value in letters):
                    raise ValueError("option-normalized first-token NLL requires single-token letters")
                scores = option_scores(first_logits, [value[0] for value in letters], row["answer"])
                prediction = {"run": identity["id"], "id": row["id"], "video": row["video"],
                    "source_group": row.get("source_group", row["video"]), "task": row.get("task"),
                    "answer": generated["response"], "token_ids": generated["token_ids"],
                    "generation": generated, **scores, **score_answer(generated["response"], row),
                    "observation": record["native_layout"].audit, "architecture": proof,
                    "timing": {"sample_preparation_seconds": prepared - began,
                               "generation_seconds": finished - prepared,
                               "total_seconds": finished - began,
                               "vision_cache_hit": samples.hits - hits,
                               "vision_cache_write": samples.writes - writes}}
                atomic_text(question_path(row), json.dumps(prediction, allow_nan=False) + "\n")
                print(json.dumps({"shard": args.shard, "completed_this_invocation": index + 1,
                    "id": row["id"], "actual_frames": 2 * len(steps), "seconds": finished - began}), flush=True)
        finally:
            net.close()
    return {"shard": args.shard, "completed_this_invocation": len(pending)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument("--media-index")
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
    parser.add_argument("--expected-count", type=int, default=0)
    parser.add_argument("--native-check", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
