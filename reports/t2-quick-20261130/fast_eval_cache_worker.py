"""Externally proven, early-stop OVO decoder; never edits the frozen release.

Run only on the model host. The caller supplies an independent canonical-cache
RGB parity receipt and owns the worker/GPU/time-limit lifecycle. No QA scoring
or answer generation occurs here. New entries disclose this external producer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

DECODER_THREADS = 8


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def decode_uniform_early_stop(row, metadata, media_hash, *, steps, pixels, timeout=180):
    """Identical selected frames with an early stop and parallel codec decoding."""
    import numpy as np
    from trace_vl.core_vlm.data import presentation_frames
    from trace_vl.v3.backbone import frame_size

    if type(steps) is not int or steps < 1 or type(pixels) is not int or pixels < 1024:
        raise ValueError("positive steps and at least 1024 pixels required")
    video = Path(row["video"])
    frames, stream = metadata["frames"], metadata["streams"][0]
    pts, keep = presentation_frames(frames, drop_bad_pts=False)
    origin = float(pts[0])
    times = pts - origin
    observation = row.get("observation", {})
    start = float(observation.get("start", 0.))
    end = observation.get("end", "video_end")
    end = float(times[np.flatnonzero(keep)[-1]]) if end == "video_end" else float(end)
    query = row.get("query_time")
    if query is None:
        if row.get("protocol") != "offline":
            raise ValueError("online examples require query_time")
        query = end
    query = float(query)
    if not all(math.isfinite(x) for x in (start, end, query)) or not 0 <= start <= end or query < start:
        raise ValueError("invalid observation/query bounds")
    indices = np.flatnonzero(keep & (times >= start) & (times <= min(end, query)))
    if len(indices) < 2 * steps:
        raise ValueError(f"need {2 * steps} distinct causal frames, found {len(indices)}")
    chosen = indices[np.linspace(0, len(indices) - 1, 2 * steps).round().astype(int)]
    height, width = frame_size(stream["height"], stream["width"], pixels, 32)
    expression = "+".join(f"eq(n\\,{int(i)})" for i in chosen)
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", str(DECODER_THREADS),
         "-noautorotate", "-i", str(video), "-map", "0:v:0", "-vf",
         f"select={expression},scale={width}:{height}", "-vsync", "0",
         "-frames:v", str(len(chosen)), "-filter_threads", "1", "-threads", "1",
         "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        check=True, capture_output=True, timeout=timeout)
    if len(decoded.stdout) != len(chosen) * height * width * 3:
        raise ValueError("fast decoder returned a different selected byte count")
    images = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(-1, 2, height, width, 3).copy()
    actual = times[chosen].reshape(-1, 2)
    resolved = {**row, "query_time": query}
    try:
        source_fps = float(Fraction(stream.get("avg_frame_rate", "0/1")))
    except (ValueError, ZeroDivisionError):
        source_fps = 0.
    audit = {"video_sha256": media_hash, "pts_origin": origin,
             "frame_indices": chosen.tolist(), "frame_times": actual.tolist(),
             "frame_hw": [height, width], "query_time": query,
             "source_fps": source_fps, "source_frame_count": len(pts),
             "decoded_rgb_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
             "sampling": "uniform-frame-index-within-observation-v1"}
    return images, actual, resolved, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--shards", required=True, type=int)
    parser.add_argument("--gate", required=True)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        raise ValueError("invalid observation shard")
    root, out, gate = Path(args.root).resolve(), Path(args.out).resolve(), Path(args.gate).resolve()
    source = root / "source" / "src"
    sys.path.insert(0, str(source))

    import torch
    import transformers
    from trace_vl.core_vlm.control import select_records
    from trace_vl.core_vlm.data import read_split
    from trace_vl.core_vlm.prepare import digest
    from trace_vl.core_vlm.t2_evaluate import CappedEvaluationSamples, EvaluationMedia, capped_blocks
    from trace_vl.v3.backbone import Backbone
    from trace_vl.v3.config import BackboneConfig, StreamConfig
    from trace_vl.v3.run_io import atomic_text

    gate_hash = file_sha(gate)
    script_hash = file_sha(__file__)
    index_path = root / "eval-media-index.json"
    index_hash = file_sha(index_path)

    def require_gate():
        value = json.loads(gate.read_text())
        if (file_sha(gate) != gate_hash or value.get("passed") is not True
                or value.get("external_worker_sha256") != script_hash
                or value.get("media_index_sha256") != index_hash):
            raise ValueError("independent canonical-cache RGB parity gate is absent, changed or failed")

    require_gate()
    cfg = json.loads((root / "protocol.json").read_text())
    training = json.loads((root / "train/pair/run.json").read_text())
    package = source / "trace_vl/core_vlm"
    code = {name: file_sha(package / name) for name in
            ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py")}
    if any(training["code"].get(name) != value for name, value in code.items()):
        raise ValueError("frozen visual producer differs from the training release")
    frozen_producer = file_sha(package / "t2_evaluate.py")
    index_path = root / "eval-media-index.json"
    index_hash = file_sha(index_path)
    script_hash = file_sha(__file__)
    provenance = {"kind": "external-uniform-decoder-early-stop-threads-v2",
                  "script_sha256": script_hash, "script": str(Path(__file__).resolve()),
                  "frozen_source_sha256": {**code, "t2_evaluate.py": frozen_producer},
                  "gate": str(gate), "gate_sha256": gate_hash,
                  "change": "same selected frames; stop after selection; codec threads8; filter/output threads1",
                  "codec_threads": DECODER_THREADS,
                  "frozen_decode_observation_executed": False}

    class FastSamples(CappedEvaluationSamples):
        def _decode(self, row):
            item = self.media.get(row["video"])
            blocks, available = capped_blocks(row, item["metadata"], self.args.steps)
            images, times, record, audit = decode_uniform_early_stop(
                row, item["metadata"], item["sha256"], steps=blocks, pixels=self.args.pixels)
            if len(images) != blocks or len(set(audit["frame_indices"])) != 2 * blocks:
                raise ValueError("early-stop decoding changed the distinct causal frame count")
            audit = {**audit, "t2_maximum_frames": 2 * self.args.steps,
                     "t2_actual_frames": 2 * blocks, "t2_available_causal_frames": available,
                     "t2_warmup_capped": blocks < self.args.steps}
            return images, times, record, audit

        def _publish(self, key, entry):
            require_gate()
            if self._path(key).exists():
                raise FileExistsError("refusing to overwrite an existing canonical cache entry")
            super()._publish(key, {**entry, "external_decode_producer": provenance})

    manifest = Path(cfg["evaluation"]["ovo"]["manifest"])
    manifest_hash = file_sha(manifest)
    if manifest_hash != cfg["evaluation"]["ovo"]["sha256"]:
        raise ValueError("frozen OVO manifest hash differs")
    rows = select_records(read_split(manifest, "val"), 0)
    if len(rows) != cfg["evaluation"]["ovo"]["questions"]:
        raise ValueError("frozen complete OVO question count differs")
    inputs = [{**row, "answer": 0} for row in rows]
    media = EvaluationMedia(index_path, root / "eval-features")
    sample_args = argparse.Namespace(steps=64, pixels=65536, timestamp_policy="native-index-fps",
        decode_workers=2, native_check=False, feature_cache=str(root / "eval-features" / digest({
            "capping_policy": "t2-capped-uniform-prefix-eval-v1", "producer": frozen_producer,
            "media_index": index_hash})))
    run = {"config": vars(sample_args), "manifest_sha256": manifest_hash,
           "ids": [row["id"] for row in rows],
           "videos": {video: media.get(video)["sha256"] for video in sorted({r["video"] for r in rows})},
           "model": training["model"], "torch": str(torch.__version__),
           "transformers": transformers.__version__, "code": code}
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.manual_seed(7)
    bb = Backbone(BackboneConfig(name=cfg["model"], dtype="bfloat16", local_files_only=True),
                  StreamConfig(pixels_per_frame=sample_args.pixels), device="cuda:0")
    bb.model.eval()
    bb.model.requires_grad_(False)
    samples = FastSamples(bb, sample_args, inputs, run, media)
    representatives = {samples.key_by_id[row["id"]]: row for row in inputs}
    assigned = [key for number, key in enumerate(sorted(representatives))
                if number % args.shards == args.shard]
    progress = {"shard": args.shard, "shards": args.shards, "dataset": "ovo",
                "assigned_observations": len(assigned), "processed_observations": 0,
                "cache_root": str(samples.root), "writes": 0, "hits": 0,
                "source_sha256": script_hash, "gate_sha256": gate_hash,
                "frozen_eval_sha256": frozen_producer, "model_identity_sha256": digest(training["model"]),
                "answers_generated": False, "outcome_scoring": False, "complete": False}

    def record_progress():
        progress.update(writes=samples.writes, hits=samples.hits,
                        seconds=time.monotonic() - started)
        atomic_text(out / f"worker-{args.shard}-progress.json", json.dumps(progress, allow_nan=False) + "\n")
        print(json.dumps(progress, allow_nan=False), flush=True)

    record_progress()
    try:
        with torch.inference_mode():
            for key in assigned:
                samples.batch([representatives[key]])
                progress["processed_observations"] += 1
                record_progress()
        progress["complete"] = True
        record_progress()
        atomic_text(out / f"worker-{args.shard}-complete.json", json.dumps(progress, allow_nan=False) + "\n")
    except BaseException as error:
        progress["error"] = repr(error)
        record_progress()
        raise


if __name__ == "__main__":
    main()
