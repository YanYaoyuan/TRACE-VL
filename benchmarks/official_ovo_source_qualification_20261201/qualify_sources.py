"""CPU-only pinned OVO source census. PRIVATE media evidence stays on A100.

This does not render clips, import a model, score answers, or admit an official
runner. Every released decision is retained, including held/empty prefixes.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

SCHEMA = "ovo-source-qualification-v1"
ANNOTATION_SHA = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
PROTOCOL_SHA = "3a5d0d6a3ec3a74a054873a3983bb94531fe2bc726e7ea27735cc43d1bae266f"
INVENTORY_SHA = "bf4ab6374fae4a74fbd12db712020381e56a262beca038fa173c674fa2d94b64"
EXPECTED = {"parents": 1640, "sources": 644, "mc_decisions": 1468,
            "far_parents": 172, "far_decisions": 1567, "decisions": 3035}
POLICY = {"schema": SCHEMA, "minimum_actual_frames": 4,
          "prefix_end": "min(ceil(annotation_time), measured_video_stream_duration)",
          "pts_clock": "best_effort_timestamp_integer_times_stream_time_base_minus_first_frame",
          "eligibility": "0 <= normalized_source_pts < prefix_end",
          "duration_scope": "source stream; MoviePy container-duration equivalence unqualified",
          "clip_scope": "source feasibility only; future re-encoded clip must be qualified separately",
          "no_source_or_decision_exclusion": True, "no_model_or_gpu": True}


class Hold(RuntimeError):
    """An intentionally sanitized reason; details belong only in private logs."""


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def stat_key(path):
    item = Path(path).stat()
    if not Path(path).is_file():
        raise Hold("not_regular_file")
    return {"device": item.st_dev, "inode": item.st_ino, "bytes": item.st_size,
            "mtime_ns": item.st_mtime_ns, "ctime_ns": item.st_ctime_ns}


def sha(path, deadline=None):
    before = stat_key(path)
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            if deadline is not None and time.monotonic() >= deadline:
                raise Hold("wall_budget_exceeded")
            value.update(chunk)
    if stat_key(path) != before:
        raise Hold("changed_during_hash")
    return value.hexdigest()


def write_new(path, value):
    """Atomically create a complete immutable JSON file without replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".new-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # fails if evidence already exists
    finally:
        Path(temporary).unlink(missing_ok=True)


def immutable_equal(path, value):
    if Path(path).exists():
        if Path(path).read_bytes() != canonical(value):
            raise Hold("existing_evidence_binding_differs")
    else:
        write_new(path, value)


def number(value, reason="invalid_numeric_metadata"):
    if value is None or isinstance(value, bool):
        raise Hold(reason)
    try:
        result = Fraction(str(value))
        if not math.isfinite(float(result)):
            raise ValueError
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
        raise Hold(reason) from error
    return result


def parse_probe(metadata):
    streams, frames = metadata.get("streams"), metadata.get("frames")
    if not isinstance(streams, list) or len(streams) != 1 or not isinstance(frames, list) or not frames:
        raise Hold("missing_video_stream_or_frames")
    stream = streams[0]
    base = number(stream.get("time_base"), "missing_time_base")
    if base <= 0 or base.denominator > 1_000_000_000:
        raise Hold("unsupported_time_base")
    if (type(stream.get("width")) is not int or stream["width"] <= 0
            or type(stream.get("height")) is not int or stream["height"] <= 0):
        raise Hold("invalid_video_geometry")
    points = []
    for frame in frames:
        tick = frame.get("best_effort_timestamp")
        if type(tick) is not int:
            raise Hold("missing_integer_frame_pts")
        points.append(Fraction(tick) * base)
    if any(left >= right for left, right in zip(points, points[1:])):
        raise Hold("nonincreasing_frame_pts")
    duration_ticks = stream.get("duration_ts")
    if type(duration_ticks) is int:
        duration = Fraction(duration_ticks) * base
    else:
        duration = number(stream.get("duration"), "missing_video_duration")
    normalized = [point - points[0] for point in points]
    if duration <= 0 or normalized[-1] >= duration:
        raise Hold("video_duration_does_not_bound_pts")
    container = metadata.get("format", {}).get("duration")
    container_duration = None if container is None else number(container, "invalid_container_duration")
    return {"time_base": str(base), "pts_origin": str(points[0]),
            "duration": str(duration), "container_duration": str(container_duration) if container_duration else None,
            "width": stream["width"], "height": stream["height"],
            "frame_count": len(points), "normalized_pts": [str(point) for point in normalized]}


def prefix_record(annotation_time, source):
    """Half-open source-prefix estimate, never a re-encoded clip admission."""
    duration = number(source["duration"])
    target = number(annotation_time)
    if target < 0:
        raise Hold("negative_annotation_time")
    requested = math.ceil(target)
    end = min(Fraction(requested), duration)
    points = [number(value) for value in source["normalized_pts"]]
    count = bisect_left(points, end)
    # A second clock is explicit; this is diagnostic and is NOT the official ceil policy.
    strict_count = sum(point <= target for point in points)
    chosen = min(128, (count // 2) * 2)
    return {"annotation_time": str(target), "requested_ceil_seconds": requested,
            "source_video_clamped_end": str(end), "end_exclusive": True,
            "estimated_source_eligible_frames": count, "strict_annotation_pts_le_count": strict_count,
            "native_sample_frames_if_pts_preserved": chosen,
            "minimum_actual_frames": 4, "source_prefix_status": "feasible" if count >= 4 else "held_under4",
            "empty_prefix": count == 0, "duration_clamped": Fraction(requested) > duration,
            "clip_qualified": False}


def tool_identity(name):
    located = shutil.which(name)
    if not located:
        raise Hold("missing_" + name)
    executable = Path(located).resolve()
    process = subprocess.run([str(executable), "-version"], capture_output=True,
                             timeout=20, stdin=subprocess.DEVNULL, check=False)
    if process.returncode:
        raise Hold(name + "_version_failed")
    return {"path": str(executable), "binary_sha256": sha(executable),
            "version_stdout_sha256": hashlib.sha256(process.stdout).hexdigest(),
            "version_stdout": process.stdout.decode("utf-8", errors="replace")}


def command_run(command, folder, label, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise Hold("wall_budget_exceeded")
    write_new(folder / (label + ".private.command.json"), command)
    with (folder / (label + ".private.stdout")).open("xb") as out, (folder / (label + ".private.stderr")).open("xb") as err:
        try:
            process = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                     timeout=remaining, check=False)
        except subprocess.TimeoutExpired as error:
            raise Hold(label + "_timeout") from error
    if process.returncode:
        raise Hold(label + "_failed")
    # At loglevel error an emitted decoder error also holds, even on exit zero.
    if (folder / (label + ".private.stderr")).stat().st_size:
        raise Hold(label + "_error_output")
    return folder / (label + ".private.stdout")


def seal(folder):
    listing = {file.name: sha(file) for file in sorted(folder.iterdir()) if file.is_file()}
    write_new(folder / "complete.private.json", {"complete": True, "artifacts": listing})


def verify_unit(folder, binding):
    marker = json.loads((folder / "complete.private.json").read_bytes())
    if marker.get("complete") is not True or not marker.get("artifacts"):
        raise Hold("incomplete_existing_unit")
    for name, expected in marker["artifacts"].items():
        if Path(name).name != name or sha(folder / name) != expected:
            raise Hold("existing_unit_integrity_failed")
    if json.loads((folder / "binding.private.json").read_bytes()) != binding:
        raise Hold("existing_unit_binding_differs")
    return json.loads((folder / "result.private.json").read_bytes())


def qualify_one(relative, source_root, private_root, common, tools, per_source_seconds, global_deadline, retry_held=False):
    deadline = min(global_deadline, time.monotonic() + per_source_seconds)
    source = source_root / relative
    # No glob or recursive NAS scan: only authenticated annotation paths are read.
    key = digest(relative)
    resolved = source.resolve()
    if not resolved.is_relative_to(source_root.resolve()):
        return {"source": relative, "status": "held", "reason": "source_path_escaped_root"}
    try:
        before = stat_key(source)
        source_sha = sha(source, deadline)
        if before != stat_key(source):
            raise Hold("source_changed_before_probe")
    except (OSError, Hold) as error:
        return {"source": relative, "status": "held", "reason": str(error) if isinstance(error, Hold) else "source_read_error"}
    binding = {"common_sha256": digest(common), "source": relative,
               "source_stat": before, "source_sha256": source_sha}
    destination = private_root / "units" / key / digest(binding)
    if destination.exists():
        existing = verify_unit(destination, binding)
        if existing["status"] == "passed" or not retry_held:
            return existing
        # Preserve every previous held attempt. Reuse a successful retry, or
        # append one new immutable attempt under exactly the same binding.
        attempt = 1
        while destination.with_name(destination.name + "-retry-" + str(attempt)).exists():
            candidate = destination.with_name(destination.name + "-retry-" + str(attempt))
            existing = verify_unit(candidate, binding)
            if existing["status"] == "passed":
                return existing
            attempt += 1
        destination = destination.with_name(destination.name + "-retry-" + str(attempt))
    destination.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=".pending-", dir=destination.parent))
    write_new(folder / "binding.private.json", binding)
    started = time.monotonic()
    result = {"source": relative, "source_stat": before, "source_sha256": source_sha,
              "binding_sha256": digest(binding), "status": "held", "reason": "uncompleted"}
    try:
        probe = [tools["ffprobe"]["path"], "-v", "error", "-threads", "1", "-select_streams", "v:0",
                 "-show_frames", "-show_streams", "-show_format", "-show_entries",
                 "frame=best_effort_timestamp:stream=index,width,height,time_base,duration_ts,duration,start_pts,start_time,avg_frame_rate,nb_frames:format=duration,size",
                 "-of", "json", str(source)]
        probe_output = command_run(probe, folder, "probe", deadline)
        try:
            measured = parse_probe(json.loads(probe_output.read_bytes()))
        except json.JSONDecodeError as error:
            raise Hold("probe_invalid_json") from error
        decode = [tools["ffmpeg"]["path"], "-v", "error", "-xerror", "-nostdin", "-threads", "1",
                  "-noautorotate", "-i", str(source), "-map", "0:v:0", "-an", "-vsync", "0",
                  "-progress", "pipe:1", "-nostats", "-f", "null", "-"]
        decode_output = command_run(decode, folder, "decode", deadline)
        progress = dict(line.split("=", 1) for line in decode_output.read_text().splitlines() if "=" in line)
        if progress.get("progress") != "end":
            raise Hold("decode_not_completed")
        try:
            count = int(progress.get("frame", "-1").strip())
        except ValueError as error:
            raise Hold("decode_frame_count_invalid") from error
        if count != measured["frame_count"]:
            raise Hold("decode_frame_count_differs_from_probe")
        if sha(source, deadline) != source_sha or stat_key(source) != before:
            raise Hold("source_changed_after_decode")
        write_new(folder / "pts.private.json", measured)
        result.update(status="passed", reason=None, measured=measured,
                      full_decode_frame_count=count, pts_strictly_increasing=True, decode_verified=True)
    except (OSError, ValueError, Hold) as error:
        result["reason"] = str(error) if isinstance(error, Hold) else "source_qualification_error"
        (folder / "exception.private.txt").write_text(repr(error) + "\n")
    result["elapsed_seconds"] = time.monotonic() - started
    write_new(folder / "result.private.json", result)
    seal(folder)
    os.rename(folder, destination)
    return result


def load_adapter(directory):
    path = directory / "protocol.py"
    if sha(path) != PROTOCOL_SHA:
        raise Hold("protocol_source_pin_differs")
    spec = importlib.util.spec_from_file_location("pinned_ovo_source_qualification_protocol", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def decisions_and_aggregate(population, results):
    by_source = {item["source"]: item for item in results}
    if len(by_source) != len(results) or set(by_source) != {item.video for item in population.decisions}:
        raise Hold("source_population_not_exact")
    rows, counts = [], Counter()
    prefix_seconds = Fraction(0)
    source_rate_storage = Fraction(0)
    estimated_sample_frames = 0
    for decision in population.decisions:
        source = by_source[decision.video]
        item = {"decision_id": decision.decision_id, "parent_index": decision.parent_index,
                "poll_index": decision.poll_index, "source": decision.video,
                "annotation_time": str(number(decision.annotation_time)), "requested_ceil_seconds": decision.requested_clip_end,
                "source_status": source["status"], "source_binding_sha256": source.get("binding_sha256"),
                "clip_qualified": False}
        if source["status"] == "passed":
            item.update(prefix_record(decision.annotation_time, source["measured"]))
            end = number(item["source_video_clamped_end"])
            prefix_seconds += end
            source_rate_storage += source["source_stat"]["bytes"] * end / number(source["measured"]["duration"])
            estimated_sample_frames += item["native_sample_frames_if_pts_preserved"]
            counts[item["source_prefix_status"]] += 1
            counts["empty_prefixes"] += item["empty_prefix"]
            counts["duration_clamped_prefixes"] += item["duration_clamped"]
        else:
            item.update(source_prefix_status="held_source_unqualified", reason=source["reason"])
            counts["held_source_unqualified"] += 1
        rows.append(item)
    return rows, {"decision_status_counts": dict(sorted(counts.items())),
                  "estimated_total_prefix_seconds": str(prefix_seconds),
                  "estimated_total_prefix_seconds_float": float(prefix_seconds),
                  "source_rate_prorated_storage_bytes_estimate": str(source_rate_storage),
                  "source_rate_prorated_storage_bytes_estimate_float": float(source_rate_storage),
                  "native_total_sample_frames_if_source_pts_preserved": estimated_sample_frames,
                  "storage_estimate_is_not_future_encode_size": True,
                  "resource_estimates_partial_if_any_source_held": counts["held_source_unqualified"] > 0}


def run(args):
    if args.workers not in (2, 3, 4) or args.source_timeout_seconds <= 0 or args.wall_seconds <= 0:
        raise Hold("invalid_cpu_resource_limits")
    private = args.private_root.resolve()
    receipt = args.receipt.resolve()
    if receipt.is_relative_to(private) or receipt == private:
        raise Hold("anonymous_receipt_must_be_outside_private_root")
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private, 0o700)
    lock = (private / ".qualification.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise Hold("qualification_run_already_locked") from error
    module = load_adapter(args.adapter_dir)
    if sha(args.inventory) != INVENTORY_SHA:
        raise Hold("inventory_source_pin_differs")
    inventory = json.loads(args.inventory.read_bytes())
    if inventory["ovo"]["source_media"]["expected"] != 644:
        raise Hold("inventory_population_differs")
    population = module.OVOProtocol(args.adapter_dir / "upstream").load_pinned_population(args.annotation)
    if dict(population.statistics["counts"]) != EXPECTED or population.annotation_sha256 != ANNOTATION_SHA:
        raise Hold("annotation_population_differs")
    tools = {name: tool_identity(name) for name in ("ffprobe", "ffmpeg")}
    common = {"schema": SCHEMA, "policy": POLICY, "annotation_sha256": population.annotation_sha256,
              "annotation_git_blob": module.ANNOTATION_BLOB, "upstream_revision": module.REVISION,
              "upstream_git_blobs": module.UPSTREAM_BLOBS, "statistics": dict(population.statistics),
              "inventory_sha256": INVENTORY_SHA, "protocol_sha256": PROTOCOL_SHA,
              "script_sha256": sha(Path(__file__)), "source_root": str(args.source_root.resolve()),
              "toolchain": tools}
    immutable_equal(private / "run-binding.private.json", common)
    sources = sorted({item.video for item in population.decisions})
    started = time.monotonic()
    deadline = started + args.wall_seconds
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(lambda relative: qualify_one(
            relative, args.source_root, private, common, tools, args.source_timeout_seconds, deadline,
            args.retry_held), sources))
    rows, resource = decisions_and_aggregate(population, results)
    # Immutable content-addressed snapshots allow resuming/retrying held units
    # without overwriting a prior complete or partial census.
    private_sources = {"schema": SCHEMA, "PRIVATE_A100_ONLY": True,
                       "common_sha256": digest(common), "sources": results}
    private_decisions = {"schema": SCHEMA, "PRIVATE_A100_ONLY": True,
                         "common_sha256": digest(common), "decisions": rows}
    snapshot = private / "snapshots" / digest({"sources": private_sources, "decisions": private_decisions})
    immutable_equal(snapshot / "sources.private.json", private_sources)
    immutable_equal(snapshot / "decisions.private.json", private_decisions)
    statuses = Counter(item["status"] for item in results)
    reasons = Counter(item["reason"] for item in results if item["status"] != "passed")
    completed = len(results) == EXPECTED["sources"] and len(rows) == EXPECTED["decisions"]
    passed = statuses["passed"] == EXPECTED["sources"]
    summary = {"schema": SCHEMA, "complete": completed, "all_sources_qualified": passed,
               "anonymous": True, "annotation_sha256": ANNOTATION_SHA,
               "annotation_git_blob": module.ANNOTATION_BLOB, "upstream_revision": module.REVISION,
               "protocol_sha256": PROTOCOL_SHA, "inventory_sha256": INVENTORY_SHA,
               "script_sha256": common["script_sha256"], "run_binding_sha256": digest(common),
               "toolchain_sha256": digest(tools), "population": dict(population.statistics),
               "source_status_counts": dict(sorted(statuses.items())),
               "source_hold_reason_counts": dict(sorted(reasons.items())),
               "source_bytes_hashed": sum(item.get("source_stat", {}).get("bytes", 0) for item in results),
               "qualified_source_duration_seconds": float(sum(
                   (number(item["measured"]["duration"]) for item in results if item["status"] == "passed"), Fraction(0))),
               "decoded_source_frames": sum(item.get("full_decode_frame_count", 0) for item in results),
               "private_sources_sha256": sha(snapshot / "sources.private.json"),
               "private_decisions_sha256": sha(snapshot / "decisions.private.json"),
               **resource, "no_source_or_decision_dropped": completed,
               "source_pts_and_full_decode_qualified": passed, "official_clips_created": 0,
               "models_or_gpus_used": False, "questions_prompts_answers_or_source_ids_exported": False,
               "official_runner_admitted": False, "official_quality_result": False,
               "minimum_actual_frames": 4, "policy": POLICY,
               "remaining": ["MoviePy-equivalent duration/clock and MC unreachable-branch correction admission",
                             "produce and separately qualify all 3035 actual official clips",
                             "resolve every held prefix without dropping, repeats, or changed query times",
                             "training-overlap audit and full raw-generation protocol admission"]}
    immutable_equal(receipt, summary)
    print(json.dumps({"complete": completed, "all_sources_qualified": passed,
                      "source_status_counts": dict(statuses), "decisions_retained": len(rows),
                      "decision_status_counts": resource["decision_status_counts"],
                      "receipt_sha256": sha(receipt), "official_runner_admitted": False}))
    return 0 if completed and passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("annotation", "source-root", "adapter-dir", "inventory", "private-root", "receipt"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2, choices=(2, 3, 4))
    parser.add_argument("--source-timeout-seconds", type=float, default=3600.)
    parser.add_argument("--wall-seconds", type=float, default=86400.)
    parser.add_argument("--retry-held", action="store_true",
                        help="Append immutable attempts for previously held units; use a new receipt path")
    args = parser.parse_args()
    try:
        return run(args)
    except Hold as error:
        print(json.dumps({"complete": False, "hold_code": str(error), "official_runner_admitted": False}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
