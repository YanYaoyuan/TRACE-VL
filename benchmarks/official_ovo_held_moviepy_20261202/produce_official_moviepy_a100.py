"""Attempt only the exact two original holds under a new MoviePy input policy.

All 3,035 decisions remain; the other 642 sources are pending_not_run here.
Original census holds remain unchanged. No QA/model/scoring path.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import threading
import time
import traceback

from moviepy_clip_core import POLICY, build_clip, digest, need, read, runtime_identity, sha, write
from held_input_policy import INPUT_POLICY, authenticate_held

ANNOTATION_SHA = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
PROTOCOL_SHA = "3a5d0d6a3ec3a74a054873a3983bb94531fe2bc726e7ea27735cc43d1bae266f"
SOURCE_SNAPSHOT_SHA = "9df94ece5479088f63ab4ffba5bc379bf13f39e0706b2cf64d22835e67bb7958"


def file_stat(path):
    value = path.stat()
    return {"device": value.st_dev, "inode": value.st_ino, "bytes": value.st_size,
            "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def reusable(job, attempt):
    receipt = attempt / "work/clip-receipt.private.json"
    if not receipt.is_file():
        return None
    result = read(receipt)
    need(result.get("policy") == POLICY and result.get("runtime_id") == job["runtime"]["id"]
         and result.get("source_sha256") == job["source_sha256"]
         and result.get("annotation_time") == job["annotation_time"]
         and result.get("independent_full_decode_passed") is True
         and result.get("minimum_four_actual_output_frames") is True, "existing_clip_receipt_binding_differs")
    destination = Path(job["destination"])
    if not destination.is_file():
        temporary = attempt / "work/prefix.pending.mp4"
        need(temporary.is_file() and sha(temporary) == result["encoded_sha256"], "interrupted_clip_bytes_missing")
        os.link(temporary, destination)
    need(sha(destination) == result["encoded_sha256"] and destination.stat().st_size == result["encoded_bytes"],
         "immutable_published_clip_bytes_differ")
    return result


def worker(job_path, attempt, cpu_slot):
    os.umask(0o077)
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {allowed[cpu_slot % len(allowed)]})
    job = read(job_path)
    source, destination = Path(job["source"]), Path(job["destination"])
    try:
        need(runtime_identity() == job["runtime"], "runtime_changed_before_encoding")
        need(file_stat(source) == job["source_stat"], "source_changed_before_encoding")
        need(shutil.disk_usage(destination.parent).free >= job["reserve_free_bytes"], "disk_reserve_reached")
        result = build_clip(source, job["annotation_time"], destination, attempt / "work", job["runtime"],
                            job["ffmpeg"], job["ffprobe"], source_digest=job["source_sha256"])
        need(file_stat(source) == job["source_stat"], "source_changed_during_encoding")
        write(attempt / "result.private.json", {"passed": True, "job_sha256": sha(job_path), "clip": result})
        return 0
    except Exception as error:
        (attempt / "traceback.private.txt").write_text(traceback.format_exc())
        code = str(error) if type(error) is ValueError and re.fullmatch(r"[A-Za-z_]+", str(error)) else "clip_worker_failed"
        write(attempt / "result.private.json", {"passed": False, "job_sha256": sha(job_path), "hold_code": code})
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census-root", type=Path)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--admission-sha256")
    parser.add_argument("--held-diagnostic-root", type=Path)
    parser.add_argument("--held-diagnostic-sha256")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-new-clips", type=int, default=0, help="0 means all; positive smoke limit retains full denominator")
    parser.add_argument("--minimum-start-free-gib", type=float, default=120.)
    parser.add_argument("--reserve-free-gib", type=float, default=20.)
    parser.add_argument("--clip-timeout-seconds", type=float, default=3600.)
    parser.add_argument("--_worker-job", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_attempt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_cpu-slot", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    invocation_started = time.monotonic()
    if args._worker_job:
        return worker(args._worker_job, args._attempt, args._cpu_slot)
    need(all(getattr(args, key) is not None for key in (
        "census_root", "annotation", "adapter_dir", "admission", "admission_sha256", "out",
        "held_diagnostic_root", "held_diagnostic_sha256")), "required_production_arguments_missing")
    need(args.max_new_clips >= 0 and args.minimum_start_free_gib >= args.reserve_free_gib > 0
         and 0 < args.clip_timeout_seconds <= 14400, "invalid_resource_limits")
    os.umask(0o077)
    for name, expected in read(Path(__file__).with_name("source-manifest.json"))["files"].items():
        need(Path(name).name == name and sha(Path(__file__).with_name(name)) == expected,
             "held_package_source_changed")
    admission = read(args.admission)
    runtime = runtime_identity()
    need(sha(args.admission) == args.admission_sha256 and admission.get("complete") is True
         and admission.get("passed") is True and admission.get("engineering_only") is True
         and admission.get("policy") == POLICY and admission.get("runtime") == runtime
         and len(admission.get("cases", [])) == 6
         and admission.get("actual_reader_iterator_and_decoded_output_compared") is True,
         "exact_passed_clock_admission_required")
    for name, expected in admission["source_files"].items():
        need(Path(name).name == name and sha(Path(__file__).with_name(name)) == expected, "admitted_producer_source_changed")
    for tool in admission["tools"].values():
        need(sha(tool["path"]) == tool["sha256"], "admitted_probe_or_decoder_changed")
    ffmpeg, ffprobe = (admission["tools"][name]["path"] for name in ("ffmpeg", "ffprobe"))
    census = read(args.census_root / "export/source-receipt-001.json")
    private = args.census_root / "private"
    common = read(private / "run-binding.private.json")
    need(census.get("complete") is True and census.get("annotation_sha256") == ANNOTATION_SHA
         and census.get("private_sources_sha256") == SOURCE_SNAPSHOT_SHA
         and census.get("source_status_counts") == {"held": 2, "passed": 642}
         and hashlib.sha256((json.dumps(common, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()).hexdigest()
             == census.get("run_binding_sha256"), "exact_census_required")
    snapshots = [path for path in (private / "snapshots").glob("*/sources.private.json") if sha(path) == SOURCE_SNAPSHOT_SHA]
    need(len(snapshots) == 1, "source_snapshot_missing_or_ambiguous")
    sources = {value["source"]: value for value in read(snapshots[0])["sources"]}
    need(len(sources) == 644, "source_population_differs")
    protocol_path = args.adapter_dir / "protocol.py"
    need(sha(protocol_path) == PROTOCOL_SHA and sha(args.annotation) == ANNOTATION_SHA, "pinned_protocol_or_annotation_changed")
    spec = importlib.util.spec_from_file_location("ovo_moviepy_pinned_protocol", protocol_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    population = module.OVOProtocol(args.adapter_dir / "upstream").load_pinned_population(args.annotation)
    need(len(population.decisions) == 3035 and {d.video for d in population.decisions} == set(sources), "full_population_required")
    allowed_sources, input_admission = authenticate_held(args.census_root, args.held_diagnostic_root,
        args.held_diagnostic_sha256, sources, population)
    target_decisions = {d.decision_id for d in population.decisions if d.video in allowed_sources}
    need(len(target_decisions) == 2, "exact_two_affected_decisions_required")
    output = args.out.resolve()
    need(not output.is_relative_to(args.census_root.resolve())
         and not output.is_relative_to(args.held_diagnostic_root.resolve())
         and not output.is_relative_to(Path(common["source_root"]).resolve()),
         "new_isolated_output_root_required")
    if args.out.exists():
        old_binding = args.out / "private/production-binding.private.json"
        need(old_binding.is_file() and read(old_binding).get("input_admission_policy") == INPUT_POLICY
             and read(old_binding).get("held_diagnostic_sha256") == args.held_diagnostic_sha256
             and read(old_binding).get("producer_sha256") == sha(__file__),
             "existing_nonmatching_output_root_refused")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (args.out / ".production.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    clips = args.out / "clips"
    units = args.out / "private/units"
    clips.mkdir(exist_ok=True)
    units.mkdir(parents=True, exist_ok=True)
    binding = {"policy": POLICY, "runtime_id": runtime["id"], "admission_sha256": sha(args.admission),
               "input_admission_policy": INPUT_POLICY, "input_admission": input_admission,
               "held_diagnostic_sha256": args.held_diagnostic_sha256,
               "held_policy_source_sha256": sha(Path(__file__).with_name("held_input_policy.py")),
               "annotation_sha256": ANNOTATION_SHA, "source_snapshot_sha256": SOURCE_SNAPSHOT_SHA,
               "protocol_sha256": PROTOCOL_SHA, "source_root": common["source_root"],
               "producer_sha256": sha(__file__), "population": dict(population.statistics),
               "resource_policy": "two workers; each pinned to one CPU; writer/probe/decode threads1; pinned MoviePy reader defaults"}
    binding_path = args.out / "private/production-binding.private.json"
    if binding_path.exists():
        need(read(binding_path) == binding, "existing_production_binding_changed")
    else:
        write(binding_path, binding)
    write(args.out / "private" / ("launch-" + str(time.time_ns()) + ".private.json"), vars(args) | {
        "census_root": str(args.census_root), "annotation": str(args.annotation), "adapter_dir": str(args.adapter_dir),
        "admission": str(args.admission), "out": str(args.out),
        "held_diagnostic_root": str(args.held_diagnostic_root), "_worker_job": None, "_attempt": None})
    need(shutil.disk_usage(args.out).free >= args.minimum_start_free_gib * (1 << 30), "insufficient_start_free_disk")
    root = Path(common["source_root"]).resolve()
    verified, verify_lock = set(), threading.Lock()
    thread_slots, active, active_lock, stopped = {}, set(), threading.Lock(), threading.Event()
    disk_paused = threading.Event()
    def stop_owned(_signal, _frame):
        stopped.set()
        with active_lock:
            for process in active:
                if process.poll() is None:
                    try:
                        if os.getpgid(process.pid) == process.pid:
                            os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        raise KeyboardInterrupt("producer_stop_requested")
    signal.signal(signal.SIGTERM, stop_owned)
    signal.signal(signal.SIGINT, stop_owned)
    reserve = int(args.reserve_free_gib * (1 << 30))
    jobs, results = [], {}
    for decision in population.decisions:
        source = sources[decision.video]
        if decision.video not in allowed_sources:
            results[decision.decision_id] = {"status": "pending_not_run", "reason": "outside_exact_two_held_input_policy"}
            continue
        path = (root / decision.video).resolve()
        need(path.is_relative_to(root) and re.fullmatch(r"[A-Za-z0-9_-]+(?:_[0-9]+)?\.mp4", decision.clip_filename),
             "unsafe_protocol_source_or_clip_path")
        job = {"decision_id": decision.decision_id, "source": str(path), "source_stat": source["source_stat"],
               "source_sha256": source["source_sha256"], "annotation_time": decision.annotation_time,
               "destination": str(clips / decision.clip_filename), "runtime": runtime,
               "ffmpeg": ffmpeg, "ffprobe": ffprobe, "reserve_free_bytes": reserve}
        folder = units / digest({key: value for key, value in job.items() if key != "reserve_free_bytes"})
        folder.mkdir(exist_ok=True)
        job_path = folder / "job.private.json"
        if job_path.exists():
            old = read(job_path)
            need(all(old[key] == value for key, value in job.items() if key != "reserve_free_bytes"), "existing_job_binding_changed")
            job = old
        else:
            write(job_path, job)
        jobs.append((decision.decision_id, path, source, job, folder, job_path))
    # Only both authenticated held decisions enter this separate queue. A limit
    # changes work performed this invocation, never the population/denominator.
    submitted = 0
    def execute(item):
        key, path, source, job, folder, job_path = item
        if stopped.is_set():
            return key, {"status": "pending_stopped"}
        if disk_paused.is_set() or shutil.disk_usage(args.out).free < reserve:
            disk_paused.set()
            return key, {"status": "pending_disk_reserve"}
        with verify_lock:
            identity = threading.get_ident()
            if identity not in thread_slots:
                thread_slots[identity] = len(thread_slots)
            slot = thread_slots[identity]
            if source["source"] not in verified:
                need(file_stat(path) == source["source_stat"] and sha(path) == source["source_sha256"], "original_source_changed")
                verified.add(source["source"])
        for attempt in sorted(folder.glob("attempt-*")):
            saved = reusable(job, attempt)
            if saved is not None:
                return key, {"status": "qualified", "encoded_bytes": saved["encoded_bytes"],
                             "seconds": saved["whole_encoded_prefix_query_clock"],
                             "frames": saved["encoded_frame_count"], "reused": True}
        need(not Path(job["destination"]).exists(), "unsealed_clip_requires_private_investigation")
        attempt = folder / ("attempt-" + str(time.time_ns()))
        attempt.mkdir()
        with (attempt / "worker.private.log").open("xb") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--_worker-job", str(job_path),
                "--_attempt", str(attempt), "--_cpu-slot", str(slot)], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            with active_lock:
                active.add(process)
            try:
                started, stop_code = time.monotonic(), None
                while process.poll() is None:
                    if time.monotonic() - started >= args.clip_timeout_seconds:
                        stop_code = "owned_clip_worker_timeout"
                    elif shutil.disk_usage(args.out).free < reserve:
                        disk_paused.set()
                        stop_code = "disk_reserve_reached_during_encoding"
                    if stop_code:
                        if process.poll() is None and os.getpgid(process.pid) == process.pid:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait(timeout=10)
                        return key, {"status": "held", "reason": stop_code}
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                with active_lock:
                    active.discard(process)
        result_path = attempt / "result.private.json"
        result = read(result_path) if result_path.is_file() else {"passed": False, "hold_code": "worker_did_not_publish_result"}
        if result.get("passed"):
            saved = reusable(job, attempt)
            return key, {"status": "qualified", "encoded_bytes": saved["encoded_bytes"],
                         "seconds": saved["whole_encoded_prefix_query_clock"],
                         "frames": saved["encoded_frame_count"], "reused": False}
        return key, {"status": "held", "reason": result["hold_code"]}
    # Do not encode every job merely to discover which were already completed.
    # Existing receipts are byte-verified on this invocation and count as reuse.
    selected = []
    for item in jobs:
        key, path, source, job, folder, job_path = item
        if any((attempt / "work/clip-receipt.private.json").is_file() for attempt in folder.glob("attempt-*")):
            selected.append(item)
        elif args.max_new_clips == 0 or submitted < args.max_new_clips:
            selected.append(item)
            submitted += 1
        else:
            results[key] = {"status": "pending_not_run"}
    def safe_execute(item):
        try:
            return execute(item)
        except Exception as error:
            key, _path, _source, _job, folder, _job_path = item
            (folder / ("coordinator-error-" + str(time.time_ns()) + ".private.txt")).write_text(traceback.format_exc())
            code = str(error) if type(error) is ValueError and re.fullmatch(r"[A-Za-z_]+", str(error)) else "clip_coordinator_failed"
            return key, {"status": "held", "reason": code}
    def live_status():
        counts = Counter(value["status"] for value in results.values())
        counts["pending_encoding_or_verification"] += 3035 - len(results)
        value = {"phase": "producing-and-qualifying-input-clips", "updated_unix": time.time(),
                 "status_counts": dict(counts), "full_decision_denominator": 3035, "official_quality_result": False}
        temporary = args.out / "status.tmp.json"
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(args.out / "status.json")
    live_status()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(safe_execute, item) for item in selected]
        for future in as_completed(futures):
            key, result = future.result()
            results[key] = result
            live_status()
    need(set(results) == {d.decision_id for d in population.decisions}, "decision_denominator_changed")
    statuses = Counter(value["status"] for value in results.values())
    reasons = Counter(value["reason"] for value in results.values() if "reason" in value)
    private_snapshot = args.out / "private" / ("decisions-" + digest(results) + ".private.json")
    if not private_snapshot.exists():
        write(private_snapshot, results)
    receipt = {"complete_population_retained": True, "anonymous": True, "policy": POLICY,
        "input_admission_policy": INPUT_POLICY, "input_admission": input_admission,
        "target_decisions": 2, "target_inputs_qualified": all(results[key]["status"] == "qualified" for key in target_decisions),
        "other_sources_processed": 0, "other_decisions_pending_not_run": 3033,
        "all_official_clips_qualified": statuses["qualified"] == 3035,
        "population": dict(population.statistics), "status_counts": dict(statuses), "reason_counts": dict(reasons),
        "qualified_encoded_bytes": sum(value.get("encoded_bytes", 0) for value in results.values()),
        "qualified_encoded_seconds": sum(value.get("seconds", 0) for value in results.values()),
        "qualified_output_frames": sum(value.get("frames", 0) for value in results.values()),
        "newly_qualified_this_invocation": sum(value.get("status") == "qualified" and value.get("reused") is False
                                              for value in results.values()),
        "invocation_wall_seconds": time.monotonic() - invocation_started,
        "census_prefix_seconds_proxy": census["estimated_total_prefix_seconds_float"],
        "private_decision_snapshot_sha256": sha(private_snapshot), "binding_sha256": digest(binding),
        "admission_sha256": sha(args.admission), "runtime_id": runtime["id"], "producer_sha256": sha(__file__),
        "source_or_decision_exclusions": 0, "original_source_holds_waived": False,
        "original_census_unchanged": True, "original_source_PTS_qualification_granted": False,
        "reader_output_RGB_correspondence_checked_on_real_clips": False,
        "MoviePy_warnings_recorded_not_required_zero": True,
        "upstream_MC_early_skip_corrected": True, "existing_outputs_verified_not_overwritten": True,
        "strict_original_PTS_annotation_causality_claimed": False, "models_or_GPUs_used": False,
        "official_model_runner_admitted": False, "official_quality_result": False}
    receipt["storage_estimate_scope"] = "Only these two held inputs are attempted; no full-population storage extrapolation."
    export = args.out / "export" / ("production-receipt-" + digest(receipt) + ".json")
    if not export.exists():
        write(export, receipt)
    status = {"phase": "two-held-input-clips-qualified" if receipt["target_inputs_qualified"] else "held-input-production-partial",
              "updated_unix": time.time(), "status_counts": dict(statuses), "receipt_sha256": sha(export),
              "receipt_filename": export.name, "official_quality_result": False}
    temporary = args.out / "status.tmp.json"
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(args.out / "status.json")
    print(json.dumps(status))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        code = str(error) if type(error) is ValueError and re.fullmatch(r"[A-Za-z_]+", str(error)) else "production_failed"
        print(json.dumps({"complete": False, "error_type": type(error).__name__, "hold_code": code,
                          "official_quality_result": False}))
        raise SystemExit(2)
