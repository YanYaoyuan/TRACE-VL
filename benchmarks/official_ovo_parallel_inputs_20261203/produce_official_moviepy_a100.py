"""Parallel NAS production of the admitted ordinary-source OVO MoviePy inputs.

Corrects the upstream MC early skip and overwrite behavior. Original source
holds stay pending; qualified sources can proceed. No QA/model/scoring path.
Only resource scheduling changes; the literal clip core is byte-unchanged.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import json
import math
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

ANNOTATION_SHA = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
PROTOCOL_SHA = "3a5d0d6a3ec3a74a054873a3983bb94531fe2bc726e7ea27735cc43d1bae266f"
SOURCE_SNAPSHOT_SHA = "9df94ece5479088f63ab4ffba5bc379bf13f39e0706b2cf64d22835e67bb7958"
RESOURCE_POLICY = "ovo-parallel-distinct-CPU-MoviePy-input-production-v1"
DEFAULT_OUTPUT = "/nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001"


def validate_resources(workers, start_gib, reserve_gib, timeout, available_cpus):
    need(type(workers) is int and 1 <= workers <= 32
         and all(type(value) in (int, float) and math.isfinite(value)
                 for value in (start_gib, reserve_gib, timeout))
         and start_gib >= 700 and 200 <= reserve_gib <= start_gib
         and 0 < timeout <= 86400, "invalid_parallel_resource_limits")
    cpus = sorted(available_cpus)
    need(len(cpus) == len(set(cpus)) and all(type(value) is int and value >= 0 for value in cpus)
         and len(cpus) >= workers, "distinct_available_CPU_per_worker_required")
    return cpus[:workers]


def partition_population(decisions, sources):
    ids = [item.decision_id for item in decisions]
    need(len(sources) == 644 and Counter(item["status"] for item in sources.values()) == {"passed": 642, "held": 2}
         and len(ids) == len(set(ids)) == 3035 and {item.video for item in decisions} == set(sources),
         "complete_original_source_and_decision_population_required")
    pending = {item.decision_id: {"status": "pending_original_source_hold", "reason": sources[item.video]["reason"]}
               for item in decisions if sources[item.video]["status"] == "held"}
    eligible = {item.decision_id for item in decisions if sources[item.video]["status"] == "passed"}
    need(len(pending) == 2 and len(eligible) == 3033 and eligible.isdisjoint(pending),
         "exact_ordinary_and_original_held_partition_required")
    return eligible, pending


def validate_result_population(results, decisions):
    need(set(results) == {item.decision_id for item in decisions}
         and sum(item["status"] == "pending_original_source_hold" for item in results.values()) == 2,
         "complete_denominator_and_original_holds_required")


def file_stat(path):
    value = path.stat()
    return {"device": value.st_dev, "inode": value.st_ino, "bytes": value.st_size,
            "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def terminate_owned_group(process, owned_pgid, *, grace_seconds=10., reap_seconds=10.):
    """Stop only the session created for this worker, including surviving tools.

    Popen used start_new_session=True, so its captured PGID must equal its PID.
    Reaping the Python leader does not imply its ffmpeg children have exited:
    the captured group still receives KILL after the bounded TERM wait.
    """
    need(type(owned_pgid) is int and owned_pgid > 0 and owned_pgid == process.pid,
         "owned_worker_process_group_required")
    need(all(type(value) in (int, float) and math.isfinite(value) and 0 < value <= 30
             for value in (grace_seconds, reap_seconds)), "bounded_owned_worker_cleanup_required")

    def send_owned(sig):
        try:
            current = os.getpgid(process.pid)
        except ProcessLookupError:
            current = None
        # A reaped leader PID becoming live again is not our worker. Never
        # signal that replacement, even if it happens to lead an equal PGID.
        need(not (process.returncode is not None and current is not None), "owned_worker_PID_reused")
        need(current is None or current == owned_pgid, "owned_worker_process_group_changed")
        try:
            os.killpg(owned_pgid, sig)
        except ProcessLookupError:
            pass

    send_owned(signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        pass
    send_owned(signal.SIGKILL)
    try:
        process.wait(timeout=reap_seconds)
    except subprocess.TimeoutExpired:
        raise ValueError("owned_worker_not_reaped_after_KILL") from None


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


def worker(job_path, attempt, cpu_id):
    os.umask(0o077)
    job = read(job_path)
    source, destination = Path(job["source"]), Path(job["destination"])
    try:
        need(hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity")
             and type(cpu_id) is int and cpu_id in os.sched_getaffinity(0), "assigned_worker_CPU_unavailable")
        os.sched_setaffinity(0, {cpu_id})
        affinity = sorted(os.sched_getaffinity(0))
        need(affinity == [cpu_id], "actual_worker_CPU_affinity_differs")
        need(runtime_identity() == job["runtime"], "runtime_changed_before_encoding")
        need(file_stat(source) == job["source_stat"], "source_changed_before_encoding")
        need(shutil.disk_usage(destination.parent).free >= job["reserve_free_bytes"], "disk_reserve_reached")
        result = build_clip(source, job["annotation_time"], destination, attempt / "work", job["runtime"],
                            job["ffmpeg"], job["ffprobe"], source_digest=job["source_sha256"])
        need(file_stat(source) == job["source_stat"], "source_changed_during_encoding")
        write(attempt / "result.private.json", {"passed": True, "job_sha256": sha(job_path), "clip": result,
                                               "actual_cpu_affinity": affinity})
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
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-new-clips", type=int, default=0, help="0 means all; positive smoke limit retains full denominator")
    parser.add_argument("--minimum-start-free-gib", type=float, default=700.)
    parser.add_argument("--reserve-free-gib", type=float, default=200.)
    parser.add_argument("--clip-timeout-seconds", type=float, default=21600.)
    parser.add_argument("--_worker-job", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_attempt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_cpu-id", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    invocation_started = time.monotonic()
    if args._worker_job:
        return worker(args._worker_job, args._attempt, args._cpu_id)
    need(all(getattr(args, key) is not None for key in (
        "census_root", "annotation", "adapter_dir", "admission", "admission_sha256", "out")), "required_production_arguments_missing")
    need(args.max_new_clips >= 0, "invalid_maximum_new_clips")
    need(hasattr(os, "sched_getaffinity"), "CPU_affinity_API_required")
    worker_cpus = validate_resources(args.workers, args.minimum_start_free_gib, args.reserve_free_gib,
                                     args.clip_timeout_seconds, os.sched_getaffinity(0))
    os.umask(0o077)
    for name, expected in read(Path(__file__).with_name("source-manifest.json"))["files"].items():
        need(Path(name).name == name and sha(Path(__file__).with_name(name)) == expected,
             "parallel_package_source_changed")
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
    eligible_decisions, results = partition_population(population.decisions, sources)
    output = args.out.resolve()
    need(not output.is_relative_to(args.census_root.resolve())
         and not output.is_relative_to(Path(common["source_root"]).resolve()), "separate_output_root_required")
    if args.out.exists() and any(args.out.iterdir()):
        old_binding = args.out / "private/production-binding.private.json"
        need(old_binding.is_file() and read(old_binding).get("resource_policy") == RESOURCE_POLICY
             and read(old_binding).get("producer_sha256") == sha(__file__),
             "existing_foreign_output_root_refused")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (args.out / ".production.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    clips = args.out / "clips"
    units = args.out / "private/units"
    clips.mkdir(exist_ok=True)
    units.mkdir(parents=True, exist_ok=True)
    binding = {"policy": POLICY, "runtime_id": runtime["id"], "admission_sha256": sha(args.admission),
               "annotation_sha256": ANNOTATION_SHA, "source_snapshot_sha256": SOURCE_SNAPSHOT_SHA,
               "protocol_sha256": PROTOCOL_SHA, "source_root": common["source_root"],
               "producer_sha256": sha(__file__), "population": dict(population.statistics),
               "resource_policy": RESOURCE_POLICY,
               "affinity_policy": "Distinct available logical CPU per active worker; actual singleton affinity verified",
               "encoding_policy": "writer/probe/independent-decode threads1; unchanged pinned MoviePy reader defaults"}
    binding_path = args.out / "private/production-binding.private.json"
    if binding_path.exists():
        need(read(binding_path) == binding, "existing_production_binding_changed")
    else:
        write(binding_path, binding)
    write(args.out / "private" / ("launch-" + str(time.time_ns()) + ".private.json"), vars(args) | {
        "census_root": str(args.census_root), "annotation": str(args.annotation), "adapter_dir": str(args.adapter_dir),
        "admission": str(args.admission), "out": str(args.out), "_worker_job": None, "_attempt": None,
        "assigned_worker_CPUs_private": worker_cpus})
    need(shutil.disk_usage(args.out).free >= args.minimum_start_free_gib * (1 << 30), "insufficient_start_free_disk")
    root = Path(common["source_root"]).resolve()
    verified, verify_lock = set(), threading.Lock()
    thread_slots, active, active_lock, stopped = {}, set(), threading.Lock(), threading.Event()
    disk_paused = threading.Event()
    def stop_owned(_signal, _frame):
        # Do not raise out of ThreadPoolExecutor while worker creation is in
        # flight. Every active poll loop observes this event and reaps its own
        # captured session; queued jobs drain as pending_stopped.
        stopped.set()
    signal.signal(signal.SIGTERM, stop_owned)
    signal.signal(signal.SIGINT, stop_owned)
    reserve = int(args.reserve_free_gib * (1 << 30))
    jobs = []
    for decision in population.decisions:
        source = sources[decision.video]
        if decision.decision_id not in eligible_decisions:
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
    # All qualified decisions are still in the queue. The optional smoke limit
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
            need(slot < len(worker_cpus), "worker_slot_exceeds_distinct_CPU_budget")
            cpu_id = worker_cpus[slot]
            if source["source"] not in verified:
                need(file_stat(path) == source["source_stat"] and sha(path) == source["source_sha256"], "original_source_changed")
                verified.add(source["source"])
        if stopped.is_set():
            return key, {"status": "pending_stopped"}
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
            with active_lock:
                if stopped.is_set():
                    return key, {"status": "pending_stopped"}
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--_worker-job", str(job_path),
                    "--_attempt", str(attempt), "--_cpu-id", str(cpu_id)], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
                owned_pgid = process.pid
                active.add(process)
            try:
                started, stop_code = time.monotonic(), None
                while process.poll() is None:
                    if stopped.is_set():
                        stop_code = "producer_stop_requested"
                    elif time.monotonic() - started >= args.clip_timeout_seconds:
                        stop_code = "owned_clip_worker_timeout"
                    elif shutil.disk_usage(args.out).free < reserve:
                        disk_paused.set()
                        stop_code = "disk_reserve_reached_during_encoding"
                    if stop_code:
                        return key, {"status": "held", "reason": stop_code}
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
                if stopped.is_set():
                    return key, {"status": "held", "reason": "producer_stop_requested"}
            finally:
                try:
                    terminate_owned_group(process, owned_pgid)
                finally:
                    with active_lock:
                        active.discard(process)
        result_path = attempt / "result.private.json"
        result = read(result_path) if result_path.is_file() else {"passed": False, "hold_code": "worker_did_not_publish_result"}
        if result.get("passed"):
            need(result.get("actual_cpu_affinity") == [cpu_id], "completed_worker_CPU_affinity_not_verified")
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
                 "status_counts": dict(counts), "full_decision_denominator": 3035,
                 "workers_requested": args.workers, "resource_policy": RESOURCE_POLICY, "official_quality_result": False}
        temporary = args.out / "status.tmp.json"
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(args.out / "status.json")
    live_status()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(safe_execute, item) for item in selected]
        for future in as_completed(futures):
            key, result = future.result()
            results[key] = result
            live_status()
    validate_result_population(results, population.decisions)
    statuses = Counter(value["status"] for value in results.values())
    reasons = Counter(value["reason"] for value in results.values() if "reason" in value)
    private_snapshot = args.out / "private" / ("decisions-" + digest(results) + ".private.json")
    if not private_snapshot.exists():
        write(private_snapshot, results)
    receipt = {"complete_population_retained": True, "anonymous": True, "policy": POLICY,
        "resource_policy": RESOURCE_POLICY, "workers_requested": args.workers,
        "resource_limits": {"minimum_start_free_gib": args.minimum_start_free_gib,
                            "reserve_free_gib": args.reserve_free_gib, "clip_timeout_seconds": args.clip_timeout_seconds},
        "worker_CPU_slots_used": len(thread_slots), "distinct_worker_CPU_slots": len({worker_cpus[slot] for slot in thread_slots.values()}),
        "actual_worker_CPU_affinity_verified_before_encoding": True,
        "ordinary_source_decisions": 3033,
        "all_ordinary_source_clips_qualified": statuses["qualified"] == 3033 and statuses["pending_original_source_hold"] == 2,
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
        "upstream_MC_early_skip_corrected": True, "existing_outputs_verified_not_overwritten": True,
        "strict_original_PTS_annotation_causality_claimed": False, "models_or_GPUs_used": False,
        "official_model_runner_admitted": False, "official_quality_result": False}
    receipt["observed_rate_prorated_full_bytes_estimate_not_bound"] = (
        receipt["qualified_encoded_bytes"] / receipt["qualified_encoded_seconds"] * receipt["census_prefix_seconds_proxy"]
        if receipt["qualified_encoded_seconds"] else None)
    receipt["storage_estimate_scope"] = "Early clip byte-rate extrapolation; source/content mix and encoded clocks vary; not an allocation bound."
    export = args.out / "export" / ("production-receipt-" + digest(receipt) + ".json")
    if not export.exists():
        write(export, receipt)
    status = {"phase": "ordinary-source-input-clips-qualified" if receipt["all_ordinary_source_clips_qualified"] else "input-production-partial",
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
