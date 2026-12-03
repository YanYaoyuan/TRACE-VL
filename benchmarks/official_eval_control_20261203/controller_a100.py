"""Finite CPU-only OVO input admission and explicitly selected production phase."""
from __future__ import annotations

import argparse
import fcntl
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import traceback

PYTHON = "/data/yyy/tracevl-ovo-moviepy-environment-20261202-002/venv/bin/python"
FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
CENSUS = "/data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001"
ANNOTATION = "/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json"
ADAPTER = "/data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo"
POLICY = "ovo-literal-moviepy-prefix-encoded-clock-v1"
RESOURCE_POLICY = "ovo-parallel-distinct-CPU-MoviePy-input-production-v1"
CONTROL_POLICY = "ovo-bounded-CPU-input-admission-control-v1"
CORE_SHA = "d718df29864cd5f43883fde76cfcf0907213e2d9cbbfda19989074fee3fb958c"
CLOCK_SHA = "6e1430b97e2de1eca5e75d18ac3f02644f2dde6e6b6e3f8a0b73185c1abb0572"
MIN_PRODUCER_TESTS = 12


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


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def clean_env():
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
    env.update(CUDA_VISIBLE_DEVICES="", FFMPEG_BINARY=FFMPEG, IMAGEIO_FFMPEG_EXE=FFMPEG,
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    return env


def verify_sources(root):
    root = Path(root).resolve()
    manifest = read(root / "source-manifest.json")
    need(manifest.get("source_only") is True and manifest.get("files"), "complete_source_manifest_required")
    for name, expected in manifest["files"].items():
        need(Path(name).name == name and sha(root / name) == expected, "source_manifest_bytes_differ")
    return sha(root / "source-manifest.json")


def validate_CPU_log(text):
    matches = re.findall(r"\bRan (\d+) tests? in\b", text)
    need(len(matches) == 1 and int(matches[0]) >= MIN_PRODUCER_TESTS
         and re.search(r"(?m)^OK\s*$", text) is not None, "actual_producer_contract_execution_required")
    return int(matches[0])


def validate_clock(value, producer):
    need(value.get("complete") is True and value.get("passed") is True
         and value.get("engineering_only") is True and value.get("policy") == POLICY
         and value.get("actual_reader_iterator_and_decoded_output_compared") is True
         and value.get("benchmark_media_or_questions_read") == 0 and value.get("models_or_GPUs_used") is False
         and value.get("official_quality_result") is False, "passed_bound_clock_admission_required")
    expected_names = {f"{kind}-{number}" for kind in ("CFR", "VFR") for number in range(3)}
    cases = value.get("cases", [])
    need(len(cases) == 6 and {item.get("case") for item in cases} == expected_names
         and all(item.get("passed") is True and item.get("independent_full_decode_passed") is True
                 and type(item.get("encoded_frame_count")) is int and item["encoded_frame_count"] >= 4
                 and item.get("MoviePy_iterator_frame_count") == item["encoded_frame_count"]
                 and Fraction(item["encoded_video_duration"]) > 0
                 and type(item.get("engineering_reader_output_max_mean_absolute_RGB_error")) in (int, float)
                 and math.isfinite(item["engineering_reader_output_max_mean_absolute_RGB_error"])
                 and 0 <= item["engineering_reader_output_max_mean_absolute_RGB_error"] <= 6 for item in cases),
         "all_six_actual_clock_cases_required")
    files = value.get("source_files", {})
    need(set(files) == {"moviepy_clip_core.py", "admit_moviepy_clocks_a100.py", "produce_official_moviepy_a100.py"}
         and all(sha(Path(producer) / name) == expected for name, expected in files.items()),
         "clock_admitted_producer_source_changed")
    tools = value.get("tools", {})
    need(set(tools) == {"ffmpeg", "ffprobe"}
         and all(tools[name]["path"] == path and sha(path) == tools[name]["sha256"]
                 for name, path in (("ffmpeg", FFMPEG), ("ffprobe", FFPROBE))), "clock_admitted_binaries_changed")
    runtime = value.get("runtime", {})
    need(runtime.get("id") == digest({key: item for key, item in runtime.items() if key != "id"})
         and runtime.get("MoviePy_ffmpeg_path") == FFMPEG
         and runtime.get("MoviePy_ffmpeg_sha256") == sha(FFMPEG)
         and all(sha(path) == expected for path, expected in runtime.get("source_files", {}).items()),
         "admitted_MoviePy_runtime_changed")


def validate_production(value, phase, *, producer_sha, admission_sha, runtime_id):
    need(phase in ("sample", "full"), "explicit_sample_or_full_phase_required")
    expected = ({"qualified": 8, "pending_not_run": 3025, "pending_original_source_hold": 2}
                if phase == "sample" else {"qualified": 3033, "pending_original_source_hold": 2})
    slots = value.get("worker_CPU_slots_used")
    need(value.get("complete_population_retained") is True and value.get("anonymous") is True
         and value.get("policy") == POLICY and value.get("resource_policy") == RESOURCE_POLICY
         and value.get("producer_sha256") == producer_sha and value.get("admission_sha256") == admission_sha
         and value.get("runtime_id") == runtime_id and value.get("status_counts") == expected
         and value.get("population", {}).get("counts", {}).get("decisions") == 3035
         and value.get("population", {}).get("counts", {}).get("sources") == 644
         and value.get("ordinary_source_decisions") == 3033
         and value.get("workers_requested") == (16 if phase == "sample" else 32)
         and type(slots) is int and 1 <= slots <= (8 if phase == "sample" else 32)
         and value.get("distinct_worker_CPU_slots") == slots
         and value.get("actual_worker_CPU_affinity_verified_before_encoding") is True
         and value.get("source_or_decision_exclusions") == 0 and value.get("original_source_holds_waived") is False
         and value.get("models_or_GPUs_used") is False and value.get("official_quality_result") is False
         and value.get("all_official_clips_qualified") is False,
         "exact_complete_sample_or_ordinary_population_required")
    if phase == "full":
        need(value.get("all_ordinary_source_clips_qualified") is True, "ordinary_full_population_not_qualified")


def producer_command(stage, production_out, admission, phase):
    need(phase in ("sample", "full"), "explicit_sample_or_full_phase_required")
    return [PYTHON, "-B", str(Path(stage) / "produce_official_moviepy_a100.py"),
            "--census-root", CENSUS, "--annotation", ANNOTATION, "--adapter-dir", ADAPTER,
            "--admission", str(admission), "--admission-sha256", sha(admission),
            "--out", str(production_out), "--workers", "16" if phase == "sample" else "32",
            "--max-new-clips", "8" if phase == "sample" else "0",
            "--minimum-start-free-gib", "700", "--reserve-free-gib", "200", "--clip-timeout-seconds", "21600"]


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_owned(child, pgid):
    need(type(pgid) is int and pgid > 1 and pgid == child.pid and pgid != os.getpgrp(), "captured_owned_process_group_required")
    if group_exists(pgid):
        os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + 90
        while group_exists(pgid) and time.monotonic() < deadline:
            child.poll()
            time.sleep(.25)
        if group_exists(pgid):
            os.killpg(pgid, signal.SIGKILL)
    child.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--production-out", type=Path, required=True)
    parser.add_argument("--phase", choices=("sample", "full"), default="sample")
    args = parser.parse_args()
    os.umask(0o077)
    stage, out, production = args.stage_dir.resolve(), args.out.resolve(), args.production_out.resolve()
    need(out != production and not out.is_relative_to(stage) and not production.is_relative_to(stage),
         "separate_control_and_production_outputs_required")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".controller.lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"phase": "existing-controller-active", "duplicate_started": False, "models_or_GPUs_used": False}))
        return
    control = Path(__file__).resolve().parent
    control_sha, producer_manifest_sha = verify_sources(control), verify_sources(stage)
    need(sha(stage / "moviepy_clip_core.py") == CORE_SHA and sha(stage / "admit_moviepy_clocks_a100.py") == CLOCK_SHA,
         "literal_core_or_six_case_source_changed")
    binding = {"policy": CONTROL_POLICY, "control_manifest_sha256": control_sha,
               "producer_manifest_sha256": producer_manifest_sha, "stage_dir": str(stage),
               "control_out": str(out), "production_out": str(production), "python": PYTHON,
               "ffmpeg": FFMPEG, "ffmpeg_sha256": sha(FFMPEG), "ffprobe": FFPROBE, "ffprobe_sha256": sha(FFPROBE),
               "census_root": CENSUS, "annotation": ANNOTATION, "adapter": ADAPTER}
    binding_path = out / "private/control-binding.json"
    if binding_path.exists():
        need(read(binding_path) == binding, "existing_control_binding_differs")
    else:
        write(binding_path, binding)
    binding_sha = sha(binding_path)
    common = {"anonymous": True, "binding_sha256": binding_sha, "control_manifest_sha256": control_sha,
              "producer_manifest_sha256": producer_manifest_sha, "controller_pid": os.getpid(),
              "full_decision_denominator": 3035, "models_or_GPUs_used": False, "official_quality_result": False}
    def publish(phase, **extra):
        value = {**common, "phase": phase, "updated_unix": time.time(), **extra}
        write(out / "status.json", value)
        write(out / "export/events" / (str(time.time_ns()) + "-" + phase + ".json"), value)
        return value
    active_path = out / "private/active-child.json"
    if active_path.exists():
        previous = read(active_path)
        pid = previous.get("pid")
        cmdline = Path(f"/proc/{pid}/cmdline") if type(pid) is int else None
        if previous.get("active") is True and cmdline is not None and cmdline.is_file():
            expected = b"\0".join(part.encode() for part in previous["command"]) + b"\0"
            if cmdline.read_bytes() == expected:
                publish("held-live-owned-child", child_pid=pid, duplicate_started=False)
                return
    def stop_controller(_signal, _frame):
        raise KeyboardInterrupt("owned_controller_stop_requested")
    signal.signal(signal.SIGTERM, stop_controller)
    def run(phase, command, timeout):
        log_path = out / "private/logs" / (str(time.time_ns()) + "-" + phase + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        child, pgid, code, started = None, None, None, time.monotonic()
        with log_path.open("xb") as log:
            try:
                child = subprocess.Popen(command, cwd=stage, env=clean_env(), stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                # start_new_session establishes this captured owned PGID even
                # if a very short child exits before a subsequent PID lookup.
                pgid = child.pid
                write(active_path, {"active": True, "pid": child.pid, "pgid": pgid, "command": command,
                                    "phase": phase, "log": str(log_path), "started_unix": time.time()})
                publish(phase, child_pid=child.pid, child_exit_code=None, running=True)
                while child.poll() is None:
                    if time.monotonic() - started >= timeout:
                        raise TimeoutError("bounded_owned_phase_timeout")
                    time.sleep(1)
                code = child.returncode
                need(code == 0, "owned_child_failed_see_private_log")
            finally:
                if child is not None:
                    if code != 0 or child.poll() is None:
                        stop_owned(child, pgid)
                    code = child.poll()
                    write(active_path, {"active": False, "pid": child.pid, "pgid": pgid, "command": command,
                                        "phase": phase, "log": str(log_path), "exit_code": code})
        result = {"child_pid": child.pid, "child_exit_code": code, "wall_seconds": time.monotonic() - started,
                  "log": str(log_path), "log_sha256": sha(log_path)}
        publish(phase + "-complete", child_pid=child.pid, child_exit_code=code,
                wall_seconds=result["wall_seconds"], log_sha256=result["log_sha256"], running=False)
        return result
    def bound_receipt(path):
        value = read(path)
        need(value.get("binding_sha256") == binding_sha and value.get("passed") is True,
             "passed_matching_control_receipt_required")
        return value
    def load_clock(metadata):
        relative = Path(metadata["clock_receipt_relative"])
        need(not relative.is_absolute() and ".." not in relative.parts, "clock_receipt_path_escaped_control")
        path = out / relative
        need(sha(path) == metadata["clock_receipt_sha256"], "saved_clock_receipt_bytes_changed")
        value = read(path)
        validate_clock(value, stage)
        return path, value
    def production_receipt(metadata, phase, clock_path, clock):
        filename = metadata["production_receipt_filename"]
        need(re.fullmatch(r"production-receipt-[0-9a-f]{64}\.json", filename), "safe_production_receipt_filename_required")
        path = production / "export" / filename
        need(sha(path) == metadata["production_receipt_sha256"], "production_receipt_bytes_changed")
        value = read(path)
        need(path.stem == "production-receipt-" + digest(value), "production_receipt_self_digest_differs")
        validate_production(value, phase, producer_sha=sha(stage / "produce_official_moviepy_a100.py"),
                            admission_sha=sha(clock_path), runtime_id=clock["runtime"]["id"])
        snapshots = list((production / "private").glob("decisions-*.private.json"))
        need(sum(sha(path) == value["private_decision_snapshot_sha256"] for path in snapshots) == 1,
             "exact_private_decision_snapshot_required")
        return value
    sample_path = out / "export/sample-admission.json"
    try:
        if args.phase == "sample":
            if sample_path.exists():
                saved = bound_receipt(sample_path)
                clock_path, clock = load_clock(saved)
                production_receipt(saved, "sample", clock_path, clock)
                publish("sample-already-admitted", passed=True, no_full_phase_started=True,
                        status_counts={"qualified": 8, "pending_not_run": 3025, "pending_original_source_hold": 2})
                return
            tests = run("producer-CPU-contracts", [PYTHON, "-B", "-m", "unittest", "-q", "test_production_contract"], 600)
            count = validate_CPU_log(Path(tests["log"]).read_text())
            write(out / "export/CPU-admission.json", {**common, "passed": True, "tests_run": count,
                  "child_pid": tests["child_pid"], "child_exit_code": 0, "log_sha256": tests["log_sha256"]})
            clock_out = out / ("clock-admission-" + str(time.time_ns()))
            run("six-case-clock-admission", [PYTHON, "-B", str(stage / "admit_moviepy_clocks_a100.py"),
                "--out", str(clock_out), "--ffmpeg", FFMPEG, "--ffprobe", FFPROBE], 1800)
            clock_path = clock_out / "export/clock-admission.json"
            clock = read(clock_path)
            validate_clock(clock, stage)
            clock_meta = {"clock_receipt_relative": str(clock_path.relative_to(out)), "clock_receipt_sha256": sha(clock_path)}
            publish("clock-admitted", passed=True, clock_receipt_sha256=sha(clock_path), clock_cases=6)
        else:
            need(sample_path.is_file(), "explicit_full_requires_completed_eight_clip_sample")
            saved = bound_receipt(sample_path)
            clock_path, clock = load_clock(saved)
            production_receipt(saved, "sample", clock_path, clock)
            clock_meta = {key: saved[key] for key in ("clock_receipt_relative", "clock_receipt_sha256")}
            publish("sample-verified-before-explicit-full", passed=True)
        child = run("producer-" + args.phase, producer_command(stage, production, clock_path, args.phase),
                    25200 if args.phase == "sample" else 604800)
        production_status = read(production / "status.json")
        metadata = {**clock_meta, "production_receipt_filename": production_status["receipt_filename"],
                    "production_receipt_sha256": production_status["receipt_sha256"]}
        result = production_receipt(metadata, args.phase, clock_path, clock)
        receipt = {**common, **metadata, "passed": True, "complete": True, "phase": args.phase,
                   "updated_unix": time.time(), "child_pid": child["child_pid"], "child_exit_code": 0,
                   "status_counts": result["status_counts"], "workers_requested": result["workers_requested"],
                   "auto_full_phase": False, "qualified_encoded_bytes": result["qualified_encoded_bytes"]}
        write(sample_path if args.phase == "sample" else out / "export/full-completion.json", receipt)
        final = publish(args.phase + "-complete", passed=True, status_counts=result["status_counts"],
                        child_pid=child["child_pid"], child_exit_code=0, receipt_sha256=digest(receipt), auto_full_phase=False)
        print(json.dumps(final))
    except BaseException as error:
        (out / "private/controller-error.txt").write_text(traceback.format_exc())
        code = str(error) if type(error) is ValueError and re.fullmatch(r"[A-Za-z_]+", str(error)) else "controller_phase_failed"
        publish("held", hold_code=code, error_type=type(error).__name__, passed=False)
        raise


if __name__ == "__main__":
    main()
