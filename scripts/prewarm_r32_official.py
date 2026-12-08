#!/usr/bin/env python3
"""Resource-only parallel exact decode, then frozen canonical vision publication.

Run on the A100 host. No answers, quality scores, model updates, protocol changes,
seeking/codec changes, or original QA timing edits occur in this entry point.
The existing sampler/encoder and cache identity remain authoritative. The sole
sampling substitution is a per-runtime facade returning its exact CPU-prefetched
original decode result. Publication never replaces an existing canonical entry.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

BASE_COMMIT = "edefa6fec54b8387e021b9aab1ef5db2734f3b5b"
BASE_BUNDLE = "947f2e3cc1f863363ec48f29ad7054d3ec293e3683081cb52a36ca09cd53069a"
POLICY = "protected-state-r32-exact-canonical-prewarm-resource-v1"
STOP = False


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def emit(**value):
    # Intentionally no request IDs, questions, answers, model output or credentials.
    print(json.dumps({"policy": POLICY, "unix": time.time(), **value}, allow_nan=False), flush=True)


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        need(path.read_bytes() == data, "immutable_resource_receipt_changed")
        return
    fd, name = tempfile.mkstemp(prefix=".resource-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            need(path.read_bytes() == data, "immutable_resource_receipt_race_differs")
    finally:
        temporary.unlink(missing_ok=True)


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def semantic_equal(a, b, torch):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu()))
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys()
                and all(semantic_equal(a[k], b[k], torch) for k in a))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(semantic_equal(x, y, torch) for x, y in zip(a, b, strict=True)))
    if hasattr(a, "tobytes") or hasattr(b, "tobytes"):
        return (type(a) is type(b) and a.shape == b.shape and a.dtype == b.dtype
                and a.tobytes() == b.tobytes())
    return type(a) is type(b) and a == b


@dataclass
class Job:
    request: dict
    descriptor: dict
    metadata: dict
    plan: dict
    row: dict
    root: Path
    path: Path
    key: str
    future: object = None


class DataFacade:
    """One runtime's decode delivery. Never modifies an imported module."""
    def __init__(self, original):
        self.original, self.active, self.decoded = original, None, None
        self.calls = 0

    def __getattr__(self, key):
        return getattr(self.original, key)

    def decode_observation(self, row, *, steps, pixels, timeout=180, recent_hz=None,
                           media=None, drop_bad_pts=False):
        job = self.active
        need(job is not None and self.decoded is not None, "prefetch_delivery_without_active_job")
        need(row == job.row and steps == job.plan["steps"] and pixels == 65536
             and timeout == 1800 and recent_hz is None and drop_bad_pts is False
             and media is not None and Path(media[0]) == Path(row["video"])
             and media[1] == job.metadata
             and media[2] == job.descriptor["artifacts"]["clip"]["sha256"],
             "prefetch_must_match_frozen_decode_arguments_exactly")
        self.calls += 1
        return self.decoded


def cache_facade(runtime, counters):
    original = runtime.modules["core_vlm.feature_cache"]
    torch = runtime.torch

    class NoReplaceSamples(original.SharedVisionSamples):
        # Inherit _layout, _encode, _make_entry, _sample and the complete identity.
        def _publish(self, key, entry):
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".prewarm-", suffix=".tmp", dir=path.parent)
            os.close(fd)
            temporary = Path(name)
            try:
                torch.save(entry, temporary)
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
                try:
                    os.link(temporary, path)
                    counters["new_publications"] += 1
                except FileExistsError:
                    winner = torch.load(path, map_location="cpu", weights_only=True)
                    need(semantic_equal(winner, entry, torch), "existing_canonical_feature_race_differs")
                    counters["identical_publication_races"] += 1
            finally:
                temporary.unlink(missing_ok=True)

    class Facade:
        SharedVisionSamples = NoReplaceSamples

        def __getattr__(self, key):
            return getattr(original, key)

    return Facade()


def make_job(runtime, request, descriptor, metadata, plan):
    frozen = runtime.frozen["runtime"]
    row = frozen.make_record(request, descriptor, plan)
    namespace = runtime.feature_cache / frozen.POLICY / frozen.digest(
        [descriptor["id"], request["prompt"], runtime.protocol["model_release_sha256"]])
    args = SimpleNamespace(feature_cache=str(namespace), steps=plan["steps"], pixels=65536,
        timestamp_policy="native-index-fps", native_check=runtime.engineering, decode_workers=1)
    run = {"config": vars(args), "manifest_sha256": frozen.digest([row]), "ids": [row["id"]],
        "videos": {row["video"]: descriptor["artifacts"]["clip"]["sha256"]},
        "model": runtime.proof["model_base"], "torch": str(runtime.torch.__version__),
        "transformers": importlib.import_module("transformers").__version__, "code": runtime.visual_code}
    samples = runtime.modules["core_vlm.feature_cache"].SharedVisionSamples(runtime.bb, args, [row], run)
    key = samples.key_by_id[row["id"]]
    return Job(request, descriptor, metadata, plan, row, samples.root, samples._path(key), key)


def decode_job(original_data, frozen, job):
    started = time.monotonic()
    decoded = original_data.decode_observation(job.row, steps=job.plan["steps"], pixels=65536,
        timeout=1800, media=(Path(job.row["video"]), job.metadata,
                             job.descriptor["artifacts"]["clip"]["sha256"]))
    frozen.validate_audit(decoded[3], job.descriptor, job.plan)
    need(decoded[0].dtype.name == "uint8", "original_decoder_must_return_uint8_pixels")
    return decoded, {"decode_seconds": time.monotonic() - started,
                     "decoded_rgb_bytes": int(decoded[0].nbytes),
                     "decoded_audit_sha256": digest(decoded[3])}


def wait_future(future):
    while not STOP:
        try:
            return future.result(timeout=1)
        except FutureTimeout:
            continue
    raise InterruptedError("owned_prewarm_stop_requested")


def materialize(runtime, facade, job, decoded):
    job.path.parent.mkdir(parents=True, exist_ok=True)
    with job.path.with_suffix(".prewarm.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if job.path.exists():
            return None, {"hit": 1, "write": 0, "root": str(job.root)}, 0.0
        before = facade.calls
        facade.active, facade.decoded = job, decoded
        started = time.monotonic()
        try:
            with runtime.torch.no_grad():
                steps, row, cache = runtime.sample(job.request, job.descriptor, job.metadata, job.plan)
            runtime.torch.cuda.synchronize(runtime.bb.device)
            need(Path(cache["root"]) == job.root and job.path.is_file(),
                 "prefetch_changed_canonical_cache_namespace")
            if cache["hit"] == 1 and cache["write"] == 0:
                need(facade.calls == before, "cache_hit_must_not_consume_prefetched_pixels")
                return None, cache, time.monotonic() - started
            need(facade.calls == before + 1 and cache["hit"] == 0 and cache["write"] == 1,
                 "cold_prefetch_must_call_one_frozen_decode_and_publish")
            return (steps, row, cache), cache, time.monotonic() - started
        finally:
            facade.active, facade.decoded = None, None


def train_smoke(runtime, original_data, facade, resource, identity):
    target = resource / "TRAIN-smoke-ok.json"
    if target.exists():
        value = read(target)
        need(value.get("identity") == identity and value.get("passed") is True
             and value.get("pixels_PTS_resolved_audit_exact") is True
             and value.get("canonical_native_features_exact") is True,
             "existing_prewarm_TRAIN_smoke_identity_differs")
        return
    ev = runtime.config["official_evaluation"]
    need(sha(ev["TRAIN_descriptor"]) == ev["TRAIN_descriptor_sha256"], "fixed_TRAIN_descriptor_changed")
    descriptor, metadata, plan, _ = runtime.frozen["descriptor"].load_descriptor(
        ev["TRAIN_descriptor"], runtime.protocol)
    need(descriptor["purpose"] == "TRAIN-engineering-only", "prefetch_smoke_must_use_TRAIN_only")
    name, prompt, role = runtime.frozen["admit"].prompts(ev["constants"], ev["constants_git_blob"])[0]
    request = {"request_id": "TRAIN-resource-prefetch-" + name, "prompt": prompt,
               "qualified_clip": ev["TRAIN_descriptor"], "role": role}
    saved_root = runtime.feature_cache
    runtime.feature_cache = resource / ("TRAIN-features-" + str(os.getpid()))
    started = time.monotonic()
    try:
        job = make_job(runtime, request, descriptor, metadata, plan)
        need(not job.path.exists(), "fresh_TRAIN_prefetch_smoke_cache_required")
        # Original and prefetch use the SAME untouched decoder/flags/PTS selector.
        baseline, baseline_cost = decode_job(original_data, runtime.frozen["runtime"], job)
        with ThreadPoolExecutor(max_workers=1) as pool:
            decoded, prefetch_cost = pool.submit(decode_job, original_data,
                runtime.frozen["runtime"], job).result()
        need(semantic_equal(baseline, decoded, runtime.torch), "parallel_original_TRAIN_decode_not_exact")
        del baseline
        # The original direct sampler is executed with its real data module.
        runtime.modules["core_vlm.data"] = original_data
        try:
            with runtime.torch.no_grad():
                direct = runtime.sample(request, descriptor, metadata, plan, direct=True)
        finally:
            runtime.modules["core_vlm.data"] = facade
        cold, _cache, encode_seconds = materialize(runtime, facade, job, decoded)
        need(cold is not None, "fresh_TRAIN_smoke_cache_was_not_cold")
        parity = runtime.frozen["admit"].compare(runtime, direct, cold)
        with runtime.torch.no_grad():
            warm = runtime.sample(request, descriptor, metadata, plan)
        need(warm[2]["hit"] == 1 and warm[2]["write"] == 0, "TRAIN_prewarm_must_replay_as_warm_hit")
        runtime.frozen["admit"].compare(runtime, cold, warm)
        write_new(target, {"policy": POLICY, "identity": identity, "passed": True,
            "engineering_only": True, "benchmark_questions_read": 0, "quality_scored": False,
            "pixels_PTS_resolved_audit_exact": True, "canonical_native_features_exact": True,
            "cold_write_warm_hit": True, "parity": parity,
            "TRAIN_descriptor_sha256": sha(ev["TRAIN_descriptor"]),
            "baseline_decode": baseline_cost, "prefetch_decode": prefetch_cost,
            "encode_and_publish_seconds": encode_seconds, "wall_seconds": time.monotonic() - started})
        emit(phase="TRAIN-smoke", passed=True, wall_seconds=time.monotonic() - started)
    finally:
        runtime.feature_cache = saved_root


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--gpu", default="cuda:0")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--memory-cap-gib", type=float, default=18)
    p.add_argument("--minimum-free-gib", type=float, default=20)
    p.add_argument("--base-commit", default=BASE_COMMIT)
    p.add_argument("--base-bundle-sha256", default=BASE_BUNDLE)
    p.add_argument("--resource-root", type=Path)
    p.add_argument("--checkpoint-arm", choices=("capacity", "protected"), default="capacity")
    return p.parse_args()


def main():
    global STOP
    args = parse_args()
    os.umask(0o077)
    sys.dont_write_bytecode = True
    need(1 <= args.workers <= 16 and args.shards == 4 and 0 <= args.shard < args.shards,
         "bounded_workers_and_four_original_shards_required")
    need(args.limit is None or args.limit > 0, "positive_limit_required")
    need(0 < args.memory_cap_gib <= 39 and args.minimum_free_gib >= 20,
         "explicit_cap_at_most39_and_preload_free_at_least20GiB_required")
    args.stage, args.run_root = args.stage.resolve(), args.run_root.resolve()
    resource = (args.resource_root or args.run_root / "resources/exact-prewarm-20261208-001").resolve()
    resource = resource / ("shard-" + str(args.shard))
    resource.mkdir(parents=True, exist_ok=True)
    owner = (resource / ".owner.lock").open("a")
    fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    evaluator = import_path("r32_frozen_evaluator_resource_prewarm", args.stage / "evaluation/evaluate_official.py")
    binding = read(args.stage / "stage-binding.json")
    need(binding["git_commit"] == args.base_commit and binding["bundle_sha256"] == args.base_bundle_sha256
         and Path(binding["stage"]).resolve() == args.stage and Path(binding["out"]).resolve() == args.run_root,
         "exact_base_stage_commit_bundle_and_output_binding_required")
    need(evaluator.verify_package(args.stage, args.base_bundle_sha256) == args.base_bundle_sha256,
         "base_frozen_package_changed")
    protocol_path = args.run_root / "private/protocol.frozen.json"
    protocol, package_sha = evaluator.authenticate(protocol_path)
    protocol["_path"] = str(protocol_path)
    need(Path(protocol["stage"]).resolve() == args.stage
         and Path(protocol["training_root"]).resolve() == args.run_root,
         "prewarm_must_target_frozen_training_run")
    checkpoint_hashes, checkpoints = {}, {}
    for arm in evaluator.ARMS:
        cp = args.run_root / "train" / arm / ("checkpoint-" + str(protocol["training"]["updates"]).zfill(6))
        evaluator.checkpoint_metadata(cp, arm, protocol)
        evaluator.require_smoke(protocol, arm, cp)
        checkpoint_hashes[arm] = sha(cp / "complete.json")
        checkpoints[arm] = cp
    checkpoint = checkpoints[args.checkpoint_arm]
    identity = {"policy": POLICY, "script_sha256": sha(__file__), "base_commit": args.base_commit,
        "package_sha256": package_sha, "stage_binding_sha256": sha(args.stage / "stage-binding.json"),
        "protocol_sha256": sha(protocol_path), "checkpoint_complete_sha256": checkpoint_hashes,
        "checkpoint_arm": args.checkpoint_arm,
        "input_manifest_sha256": protocol["official_evaluation"]["input_manifest_sha256"],
        "annotation_sha256": protocol["official_evaluation"]["annotation_sha256"],
        "current_namespace_only": True, "original_producer_inherited": True,
        "original_decoder_timeout_seconds": 1800, "changed_pixels_PTS_sampling": False,
        "original_QA_records_modified": False, "quality_scored": False,
        "shards": args.shards, "shard": args.shard, "workers": args.workers,
        "maximum_prefetch_buffers": 2 * args.workers, "memory_cap_GiB": args.memory_cap_gib,
        "GPU": args.gpu, "ordering": "reverse_original_pending_decisions_within_fixed_shard"}
    write_new(resource / "identity.json", identity)
    if not args.smoke_only and (resource / "complete.json").exists():
        previous = read(resource / "complete.json")
        need(previous.get("identity_sha256") == sha(resource / "identity.json")
             and previous.get("complete") is True and previous.get("passed") is True
             and previous.get("limit") == args.limit
             and previous.get("TRAIN_smoke_sha256") == sha(resource / "TRAIN-smoke-ok.json"),
             "completed_resource_receipt_identity_or_limit_differs")
        emit(phase="already-complete", passed=True)
        return
    frozen = evaluator.frozen_modules(protocol)
    frozen["common"].preimport_environment()
    torch = importlib.import_module("torch")
    device = torch.device("cuda:" + args.gpu if args.gpu.isdigit() else args.gpu)
    need(device.type == "cuda", "A100_GPU_required")
    torch.cuda.set_device(device)
    free, capacity = torch.cuda.mem_get_info(device)
    need(free >= args.minimum_free_gib * (1 << 30), "preload_GPU_free_memory_below_requested_floor")
    need(args.memory_cap_gib * (1 << 30) <= capacity, "requested_cap_exceeds_GPU_capacity")
    started = time.monotonic()
    runtime = evaluator.OperatorOfficialRuntime(protocol, checkpoint, args.checkpoint_arm,
        protocol["official_evaluation"]["feature_cache"], str(device), engineering=False)
    # The immutable factory installs its39GiB training cap; immediately replace
    # the process resource limit, without changing model/config/source bytes.
    torch.cuda.set_per_process_memory_fraction(args.memory_cap_gib * (1 << 30) / capacity, device)
    counters = {"new_publications": 0, "identical_publication_races": 0,
        "already_cached": 0, "already_complete": 0, "decoded": 0, "materialized": 0,
        "decode_seconds_sum": 0.0, "decoded_rgb_bytes_sum": 0,
        "encode_publish_seconds_sum": 0.0, "maximum_buffer_slots": 0}
    original_data = runtime.modules["core_vlm.data"]
    facade = DataFacade(original_data)
    runtime.modules["core_vlm.data"] = facade
    runtime.modules["core_vlm.feature_cache"] = cache_facade(runtime, counters)
    runtime.proof["resource_prewarm_process_cap_GiB"] = args.memory_cap_gib
    runtime.proof["original_factory_cap_GiB"] = protocol["training"]["memory_cap_gib"]
    for sig in (signal.SIGINT, signal.SIGTERM):
        def stopping(_sig, _frame):
            global STOP
            STOP = True
        signal.signal(sig, stopping)
    try:
        train_smoke(runtime, original_data, facade, resource, identity)
        if args.smoke_only:
            return
        _adapter, dataset = evaluator.population(protocol, frozen)
        mapping = evaluator.descriptors(protocol, dataset.decisions, frozen)
        planned = list(reversed(dataset.decisions[args.shard::args.shards]))
        pending, submitted, exhausted = deque(), 0, False
        decisions = iter(planned)
        execution_started = time.monotonic()
        # Queue size is the bound on all running/completed RGB buffers. Features
        # are encoded serially on this ONE GPU; only exact decodes use threads.
        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="exact-decode") as pool:
            while not STOP:
                while not exhausted and len(pending) < 2 * args.workers:
                    if args.limit is not None and submitted >= args.limit:
                        exhausted = True
                        break
                    try:
                        decision = next(decisions)
                    except StopIteration:
                        exhausted = True
                        break
                    filename = hashlib.sha256(decision.decision_id.encode()).hexdigest() + ".json"
                    if all((args.run_root / "official" / arm / "questions" / filename).is_file()
                           for arm in evaluator.ARMS):
                        counters["already_complete"] += 1
                        continue
                    entry = mapping[decision.decision_id]
                    descriptor, metadata, plan, clocks = frozen["descriptor"].load_descriptor(
                        entry["path"], runtime.protocol)
                    need(descriptor["purpose"] == "benchmark" and descriptor["decision_id"] == decision.decision_id
                         and clocks["annotation_time"] == decision.annotation_time
                         and clocks["requested_ceil_seconds"] == decision.requested_clip_end,
                         "original_public_descriptor_endpoint_must_match")
                    request = {"request_id": decision.decision_id, "prompt": decision.prompt,
                               "qualified_clip": entry["path"], "role": "short"}
                    job = make_job(runtime, request, descriptor, metadata, plan)
                    if job.path.is_file():
                        counters["already_cached"] += 1
                        continue
                    job.future = pool.submit(decode_job, original_data, runtime.frozen["runtime"], job)
                    pending.append(job)
                    submitted += 1
                    counters["maximum_buffer_slots"] = max(counters["maximum_buffer_slots"], len(pending))
                if not pending:
                    break
                job = pending.popleft()
                decoded, cost = wait_future(job.future)
                job.future = None
                counters["decoded"] += 1
                counters["decode_seconds_sum"] += cost["decode_seconds"]
                counters["decoded_rgb_bytes_sum"] += cost["decoded_rgb_bytes"]
                result, cache, elapsed = materialize(runtime, facade, job, decoded)
                counters["materialized"] += int(result is not None)
                counters["already_cached"] += int(result is None)
                counters["encode_publish_seconds_sum"] += elapsed
                del decoded, result, job
                emit(phase="prewarm", **counters, wall_seconds=time.monotonic() - execution_started)
            if STOP:
                for job in pending:
                    job.future.cancel()
                raise InterruptedError("owned_prewarm_stop_requested")
        write_new(resource / "complete.json", {"policy": POLICY, "identity_sha256": sha(resource / "identity.json"),
            "TRAIN_smoke_sha256": sha(resource / "TRAIN-smoke-ok.json"), "complete": True,
            "passed": True, "limit": args.limit, "limited_run": args.limit is not None,
            "all_fixed_shard_decisions_scanned": exhausted and args.limit is None,
            "counts_and_external_cost": counters, "wall_seconds_including_initialization": time.monotonic() - started,
            "external_cost_required_in_results": True,
            "original_QA_timing_scope_unchanged": True, "original_QA_records_modified": False,
            "runtime_proof": runtime.proof, "quality_scored": False,
            "shared_GPU_timing_benchmark_claimed": False})
        emit(phase="complete", passed=True, **counters, wall_seconds=time.monotonic() - started)
    except BaseException as exc:
        # Error details may include media paths. Store them only as a hash;
        # frozen decoder/model tracebacks remain in the private operator log.
        write_new(resource / ("failure-" + str(os.getpid()) + ".json"), {
            "identity_sha256": sha(resource / "identity.json"), "passed": False,
            "exception_type": type(exc).__name__, "exception_text_sha256": digest(str(exc)),
            "counts_and_external_cost": counters, "wall_seconds": time.monotonic() - started})
        emit(phase="failed", exception_type=type(exc).__name__)
        raise
    finally:
        runtime.close()
        owner.close()


if __name__ == "__main__":
    main()
