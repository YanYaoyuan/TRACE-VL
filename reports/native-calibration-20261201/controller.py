"""Resumable matched3-arm native calibration pilot; no partial QA reporting."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

PYTHON = "/data/yyy/TRACE-VL/.venv/bin/python"
ARMS = ("none", "unnormalized", "conserved")
SUBJECTS = ("initial_full", *ARMS)
POLICY = "native-uniform-causal-cap128-min4-v1"
ROOT = SOURCE = None
ENV = None


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def require(condition, code):
    if not condition:
        raise RuntimeError(code)


def status(stage, **fields):
    value = {"stage": stage, "observed_unix": time.time(), **fields}
    write(ROOT / "status.json", value)
    print(json.dumps(value), flush=True)


def verify_source():
    release = read(ROOT / "release.json")
    for name, expected in release["files"].items():
        require(sha(ROOT / name) == expected, "immutable_release_source_changed")
    return release


def exclusive_gpus():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"], text=True)
    gpus = {int(row[0]): (row[1].strip(), int(row[2])) for row in csv.reader(text.splitlines())}
    require(set(gpus) == {0, 1, 2, 3}, "exactly_four_native_gpus_required")
    require(all(memory >= 30 * 1024 for _uuid, memory in gpus.values()), "hold_gpu_memory_occupied")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits"], text=True)
    selected = {uuid for uuid, _memory in gpus.values()}
    require(not any(row and row[0].strip() in selected for row in csv.reader(apps.splitlines())), "hold_unrelated_compute_process_present")


def stop_owned(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=15)


def run(name, command, *, cuda="", timeout=43200):
    verify_source()
    if cuda:
        exclusive_gpus()
    (ROOT / "logs").mkdir(exist_ok=True)
    started = time.monotonic()
    with (ROOT / "logs" / (name + ".private.log")).open("ab", buffering=0) as log:
        child = subprocess.Popen(command, cwd=SOURCE, env={**ENV, "CUDA_VISIBLE_DEVICES": cuda},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        status(name, pid=child.pid, gpu_count=len(cuda.split(",")) if cuda else 0)
        try:
            child.wait(timeout=timeout)
            require(child.returncode == 0, "owned_stage_failed_see_private_log")
        finally:
            stop_owned(child)
    with (ROOT / "costs.jsonl").open("a") as handle:
        handle.write(json.dumps({"stage": name, "wall_seconds": time.monotonic() - started,
                                 "cuda_visible_devices": cuda, "exit_code": child.returncode}) + "\n")


def inherit_assets(cfg):
    from trace_vl.core_vlm.train import checked_checkpoint

    data = cfg["data"]
    keys = ("manifest_sha256", "media_index_sha256", "schedule_sha256", "qualification_sha256", "private_complete_sha256")
    require(all(isinstance(data[key], str) and len(data[key]) == 64 for key in keys), "qualified_data_hashes_not_frozen")
    private = Path(data["private_assets"])
    require(sha(private / "complete.json") == data["private_complete_sha256"], "private_completion_changed")
    complete = read(private / "complete.json")
    require(complete.get("complete") is True, "private_materialization_incomplete")
    expected = {"train.jsonl": data["manifest_sha256"], "train-media-index.json": data["media_index_sha256"],
                "schedule.json": data["schedule_sha256"], "qualification.json": data["qualification_sha256"]}
    for name, fingerprint in expected.items():
        require(sha(private / name) == fingerprint, "qualified_private_asset_changed")
        if name != "qualification.json":
            require(complete["files"].get(name) == fingerprint, "private_completion_binding_differs")
        target = ROOT / name
        if target.exists():
            require(sha(target) == fingerprint, "existing_run_asset_changed")
        else:
            temporary = target.with_name(target.name + ".partial")
            temporary.write_bytes((private / name).read_bytes())
            os.replace(temporary, target)
    qualification = read(ROOT / "qualification.json")
    require(qualification.get("passed") is True and qualification["selected_questions"] == 4096
            and qualification["family_counts"] == {"general": 2048, "temporal": 2048}
            and qualification["qa_presentations"] == qualification["unique_presentations"] == 4096
            and qualification.get("repeats") == 0 and not qualification.get("overlap_counts"), "balanced_population_not_qualified")
    parent = Path(cfg["common_initialization"]["checkpoint"])
    parent_run = read(parent.parent / "run.json")
    require(checked_checkpoint(parent, parent_run["id"]) == cfg["common_initialization"]["receipt"], "common_F256_changed")
    evaluation = cfg["evaluation"]
    require(isinstance(evaluation["media_index_sha256"], str) and len(evaluation["media_index_sha256"]) == 64,
            "evaluation_media_identity_not_frozen")
    require(sha(evaluation["media_index"]) == evaluation["media_index_sha256"], "shared_eval_media_index_changed")
    for item in evaluation["datasets"].values():
        require(sha(item["manifest"]) == item["sha256"], "frozen_dev_manifest_changed")
    require(cfg["model_backend"] == "torch", "only_reviewed_TORCH_policy_supported")
    write(ROOT / "asset-admission.json", {"complete": True, "passed": True,
        "qualified_files": expected, "private_complete_sha256": data["private_complete_sha256"],
        "common_checkpoint": cfg["common_initialization"]["receipt"], "backend": "torch"})


def engineering(cfg, mode):
    out = ROOT / "engineering" / mode
    out.parent.mkdir(parents=True, exist_ok=True)
    binding = {"release": verify_source()["id"], "protocol_sha256": sha(ROOT / "protocol.json"),
               "mode": mode, "common_checkpoint": cfg["common_initialization"]["receipt"],
               "manifest_sha256": cfg["data"]["manifest_sha256"], "media_index_sha256": cfg["data"]["media_index_sha256"],
               "backend": "torch"}
    saved = out.parent / (mode + "-controller-binding.json")
    if saved.exists():
        require(read(saved) == binding, "engineering_binding_changed")
    else:
        write(saved, binding)
    receipt = out / "receipt.json"
    reuse = receipt.exists() and read(receipt).get("complete") is True and read(receipt).get("passed") is True
    command = [PYTHON, "-m", "trace_vl.core_vlm.native_calibration_admit", "--model", cfg["model"],
        "--checkpoint", cfg["common_initialization"]["checkpoint"], "--manifest", str(ROOT / "train.jsonl"),
        "--training-media-index", str(ROOT / "train-media-index.json"), "--feature-cache", str(ROOT / "train-features"),
        "--out", str(out), "--mode", mode, "--native-backend", "torch", "--device", "cuda:0"]
    # The helper's exact-passed resume path checks its own saved checkpoint on
    # CPU and returns before creating a CUDA context/model.
    run("engineering-" + mode, command, cuda="" if reuse else "0", timeout=1800)
    require(receipt.is_file() and read(receipt).get("complete") is True and read(receipt).get("passed") is True,
            "real_model_engineering_admission_missing")


def train(cfg, arm, flow):
    from summarize import audit_training

    folder = ROOT / ("flow" if flow else "train") / arm
    target = 2 if flow else 256
    checkpoint = folder / f"checkpoint-{target:06d}" / "complete.json"
    if checkpoint.exists():
        return audit_training(ROOT, cfg, arm, flow=flow)
    command = [PYTHON, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=4",
        "-m", "trace_vl.core_vlm.train", "--model", cfg["model"], "--manifest", str(ROOT / "train.jsonl"),
        "--out", str(folder), "--mode", "grid", "--pool-grid", "4", "4", "--recent-dense-steps", "2",
        "--native-prefix", "all", "--temporal", "none", "--side-attention", "none",
        "--native-calibration", arm, "--calibration-lr-factor", "50", "--allow-native-calibration-migration",
        "--native-observation-policy", POLICY, "--training-media-index", str(ROOT / "train-media-index.json"),
        "--native-backend", "torch", "--steps", "64", "--pixels", "65536", "--updates", "256",
        "--accumulation", "4", "--microbatch-size", "1", "--rank", "8", "--lr", "0.00002", "--seed", "17",
        "--save-every", "32", "--decode-workers", "4", "--prefetch-accumulation", "--cache-mb", "1024",
        "--timestamp-policy", "native-index-fps", "--feature-cache", str(ROOT / "train-features"),
        "--init-checkpoint", cfg["common_initialization"]["checkpoint"], "--native-check"]
    if flow:
        command += ["--stop-after", "2"]
    run(("flow-" if flow else "train-") + arm, command, cuda="0,1,2,3", timeout=3600 if flow else 43200)
    return audit_training(ROOT, cfg, arm, flow=flow)


def evaluation_command(cfg, dataset, subject):
    item = cfg["evaluation"]["datasets"][dataset]
    checkpoint = cfg["common_initialization"]["checkpoint"] if subject == "initial_full" else str(ROOT / "train" / subject / "checkpoint-000256")
    return [PYTHON, "-m", "trace_vl.core_vlm.native_calibration_evaluate", "--subject", subject,
        "--model", cfg["model"], "--checkpoint", checkpoint,
        "--common-full-checkpoint", cfg["common_initialization"]["checkpoint"],
        "--manifest", item["manifest"], "--out", str(ROOT / "eval" / dataset / subject),
        "--feature-cache", cfg["evaluation"]["shared_feature_cache"],
        "--media-index", cfg["evaluation"]["media_index"], "--shared-eval-root", cfg["evaluation"]["shared_eval_root"],
        "--steps", "64", "--pixels", "65536", "--timestamp-policy", "native-index-fps", "--backend", "torch",
        "--expected-count", str(item["questions"]), "--shards", "4", "--max-new-tokens", "8"]


def question_population(cfg, dataset, subject):
    out = ROOT / "eval" / dataset / subject
    if not (out / "run.json").exists():
        return None, [0, 1, 2, 3]
    record = read(out / "run.json")
    item = cfg["evaluation"]["datasets"][dataset]
    require(record["manifest_sha256"] == item["sha256"] and record["config"]["subject"] == subject
            and record["config"]["backend"] == "torch"
            and record["common_full_checkpoint"] == cfg["common_initialization"]["receipt"],
            "saved_evaluation_protocol_or_common_parent_changed")
    package = SOURCE / "src/trace_vl/core_vlm"
    require(all(sha(package / name) == expected for name, expected in record["code"].items()),
            "saved_evaluation_executed_source_changed")
    ids = record["ids"]
    require(len(ids) == cfg["evaluation"]["datasets"][dataset]["questions"] and len(set(ids)) == len(ids), "evaluation_population_count_changed")
    expected = {hashlib.sha256(qid.encode()).hexdigest() + ".json" for qid in ids}
    actual = {path.name for path in (out / "questions").glob("*.json")}
    require(actual <= expected, "unexpected_evaluation_question_units")
    pending = [shard for shard in range(4) if any(hashlib.sha256(qid.encode()).hexdigest() + ".json" not in actual for qid in ids[shard::4])]
    return {"run_sha256": sha(out / "run.json"), "question_count": len(actual), "expected_count": len(expected)}, pending


def launch_shards(name, command, pending):
    verify_source()
    exclusive_gpus()
    children, handles = [], []
    started = time.monotonic()
    try:
        for shard in pending:
            log = (ROOT / "logs" / f"{name}-{shard}.private.log").open("ab", buffering=0)
            handles.append(log)
            children.append(subprocess.Popen(command + ["--shard", str(shard)], cwd=SOURCE,
                env={**ENV, "CUDA_VISIBLE_DEVICES": str(shard)}, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        status(name, pids=[child.pid for child in children], quality_inspected=False)
        while any(child.poll() is None for child in children):
            require(not any(child.returncode for child in children if child.poll() is not None), "evaluation_shard_failed")
            if time.monotonic() - started > 43200:
                raise TimeoutError("evaluation_population_timeout")
            time.sleep(1)
        require(not any(child.returncode for child in children), "evaluation_shard_failed")
    finally:
        for child in children:
            stop_owned(child)
        for log in handles:
            log.close()
    with (ROOT / "costs.jsonl").open("a") as handle:
        handle.write(json.dumps({"stage": name, "wall_seconds": time.monotonic() - started,
                                 "gpu_shards": pending, "quality_inspected": False}) + "\n")


def evaluator_smoke(cfg, dataset):
    out = ROOT / "smoke" / dataset / "initial_full"
    command = evaluation_command(cfg, dataset, "initial_full")
    command[command.index("--out") + 1] = str(out)
    command += ["--question-limit-per-shard", "1"]
    pending = [0, 1, 2, 3]
    if (out / "run.json").exists():
        record = read(out / "run.json")
        require(record["manifest_sha256"] == cfg["evaluation"]["datasets"][dataset]["sha256"]
                and len(record["ids"]) == cfg["evaluation"]["datasets"][dataset]["questions"]
                and record["common_full_checkpoint"] == cfg["common_initialization"]["receipt"], "smoke_population_changed")
        require(all(sha(SOURCE / "src/trace_vl/core_vlm" / name) == expected for name, expected in record["code"].items()),
                "smoke_executed_source_changed")
        first = {shard: hashlib.sha256(record["ids"][shard].encode()).hexdigest() + ".json" for shard in range(4)}
        actual = {path.name for path in (out / "questions").glob("*.json")}
        require(actual <= set(first.values()), "smoke_has_unexpected_extra_question_units")
        pending = [shard for shard in range(4) if first[shard] not in actual]
    if pending:
        launch_shards("smoke-" + dataset + "-initial_full", command, pending)
    require(len(list((out / "questions").glob("*.json"))) == 4 and not (out / "report.json").exists(),
            "engineering_smoke_must_have_four_units_and_no_quality_summary")
    write(out / "smoke-receipt.json", {"complete": True, "question_files": 4,
          "run_sha256": sha(out / "run.json"), "quality_inspected": False})


def infer(cfg, dataset, subject):
    population, pending = question_population(cfg, dataset, subject)
    if not pending:
        return population
    launch_shards("eval-" + dataset + "-" + subject, evaluation_command(cfg, dataset, subject), pending)
    population, pending = question_population(cfg, dataset, subject)
    require(not pending, "evaluation_question_population_incomplete")
    write(ROOT / "eval" / dataset / subject / "inference-count-receipt.json", {"complete": True, **population, "quality_inspected": False})
    return population


def main():
    global ROOT, SOURCE, ENV
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    ROOT, SOURCE = args.root.resolve(), args.root.resolve() / "source"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(SOURCE / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ENV = {**os.environ, "PYTHONPATH": str(SOURCE / "src"), "USE_HUB_KERNELS": "NO", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
           "TRACE_WANDB": "0", "TRACE_SWANLAB": "0", "WANDB_MODE": "offline", "OMP_NUM_THREADS": "4",
           "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    os.environ.update(ENV)
    with (ROOT / ".controller.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_source()
        cfg = read(ROOT / "protocol.json")
        inherit_assets(cfg)
        tests = ["tests/test_conditional_calibration.py", "tests/test_capped_native_samples.py",
                 "tests/test_native_calibration_training.py", "tests/test_native_recent.py", "tests/test_native_generate.py",
                 "tests/test_native_calibration_evaluate.py", "tests/test_native_backend.py",
                 "reports/native-calibration-20261201/test_summary_contracts.py"]
        run("cpu-contracts", [PYTHON, "-m", "pytest", "-q", *tests], timeout=1200)
        run("cpu-lint", ["/data/yyy/TRACE-VL/.venv/bin/ruff", "check",
            "src/trace_vl/core_vlm/train.py", "src/trace_vl/core_vlm/native_backend.py",
            "src/trace_vl/core_vlm/calibration_training.py", "src/trace_vl/core_vlm/capped_native_samples.py",
            "src/trace_vl/core_vlm/conditional_calibration.py", "src/trace_vl/core_vlm/calibrated_native.py",
            "src/trace_vl/core_vlm/native_calibration_admit.py", "src/trace_vl/core_vlm/native_calibration_evaluate.py",
            "reports/native-calibration-20261201/controller.py", "reports/native-calibration-20261201/summarize.py", *tests], timeout=120)
        for mode in ("unnormalized", "conserved"):
            engineering(cfg, mode)
        flow = {arm: train(cfg, arm, True) for arm in ARMS}
        require(len({item["initial_lora_sha256"] for item in flow.values()}) == 1, "flow_initializer_not_matched")
        status("all-real-four-rank-flows-passed", modes=list(ARMS), quality_inspected=False)
        for dataset in ("nextqa", "ovo"):
            evaluator_smoke(cfg, dataset)
        status("both-initial-evaluator-smokes-passed", quality_inspected=False)
        for arm in ARMS:
            train(cfg, arm, False)
        status("all-training-complete", fixed_checkpoint=256, quality_inspected=False)
        populations = {}
        for dataset in ("nextqa", "ovo"):
            for subject in SUBJECTS:
                populations[dataset + "/" + subject] = infer(cfg, dataset, subject)
        write(ROOT / "all-eight-inference-complete.json", {"complete": True, "populations": populations,
              "all_three_checkpoints_complete": True, "quality_inspected": False})
        # Only now may any aggregate accuracy/NLL be computed or inspected.
        for dataset in ("nextqa", "ovo"):
            for subject in SUBJECTS:
                run("report-" + dataset + "-" + subject, evaluation_command(cfg, dataset, subject) + ["--report-only"], timeout=1200)
        run("final-audit-and-summary", [PYTHON, str(ROOT / "summarize.py"), "--root", str(ROOT)], timeout=1200)
        status("completed", all_three_checkpoints=256, complete_evaluation_populations=8,
               final_report_sha256=sha(ROOT / "final_report.json"))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if ROOT is not None:
            status("held-or-failed", error_type=type(error).__name__, quality_summary_not_emitted=True)
        raise
