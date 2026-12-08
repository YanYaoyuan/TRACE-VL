"""Register implemented, committed mid128/final512 tools for the active trainer.

This writes an external evaluation resource plan; the training configuration,
model, optimizer, schedule, checkpoints and quality-stop policy are unchanged.
It never launches training or evaluation and cannot register a missing entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

SOURCES = ("scripts/evaluate_history_training.py", "scripts/launch_history_channel_training.py",
           "scripts/score_history_training.py", "scripts/score_history_channel.py",
           "scripts/train_history_channel.py", "src/trace_vl/core_vlm/history_attention.py",
           "scripts/register_history_training_evaluation.py")


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, value):
    path = Path(path)
    raw = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(read(path) == value, "registered_evaluation_plan_changed")
        return
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(raw)
    temporary.replace(path)


def register(config_path, repo, commit, destination):
    config_path, repo = Path(config_path).resolve(), Path(repo).resolve()
    need(re.fullmatch(r"[0-9a-f]{40}", commit), "exact_evaluation_source_commit_required")
    config = read(config_path)
    need(config.get("schema") == "trace-history-channel-training-v1"
         and config.get("protocol") == "trace-history-channel-joint-QA-v1", "new_training_configuration_required")
    actual = {}
    for name in SOURCES:
        path = repo / name
        need(path.is_file(), "implemented_evaluation_dependency_required_" + name)
        raw = subprocess.check_output(["git", "-C", str(repo), "show", commit + ":" + name], timeout=60)
        need(path.read_bytes() == raw, "actual_evaluation_dependency_differs_from_commit_" + name)
        actual[name] = sha(path)
    need(actual["src/trace_vl/core_vlm/history_attention.py"] == config["history_core"]["sha256"],
         "evaluation_must_use_actual_trained_history_core")
    config_raw = subprocess.check_output(["git", "-C", str(repo), "show",
        commit + ":configs/core_vlm/history_channel_train_20261208.json"], timeout=60)
    need(config_path.read_bytes() == config_raw, "registered_training_config_differs_from_commit")
    root = Path(config["run_root"]).resolve()
    destination = Path(destination).resolve() if destination else root / "private/evaluation-plan.json"
    need(destination == root / "private/evaluation-plan.json", "dedicated_active_run_evaluation_plan_required")
    block = {"repo_root": str(repo), "source_commit": commit,
        "entry": "scripts/evaluate_history_training.py",
        "entry_sha256": actual["scripts/evaluate_history_training.py"], "shards": 4,
        "argv": ["--training-config", "{config}", "--run-root", "{run_root}", "--update", "{update}",
            "--out", "{output}", "--shards", "4", "--shard", "{shard}", "--gpu", "cuda:0",
            "--source-commit", commit],
        "scorer": {"entry": "scripts/score_history_training.py",
            "entry_sha256": actual["scripts/score_history_training.py"],
            "argv": ["--training-config", "{config}", "--run-root", "{run_root}", "--update", "{update}",
                "--root", "{output}", "--out", "{output}/report.json", "--source-commit", commit]},
        "source_files": actual, "quality_used_to_stop_or_select": False,
        "trained_generation_policy": "drop_old_visual", "evaluation_control_policies": ["full", "drop_old_visual"],
        "midpoint_count": 128, "final_count": 512}
    value = {"schema": "trace-history-training-evaluation-plan-v1",
        "training_config_sha256": sha(config_path), "training_configuration_changed": False,
        "midpoint": block, "final_dev": block,
        "official_status": "Not registered here; require an implemented new-checkpoint public adapter before invocation"}
    if destination.exists():
        previous = read(destination)
        # A later official adapter may be registered independently. Never alter
        # already frozen midpoint/final analysis when registering it again.
        if "official" in previous:
            value["official"] = previous["official"]
            value["official_status"] = previous.get("official_status", value["official_status"])
    publish(destination, value)
    receipt = {"complete": True,
        "training_config_sha256": sha(config_path), "evaluation_source_commit": commit,
        "evaluation_plan_sha256": sha(destination), "midpoint128_ready": True, "final512_ready": True,
        "training_or_optimization_launched": False, "unimplemented_entry_queued": False}
    archived = root / "private/evaluation-registrations" / (sha(destination) + ".json")
    publish(archived, receipt)
    # The active pointer is mutable resource metadata; each distinct plan's
    # registration receipt remains immutable, including a later official entry.
    pointer = root / "private/evaluation-registration.json"
    temporary = pointer.with_name(pointer.name + ".partial")
    temporary.write_text(json.dumps({**receipt, "immutable_receipt": str(archived)}, indent=2) + "\n")
    temporary.replace(pointer)
    return {"complete": True, "plan": str(destination), "plan_sha256": sha(destination),
            "source_commit": commit, "midpoint128_ready": True, "final512_ready": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(register(args.training_config, args.repo_root, args.source_commit, args.out)), flush=True)


if __name__ == "__main__":
    main()
