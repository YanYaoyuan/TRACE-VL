"""Append a pinned NEW-model official phase without changing registered dev work.

Registration is source-only metadata work and does not require final weights to
exist yet. The pipeline itself refuses to execute until both new1024 checkpoints,
paired provenance and TRAIN smokes pass. Existing dev blocks remain byte-for-byte
identical when serialized; training configuration and active training are untouched.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess

SOURCES = ("scripts/run_history_training_official.py", "scripts/evaluate_history_training_official.py",
           "scripts/score_history_training_official.py", "scripts/register_history_training_official.py",
           "scripts/train_history_channel.py", "scripts/launch_history_channel_training.py",
           "src/trace_vl/core_vlm/history_attention.py")


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        stream.flush()
    temporary.replace(path)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        need(read(path) == value, "immutable_official_registration_receipt_changed")
    else:
        atomic(path, value)


def append_official(previous, block, config_sha):
    need(previous.get("schema") == "trace-history-training-evaluation-plan-v1"
         and previous.get("training_config_sha256") == config_sha
         and isinstance(previous.get("midpoint"), dict) and isinstance(previous.get("final_dev"), dict),
         "actual_preexisting_midpoint_and_finaldev_plan_required")
    if "official" in previous:
        need(previous["official"] == block, "already_registered_official_source_changed")
    result = dict(previous)
    result["official"] = block
    result["official_status"] = "Implemented new-history-training final1024 consumer and complete3035 paired scorer registered"
    for phase in ("midpoint", "final_dev"):
        need(json.dumps(previous[phase], allow_nan=False) == json.dumps(result[phase], allow_nan=False),
             "existing_registered_dev_block_must_remain_exact")
    return result


def register(config_path, repo, commit):
    config_path, repo = Path(config_path).resolve(), Path(repo).resolve()
    need(re.fullmatch(r"[a-f0-9]{40}", commit), "exact_official_source_commit_required")
    config = read(config_path)
    need(config.get("schema") == "trace-history-channel-training-v1"
         and config.get("protocol") == "trace-history-channel-joint-QA-v1"
         and config.get("attention_policy") == "drop_old_visual", "actual_new_training_configuration_required")
    sources = {}
    for name in SOURCES:
        path = repo / name
        need(path.is_file(), "implemented_official_dependency_required_" + name)
        committed = subprocess.check_output(["git", "-C", str(repo), "show", commit + ":" + name], timeout=60)
        need(path.read_bytes() == committed, "actual_official_dependency_differs_from_commit_" + name)
        sources[name] = sha(path)
    cfg_bytes = subprocess.check_output(["git", "-C", str(repo), "show",
        commit + ":configs/core_vlm/history_channel_train_20261208.json"], timeout=60)
    need(cfg_bytes == config_path.read_bytes()
         and sources["src/trace_vl/core_vlm/history_attention.py"] == config["history_core"]["sha256"],
         "official_registration_must_match_frozen_training_config_and_core")
    root = Path(config["run_root"]).resolve()
    plan_path = root / "private/evaluation-plan.json"
    need(plan_path.is_file(), "register_dev_plan_first_no_reconstruction_allowed")
    lock_path = root / "private/.evaluation-plan-registration.lock"
    with lock_path.open("a") as owner:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX)
        previous, before_sha = read(plan_path), sha(plan_path)
        block = {"repo_root": str(repo), "source_commit": commit,
            "entry": "scripts/run_history_training_official.py",
            "entry_sha256": sources["scripts/run_history_training_official.py"], "shards": 1,
            "argv": ["--config", "{config}", "--run-root", "{run_root}", "--update", "{update}", "--source-commit", commit],
            "scorer": {"entry": "scripts/score_history_training_official.py",
                "entry_sha256": sources["scripts/score_history_training_official.py"],
                "argv": ["--config", "{config}", "--run-root", "{run_root}",
                    "--out", "{run_root}/official-report.json", "--source-commit", commit]},
            "source_files": sources, "new_history_training_consumer": True,
            "trained_and_executed_FA_policy": "drop_old_visual", "final_update": 1024,
            "decisions_per_arm": 3035, "pipeline_child_GPU_devices": [0, 1, 2, 3],
            "pipeline": "new TRAINsmokes both; CPU publish both; four Capacity workers; four Protected workers; complete-only paired scorer",
            "formal_old_canonical_vision_cache_read_only": True,
            "no_old_training_or_checkpoint_identity_substitution": True,
            "public_prompt_generation_scoring_protocol_changed": False,
            "source_byte_bootstrap_clusters": 642, "bootstrap_draws": 4000, "bootstrap_seed": 23,
            "quality_used_to_stop_or_select": False}
        result = append_official(previous, block, sha(config_path))
        preserved = {phase: {"canonical_sha256": digest(previous[phase]),
            "serialized_sha256": hashlib.sha256(json.dumps(previous[phase], allow_nan=False).encode()).hexdigest()}
            for phase in ("midpoint", "final_dev")}
        if result != previous:
            atomic(plan_path, result)
        actual = read(plan_path)
        need(actual == result and all(actual[phase] == previous[phase] for phase in preserved),
             "registered_dev_blocks_changed_during_official_append")
        receipt = {"complete": True, "training_config_sha256": sha(config_path),
            "evaluation_source_commit": commit, "evaluation_plan_sha256": sha(plan_path),
            "official3035_ready": True, "midpoint128_ready": True, "final512_ready": True,
            "preserved_dev_blocks": preserved, "training_configuration_changed": False,
            "training_or_evaluation_launched": False, "unimplemented_entry_queued": False,
            "source_files": sources}
        archive = root / "private/evaluation-registrations" / (sha(plan_path) + "-official.json")
        immutable(archive, receipt)
        # Record the transition separately: re-registering the same plan does
        # not alter its immutable admission receipt or predecessor reference.
        transition = root / "private/evaluation-registrations" / (before_sha + "-to-" + sha(plan_path) + ".json")
        immutable(transition, {"prior_plan_sha256": before_sha, "new_plan_sha256": sha(plan_path),
            "official_block_sha256": digest(block), "preserved_dev_blocks": preserved})
        atomic(root / "private/evaluation-registration.json", {**receipt, "immutable_receipt": str(archive)})
    return {"complete": True, "official3035_ready": True, "plan": str(plan_path),
            "plan_sha256": sha(plan_path), "existing_dev_blocks_preserved_exactly": True,
            "training_or_evaluation_launched": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(register(args.training_config, args.repo_root, args.source_commit)), flush=True)


if __name__ == "__main__":
    main()
