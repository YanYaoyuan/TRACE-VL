"""Stdlib identities/coverage; no project or model imports."""
import hashlib
import json
from pathlib import Path

ARMS = ("grid", "full")
DATASETS = ("nextqa", "ovo")
CONFIGURATIONS = {"grid_grid": ("grid", "grid"), "grid_full": ("grid", "full"), "full_full": ("full", "full")}
TRAIN_PROTOCOL = "full-history-matched-qa-continuation-v1"
EVAL_PROTOCOL = "full-history-matched-development-eval-v1"
PARENT = {"run": "8dcddd43802d63366e5e8ef8572871c57c1d8d4471430908d742df1b03efde80",
          "update": 256, "adapter_sha256": "d5992f31936c5c8e9b05c52578f5439f048736a9664991b6fb35fd8a53b20878"}


def require(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def geometry(arm):
    require(arm in ARMS, "unknown_training_arm")
    return {"native_prefix": "all", "mode": arm, "pool_grid": [4, 4],
            "recent_dense_steps": 2 if arm == "grid" else 0}


def configuration(arm, read_mode):
    key = arm + "_" + read_mode
    require(CONFIGURATIONS.get(key) == (arm, read_mode), "unplanned_checkpoint_read_geometry_pair")
    return key


def authenticate_package(protocol_path):
    package = Path(__file__).resolve().parent
    source = read(package / "source-manifest.json")
    for name, expected in source["files"].items():
        require(Path(name).name == name and sha(package / name) == expected, "evaluation_source_changed")
    protocol = read(protocol_path)
    release_path = Path(protocol["source_root"]) / "full-history-release.json"
    require(sha(release_path) == protocol["model_release_sha256"], "model_release_bytes_changed")
    require(set(protocol["checkpoints"]) == set(ARMS)
            and set(protocol["evaluation"]["datasets"]) == set(DATASETS), "paired_two_dataset_protocol_required")
    return package, protocol, sha(package / "source-manifest.json")


def validate_checkpoint_metadata(training, receipt, arm, release, *, smoke=False):
    cfg, initial = training.get("config", {}), training.get("initial_checkpoint", {})
    migration = initial.get("full_history_continuation", {})
    require(training.get("id") == digest({k: v for k, v in training.items() if k != "id"})
            and training.get("protocol") == TRAIN_PROTOCOL and training.get("full_history_release") == release
            and training.get("full_history_arm") == cfg.get("full_history_arm") == arm
            and receipt.get("run") == training["id"] and receipt.get("update") == (2 if smoke else 256)
            and cfg.get("updates") == 256
            and all(cfg.get(key) == value for key, value in geometry(arm).items())
            and cfg.get("steps") == 64 and cfg.get("pixels") == 65536
            and cfg.get("timestamp_policy") == "native-index-fps"
            and all(initial.get(key) == value for key, value in PARENT.items())
            and migration.get("authorized") is True and migration.get("optimizer_reused") is False
            and migration.get("arm") == arm and migration.get("parent") == PARENT,
            "trained_checkpoint_arm_geometry_or_parent_differs")
    require(isinstance(training.get("full_history_schedule_sha256"), str)
            and len(training["full_history_schedule_sha256"]) == 64, "training_schedule_proof_required")


def validate_geometry(proof, arm, *, maximum=64, exact_cap=False):
    """Unlike the legacy 'full' validator, actually admit all native tokens."""
    blocks = proof.get("observed_blocks")
    grids, counts = proof.get("actual_grid_per_block"), proof.get("visual_tokens_per_step")
    require(type(blocks) is int and 2 <= blocks <= maximum
            and (not exact_cap or blocks == maximum)
            and isinstance(grids, list) and isinstance(counts, list) and len(grids) == len(counts) == blocks
            and proof.get("native_prefix") == "all" and proof.get("mode") == arm
            and proof.get("recent_dense_steps") == geometry(arm)["recent_dense_steps"]
            and proof.get("side_readers") is False and proof.get("carried_lm_state") is False,
            "actual_native_geometry_differs")
    dense = []
    for grid in grids:
        require(isinstance(grid, list) and len(grid) == 2
                and all(type(value) is int and value > 0 for value in grid), "invalid_actual_native_grid")
        dense.append(grid[0] * grid[1])
    expected = dense if arm == "full" else [16] * (blocks - 2) + dense[-2:]
    require(counts == expected and sum(counts) == proof.get("visual_tokens_total")
            and proof.get("actual_frame_count") == 2 * blocks
            and proof.get("observed_dense_visual_tokens") == sum(dense), "native_tokens_dropped_or_wrongly_pooled")


def validate_generation(generated, budget=8):
    require(isinstance(generated, dict) and isinstance(generated.get("response"), str)
            and generated.get("max_new_tokens") == budget and isinstance(generated.get("token_ids"), list)
            and all(type(value) is int and value >= 0 for value in generated["token_ids"])
            and type(generated.get("eos")) is bool and type(generated.get("truncated")) is bool
            and generated["truncated"] != generated["eos"]
            and generated.get("predicted_tokens") == len(generated["token_ids"]) + int(generated["eos"])
            and 1 <= generated["predicted_tokens"] <= budget, "raw_native_generation_differs")
    require((generated["eos"] and generated.get("stop_reason") == "eos"
             and type(generated.get("stop_token_id")) is int)
            or (not generated["eos"] and generated.get("stop_reason") == "max_new_tokens"
                and generated.get("stop_token_id") is None and len(generated["token_ids"]) == budget),
            "native_stop_metadata_differs")


def validate_data(protocol, dataset, *, binding=None, manifest=None, media=None, smoke=False):
    require(dataset in DATASETS, "unknown_evaluation_dataset")
    item = protocol["evaluation"]["datasets"][dataset]
    if smoke:
        require(all(value is not None for value in (binding, manifest, media)), "TRAIN_fixture_arguments_required")
        value = read(binding)
        require(value.get("purpose") == "TRAIN-engineering-only" and value.get("split") == "train"
                and value.get("questions") == 1 and value.get("manifest_sha256") == sha(manifest)
                and value.get("media_index_sha256") == sha(media), "single_TRAIN_fixture_binding_required")
    else:
        manifest, media, binding = item["manifest"], item["media_index"], item.get("binding")
        require(sha(manifest) == item["manifest_sha256"] and sha(media) == item["media_index_sha256"],
                "fixed_development_input_bytes_changed")
        value = {"split": "val", "questions": item["questions"]}
        require(value["questions"] == (600 if dataset == "nextqa" else 674), "complete_fixed_cohort_required")
        if dataset == "nextqa":
            require(binding and sha(binding) == item["binding_sha256"], "fixed_nextqa_binding_changed")
            value = read(binding)
            require(value.get("purpose") == "documented-lineage-disjoint-development"
                    and value.get("questions") == 600 and value.get("source_clusters") == 300
                    and value.get("project_wide_exposure_audit_complete") is False
                    and value.get("manifest_sha256") == sha(manifest)
                    and value.get("media_index_sha256") == sha(media), "scoped_reused_nextqa600_required")
    if binding:
        receipt = read(value["qualification_receipt_path"])
        require(sha(value["qualification_receipt_path"]) == value["qualification_receipt_sha256"]
                and receipt.get("complete") is True and receipt.get("passed") is True
                and receipt.get("no_selected_row_dropped") is True
                and receipt.get("minimum_actual_frames", 0) >= (256 if not smoke else 128),
                "complete_no_drop_media_receipt_required")
    return Path(manifest), Path(media), value, {
        "manifest_sha256": sha(manifest), "media_index_sha256": sha(media),
        "binding_sha256": sha(binding) if binding else None,
        "scope": "TRAIN-engineering-only" if smoke else "reused-diagnostic-development"}


def complete_populations(root, protocol_path):
    _package, protocol, package_sha = authenticate_package(protocol_path)
    root, runs, schedule = Path(root), {}, None
    for dataset in DATASETS:
        runs[dataset] = {}
        manifest, _media, data, data_identity = validate_data(protocol, dataset)
        rows = sorted((json.loads(line) for line in manifest.read_text().splitlines() if line.strip()), key=lambda row: row["id"])
        ids = [row["id"] for row in rows]
        require(len(ids) == len(set(ids)) == data["questions"], "complete_fixed_manifest_required")
        shared = None
        for name, (arm, read_mode) in CONFIGURATIONS.items():
            folder = root / "eval" / dataset / name
            run = read(folder / "run.json")
            require(run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
                    and run.get("protocol") == EVAL_PROTOCOL and run.get("package_sha256") == package_sha
                    and run.get("protocol_sha256") == sha(protocol_path)
                    and run.get("dataset") == dataset and run.get("arm") == arm
                    and run.get("read_mode") == read_mode and run.get("configuration") == name
                    and run.get("inference_geometry_migration") is (arm != read_mode) and run.get("smoke") is False
                    and run.get("ids") == ids and run.get("data") == data_identity,
                    "complete_evaluation_identity_differs")
            require(run.get("checkpoint_path") == str(Path(protocol["checkpoints"][arm]).resolve())
                    and sha(Path(run["checkpoint_path"]) / "complete.json") == run["checkpoint_complete_sha256"],
                    "evaluated_checkpoint_binding_changed")
            current = run["training_schedule_sha256"]
            require(schedule is None or current == schedule, "paired_training_schedules_differ")
            schedule = current
            observation = (run["ids"], run["videos"], run["producer"], run["model"], run["backend"])
            require(shared is None or shared == observation, "paired_input_or_backend_binding_differs")
            shared = observation
            expected = {hashlib.sha256(key.encode()).hexdigest() + ".json" for key in ids}
            require({path.name for path in (folder / "questions").glob("*.json")} == expected,
                    "all_six_complete_populations_required_before_quality")
            runs[dataset][name] = run
    return runs
