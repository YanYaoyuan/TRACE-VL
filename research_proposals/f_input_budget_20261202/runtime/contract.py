"""Stdlib contract helpers; importing this module never imports models."""
import hashlib
import json
from pathlib import Path

ARMS = ("A128_grid4", "B128_full", "C256_grid4", "D256_full")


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
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def authenticate_package():
    root = Path(__file__).resolve().parent
    manifest = read(root / "source-manifest.json")
    for name, expected in manifest["files"].items():
        require(Path(name).name == name and sha(root / name) == expected, "bottleneck_source_changed")
    protocol = read(root / "protocol.json")
    require(tuple(protocol["arms"]) == ARMS and protocol["inference_only"] is True
            and protocol["new_trainable_parameters"] == 0, "frozen_four_arm_protocol_required")
    return root, protocol, sha(root / "source-manifest.json")


def validate_binding(binding, manifest, media, *, smoke=False):
    value = read(binding)
    require(value.get("manifest_sha256") == sha(manifest)
            and value.get("media_index_sha256") == sha(media), "data_binding_bytes_changed")
    purpose = "TRAIN-engineering-only" if smoke else "documented-lineage-disjoint-development"
    require(value.get("purpose") == purpose and value.get("split") == ("train" if smoke else "val")
            and type(value.get("questions")) is int and value["questions"] > 0
            and type(value.get("source_clusters")) is int and value["source_clusters"] > 0,
            "cohort_purpose_or_size_differs")
    if smoke:
        require(value["questions"] == 1, "single_TRAIN_smoke_fixture_required")
    else:
        require(value.get("independent_from_current_F_training_and_documented_development") is True
                and value.get("project_wide_exposure_audit_complete") is False
                and value.get("project_unknown_legacy_archive_audit_pending") is True
                and "independent_from_prior_training_and_development" not in value
                and value["source_clusters"] >= 300, "documented_lineage_300_source_development_required")
    receipt = Path(value["qualification_receipt_path"])
    require(sha(receipt) == value.get("qualification_receipt_sha256"), "qualification_receipt_changed")
    qualification = read(receipt)
    require(qualification.get("complete") is True and qualification.get("passed") is True
            and qualification.get("no_selected_row_dropped") is True
            and qualification.get("minimum_actual_frames", 0) >= 256,
            "complete_no_drop_media_qualification_required")
    if not smoke:
        require(qualification.get("exposure_scope")
                == "documented-current-F-lineage-plus-documented-mainline-development-v1"
                and qualification.get("project_wide_exposure_audit_complete") is False
                and qualification.get("project_unknown_legacy_archive_audit_pending") is True
                and all(type(qualification.get(key)) is int and qualification[key] == 0 for key in (
                    "documented_training_source_overlap", "documented_development_source_overlap",
                    "documented_training_exact_byte_overlap", "documented_development_exact_byte_overlap")),
                "documented_lineage_source_exclusion_not_established")
    return value


def complete_populations(root, binding, package_sha):
    """Identity+file coverage only; never inspect prediction scores here."""
    root, expected_ids = Path(root), None
    runs = {}
    for arm in ARMS:
        folder = root / "eval" / arm
        run = read(folder / "run.json")
        ids = run.get("ids", [])
        require(run.get("id") == digest({k: v for k, v in run.items() if k != "id"})
                and run.get("arm") == arm and run.get("package_sha256") == package_sha
                and run.get("data_binding_sha256") == sha(binding)
                and len(ids) == len(set(ids)) == read(binding)["questions"], "one_full_arm_identity_differs")
        require(expected_ids is None or ids == expected_ids, "paired_question_order_differs")
        expected_ids = ids
        names = {hashlib.sha256(key.encode()).hexdigest() + ".json" for key in ids}
        require({p.name for p in (folder / "questions").glob("*.json")} == names,
                "all_four_complete_populations_required")
        runs[arm] = run
    return runs
