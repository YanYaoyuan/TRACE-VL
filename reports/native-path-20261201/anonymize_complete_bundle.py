"""Create an identifier-only anonymous native evidence derivative ON A100.

The complete original bundle and its already-passed independent audit stay on
the model host. No project/model imports, source manifests, media reads, decode
or network operations occur. Only this derivative and its passed audit/receipt
are eligible for transfer. The original identifier map is held in RAM only.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

HOST_ROOT = Path("/data/yyy")
COHORTS = {"nextqa": 1744, "ovo": 674}
SUBJECTS = {"initial_recent", "recent", "full"}
ROW_FIELDS = {"id", "source_group", "task", "gold", "option_count", "subjects"}
PREDICTION_FIELDS = {"answer", "option_logits", "choice", "gold_option_nll", "run",
                     "observation_sha256", "video_sha256", "actual_frames",
                     "observed_span_seconds", "query_time", "native_input_ids_sha256"}
BUNDLE_FIELDS = {"complete", "root", "status", "report", "results_markdown", "protocol",
                 "release", "inherited_assets", "costs", "evaluation_reports", "raw_evidence",
                 "prediction_hashes", "manifests", "optional_unary_source", "source_hashes",
                 "source_identity", "scope"}


def require(value, code):
    if not value:
        raise ValueError(code)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    # Exactly the existing independent verifier's ordered-ID encoding.
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def new_bytes(path, data):
    # Exclusive creation also refuses a symlink or a concurrent output writer.
    with Path(path).open("xb") as stream:
        stream.write(data)


def new_json(path, value):
    new_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def check_content_schema(value):
    """Refuse newly added raw TRAIN/prompt content rather than sanitize by guess."""
    forbidden = {"question", "questiontext", "prompt", "prompttext", "messages", "options",
                 "inputids", "questionidsbyrank", "trainrows", "trainingrows", "trainmanifest",
                 "trainingmanifest", "schedule", "metrics"}
    if isinstance(value, dict):
        for key, item in value.items():
            require(isinstance(key, str), "nonstring_metadata_key")
            token = re.sub(r"[^a-z]", "", key.casefold())
            if token in forbidden:
                # File hashes/paths and numeric counts are provenance, not rows.
                require(not isinstance(item, (dict, list)), "raw_training_or_question_content_present")
                if token in {"question", "questiontext", "prompt", "prompttext"}:
                    require(not isinstance(item, str), "raw_question_or_prompt_text_present")
            if token in {"ids", "questionids", "sourceids"}:
                require(not isinstance(item, (list, dict)), "raw_identifier_manifest_present")
            if token == "questions":
                require(not isinstance(item, (list, dict)), "raw_question_rows_present")
            check_content_schema(item)
    elif isinstance(value, list):
        for item in value:
            check_content_schema(item)
    elif isinstance(value, float):
        require(math.isfinite(value), "nonfinite_metadata_value")


def complete_gate(bundle):
    require(set(bundle) == BUNDLE_FIELDS, "unexpected_bundle_schema_refuse_unreviewed_content")
    require(bundle.get("complete") is True and bundle["report"].get("complete") is True
            and bundle["status"].get("stage") == "completed"
            and bundle["inherited_assets"].get("complete") is True,
            "original_bundle_not_all_complete")
    report = bundle["report"]
    require(report["training_audit"].get("passed") is True
            and bundle["source_identity"].get("weights_exported") is False,
            "training_audit_or_no_weights_gate_failed")
    for arm in ("recent", "full"):
        audit = report["training_audit"]["arms"][arm]
        require(audit.get("passed") is True and audit["checkpoint"]["update"] == 256
                and bool(audit["checkpoint"]["files"]) and audit["added_parameters"] == 0,
                "both_final_native_checkpoints_required")
    require(set(bundle["raw_evidence"]) == set(COHORTS), "raw_cohort_schema_changed")
    subjects = SUBJECTS | ({"unary"} if "datasets" in report["optional_t2_unary"] else set())
    for dataset, count in COHORTS.items():
        rows = bundle["raw_evidence"][dataset]
        require(len(rows) == count and len({row["id"] for row in rows}) == count,
                "raw_cohort_coverage_changed")
        for subject in SUBJECTS:
            marker = bundle["evaluation_reports"][dataset + "/" + subject]
            require(marker.get("completed") is True and marker["n"] == count,
                    "six_complete_cohort_markers_required")
        require(bundle["manifests"][dataset]["ordered_ids_sha256"] == object_sha([row["id"] for row in rows]),
                "original_ordered_id_binding_changed")
        for row in rows:
            require(set(row) == ROW_FIELDS and set(row["subjects"]) == subjects,
                    "unreviewed_raw_row_or_subject_schema")
            require(all(isinstance(row[key], str) and row[key] for key in ("id", "source_group", "task")),
                    "invalid_identifier_or_task_type")
            for prediction in row["subjects"].values():
                require(set(prediction) == PREDICTION_FIELDS, "unreviewed_prediction_content_schema")
    check_content_schema(bundle)


def mappings(bundle):
    scoped, all_choices, proofs = {}, {}, {}
    for dataset, rows in bundle["raw_evidence"].items():
        id_map = {row["id"]: f"{dataset}-row-{index:06d}" for index, row in enumerate(rows)}
        sources = sorted({row["source_group"] for row in rows})
        source_map = {source: f"{dataset}-source-{index:06d}" for index, source in enumerate(sources)}
        require(len(set(id_map.values())) == len(id_map)
                and len(set(source_map.values())) == len(source_map), "noninjective_ordinal_mapping")
        combined = {}
        for mapping in (id_map, source_map):
            for old, new in mapping.items():
                combined.setdefault(old, set()).add(new)
                all_choices.setdefault(old, set()).add(new)
        scoped[dataset] = (id_map, source_map, combined)
        proofs[dataset] = {"questions": len(rows), "source_clusters": len(sources),
                           "row_order_preserved": True, "source_lexicographic_order_preserved": True}
    return scoped, all_choices, proofs


def replace_exact(value, choices, scoped, context=None):
    """Replace exact identifier values/keys in ancillary metadata, never substrings."""
    def replacement(text):
        local = scoped[context][2] if context is not None else {}
        options = local.get(text, choices.get(text))
        if options is None:
            return text
        require(len(options) == 1, "ambiguous_identifier_in_ancillary_metadata")
        return next(iter(options))

    if isinstance(value, str):
        return replacement(value)
    if isinstance(value, list):
        return [replace_exact(item, choices, scoped, context) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            new_key = replacement(key)
            require(new_key not in result, "identifier_replacement_key_collision")
            child_context = key if key in COHORTS else context
            result[new_key] = replace_exact(item, choices, scoped, child_context)
        return result
    return value


def no_identifier_residue(value, original_identifiers):
    # Fail closed on any remaining literal, including an ID embedded in a path,
    # exception reason, Markdown or dictionary key. Do not mutate hashes or prose.
    pattern = re.compile("|".join(re.escape(item) for item in sorted(original_identifiers, key=lambda x: (-len(x), x))))
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            require(pattern.search(item) is None, "residual_original_identifier_detected_no_export")


def derive(bundle, original_sha, original_audit_sha, verifier_sha, script_sha):
    scoped, choices, proofs = mappings(bundle)
    derived = {key: replace_exact(copy.deepcopy(value), choices, scoped)
               for key, value in bundle.items() if key != "raw_evidence"}
    derived["raw_evidence"] = {}
    original_ordered, anonymous_ordered = {}, {}
    for dataset, rows in bundle["raw_evidence"].items():
        id_map, source_map, _ = scoped[dataset]
        new_rows = []
        for row in rows:
            item = copy.deepcopy(row)
            item["id"], item["source_group"] = id_map[row["id"]], source_map[row["source_group"]]
            require({k: v for k, v in row.items() if k not in ("id", "source_group")}
                    == {k: v for k, v in item.items() if k not in ("id", "source_group")},
                    "scientific_row_content_changed")
            new_rows.append(item)
        original_ordered[dataset] = bundle["manifests"][dataset]["ordered_ids_sha256"]
        anonymous_ordered[dataset] = object_sha([row["id"] for row in new_rows])
        derived["manifests"][dataset]["ordered_ids_sha256"] = anonymous_ordered[dataset]
        derived["raw_evidence"][dataset] = new_rows
        # Every stratum uses a subset of the same monotonic, fixed-width source
        # ranking, so seeded index draws preserve their exact cluster ordering.
        groups = [[True] * len(rows)]
        groups += [[row["task"] == task for row in rows] for task in sorted({row["task"] for row in rows})]
        if dataset == "ovo":
            groups += [[row["task"] in group["task_labels"] for row in rows]
                       for group in bundle["report"]["results"][dataset]["category_task_macros"].values()]
        for membership in groups:
            old_sources = sorted({row["source_group"] for row, selected in zip(rows, membership) if selected})
            new_sources = sorted({row["source_group"] for row, selected in zip(new_rows, membership) if selected})
            require([source_map[source] for source in old_sources] == new_sources,
                    "source_order_changed_in_bootstrap_stratum")
        proofs[dataset]["bootstrap_strata_checked"] = len(groups)
        require(derived["report"]["results"][dataset] == bundle["report"]["results"][dataset],
                "reported_results_or_task_labels_changed")
    provenance = {
        "protocol": "native-complete-evidence-identifier-anonymization-v1",
        "original_bundle_sha256": original_sha,
        "original_independent_audit_sha256": original_audit_sha,
        "unchanged_independent_verifier_sha256": verifier_sha,
        "anonymizer_sha256": script_sha,
        "original_ordered_ids_sha256": original_ordered,
        "anonymous_ordered_ids_sha256": anonymous_ordered,
        "cohorts": proofs,
        "identifier_map_exported": False,
        "original_bundle_modified": False,
        "raw_training_manifests_or_question_texts_included": False,
        "transformation": "Only raw row/source labels and exact occurrences in ancillary metadata are replaced; ordered-ID hashes are updated. Row order, predictions, numbers, task labels, media/observation/prompt hashes and original artifact hashes are retained.",
        "source_hash_scope": "Retained source/manifest/prediction hashes authenticate private original artifacts, not the derivative JSON serialization. The original ordered-ID hashes remain here, not as current anonymous ID bindings.",
        "privacy_scope": "Pseudonymous numeric-reproduction package, not a formal anonymity guarantee. Task labels, times, gold option indices, model predictions and media hashes are deliberately retained; external data could permit linkage. No question/option text, TRAIN rows or identifier lookup is exported.",
        "export_gate": "Transfer only when the separate unchanged independent-verifier audit and anonymization receipt both passed for these exact derivative bytes.",
    }
    derived["privacy_transformation"] = provenance
    derived["source_identity"]["privacy_derivative"] = {
        "protocol": provenance["protocol"], "original_bundle_sha256": original_sha,
        "original_ordered_ids_sha256": original_ordered,
        "anonymous_ordered_ids_sha256": anonymous_ordered,
    }
    for name in ("source_hashes", "release", "inherited_assets", "prediction_hashes"):
        require(derived[name] == bundle[name], "original_artifact_provenance_hashes_changed")
    for dataset in COHORTS:
        original_manifest = {k: v for k, v in bundle["manifests"][dataset].items() if k != "ordered_ids_sha256"}
        anonymous_manifest = {k: v for k, v in derived["manifests"][dataset].items() if k != "ordered_ids_sha256"}
        require(original_manifest == anonymous_manifest, "non_identifier_manifest_provenance_changed")
    no_identifier_residue(derived, choices)
    return derived, choices, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--original-audit", type=Path, required=True)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    require(30 <= args.timeout_seconds <= 900, "verifier_timeout_out_of_range")
    paths = {name: getattr(args, name).resolve() for name in
             ("bundle", "original_audit", "verifier", "out", "audit_out", "receipt")}
    require(all(path.is_relative_to(HOST_ROOT) for path in paths.values()), "run_only_on_recorded_a100_data_root")
    require(len(set(paths.values())) == len(paths), "input_output_paths_must_all_differ")
    for name in ("bundle", "original_audit", "verifier"):
        require(paths[name].is_file(), "required_private_source_missing")
    for name in ("out", "audit_out", "receipt"):
        require(not paths[name].exists() and not paths[name].with_name(paths[name].name + ".partial").exists(),
                "output_already_exists_preserve_existing_artifact")
        paths[name].parent.mkdir(parents=True, exist_ok=True)
    audit_work = paths["audit_out"].with_name(paths["audit_out"].name + ".private-work")
    require(not audit_work.exists(), "verifier_work_directory_already_exists")
    started = time.monotonic()
    receipt = {"complete": False, "passed": False, "ready_for_transfer": False,
               "protocol": "native-complete-evidence-identifier-anonymization-v1",
               "anonymizer_sha256": file_sha(__file__), "identifier_map_exported": False}
    try:
        original_sha, verifier_sha = file_sha(paths["bundle"]), file_sha(paths["verifier"])
        original_audit = read_json(paths["original_audit"])
        require(original_audit.get("complete") is True and original_audit.get("passed") is True
                and original_audit.get("failure_count") == 0
                and original_audit["bundle_sha256"] == original_sha
                and original_audit["verifier_sha256"] == verifier_sha,
                "same_original_bundle_must_already_pass_exact_independent_verifier")
        bundle = json.loads(gzip.decompress(paths["bundle"].read_bytes()))
        complete_gate(bundle)
        derived, old_identifiers, provenance = derive(bundle, original_sha,
            file_sha(paths["original_audit"]), verifier_sha, receipt["anonymizer_sha256"])
        compressed = gzip.compress(json.dumps(derived, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
        new_bytes(paths["out"], compressed)
        derivative_sha = hashlib.sha256(compressed).hexdigest()
        audit_work.mkdir(exist_ok=False)
        private_audit_path = audit_work / "audit.json"
        # Exact same source-only verifier, fresh CPU subprocess. No project imports.
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        run = subprocess.run([sys.executable, "-B", str(paths["verifier"]), str(paths["out"]),
                              "--out", str(private_audit_path)], env=env, capture_output=True,
                             timeout=args.timeout_seconds, check=False)
        require(run.returncode == 0 and private_audit_path.is_file(), "anonymous_bundle_verifier_failed_no_transfer")
        audit = read_json(private_audit_path)
        require(audit.get("complete") is True and audit.get("passed") is True
                and audit.get("failure_count") == 0 and audit["bundle_sha256"] == derivative_sha
                and audit["verifier_sha256"] == verifier_sha,
                "anonymous_verification_receipt_binding_failed_no_transfer")
        for name in ("cohort_rows", "raw_subject_predictions", "report_numeric_comparisons",
                     "exact_count_comparisons", "exact_boolean_comparisons", "raw_fp32_nll_comparisons"):
            require(audit[name] == original_audit[name], "anonymous_verifier_comparison_coverage_changed")
        no_identifier_residue(audit, old_identifiers)
        require(file_sha(paths["bundle"]) == original_sha and file_sha(paths["out"]) == derivative_sha
                and file_sha(paths["verifier"]) == verifier_sha,
                "source_or_derivative_changed_during_verification")
        # Publish the verifier's exact output bytes exclusively, without changing
        # its content or permitting its generic replace-write to clobber a file.
        new_bytes(paths["audit_out"], private_audit_path.read_bytes())
        receipt.update(complete=True, passed=True, ready_for_transfer=True,
            original_bundle_sha256=original_sha, anonymous_bundle_sha256=derivative_sha,
            anonymous_bundle_bytes=len(compressed), anonymous_audit_sha256=file_sha(paths["audit_out"]),
            unchanged_verifier_sha256=verifier_sha, original_bundle_preserved=True,
            original_ordered_ids_sha256=provenance["original_ordered_ids_sha256"],
            anonymous_ordered_ids_sha256=provenance["anonymous_ordered_ids_sha256"],
            cohort_order_proofs=provenance["cohorts"],
            report_numeric_comparisons=audit["report_numeric_comparisons"],
            exact_count_comparisons=audit["exact_count_comparisons"],
            raw_fp32_nll_comparisons=audit["raw_fp32_nll_comparisons"],
            maximum_report_numeric_error=audit["maximum_report_numeric_error"],
            scope=provenance["privacy_scope"])
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError,
            EOFError, zlib.error, subprocess.SubprocessError) as exc:
        # Do not expose raw IDs from JSON keys or exception messages.
        receipt.update(complete=True, passed=False, ready_for_transfer=False,
                       error_type=type(exc).__name__,
                       error_code=str(exc) if isinstance(exc, ValueError) and re.fullmatch(r"[a-z0-9_]+", str(exc))
                       else "private_transformation_or_verification_failed")
    receipt["elapsed_seconds"] = time.monotonic() - started
    new_json(paths["receipt"], receipt)
    print(json.dumps({key: receipt[key] for key in ("complete", "passed", "ready_for_transfer")}), flush=True)
    return 0 if receipt["ready_for_transfer"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
