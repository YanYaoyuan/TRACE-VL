"""Use the pinned official raw scorer only after every retained decision exists."""
import argparse
import hashlib
import json
from pathlib import Path

from common import SUBJECTS, authenticate, digest, need, read, sha, write_new
from run_benchmark import population


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "adapter-dir", "annotation", "root", "out"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    protocol, package_sha = authenticate(args.protocol)
    adapter, dataset = population(args.adapter_dir, args.annotation, protocol)
    expected_ids = [decision.decision_id for decision in dataset.decisions]
    expected_files = {hashlib.sha256(key.encode()).hexdigest() + ".json" for key in expected_ids}
    runs = {}
    # Metadata and coverage of all three subjects precede score reads.
    shared = None
    for subject in SUBJECTS:
        folder = Path(args.root) / subject
        run = read(folder / "run.json")
        need(run.get("id") == digest({key: value for key, value in run.items() if key != "id"})
             and run.get("subject") == subject and run.get("ids") == expected_ids
             and run.get("package_sha256") == package_sha and run.get("protocol_sha256") == sha(args.protocol)
             and {path.name for path in (folder / "questions").glob("*.json")} == expected_files,
             "all_three_full3035_populations_required_before_score")
        binding = (run["input_manifest_sha256"], run["admission_sha256"], run["annotation_sha256"])
        need(shared is None or binding == shared, "same_official_inputs_and_admission_required")
        shared, runs[subject] = binding, run
    reports = {}
    for subject in SUBJECTS:
        folder, run = Path(args.root) / subject, runs[subject]
        predictions = []
        for key in expected_ids:
            value = read(folder / "questions" / (hashlib.sha256(key.encode()).hexdigest() + ".json"))
            need(value.get("run") == run["id"] and value.get("request_id") == key
                 and value.get("raw_response") == value["generation"]["response"], "raw_prediction_identity_differs")
            predictions.append({"decision_id": key, "response": value["raw_response"]})
        reports[subject] = adapter.score_complete(dataset, predictions)
        write_new(folder / "upstream-compatible-private-results.json", adapter.upstream_result_bundle(dataset, predictions))
    result = {"complete": True, "all3035_decisions_per_subject_retained": True, "subjects": reports,
        "protocol_sha256": sha(args.protocol), "package_sha256": package_sha,
        "formula": "Pinned OVOBenchScore raw-response formula; unchanged full task/category macros",
        "new_architecture_or_memory_claim": False, "training_overlap_audit_still_required_for_paper_claim": True,
        "official_submission_or_author_bit_identical_clips_claimed": False}
    write_new(args.out, result)
    print(json.dumps({"complete": True, "report_sha256": sha(args.out)}))


if __name__ == "__main__":
    main()
