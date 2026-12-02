"""Stdlib authentication for a prospective, exact-two-source MoviePy policy.

This never changes the original census or grants source-PTS qualification.
Passing permits an actual literal-MoviePy clip attempt, not final admission.
"""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path

INPUT_POLICY = "ovo-exact-two-held-literal-MoviePy-input-attempt-v2"
ANNOTATION_SHA = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
SOURCE_SNAPSHOT_SHA = "9df94ece5479088f63ab4ffba5bc379bf13f39e0706b2cf64d22835e67bb7958"
DECISION_SNAPSHOT_SHA = "df0cc55588b7b8df23ca9d116ada97b23f199619c32e25dcab5320548ed3d86c"
DIAGNOSTIC_CODE_SHA = "358829dd04d61945c6ba51c0dfe493d0c98e755856fb815264e4ec2bd4692e4b"
EXPECTED_REASONS = {"decode_error_output": 1, "nonincreasing_frame_pts": 1}
EXPECTED_COUNTS = {
    "framemd5_attempts": 2, "framemd5_exit_zero": 2, "framemd5_zero_stderr": 2,
    "framemd5_count_matches_probe": 2, "original_duplicate_PTS_pairs": 1,
    "original_decreasing_PTS_pairs": 0, "previous_muxer_nonmonotonic_DTS": 215,
}


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    return hashlib.sha256(raw).hexdigest()


def file_stat(path):
    value = Path(path).stat()
    return {"device": value.st_dev, "inode": value.st_ino, "bytes": value.st_size,
            "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def validate_diagnostic_receipt(value, *, census_sha):
    need(value.get("complete") is True and value.get("anonymous") is True
         and value.get("diagnostic_only") is True
         and value.get("census_receipt_sha256") == census_sha
         and value.get("script_sha256") == DIAGNOSTIC_CODE_SHA
         and value.get("sources_examined") == 2
         and value.get("all_census_sources_retained") == 644
         and value.get("all_census_decisions_retained") == 3035
         and value.get("original_hold_reason_counts") == EXPECTED_REASONS
         and value.get("source_mutation") is False and value.get("timestamps_rewritten") is False
         and value.get("clips_created") == 0 and value.get("official_sources_newly_qualified") == 0
         and value.get("official_runner_admitted") is False
         and value.get("official_quality_result") is False,
         "complete_bound_two_held_diagnostic_required")
    counts = value.get("counts", {})
    need(isinstance(counts, dict) and all(type(counts.get(key)) is int and counts[key] == expected
         for key, expected in EXPECTED_COUNTS.items())
         and not any(key.startswith("previous_") and key != "previous_muxer_nonmonotonic_DTS" and count
                     for key, count in counts.items()), "exact_supported_diagnostic_results_required")


def one_snapshot(private, name, expected):
    matches = [path for path in (private / "snapshots").glob("*/" + name) if sha(path) == expected]
    need(len(matches) == 1, "exact_original_snapshot_required")
    return matches[0]


def authenticate_held(census_root, diagnostic_root, expected_diagnostic_sha, sources, population):
    """Authenticate public pins and every private source/decoder evidence link."""
    census_root, diagnostic_root = Path(census_root).resolve(), Path(diagnostic_root).resolve()
    private = census_root / "private"
    census_path = census_root / "export/source-receipt-001.json"
    census, common = read(census_path), read(private / "run-binding.private.json")
    need(census.get("complete") is True and census.get("annotation_sha256") == ANNOTATION_SHA
         and census.get("private_sources_sha256") == SOURCE_SNAPSHOT_SHA
         and census.get("private_decisions_sha256") == DECISION_SNAPSHOT_SHA
         and census.get("source_status_counts") == {"held": 2, "passed": 642}
         and census.get("source_hold_reason_counts") == EXPECTED_REASONS
         and census.get("run_binding_sha256") == digest(common), "exact_original_census_required")
    source_path = one_snapshot(private, "sources.private.json", SOURCE_SNAPSHOT_SHA)
    decision_path = one_snapshot(private, "decisions.private.json", DECISION_SNAPSHOT_SHA)
    original_sources, original_decisions = read(source_path)["sources"], read(decision_path)["decisions"]
    need({value["source"]: value for value in original_sources} == sources
         and len(original_sources) == 644 and len(original_decisions) == len(population.decisions) == 3035
         and {value["decision_id"] for value in original_decisions}
             == {value.decision_id for value in population.decisions}, "original_population_binding_differs")
    held = {key: value for key, value in sources.items() if value["status"] == "held"}
    need(len(held) == 2 and Counter(value["reason"] for value in held.values()) == EXPECTED_REASONS,
         "only_exact_original_two_holds_supported")
    receipt_path = diagnostic_root / "export/diagnostic-receipt.json"
    need(sha(receipt_path) == expected_diagnostic_sha, "diagnostic_receipt_bytes_differ")
    receipt = read(receipt_path)
    validate_diagnostic_receipt(receipt, census_sha=sha(census_path))
    binding = read(diagnostic_root / "private/run-binding.private.json")
    need(binding.get("census_receipt_sha256") == sha(census_path)
         and binding.get("source_snapshot_sha256") == SOURCE_SNAPSHOT_SHA
         and binding.get("script_sha256") == DIAGNOSTIC_CODE_SHA
         and binding.get("decode_requested") is True, "private_diagnostic_binding_differs")
    decoder = common["toolchain"]["ffmpeg"]
    need(sha(decoder["path"]) == decoder["binary_sha256"], "original_diagnostic_decoder_changed")
    source_root = Path(common["source_root"]).resolve()
    details, seen, measured = [], set(), Counter()
    for folder in sorted((diagnostic_root / "private").glob("held-*")):
        detail_path = folder / "diagnostic.private.json"
        detail = read(detail_path)
        source = detail["original_source_private"]
        key = source["source"]
        need(key in held and key not in seen and source == held[key], "diagnostic_source_binding_differs")
        seen.add(key)
        source_file = (source_root / key).resolve()
        need(source_file.is_relative_to(source_root) and file_stat(source_file) == source["source_stat"]
             and sha(source_file) == source["source_sha256"]
             and file_stat(source_file) == source["source_stat"], "original_held_source_changed")
        unit = Path(detail["previous_unit_private"]).resolve()
        need(unit.is_relative_to(private / "units"), "diagnostic_unit_escaped_original_census")
        seal = read(unit / "complete.private.json")
        need(seal.get("complete") is True and seal.get("artifacts"), "original_held_unit_unsealed")
        for name, expected in seal["artifacts"].items():
            need(Path(name).name == name and sha(unit / name) == expected, "original_held_unit_changed")
        need(read(unit / "result.private.json") == source
             and digest(read(unit / "binding.private.json")) == source["binding_sha256"],
             "original_held_unit_binding_differs")
        affected = [row for row in original_decisions if row["source"] == key]
        need(detail.get("affected_decisions_private") == affected, "diagnostic_affected_decisions_differ")
        probe = read(unit / "probe.private.stdout")
        ticks = [frame.get("best_effort_timestamp") for frame in probe["frames"]]
        need(ticks and all(type(value) is int for value in ticks), "original_integer_PTS_missing")
        differences = [right - left for left, right in zip(ticks, ticks[1:])]
        pts = detail["PTS"]
        need(pts.get("frame_count") == len(ticks)
             and pts.get("equal_adjacent_PTS") == sum(value == 0 for value in differences)
             and pts.get("decreasing_adjacent_PTS") == sum(value < 0 for value in differences)
             and Fraction(pts["time_base"]) == Fraction(probe["streams"][0]["time_base"]),
             "private_original_PTS_diagnostic_differs")
        raw = folder / "framemd5.private.stdout"
        err = folder / "framemd5.private.stderr"
        decoded = detail.get("framemd5", {})
        expected_command = [decoder["path"], "-v", "error", "-xerror", "-nostdin", "-threads", "1",
                            "-noautorotate", "-i", str(source_file), "-map", "0:v:0", "-an",
                            "-vsync", "0", "-f", "framemd5", "-"]
        frame_count = sum(bool(line.strip()) and not line.startswith("#") for line in raw.read_text().splitlines())
        need(read(folder / "framemd5.private.command.json") == expected_command
             and decoded.get("exit_code") == 0 and decoded.get("timed_out") is False
             and decoded.get("stderr_bytes") == err.stat().st_size == 0
             and decoded.get("stderr_categories") == {}
             and decoded.get("frames_reported") == frame_count == len(ticks)
             and decoded.get("stdout_sha256") == sha(raw), "complete_clean_held_framemd5_required")
        measured.update({"framemd5_attempts": 1, "framemd5_exit_zero": 1, "framemd5_zero_stderr": 1,
                         "framemd5_count_matches_probe": 1,
                         "original_duplicate_PTS_pairs": pts["equal_adjacent_PTS"],
                         "original_decreasing_PTS_pairs": pts["decreasing_adjacent_PTS"]})
        measured.update({"previous_" + name: count for name, count in detail["previous_decode_stderr_categories"].items()})
        details.append(sha(detail_path))
    need(seen == set(held) and dict(measured) == receipt["counts"]
         and digest(details) == receipt["private_diagnostics_binding_sha256"],
         "private_diagnostic_evidence_not_bound_to_receipt")
    return set(held), {"input_policy": INPUT_POLICY, "diagnostic_receipt_sha256": expected_diagnostic_sha,
                       "census_receipt_sha256": sha(census_path), "source_snapshot_sha256": SOURCE_SNAPSHOT_SHA,
                       "decision_snapshot_sha256": DECISION_SNAPSHOT_SHA,
                       "private_diagnostics_binding_sha256": receipt["private_diagnostics_binding_sha256"],
                       "held_sources_permitted_to_attempt": 2, "original_census_unchanged": True,
                       "original_source_PTS_qualification_granted": False}
