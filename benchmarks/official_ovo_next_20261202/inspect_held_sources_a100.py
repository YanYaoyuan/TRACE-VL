"""CPU-only diagnosis of exactly the two sealed OVO source holds.

No source modification, timestamp repair, exclusions, clip creation, or model
execution. Details and frame digests remain private on A100. A successful
diagnosis is not qualification and cannot override the previous census.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

EXPECTED = {"decode_error_output": 1, "nonincreasing_frame_pts": 1}
SOURCE_SNAPSHOT_SHA = "9df94ece5479088f63ab4ffba5bc379bf13f39e0706b2cf64d22835e67bb7958"
DECISION_SNAPSHOT_SHA = "df0cc55588b7b8df23ca9d116ada97b23f199619c32e25dcab5320548ed3d86c"
ANNOTATION_SHA = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"


def need(condition, code):
    if not condition:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical(value))


def stat(path):
    value = path.stat()
    return {"device": value.st_dev, "inode": value.st_ino, "bytes": value.st_size,
            "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def classify_stderr(raw):
    counts = Counter()
    for line in raw.decode("utf-8", errors="replace").lower().splitlines():
        if not line.strip():
            continue
        if "non monotonically increasing dts" in line or "non-monotonous dts" in line:
            category = "muxer_nonmonotonic_DTS"
        elif "error while decoding" in line or "decode_slice_header error" in line:
            category = "decoder_reported_error"
        elif "invalid" in line and "nal" in line:
            category = "invalid_NAL"
        elif "corrupt" in line:
            category = "corruption_reported"
        elif "invalid data found" in line:
            category = "invalid_data"
        else:
            category = "other_error_output"
        counts[category] += 1
    return dict(counts)


def pts_diagnostic(metadata):
    streams, frames = metadata.get("streams", []), metadata.get("frames", [])
    need(len(streams) == 1 and frames, "held_probe_missing_frames")
    base = Fraction(streams[0]["time_base"])
    raw = [frame.get("best_effort_timestamp") for frame in frames]
    need(all(type(tick) is int for tick in raw), "held_probe_missing_integer_PTS")
    differences = [right - left for left, right in zip(raw, raw[1:])]
    anomalies = [{"left_index": i, "right_index": i + 1,
                  "left_PTS": str(Fraction(raw[i]) * base),
                  "right_PTS": str(Fraction(raw[i + 1]) * base)}
                 for i, delta in enumerate(differences) if delta <= 0]
    return {"frame_count": len(raw), "time_base": str(base),
            "equal_adjacent_PTS": sum(delta == 0 for delta in differences),
            "decreasing_adjacent_PTS": sum(delta < 0 for delta in differences),
            "source_pts_strictly_increasing": all(delta > 0 for delta in differences),
            "anomalies_private": anomalies,
            "stream_metadata_private": streams[0], "format_metadata_private": metadata.get("format")}


def find_snapshot(private, filename, expected):
    matches = [path for path in (private / "snapshots").glob("*/" + filename) if sha(path) == expected]
    need(len(matches) == 1, "exact_sealed_snapshot_missing_or_ambiguous")
    return matches[0]


def sealed_unit(private, source):
    relative = source["source"]
    parent = private / "units" / digest(relative)
    candidates = [path for path in parent.iterdir() if path.is_dir()
                  and (path.name == source["binding_sha256"]
                       or path.name.startswith(source["binding_sha256"] + "-retry-"))]
    matched = []
    for folder in candidates:
        marker = read(folder / "complete.private.json")
        need(marker.get("complete") and marker.get("artifacts"), "unsealed_previous_attempt")
        for name, expected in marker["artifacts"].items():
            need(Path(name).name == name and sha(folder / name) == expected, "sealed_previous_artifact_changed")
        binding = read(folder / "binding.private.json")
        need(digest(binding) == source["binding_sha256"], "held_binding_hash_differs")
        if read(folder / "result.private.json") == source:
            matched.append(folder)
    need(len(matched) == 1, "exact_held_attempt_missing_or_ambiguous")
    return matched[0]


def framemd5(source, ffmpeg, destination, timeout):
    command = [ffmpeg, "-v", "error", "-xerror", "-nostdin", "-threads", "1", "-noautorotate",
               "-i", str(source), "-map", "0:v:0", "-an", "-vsync", "0", "-f", "framemd5", "-"]
    write_new(destination / "framemd5.private.command.json", command)
    started = time.monotonic()
    with (destination / "framemd5.private.stdout").open("xb") as out, (destination / "framemd5.private.stderr").open("xb") as err:
        try:
            process = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                     timeout=timeout, check=False)
            exit_code, timed_out = process.returncode, False
        except subprocess.TimeoutExpired:
            exit_code, timed_out = None, True
    output = destination / "framemd5.private.stdout"
    # Framemd5 hashes/counts describe an alternative output sink; they do not
    # resolve input-clock ambiguity or establish official MoviePy equivalence.
    rows = [line for line in output.read_text(errors="replace").splitlines()
            if line.strip() and not line.startswith("#")]
    stderr = (destination / "framemd5.private.stderr").read_bytes()
    return {"exit_code": exit_code, "timed_out": timed_out, "frames_reported": len(rows),
            "stderr_bytes": len(stderr), "stderr_categories": classify_stderr(stderr),
            "stdout_sha256": sha(output), "elapsed_seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Fresh dedicated result directory")
    parser.add_argument("--decode", action="store_true", help="Add bounded one-thread framemd5 diagnosis")
    parser.add_argument("--source-timeout-seconds", type=float, default=1800.)
    args = parser.parse_args()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_only_required")
    need(0 < args.source_timeout_seconds <= 3600, "invalid_per_source_budget")
    os.umask(0o077)
    census, private = args.census_root, args.census_root / "private"
    receipt_path = census / "export/source-receipt-001.json"
    receipt, common = read(receipt_path), read(private / "run-binding.private.json")
    need(receipt.get("complete") is True and receipt.get("anonymous") is True
         and receipt["annotation_sha256"] == ANNOTATION_SHA
         and receipt["private_sources_sha256"] == SOURCE_SNAPSHOT_SHA
         and receipt["private_decisions_sha256"] == DECISION_SNAPSHOT_SHA
         and receipt["run_binding_sha256"] == digest(common)
         and receipt["source_status_counts"] == {"held": 2, "passed": 642}
         and receipt["source_hold_reason_counts"] == EXPECTED, "exact_completed_two_hold_census_required")
    source_snapshot = find_snapshot(private, "sources.private.json", SOURCE_SNAPSHOT_SHA)
    decision_snapshot = find_snapshot(private, "decisions.private.json", DECISION_SNAPSHOT_SHA)
    sources = read(source_snapshot)["sources"]
    decisions = read(decision_snapshot)["decisions"]
    held = [source for source in sources if source["status"] == "held"]
    need(len(sources) == 644 and len(decisions) == 3035 and Counter(x["reason"] for x in held) == EXPECTED,
         "population_changed")
    source_root = Path(common["source_root"]).resolve()
    ffmpeg = common["toolchain"]["ffmpeg"]
    need(sha(ffmpeg["path"]) == ffmpeg["binary_sha256"], "pinned_ffmpeg_changed")
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    write_new(args.out / "private/run-binding.private.json", {
        "census_receipt_sha256": sha(receipt_path), "source_snapshot_sha256": SOURCE_SNAPSHOT_SHA,
        "script_sha256": sha(__file__), "decode_requested": args.decode,
        "source_timeout_seconds": args.source_timeout_seconds})
    summary, details = Counter(), []
    for ordinal, source in enumerate(held):
        unit = sealed_unit(private, source)
        path = (source_root / source["source"]).resolve()
        need(path.is_relative_to(source_root) and stat(path) == source["source_stat"]
             and sha(path) == source["source_sha256"], "original_source_changed")
        folder = args.out / "private" / f"held-{ordinal:02d}"
        folder.mkdir()
        probe = pts_diagnostic(read(unit / "probe.private.stdout"))
        decode_err = unit / "decode.private.stderr"
        previous_error = decode_err.read_bytes() if decode_err.is_file() else b""
        diagnostic = {"original_source_private": source, "previous_unit_private": str(unit),
                      "previous_decode_stderr_categories": classify_stderr(previous_error),
                      "PTS": probe,
                      "affected_decisions_private": [row for row in decisions if row["source"] == source["source"]]}
        if args.decode:
            diagnostic["framemd5"] = framemd5(path, ffmpeg["path"], folder, args.source_timeout_seconds)
            summary["framemd5_attempts"] += 1
            summary["framemd5_exit_zero"] += diagnostic["framemd5"]["exit_code"] == 0
            summary["framemd5_zero_stderr"] += diagnostic["framemd5"]["stderr_bytes"] == 0
            summary["framemd5_count_matches_probe"] += diagnostic["framemd5"]["frames_reported"] == probe["frame_count"]
        need(stat(path) == source["source_stat"] and sha(path) == source["source_sha256"], "source_changed_during_diagnosis")
        summary["original_duplicate_PTS_pairs"] += probe["equal_adjacent_PTS"]
        summary["original_decreasing_PTS_pairs"] += probe["decreasing_adjacent_PTS"]
        summary.update({"previous_" + key: value for key, value in classify_stderr(previous_error).items()})
        write_new(folder / "diagnostic.private.json", diagnostic)
        details.append(sha(folder / "diagnostic.private.json"))
    result = {"complete": True, "anonymous": True, "diagnostic_only": True,
              "census_receipt_sha256": sha(receipt_path), "script_sha256": sha(__file__),
              "sources_examined": 2, "all_census_sources_retained": 644,
              "all_census_decisions_retained": 3035, "original_hold_reason_counts": EXPECTED,
              "counts": dict(summary), "private_diagnostics_binding_sha256": digest(details),
              "source_mutation": False, "timestamps_rewritten": False, "clips_created": 0,
              "models_or_GPUs_used": False, "official_sources_newly_qualified": 0,
              "official_runner_admitted": False, "official_quality_result": False,
              "remaining": "Inspect private diagnoses; version any source repair/clock-policy change and rerun all affected source and clip admissions. No hold is waived."}
    write_new(args.out / "export/diagnostic-receipt.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Explicit sanitized hold codes may be public. An OS/library exception
        # can contain source addresses, so never print its message/traceback.
        code = str(error) if type(error) is ValueError and re.fullmatch(r"[a-z_]+", str(error)) else "diagnostic_failed"
        print(json.dumps({"complete": False, "diagnostic_only": True, "error_type": type(error).__name__,
                          "hold_code": code, "official_runner_admitted": False}))
        raise SystemExit(2)
