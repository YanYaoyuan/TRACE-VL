"""Exact sealed MoviePy output -> encoded-clock native metadata; stdlib only."""
import argparse
from fractions import Fraction
import math
import os
from pathlib import Path

from common import authenticate, digest, need, read, sha, write_new

SCHEMA = "official-ovo-moviepy-encoded-clip-v1"
CORE_SHA = "d718df29864cd5f43883fde76cfcf0907213e2d9cbbfda19989074fee3fb958c"
CORE_POLICY = "ovo-literal-moviepy-prefix-encoded-clock-v1"
TRAIN_MANIFEST_SHA = "242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4"


def artifact(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def load_descriptor(path, protocol):
    value = read(path)
    need(value.get("schema") == SCHEMA and value.get("purpose") in ("TRAIN-engineering-only", "benchmark")
         and isinstance(value.get("decision_id"), str) and value["decision_id"]
         and value.get("id") == digest({k: v for k, v in value.items() if k != "id"}), "encoded_descriptor_identity_differs")
    for item in value["artifacts"].values():
        need(sha(item["path"]) == item["sha256"], "encoded_descriptor_artifact_changed")
    artifacts = value["artifacts"]
    receipt, admission = read(artifacts["receipt"]["path"]), read(artifacts["clock_admission"]["path"])
    creator = sha(Path(__file__).with_name("prepare_train_descriptor.py")) if value["purpose"] == "TRAIN-engineering-only" else value["producer_sha256"]
    need(value.get("clip_creation_source_sha256") == creator, "actual_clip_creation_source_identity_differs")
    need(artifacts["clock_admission"]["sha256"] in protocol["allowed_clock_admission_sha256"]
         and admission.get("complete") is True and admission.get("passed") is True
         and admission.get("engineering_only") is True and admission.get("policy") == CORE_POLICY
         and len(admission.get("cases", [])) == 6
         and admission.get("actual_reader_iterator_and_decoded_output_compared") is True
         and admission.get("source_files", {}).get("moviepy_clip_core.py") == CORE_SHA
         and admission.get("source_files", {}).get("produce_official_moviepy_a100.py") == value["producer_sha256"]
         and admission.get("runtime", {}).get("versions", {}).get("moviepy") == "1.0.3"
         and receipt.get("runtime_id") == admission["runtime"]["id"], "registered_actual_MoviePy_admission_required")
    metadata = read(artifacts["metadata"]["path"])
    need(receipt.get("policy") == CORE_POLICY and receipt.get("encoded_sha256") == artifacts["clip"]["sha256"]
         and receipt.get("encoded_bytes") == Path(artifacts["clip"]["path"]).stat().st_size
         and receipt.get("encoded_PTS_strict") is True and receipt.get("independent_full_decode_passed") is True
         and receipt.get("minimum_four_actual_output_frames") is True
         and len(metadata.get("streams", [])) == 1, "sealed_MoviePy_clip_qualification_required")
    annotation, reader, endpoint = (receipt[key] for key in ("annotation_time", "MoviePy_reader_duration", "MoviePy_clamped_source_endpoint"))
    need(all(type(number) in (int, float) and math.isfinite(number) for number in (annotation, reader, endpoint))
         and annotation >= 0 and reader > 0 and receipt["requested_ceil_seconds"] == math.ceil(annotation)
         and endpoint == min(math.ceil(annotation), reader) and endpoint > 0,
         "unchanged_annotation_ceil_MoviePy_clamp_required")
    stream = metadata["streams"][0]
    base = Fraction(stream["time_base"])
    ticks = [frame.get("best_effort_timestamp") for frame in metadata.get("frames", [])]
    need(base > 0 and len(ticks) >= 4 and all(type(tick) is int for tick in ticks)
         and all(a < b for a, b in zip(ticks, ticks[1:])), "strict_actual_encoded_integer_PTS_required")
    points = [tick * base for tick in ticks]
    duration = Fraction(stream["duration_ts"]) * base if type(stream.get("duration_ts")) is int else Fraction(stream["duration"])
    need(points[0] >= 0 and duration > points[-1]
         and str(base) == receipt["encoded_time_base"] and str(points[0]) == receipt["encoded_first_PTS"]
         and str(points[-1]) == receipt["encoded_last_PTS"] and str(duration) == receipt["encoded_video_duration"]
         and len(ticks) == receipt["encoded_frame_count"] == receipt["MoviePy_iterator_frame_count"]
         and receipt["whole_encoded_prefix_query_clock"] == float(duration), "actual_encoded_clock_receipt_differs")
    decoded = Path(artifacts["decode_frames"]["path"]).read_text().splitlines()
    need(Path(artifacts["decode_stderr"]["path"]).stat().st_size == 0
         and sum(bool(line.strip()) and not line.startswith("#") for line in decoded) == len(ticks),
         "sealed_full_decode_frame_evidence_differs")
    command = read(artifacts["decode_command"]["path"])
    tools = admission["tools"]
    expected = [tools["ffmpeg"]["path"], "-v", "error", "-xerror", "-nostdin", "-threads", "1", "-noautorotate",
                "-i", str(Path(artifacts["receipt"]["path"]).parent / "prefix.pending.mp4"),
                "-map", "0:v:0", "-an", "-vsync", "0", "-f", "framemd5", "-"]
    need(command == expected, "sealed_encoded_decode_command_differs")
    if value["purpose"] == "TRAIN-engineering-only":
        train = value.get("TRAIN_provenance", {})
        need(sha(train["manifest"]) == train.get("manifest_sha256") == TRAIN_MANIFEST_SHA,
             "pinned_existing_TRAIN_provenance_required")
        rows = [row for row in (read_json_line(line) for line in Path(train["manifest"]).read_text().splitlines() if line.strip())
                if row.get("id") == train.get("row_id")]
        need(len(rows) == 1 and rows[0].get("split") == "train"
             and rows[0].get("media_sha256") == receipt["source_sha256"], "TRAIN_descriptor_source_not_in_manifest")
    # Native decoder consumes decimal timestamp strings. Preserve original
    # integer ticks/time base and bridge only the encoded clock in memory.
    bridged = {**metadata, "frames": [{**frame, "best_effort_timestamp_time": repr(float(tick * base))}
                                      for frame, tick in zip(metadata["frames"], ticks, strict=True)]}
    normalized = [float(point) - float(points[0]) for point in points]
    steps = min(64, len(ticks) // 2)
    plan = {"steps": steps, "frames": 2 * steps, "eligible_indices": tuple(range(len(ticks))),
            "normalized_pts": normalized, "query_clip_seconds": float(duration),
            "decode_end_inclusive_seconds": normalized[-1], "clock": "whole-qualified-MoviePy-encoded-prefix",
            "end_exclusive": True, "original_source_affine_mapping_claimed": False}
    clocks = {key: receipt[key] for key in ("annotation_time", "requested_ceil_seconds", "MoviePy_reader_duration",
        "MoviePy_clamped_source_endpoint", "encoded_time_base", "encoded_first_PTS", "encoded_last_PTS",
        "encoded_video_duration", "whole_encoded_prefix_query_clock", "MoviePy_warning_count")}
    return value, bridged, plan, clocks


def read_json_line(line):
    import json
    return json.loads(line)


def seal_descriptor(*, clip, work, admission, producer_sha256, decision_id, purpose, out, protocol,
                    train_manifest=None, train_row_id=None, creation_source_sha256=None):
    work = Path(work)
    value = {"schema": SCHEMA, "purpose": purpose, "decision_id": decision_id,
        "producer_sha256": producer_sha256,
        "clip_creation_source_sha256": creation_source_sha256 or producer_sha256,
        "artifacts": {"clip": artifact(clip),
            "receipt": artifact(work / "clip-receipt.private.json"), "metadata": artifact(work / "encoded_probe.private.stdout"),
            "decode_frames": artifact(work / "encoded_decode.private.stdout"),
            "decode_stderr": artifact(work / "encoded_decode.private.stderr"),
            "decode_command": artifact(work / "encoded_decode.private.command.json"), "clock_admission": artifact(admission)}}
    if purpose == "TRAIN-engineering-only":
        value["TRAIN_provenance"] = {"manifest": str(Path(train_manifest).resolve()),
                                     "manifest_sha256": sha(train_manifest), "row_id": train_row_id}
    value["id"] = digest(value)
    # Validate a staged descriptor before publishing the requested immutable file.
    temporary = Path(out).with_name(Path(out).name + ".validation-private.json")
    need(not temporary.exists() and not Path(out).exists(), "fresh_descriptor_output_required")
    write_new(temporary, value)
    try:
        load_descriptor(temporary, protocol)
        write_new(out, value)
    finally:
        temporary.unlink()
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "clip", "work", "admission", "producer-sha256", "decision-id", "purpose", "out"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--train-manifest")
    parser.add_argument("--train-row-id")
    args = parser.parse_args()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_only_descriptor_composition_required")
    protocol, _package = authenticate(args.protocol)
    seal_descriptor(clip=args.clip, work=args.work, admission=args.admission, producer_sha256=args.producer_sha256,
        decision_id=args.decision_id, purpose=args.purpose, out=args.out, protocol=protocol,
        train_manifest=args.train_manifest, train_row_id=args.train_row_id)
