"""Select one existing TRAIN full-prefix fixture before model execution."""
import argparse
import json
import math
from pathlib import Path

from contract import authenticate_package, read, require, sha, validate_binding, write

TRAIN = Path("/data/yyy/tracevl-runs/native-calibration-20261201-001/train.jsonl")
MEDIA = TRAIN.with_name("train-media-index.json")
TRAIN_SHA = "242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4"
MEDIA_SHA = "82ca359beadc901f6fa9510a9ec03a9e3bb98e78bb8841ccb64b6f05aa9c1eef"


def prepare(out):
    _package, protocol, package_sha = authenticate_package()
    out = Path(out)
    if (out / "binding.json").exists():
        validate_binding(out / "binding.json", out / "train.jsonl", out / "media-index.json", smoke=True)
        return
    require(sha(TRAIN) == TRAIN_SHA and sha(MEDIA) == MEDIA_SHA, "pinned_existing_TRAIN_assets_changed")
    payload = read(MEDIA)
    index = payload.get("videos", payload)
    rows = sorted((json.loads(line) for line in TRAIN.read_text().splitlines() if line.strip()), key=lambda r: r["id"])
    selected = None
    for row in rows:
        if row.get("split") != "train" or "options" not in row:
            continue
        video = str((TRAIN.parent / row["video"]).resolve())
        item = index.get(video)
        if not item:
            continue
        metadata = item["metadata"]
        values = [frame.get("best_effort_timestamp_time") for frame in metadata["frames"]]
        if any(value in (None, "N/A") for value in values):
            continue
        pts = [float(value) for value in values]
        if (not pts or not all(math.isfinite(t) for t in pts)
                or any(a >= b for a, b in zip(pts, pts[1:]))):
            continue
        times = [t - pts[0] for t in pts]
        observation = row.get("observation", {})
        start = float(observation.get("start", 0.))
        endpoint = observation.get("end", "video_end")
        endpoint = times[-1] if endpoint == "video_end" else float(endpoint)
        query = row.get("query_time")
        query = endpoint if query is None and row.get("protocol") == "offline" else query
        if query is None or min(endpoint, float(query)) < times[-1] - .05:
            continue
        available = sum(start <= t <= min(endpoint, float(query)) for t in times)
        stream = metadata["streams"][0]
        scale = math.sqrt(protocol["pixels"] / (stream["height"] * stream["width"]))
        merged = [max(1, round(stream[dimension] * scale / 32)) for dimension in ("height", "width")]
        if available >= 256 and min(merged) >= 4:
            selected = {**row, "video": video}, item, available, merged
            break
    require(selected is not None, "no_unmodified_full_endpoint_TRAIN_fixture_reaches256_frames_and_grid4")
    row, item, available, merged = selected
    stat = Path(row["video"]).stat()
    require(("bytes" not in item or item["bytes"] == stat.st_size)
            and ("mtime_ns" not in item or item["mtime_ns"] == stat.st_mtime_ns)
            and sha(row["video"]) == item["sha256"], "qualified_TRAIN_source_changed")
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text(json.dumps(row, allow_nan=False) + "\n")
    write(out / "media-index.json", {"videos": {row["video"]: item}})
    write(out / "qualification.json", {"complete": True, "passed": True,
        "no_selected_row_dropped": True, "minimum_actual_frames": 256,
        "eligible_actual_source_frames": available, "merged_native_grid": merged,
        "selection": "first existing TRAIN id with unmodified full endpoint, >=256 causal PTS, and fitting grid4",
        "metadata_only_qualification": True, "actual_selected_RGB_decode_and_model_admission_pending": True,
        "original_TRAIN_manifest_sha256": TRAIN_SHA, "original_media_index_sha256": MEDIA_SHA,
        "package_sha256": package_sha, "models_or_GPUs_used": False})
    binding = {"purpose": "TRAIN-engineering-only", "split": "train", "questions": 1, "source_clusters": 1,
        "manifest_sha256": sha(out / "train.jsonl"), "media_index_sha256": sha(out / "media-index.json"),
        "qualification_receipt_path": str((out / "qualification.json").resolve()),
        "qualification_receipt_sha256": sha(out / "qualification.json")}
    write(out / "binding.json", binding)
    print(json.dumps({"TRAIN_fixture_prepared": True, "full_frame_admission_required": 256,
        "metadata_only": True, "model_quality_read": False}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out)
