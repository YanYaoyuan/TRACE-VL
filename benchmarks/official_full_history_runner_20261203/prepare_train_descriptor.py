"""Build one existing TRAIN-derived literal MoviePy prefix; CPU only."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

from common import authenticate, need, read, sha
from descriptor import CORE_SHA, TRAIN_MANIFEST_SHA, seal_descriptor

FIXTURE = Path("/data/yyy/tracevl-runs/f-input-budget-20261202-002/TRAIN-fixture")
TRAIN = Path("/data/yyy/tracevl-runs/native-calibration-20261201-001/train.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "moviepy-core", "admission", "admission-sha256", "out"):
        parser.add_argument("--" + name, required=True, type=Path if name != "admission-sha256" else str)
    parser.add_argument("--fixture", type=Path, default=FIXTURE / "train.jsonl")
    parser.add_argument("--fixture-media", type=Path, default=FIXTURE / "media-index.json")
    parser.add_argument("--train-manifest", type=Path, default=TRAIN)
    args = parser.parse_args()
    args.out = args.out.resolve()
    os.umask(0o077)
    protocol, _package = authenticate(args.protocol)
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not args.out.exists(), "fresh_CPU_only_TRAIN_prefix_required")
    admission = read(args.admission)
    need(sha(args.admission) == args.admission_sha256
         and args.admission_sha256 in protocol["allowed_clock_admission_sha256"]
         and admission.get("complete") is True and admission.get("passed") is True
         and sha(args.moviepy_core) == CORE_SHA
         and admission.get("source_files", {}).get("moviepy_clip_core.py") == CORE_SHA,
         "registered_exact_MoviePy_core_and_admission_required")
    need(sha(args.train_manifest) == TRAIN_MANIFEST_SHA, "pinned_existing_TRAIN_manifest_changed")
    rows = [json.loads(line) for line in args.fixture.read_text().splitlines() if line.strip()]
    need(len(rows) == 1 and rows[0].get("split") == "train", "one_existing_TRAIN_fixture_required")
    row = rows[0]
    original = [value for value in (json.loads(line) for line in args.train_manifest.read_text().splitlines() if line.strip())
                if value["id"] == row["id"]]
    need(len(original) == 1 and original[0] == row, "fixture_differs_from_existing_TRAIN_row")
    payload = read(args.fixture_media)
    media = payload.get("videos", payload)[row["video"]]
    need(sha(row["video"]) == media["sha256"] == row["media_sha256"], "existing_TRAIN_source_bytes_changed")
    spec = importlib.util.spec_from_file_location("official_full_history_exact_moviepy_core", args.moviepy_core)
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    spec.loader.exec_module(core)
    runtime = core.runtime_identity()
    need(runtime == admission["runtime"], "exact_admitted_MoviePy_runtime_required")
    for tool in admission["tools"].values():
        need(sha(tool["path"]) == tool["sha256"], "admitted_clip_decoder_or_probe_changed")
    args.out.mkdir(parents=True, mode=0o700)
    core.build_clip(Path(row["video"]), 8.0, args.out / "TRAIN-prefix.mp4", args.out / "work", runtime,
        admission["tools"]["ffmpeg"]["path"], admission["tools"]["ffprobe"]["path"], source_digest=media["sha256"])
    seal_descriptor(clip=args.out / "TRAIN-prefix.mp4", work=args.out / "work", admission=args.admission,
        producer_sha256=admission["source_files"]["produce_official_moviepy_a100.py"], decision_id="TRAIN-fixture-only",
        purpose="TRAIN-engineering-only", out=args.out / "descriptor.json", protocol=protocol,
        train_manifest=args.train_manifest, train_row_id=row["id"], creation_source_sha256=sha(__file__))
    print(json.dumps({"complete": True, "TRAIN_only": True, "descriptor_sha256": sha(args.out / "descriptor.json"),
                      "benchmark_questions_read": 0, "models_or_GPUs_used": False}))


if __name__ == "__main__":
    main()
