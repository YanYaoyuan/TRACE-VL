"""A100-only private materialization for the authorized matched calibration pilot.

This source is not deployed or executed. Default qualifier remains read-only.
No model, training, source modification or cache publication happens here.
"""

import argparse
import json
import socket
from pathlib import Path

from qualify import qualify, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent-probes", type=Path, required=True)
    parser.add_argument("--external-data", type=Path, required=True)
    parser.add_argument("--media-index", type=Path)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--probe-timeout", type=int, default=600)
    args = parser.parse_args()
    if socket.gethostname() != "VM-96-2-ubuntu" or not args.private_root.resolve().is_relative_to(Path("/data/yyy")):
        raise RuntimeError("private TRAIN assets must stay on the named A100 host under /data/yyy")
    if args.private_root.exists():
        raise RuntimeError("never overwrite a previous private plan")
    if not 1 <= args.workers <= 8 or not 30 <= args.probe_timeout <= 600:
        raise ValueError("bounded CPU resources required")
    try:
        summary, rows, media, schedule = qualify(args)
    except Exception as error:
        print(json.dumps({"complete": True, "passed": False, "error_type": type(error).__name__,
                          "status": "held_no_assets_published"}))
        return 2
    if not summary["passed"]:
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 2
    args.private_root.mkdir(parents=True, exist_ok=False)
    (args.private_root / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    for name, value in (("train-media-index.json", media), ("schedule.json", schedule), ("qualification.json", summary)):
        (args.private_root / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    expected = {"train.jsonl": summary["selected_manifest_sha256"],
                "train-media-index.json": summary["training_media_index_sha256"],
                "schedule.json": summary["schedule_sha256"]}
    if any(sha(args.private_root / name) != value for name, value in expected.items()):
        raise RuntimeError("private publication hashes differ; no training admission")
    (args.private_root / "complete.json").write_text(json.dumps({"complete": True, "files": expected}, indent=2) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
