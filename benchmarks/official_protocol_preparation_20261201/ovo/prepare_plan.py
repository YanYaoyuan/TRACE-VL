"""Future CPU metadata-only plan builder. No decode, download or VLM execution.

The detailed plan is PRIVATE (source addresses/decision IDs). The receipt is
anonymous aggregate metadata. This file is draft source, not an executed run.
"""
import argparse
import hashlib
import json
from pathlib import Path

from protocol import ANNOTATION_BLOB, REVISION, UPSTREAM_BLOBS, OVOProtocol, clip_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotation", "source-root", "clip-root", "private-plan", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.private_plan.resolve() == args.receipt.resolve():
        raise ValueError("private plan and anonymous receipt must differ")
    if args.private_plan.exists() or args.receipt.exists():
        raise FileExistsError("new output files required; never overwrite previous evidence")
    population = OVOProtocol().load_pinned_population(args.annotation)
    plan = clip_plan(population, source_root=args.source_root, clip_root=args.clip_root)
    args.private_plan.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode()
    with args.private_plan.open("xb") as stream:
        stream.write(raw)
    receipt = {"complete": True, "metadata_only": True, "anonymous": True,
               "upstream_revision": REVISION, "upstream_git_blobs": UPSTREAM_BLOBS,
               "annotation_git_blob": ANNOTATION_BLOB, "annotation_sha256": population.annotation_sha256,
               "statistics": dict(population.statistics), "private_plan_sha256": hashlib.sha256(raw).hexdigest(),
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "protocol_source_sha256": hashlib.sha256(Path(__file__).with_name("protocol.py").read_bytes()).hexdigest(),
               "media_read_or_hashed": False, "clips_created": False, "models_run": False,
               "official_ready": False, "readme_3100_is_not_this_pinned_expanded_population": True,
               "remaining": ["all-media integrity/duration/PTS qualification", "all 3035 admitted clips",
                             "fixed native prompt/generation/sampling adapter and early-prefix coverage",
                             "actual training/source overlap audit", "complete raw-generation protocol admission"]}
    with args.receipt.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"complete": True, "decisions_planned": len(plan), "official_ready": False}))


if __name__ == "__main__":
    main()
