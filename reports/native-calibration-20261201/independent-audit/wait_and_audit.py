"""CPU sidecar: wait on completed controller/hash, then audit and bundle once.

Polls completion metadata only. No partial QA metrics, GPU use, frozen-source
edits, unrelated-process control or network publication.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from independent_final_audit import read, require, sha

OUTPUT_DIR = None


def state(path, **value):
    value["observed_unix"] = time.time()
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("audit_contract.json"))
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--wait-timeout-seconds", type=int, default=172800)
    parser.add_argument("--audit-timeout-seconds", type=int, default=7200)
    args = parser.parse_args()
    require(1 <= args.poll_seconds <= 60 and 60 <= args.wait_timeout_seconds <= 604800,
            "bounded_metadata_wait_required")
    require(60 <= args.audit_timeout_seconds <= 14400, "bounded_audit_wall_budget_required")
    root, out = args.root.resolve(), args.out_dir.resolve()
    require(not out.is_relative_to(root / "source"), "sidecar_output_inside_frozen_source")
    out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__).resolve(), Path(__file__).with_name("independent_final_audit.py"),
             Path(__file__).with_name("build_anonymous_bundle.py"), args.contract]
    binding = {"sidecar_sources": {path.name: sha(path) for path in files},
               "root": str(root), "contract_release": read(args.contract)["expected_release_id"],
               "GPU_used": False, "partial_quality_inspected": False}
    frozen = out / "sidecar-binding.json"
    if frozen.exists():
        require(read(frozen) == binding, "sidecar_sources_or_run_changed")
    else:
        frozen.write_text(json.dumps(binding, indent=2) + "\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "USE_HUB_KERNELS": "NO", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",
           "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
    sys.dont_write_bytecode = True
    with (out / ".sidecar.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OUTPUT_DIR = out
        if (out / "status.json").is_file() and read(out / "status.json").get("stage") == "complete":
            return 0
        start = time.monotonic()
        final_hash = None
        while time.monotonic() - start < args.wait_timeout_seconds:
            try:
                marker = read(root / "status.json")
                require(marker.get("stage") != "held-or-failed", "controller_held_or_failed")
                path = root / "final_report.json"
                if marker.get("stage") == "completed" and path.is_file():
                    actual = sha(path)
                    if marker.get("final_report_sha256") == actual:
                        final_hash = actual
                        break
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            state(out / "status.json", stage="waiting-controller-completion", partial_quality_inspected=False,
                  elapsed_seconds=time.monotonic() - start, GPU_used=False)
            time.sleep(args.poll_seconds)
        require(final_hash is not None, "wait_for_final_completion_timed_out")
        require(all(sha(path) == binding["sidecar_sources"][path.name] for path in files), "sidecar_source_changed_while_waiting")
        receipt, derivative, private = out / "independent-audit.json", out / "anonymous-clusters.json", out / "PRIVATE-row-source-ranks.json"
        command = [sys.executable, "-B", str(Path(__file__).with_name("independent_final_audit.py")),
                   "--root", str(root), "--contract", str(args.contract), "--out", str(receipt),
                   "--derivative-out", str(derivative), "--private-ranks-out", str(private)]
        state(out / "status.json", stage="independent-audit", controller_report_sha256=final_hash, GPU_used=False)
        with (out / "audit.private.log").open("ab") as log:
            result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=args.audit_timeout_seconds, check=False)
        require(result.returncode == 0 and read(receipt).get("passed") is True, "independent_final_audit_failed")
        require(sha(root / "final_report.json") == final_hash, "controller_report_changed_before_bundle")
        state(out / "status.json", stage="building-anonymous-bundle", GPU_used=False)
        bundle = out / "anonymous-final-review.tar.gz"
        command = [sys.executable, "-B", str(Path(__file__).with_name("build_anonymous_bundle.py")),
                   "--root", str(root), "--contract", str(args.contract), "--audit-receipt", str(receipt),
                   "--derivative", str(derivative), "--out", str(bundle)]
        with (out / "bundle.private.log").open("ab") as log:
            subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                           stderr=subprocess.STDOUT, timeout=1800, check=True)
        state(out / "status.json", stage="complete", controller_report_sha256=final_hash,
              independent_audit_sha256=sha(receipt), anonymous_bundle_sha256=sha(bundle), GPU_used=False,
              partial_quality_inspected=False, raw_ids_logits_or_source_labels_exported=False)
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        if OUTPUT_DIR is not None:
            code = str(error)
            state(OUTPUT_DIR / "status.json", stage="held-or-failed", error_type=type(error).__name__,
                  error_code=code if re.fullmatch(r"[A-Za-z0-9_]+", code) else "private_detail_not_exported",
                  GPU_used=False, partial_quality_inspected=False)
        print(json.dumps({"complete": True, "passed": False, "error_type": type(error).__name__,
                          "GPU_used": False, "private_details_not_exported": True}), flush=True)
        raise SystemExit(2)
