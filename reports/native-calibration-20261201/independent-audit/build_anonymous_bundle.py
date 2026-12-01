"""Final-only allowlisted public archive; private rows/logits/maps never copied."""

import argparse
import io
import json
from pathlib import Path
import tarfile

from independent_final_audit import digest, metadata_gate, read, require, sha, write_new


FORBIDDEN = {"ids", "videos", "question", "options", "answer", "token_ids", "option_logits",
             "option_log_probs", "source_group", "source_aliases", "source_id", "video",
             "frame_indices", "frame_times", "source_labels_in_bootstrap_order", "PRIVATE_A100_ONLY"}


def anonymous(value):
    if isinstance(value, dict):
        require(not FORBIDDEN.intersection(value), "forbidden_private_field_in_public_bundle")
        for item in value.values():
            anonymous(item)
    elif isinstance(value, list):
        for item in value:
            anonymous(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("audit_contract.json"))
    parser.add_argument("--audit-receipt", type=Path, required=True)
    parser.add_argument("--derivative", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, contract, receipt = args.root.resolve(), read(args.contract), read(args.audit_receipt)
    cfg, _common, _markers, current_final_sha = metadata_gate(root, contract)
    require(receipt.get("complete") is True and receipt.get("passed") is True
            and receipt["controller_report_sha256"] == current_final_sha
            and receipt["contract_sha256"] == digest(contract, ascii=True), "final_independent_audit_not_bound_or_passed")
    require(receipt["auditor_sha256"] == sha(Path(__file__).with_name("independent_final_audit.py"))
            and receipt["numeric_derivative_sha256"] == sha(args.derivative), "auditor_or_numeric_derivative_changed")
    derivative, final = read(args.derivative), read(root / "final_report.json")
    require(derivative["raw_logits_or_ids"] is False and derivative["source_labels"] is False, "derivative_is_not_anonymous")
    public_protocol = {"protocol": cfg["protocol"], "model_backend": cfg["model_backend"],
        "common_F256": cfg["common_initialization"]["receipt"], "training": cfg["training"],
        "data": {key: value for key, value in cfg["data"].items() if key not in ("private_assets", "preparation_root")},
        "evaluation": {"subjects": cfg["evaluation"]["subjects"],
                       "datasets": {name: {key: value for key, value in item.items() if key != "manifest"}
                                    for name, item in cfg["evaluation"]["datasets"].items()},
                       "scope": cfg["evaluation"]["scope"], "max_new_tokens": 8},
        "analysis": cfg["analysis"], "source_release_id": contract["expected_release_id"]}
    for value in (receipt, derivative, final, public_protocol, contract):
        anonymous(value)
    files = {"independent-audit.json": args.audit_receipt.read_bytes(),
             "anonymous-cluster-sufficient-statistics.json": args.derivative.read_bytes(),
             "controller-final-report.json": (root / "final_report.json").read_bytes(),
             "final-results.md": (root / "final_results.md").read_bytes(),
             "protocol-public.json": (json.dumps(public_protocol, indent=2, allow_nan=False) + "\n").encode(),
             "audit-contract.json": args.contract.read_bytes(),
             "independent_final_audit.py": Path(__file__).with_name("independent_final_audit.py").read_bytes()}
    manifest = {"schema": 1, "release_id": contract["expected_release_id"],
                "files": {name: __import__("hashlib").sha256(value).hexdigest() for name, value in files.items()},
                "controller_report_sha256": current_final_sha, "raw_QIDs_or_logits": False,
                "source_labels_or_private_rank_map": False,
                "replay_scope": "Public ordinal cluster sufficient statistics reproduce the same source-ranked bootstrap. The independent raw-unit NLL/token/context/checkpoint audit ran privately on A100; this public replay is not a raw-logit re-audit."}
    files["bundle-manifest.json"] = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    require(not args.out.exists(), "public_archive_already_exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out, "x:gz", compresslevel=9) as archive:
        for name, value in sorted(files.items()):
            require(not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe_public_archive_member")
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(value), 0, 0o644
            archive.addfile(info, io.BytesIO(value))
    require(sha(root / "final_report.json") == current_final_sha, "final_report_changed_during_bundle")
    result = {"complete": True, "passed": True, "files": len(files), "bytes": args.out.stat().st_size,
              "archive_sha256": sha(args.out), "raw_data_exported": False}
    write_new(args.out.with_suffix(args.out.suffix + ".receipt.json"), result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
