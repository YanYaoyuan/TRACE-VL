"""Coverage-preserving GNU find discovery of prior run.json manifests.

No directory, filesystem or file-type pruning is applied. Execute on A100 only;
raw paths, commands, stderr and traversal receipts stay in the private output.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

POLICY = "GNU-find-P-all-real-directories-name-run.json-matched-exists-v2"


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_identity():
    executable = shutil.which("find")
    need(executable is not None, "GNU_find_executable_missing")
    executable = Path(executable).resolve()
    result = subprocess.run([str(executable), "--version"], capture_output=True, timeout=10, check=False)
    need(result.returncode == 0 and not result.stderr and b"GNU findutils" in result.stdout,
         "GNU_find_version_unavailable")
    return {"policy": POLICY, "executable": str(executable), "executable_sha256": sha(executable),
            "version_first_line": result.stdout.decode("utf-8", errors="replace").splitlines()[0],
            "version_stdout_sha256": hashlib.sha256(result.stdout).hexdigest(),
            "arguments": ["-P", "RESOLVED_ROOT", "-name", "run.json", "-print0"],
            "directory_pruning": False, "filesystem_boundary_pruning": False, "type_filter": False,
            "matching_path_exists_filter": True}


def discover(folder, private, *, runtime=None, timeout=600):
    """Return sorted paths; fail rather than accept a partial traversal."""
    folder = Path(folder).resolve()
    need(folder.is_dir(), "required_exposure_root_missing")
    identity = runtime_identity() if runtime is None else runtime
    need(identity.get("policy") == POLICY
         and sha(identity["executable"]) == identity["executable_sha256"], "GNU_find_runtime_changed")
    private = Path(private)
    private.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.fsencode(folder)).hexdigest()
    command = [identity["executable"], "-P", str(folder), "-name", "run.json", "-print0"]
    (private / (key + ".command.private.json")).write_text(json.dumps(command) + "\n")
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        (private / (key + ".stdout.private.bin")).write_bytes(error.stdout or b"")
        (private / (key + ".stderr.private.bin")).write_bytes(error.stderr or b"")
        (private / (key + ".result.private.json")).write_text(json.dumps({
            "complete": False, "timed_out": True, "timeout_seconds": timeout}) + "\n")
        raise ValueError("prior_run_discovery_timeout_no_partial_inventory_accepted") from error
    (private / (key + ".stdout.private.bin")).write_bytes(result.stdout)
    (private / (key + ".stderr.private.bin")).write_bytes(result.stderr)
    (private / (key + ".result.private.json")).write_text(json.dumps({
        "complete": result.returncode == 0 and not result.stderr, "returncode": result.returncode,
        "stderr_bytes": len(result.stderr), "stdout_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "runtime": identity}, indent=2) + "\n")
    need(result.returncode == 0 and not result.stderr, "prior_run_discovery_failed_no_partial_inventory_accepted")
    need(not result.stdout or result.stdout.endswith(b"\0"), "prior_run_discovery_truncated_NUL_output")
    paths = [Path(os.fsdecode(value)) for value in result.stdout.split(b"\0") if value]
    need(len(paths) == len(set(paths)) and all(path.name == "run.json" for path in paths),
         "prior_run_discovery_duplicate_or_unexpected_name")
    # Path.rglob's precise-name selector checks exists(), so a dangling symlink
    # named run.json was not part of the previous exposure inventory. Apply that
    # same check only to matched paths, not once for every directory in the tree.
    before_exists = len(paths)
    paths = [path for path in paths if path.exists()]
    need(sha(identity["executable"]) == identity["executable_sha256"], "GNU_find_runtime_changed")
    (private / (key + ".result.private.json")).write_text(json.dumps({
        "complete": True, "returncode": result.returncode, "stderr_bytes": len(result.stderr),
        "paths": len(paths), "paths_before_matched_exists_filter": before_exists,
        "nonexisting_matches_filtered": before_exists - len(paths),
        "stdout_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "runtime": identity}, indent=2) + "\n")
    return sorted(paths)
