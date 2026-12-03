"""Stdlib-only source/data bindings for the new official runner."""
import hashlib
import json
import os
from pathlib import Path

SUBJECTS = ("full_full", "grid_full", "original4b_full")
POLICY = "official-full-history-encoded-prefix-native128-v1"
MODEL_PROTOCOL = "full-history-matched-qa-continuation-v1"


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists():
        need(path.read_text() == raw, "immutable_output_changed")
    else:
        with path.open("x") as handle:
            handle.write(raw)


def authenticate(protocol_path):
    package = Path(__file__).resolve().parent
    manifest = read(package / "source-manifest.json")
    for name, expected in manifest["files"].items():
        need(Path(name).name == name and sha(package / name) == expected, "runner_source_changed")
    protocol = read(protocol_path)
    need(protocol.get("policy") == POLICY and protocol.get("subjects") == list(SUBJECTS)
         and protocol.get("short_max_new_tokens") == 8 and protocol.get("free_max_new_tokens") == 64
         and protocol.get("pixels") == 65536 and protocol.get("maximum_frames") == 128,
         "fixed_native_runner_policy_required")
    return protocol, sha(package / "source-manifest.json")


def preimport_environment():
    need(os.environ.get("USE_HUB_KERNELS") == "NO"
         and os.environ.get("HF_HUB_OFFLINE") == "1"
         and os.environ.get("TRANSFORMERS_OFFLINE") == "1", "frozen_offline_Torch_environment_required")


def validate_generation(value, budget):
    fields = {"token_ids", "response", "eos", "truncated", "stop_reason", "stop_token_id", "predicted_tokens", "max_new_tokens"}
    need(isinstance(value, dict) and set(value) == fields and isinstance(value.get("response"), str)
         and value.get("max_new_tokens") == budget and isinstance(value.get("token_ids"), list)
         and all(type(item) is int and item >= 0 for item in value["token_ids"])
         and type(value.get("eos")) is bool and type(value.get("truncated")) is bool
         and value["eos"] != value["truncated"]
         and value.get("predicted_tokens") == len(value["token_ids"]) + int(value["eos"])
         and 1 <= value["predicted_tokens"] <= budget, "raw_full_vocabulary_generation_contract_differs")
    need((value["eos"] and value["stop_reason"] == "eos" and type(value["stop_token_id"]) is int)
         or (not value["eos"] and value["stop_reason"] == "max_new_tokens"
             and value["stop_token_id"] is None and len(value["token_ids"]) == budget), "raw_stop_metadata_differs")
