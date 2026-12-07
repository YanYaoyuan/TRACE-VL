"""Freeze source bytes without importing the model or running any tests."""
import ast
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
files = {}
for path in sorted((root / "src").rglob("*.py")):
    raw = path.read_bytes()
    ast.parse(raw, filename=str(path))
    files[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
for path in sorted((root / "tests").rglob("*.py")):
    ast.parse(path.read_bytes(), filename=str(path))
payload = {
    "protocol": "protected-state-r32-paired-joint-QA-v1",
    "training_scale": {"allowed_updates": [1024], "global_batch": 16,
                       "unique_examples": [16384], "epoch_count": 1, "real_microbatches": [2, 4], "allocator_cap_GiB": 39},
    "base_release_id": "bdad40bea6c3a86033bee8c4a594a8549c0d89acda446dd55c62bdc0e6c97e25",
    "common_parent": {
        "update": 256,
        "adapter_sha256": "26929bda17061d8a9bdaad7784aadc5f1c5ad40e43087005d1fae76444321117",
        "complete_sha256": "f74c0d4f5fbcc5cf81a0c47327c2de833e2ec33bbdb10e668c1a290f9c30bbd9",
    },
    "selected_layer_indices": [24, 25, 26],
    "native_geometry": {"native_prefix": "all", "mode": "grid", "pool_grid": [4, 4], "recent_dense_steps": 2},
    "trainable_scope": "rank32 alpha64 LM attention/GDN plus MLP LoRA and matched QA-only gates",
    "arms": ["capacity", "protected"],
    "source_files": files,
}
payload["id"] = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
(root / "protected-state-release.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
print(json.dumps({"release_id": payload["id"], "source_files": len(files),
                  "source_only": True, "project_imports_or_tests_run": False}))
