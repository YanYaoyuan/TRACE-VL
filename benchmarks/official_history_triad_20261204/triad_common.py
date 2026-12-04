"""Source identities and pure consumed-history guards for the fixed-weight triad."""
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

POLICY = "official-posthoc-fixed-grid256-history-triad-v1"
ARMS = ("full", "recent")
SUBJECTS = {"full": "grid_full_timed", "recent": "grid_recent"}
OLD_OUT = Path("/data/yyy/tracevl-runs/official-full-evaluation-20261203-001")
OLD_STAGE = Path("/data/yyy/tracevl-official-full-evaluation-20261203-001")
OLD_RUNTIME = OLD_STAGE / "benchmarks/official_full_history_runner_20261203"
OLD_CONFIG = Path("/data/yyy/tracevl-runs/official-full-history-admission-control-20261203-001/runtime-config.json")
OLD_CONFIG_SHA = "aaea8fa65b956f931d27608101fee6c49ee17182b6dce73c54e0547c750b1d98"
RUNTIME_MANIFEST_SHA = "c2cd5de64bdb9e55091f890877e98110d5633b28c5077a5c8a4d0ec2175a0bde"
RESOURCE = Path("/data/yyy/tracevl-official-decode-deadline-20261204-001/benchmarks/official_decode_deadline_20261204")
RESOURCE_MANIFEST_SHA = "add75af16a02a9942b13738ba3cffb1f2f972cf8edd81221f40b6168f91fbdf6"
RESOURCE_ADMISSION = Path("/data/yyy/tracevl-runs/official-decode-deadline-20261204-001/resource-admission/admission-receipt.json")
RESOURCE_ADMISSION_SHA = "68340384fb97f5e4fc41c512b73644e84d32a55fc45aa005c6aaa382fbcc3e0d"
INPUT_MANIFEST = OLD_OUT / "input-composition/inputs.private.json"
INPUT_MANIFEST_SHA = "8329fb89bc6557deda64a620fd0a4a1c41c8a5540777387fb12dea8f6b4c7b75"
BASELINE_SCORE = OLD_OUT / "complete-score.json"
BASELINE_SCORE_SHA = "dab472b70e436a1a987aca1878cbf628fb494ae6324c05fd2d69e2bbfc65f44b"
GRID_CHECKPOINT = OLD_OUT.parent / "full-history-training-20261202-001/train/grid/checkpoint-000256"
GRID_PARAMETER_SHA = "26929bda17061d8a9bdaad7784aadc5f1c5ad40e43087005d1fae76444321117"
GRID_COMPLETE_SHA = "f74c0d4f5fbcc5cf81a0c47327c2de833e2ec33bbdb10e668c1a290f9c30bbd9"
POSITION_POLICIES = {
    "full": "unchanged-full-native-MRoPE",
    "recent": "original-timestamp-text; compact-native-MRoPE-recomputed-after-wrapper-removal",
}


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists():
        need(path.read_text() == raw, "immutable_triad_output_changed")
    else:
        with path.open("x") as stream:
            stream.write(raw)


def verify_package(root, expected=None):
    root = Path(root)
    manifest = root / "source-manifest.json"
    need(expected is None or sha(manifest) == expected, "fixed_source_manifest_changed")
    value = read(manifest)
    need(value.get("source_only") is True and value.get("files"), "source_only_complete_package_required")
    for name, expected_sha in value["files"].items():
        need(Path(name).name == name and sha(root / name) == expected_sha, "fixed_package_source_changed")
    return sha(manifest)


def authenticate(protocol_path):
    package = Path(__file__).resolve().parent
    package_sha = verify_package(package)
    need(sha(protocol_path) == sha(package / "protocol.json"), "exact_frozen_history_triad_protocol_required")
    value = read(protocol_path)
    need(value.get("policy") == POLICY and value.get("arms") == list(ARMS)
         and value.get("posthoc_supplemental_control") is True
         and value.get("pixels") == 65536 and value.get("maximum_frames") == 128
         and value.get("minimum_frames") == 4 and value.get("short_max_new_tokens") == 8
         and value.get("free_max_new_tokens") == 64
         and value.get("input_manifest_sha256") == INPUT_MANIFEST_SHA
         and value.get("grid_parameter_sha256") == GRID_PARAMETER_SHA
         and value.get("grid_complete_sha256") == GRID_COMPLETE_SHA
         and value.get("old_baseline_score_sha256") == BASELINE_SCORE_SHA,
         "fixed_posthoc_grid256_history_triad_required")
    return value, package_sha


def verify_external():
    verify_package(OLD_RUNTIME, RUNTIME_MANIFEST_SHA)
    verify_package(RESOURCE, RESOURCE_MANIFEST_SHA)
    need(sha(OLD_CONFIG) == OLD_CONFIG_SHA and sha(RESOURCE_ADMISSION) == RESOURCE_ADMISSION_SHA
         and sha(INPUT_MANIFEST) == INPUT_MANIFEST_SHA and sha(BASELINE_SCORE) == BASELINE_SCORE_SHA
         and sha(GRID_CHECKPOINT / "complete.json") == GRID_COMPLETE_SHA,
         "completed_baseline_input_resource_or_grid_checkpoint_changed")


def frozen_modules():
    verify_external()
    sys.dont_write_bytecode = True
    for name in ("common", "descriptor", "runtime"):
        existing = sys.modules.get(name)
        need(existing is None or (getattr(existing, "__file__", None)
             and Path(existing.__file__).resolve() == (OLD_RUNTIME / (name + ".py")).resolve()),
             "foreign_common_descriptor_or_runtime_import_forbidden")
    sys.path.insert(0, str(OLD_RUNTIME))
    modules = {name: importlib.import_module(name) for name in ("common", "descriptor", "runtime")}
    spec = importlib.util.spec_from_file_location("frozen_deadline_adapter_for_history_triad", RESOURCE / "deadline_adapter.py")
    resource = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = resource
    spec.loader.exec_module(resource)
    modules["deadline_adapter"] = resource
    return modules


def geometry(arm):
    need(arm in ARMS, "known_full_or_recent_triad_arm_required")
    return {"native_prefix": "all" if arm == "full" else "recent",
            "mode": "full" if arm == "full" else "grid", "pool_grid": (4, 4),
            "recent_dense_steps": 0 if arm == "full" else 2}


def consumed_indices(arm, blocks):
    need(arm in ARMS and type(blocks) is int and 2 <= blocks <= 64,
         "known_arm_and_two_to64_observed_blocks_required")
    return list(range(blocks)) if arm == "full" else [blocks - 2, blocks - 1]


def validate_consumed_tokens(info, grids, arm, frame_times=None):
    """Separate all acquired sampled blocks from the blocks entering the LM."""
    indices = consumed_indices(arm, len(grids))
    need(all(len(grid) == 2 and all(type(value) is int and value >= 1 for value in grid) for grid in grids),
         "actual_native_spatial_grid_required")
    counts = [grids[index][0] * grids[index][1] for index in indices]
    common = (info.get("visual_tokens_per_step") == counts
              and info.get("visual_tokens_total") == sum(counts)
              and info.get("dense_visual_tokens") == sum(counts)
              and info.get("historical_pooled_steps") == 0
              and info.get("historical_visual_tokens") == 0
              and info.get("observed_blocks") == len(grids)
              and info.get("observed_frame_count") == 2 * len(grids)
              and info.get("prefix_frame_count") == 2 * len(indices)
              and info.get("side_readers") is False and info.get("carried_lm_state") is False)
    if arm == "full":
        valid = (info.get("native_prefix") == "all" and info.get("mode") == "full"
                 and info.get("recent_dense_steps") == 0)
    else:
        valid = (info.get("native_prefix") == "recent" and info.get("mode") == "full"
                 and info.get("recent_dense_steps") == 2
                 and info.get("prefix_step_indices") == indices
                 and info.get("removed_historical_wrappers") == len(grids) - 2)
    need(common and valid, "actual_full_or_recent_dense_consumption_required")
    if frame_times is not None:
        need(len(frame_times) == len(grids) and all(len(pair) == 2 for pair in frame_times),
             "actual_two_frame_times_per_acquired_block_required")
        acquired = [time for pair in frame_times for time in pair]
        consumed = [time for index in indices for time in frame_times[index]]
        need(info.get("observed_frame_times") == acquired
             and info.get("lm_prefix_frame_times") == consumed
             and info.get("lm_prefix_step_ends") == [frame_times[index][-1] for index in indices],
             "LM_must_consume_exact_original_sampled_frame_times")
    return indices, counts
