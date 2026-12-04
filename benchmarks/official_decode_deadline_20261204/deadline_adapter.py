"""Source-bound deadline-only native decoder resource adapter; stdlib only."""
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path

POLICY = "official-native-decode-deadline1800-resource-only-v1"
OLD_STAGE = Path("/data/yyy/tracevl-official-full-evaluation-20261203-001")
OLD_OUT = Path("/data/yyy/tracevl-runs/official-full-evaluation-20261203-001")
RUNTIME = OLD_STAGE / "benchmarks/official_full_history_runner_20261203"
PIPELINE = OLD_STAGE / "benchmarks/official_full_eval_pipeline_20261203"
OLD_COMMIT = "deb1a5086d2d42c868cd6b900394985161c591d8"
OLD_BINDING_SHA = "b3c107456548b786efac50b06acad7c7bd901872bc7b38548f02446a20da1d38"
OLD_CPU_SHA = "36a97d58d28b3a3522c5edd059b4efd0716e429be811a9424f8165bef862aaa7"
RUNTIME_MANIFEST = "c2cd5de64bdb9e55091f890877e98110d5633b28c5077a5c8a4d0ec2175a0bde"
PIPELINE_MANIFEST = "d58168e5ae25f3125dc5369c9df130071e0384b685772fb9453b8a0014fbdad0"
COMPOSER_MANIFEST = "8d198c55c764371f26970f9edc86f9a2b7db24b40422d47fd06095cbecf4a743"
INPUT_MANIFEST_SHA = "8329fb89bc6557deda64a620fd0a4a1c41c8a5540777387fb12dea8f6b4c7b75"
CPU_FULL_SHA = "93e1dad18e510c83a99acff0dce52532fe05eb5535f727680857b8027e6218a3"
MODEL_ADMISSION_SHA = "61fd5aa5dc247051bd7c85b8a29b61338b6520fe01d7f14b4ba9b6381204a16d"
SUBJECTS = ("full_full", "grid_full", "original4b_full")
BASE_TIMEOUT, RESOURCE_TIMEOUT = 180, 1800


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def verify_package(root, expected=None):
    root = Path(root)
    manifest = root / "source-manifest.json"
    need(expected is None or sha(manifest) == expected, "frozen_package_manifest_changed")
    value = read(manifest)
    need(value.get("source_only") is True and value.get("files"), "complete_source_only_package_required")
    for name, expected_sha in value["files"].items():
        need(Path(name).name == name and sha(root / name) == expected_sha, "frozen_source_bytes_changed")
    return sha(manifest)


def authenticate():
    own = verify_package(Path(__file__).parent)
    verify_package(RUNTIME, RUNTIME_MANIFEST)
    verify_package(PIPELINE, PIPELINE_MANIFEST)
    verify_package(OLD_STAGE / "benchmarks/official_ovo_input_composition_20261203", COMPOSER_MANIFEST)
    need(sha(OLD_STAGE / "stage-binding.json") == OLD_BINDING_SHA
         and sha(OLD_OUT / "A100-CPU-contracts.json") == OLD_CPU_SHA
         and sha(OLD_OUT / "input-composition/inputs.private.json") == INPUT_MANIFEST_SHA
         and sha("/data/yyy/tracevl-runs/official-eval-cpu-20261203-001/export/full-completion.json") == CPU_FULL_SHA,
         "completed_old_pipeline_input_or_admission_binding_changed")
    binding = read(OLD_STAGE / "stage-binding.json")
    need(binding.get("git_commit") == OLD_COMMIT and binding.get("stage") == str(OLD_STAGE)
         and binding.get("out") == str(OLD_OUT), "same_original_stage_and_output_required")
    return own


def decode_calls(node):
    return [value for value in ast.walk(node) if isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute) and value.func.attr == "decode_observation"
            and isinstance(value.func.value, ast.Name) and value.func.value.id == "data"]


def derive_sample(method):
    """Add exactly two timeout keywords; normalization must recover original AST."""
    original = copy.deepcopy(method)
    need(isinstance(original, ast.FunctionDef) and original.name == "sample" and not original.decorator_list,
         "exact_frozen_sample_method_required")
    modified = copy.deepcopy(original)
    calls = decode_calls(modified)
    need(len(calls) == 2 and all(not any(keyword.arg == "timeout" for keyword in call.keywords) for call in calls),
         "exact_two_original_default_timeout_calls_required")
    for call in calls:
        call.keywords.append(ast.keyword(arg="timeout", value=ast.Constant(RESOURCE_TIMEOUT)))
    normalized = copy.deepcopy(modified)
    for call in decode_calls(normalized):
        added = [keyword for keyword in call.keywords if keyword.arg == "timeout"]
        need(len(added) == 1 and isinstance(added[0].value, ast.Constant)
             and added[0].value.value == RESOURCE_TIMEOUT, "only_resource_timeout_keyword_allowed")
        call.keywords = [keyword for keyword in call.keywords if keyword.arg != "timeout"]
    before, after = ast.dump(original, include_attributes=False), ast.dump(normalized, include_attributes=False)
    need(before == after, "deadline_normalized_sample_AST_differs")
    return ast.fix_missing_locations(modified), hashlib.sha256(before.encode()).hexdigest()


def frozen_sample_ast():
    authenticate()
    tree = ast.parse((RUNTIME / "runtime.py").read_bytes())
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime"]
    need(len(classes) == 1, "one_frozen_runtime_class_required")
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == "sample"]
    need(len(methods) == 1, "one_frozen_sample_required")
    return methods[0]


def runtime_class(base):
    own_sha = authenticate()
    need(not getattr(base, "decode_deadline_resource_policy", None)
         and Path(inspect.getsourcefile(base)).resolve() == (RUNTIME / "runtime.py").resolve()
         and Path(inspect.getsourcefile(base.sample)).resolve() == (RUNTIME / "runtime.py").resolve(),
         "unnested_exact_original_Runtime_required")
    method, original_ast_sha = derive_sample(frozen_sample_ast())
    namespace = {}
    # Preserve the frozen method's globals and nested EncodedSamples closure.
    exec(compile(ast.Module(body=[method], type_ignores=[]),
                 str(Path(__file__).resolve()) + "#derived-timeout1800", "exec"), base.sample.__globals__, namespace)
    compiled_sample = namespace["sample"]

    class DeadlineRuntime(base):
        decode_deadline_resource_policy = POLICY
        sample = compiled_sample

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            data = self.modules["core_vlm.data"]
            function = data.decode_observation
            source = Path(self.protocol["source_root"])
            release = self.modules["core_vlm.full_history_training"].authenticate_release()
            need(inspect.signature(function).parameters["timeout"].default == BASE_TIMEOUT
                 and not getattr(function, "__wrapped__", None)
                 and Path(inspect.getsourcefile(function)).resolve() == (source / "src/trace_vl/core_vlm/data.py").resolve()
                 and sha(source / "src/trace_vl/core_vlm/data.py") == release["source_files"]["src/trace_vl/core_vlm/data.py"],
                 "original_authenticated_decoder_default180_must_remain_unchanged")
            self.proof["decode_resource_provenance"] = {"policy": POLICY, "resource_manifest_sha256": own_sha,
                "adapter_source_sha256": sha(__file__), "frozen_runtime_manifest_sha256": RUNTIME_MANIFEST,
                "original_sample_AST_sha256": original_ast_sha, "normalized_sample_AST_exact": True,
                "changed_call_sites": 2, "original_timeout_seconds": BASE_TIMEOUT,
                "timeout_seconds": RESOURCE_TIMEOUT, "model_data_function_or_source_modified": False,
                "sampling_pixels_FFmpeg_options_prompts_generation_and_cache_identity_changed": False}

    return DeadlineRuntime


def wrapper_arguments(argv):
    need(len(argv) >= 2 and argv[0] == "-B", "original_B_script_invocation_required")
    path = Path(argv[1]).resolve()
    need(path in (RUNTIME / "admit.py", RUNTIME / "run_benchmark.py"), "only_frozen_admit_or_benchmark_script_allowed")
    return path, list(argv[2:])


def validate_resource_admission(value):
    need(value.get("complete") is True and value.get("passed") is True and value.get("engineering_only") is True
         and value.get("package_sha256") == RUNTIME_MANIFEST and value.get("benchmark_questions_read") == 0
         and value.get("quality_scored") is False and set(value.get("subjects", {})) == set(SUBJECTS)
         and all(item.get("passed") is True and item.get("fresh_cache_events") == 13
                 and item.get("A_B_A_isolation_exact") is True and len(item.get("cases", [])) == 4
                 and all(case.get("passed") is True for case in item["cases"])
                 for item in value["subjects"].values()), "fresh_three_subject39_cache_resource_TRAIN_admission_required")


def response_snapshot():
    return {subject: {path.name: sha(path) for path in sorted((OLD_OUT / subject / "questions").glob("*.json"))}
            for subject in SUBJECTS}


def validate_snapshot(snapshot):
    for subject, files in snapshot.items():
        for name, expected in files.items():
            need(Path(name).name == name and sha(OLD_OUT / subject / "questions" / name) == expected,
                 "previous_immutable_raw_response_changed")
