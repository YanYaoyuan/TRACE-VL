"""Four matched full-native subjects on unchanged frozen public development inputs.

Raw max8 greedy generation receives no reference answer. Option NLL is scored
only afterwards. All eight cohorts must complete before a comparative report.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import inspect
import json
import time
from pathlib import Path

import torch

from trace_vl.v3.backbone import Backbone
from trace_vl.v3.config import BackboneConfig, StreamConfig
from trace_vl.v3.run_io import atomic_text, ensure_run_manifest

from .calibrated_native import CalibratedNativeVideoQALoss, build_native_context, load_calibration_parameters
from .calibration_generation import generation_context_proof
from .calibration_training import COMMON_F256, POLICY
from .control import checkpoint_identity, score_answer, select_records
from .data import read_split, sha256
from .native_backend import prepare_backend
from .native_path_evaluate import (
    FrozenEvaluationSamples,
    model_record,
    shared_feature_binding,
    validate_native_prefix,
    validate_observation,
)
from .native_recent import make_native_qa
from .prepare import digest
from .t2_evaluate import EvaluationMedia, _validated_prediction, option_scores, summarize
from .train import checked_checkpoint, tensor_digest

PROTOCOL = "native-calibration-capped-uniform-prefix-eval-v1"
SUBJECTS = ("initial_full", "none", "unnormalized", "conserved")
COHORTS = {"nextqa": 1744, "ovo": 674}
HF_SOURCE_SHA256 = "b4b17fe08d8d54da34a0fce78639666279ae7fd0a9e4ec06fce6602774707ca3"
EXECUTED_CODE = (
    "native_calibration_evaluate.py", "calibrated_native.py", "calibration_generation.py",
    "conditional_calibration.py", "calibration_training.py", "native_path_evaluate.py",
    "native_recent.py", "t2_evaluate.py", "t2_native.py", "temporal_relation.py",
    "native.py", "data.py", "qa.py", "feature_cache.py", "control.py", "prepare.py",
    "train.py", "native_generate.py", "native_backend.py", "../v3/backbone.py", "../v3/positions.py",
    "../v3/config.py", "../v3/run_io.py",
)


def _origin(fn):
    source = inspect.getsourcefile(fn)
    if source is None:
        raise ValueError("operator source cannot be authenticated")
    return {"module": fn.__module__, "qualname": fn.__qualname__, "file_sha256": sha256(source)}


def runtime_backend_proof(args):
    """Authenticate the four actual GDN/CONV globals, never availability flags.

    Optional IEEE installation must happen in a fresh bootstrap BEFORE this
    module/Torch is imported. A passed new full-model receipt is mandatory.
    """
    hf = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    if sha256(hf.__file__) != HF_SOURCE_SHA256:
        raise ValueError("installed native HF source differs")
    names = {"chunk": "torch_chunk_gated_delta_rule", "recurrent": "torch_recurrent_gated_delta_rule",
             "conv": "causal_conv1d_fn", "conv_update": "causal_conv1d_update"}
    if args.backend == "torch":
        if args.backend_installation or args.backend_admission:
            raise ValueError("Torch policy cannot borrow an unrelated kernel receipt")
        # Same active-environment/versions/Hub-disabled admission as training.
        native_backend = prepare_backend("torch")
        providers = {}
        for key, name in names.items():
            current, seen, selected = getattr(hf, name), set(), None
            while callable(current) and id(current) not in seen:
                seen.add(id(current))
                closure = inspect.getclosurevars(current).nonlocals if inspect.isfunction(current) else {}
                if "implementation" in closure and "torch_function" in closure:
                    if (closure.get("is_new_implementation") is not False
                            or closure["implementation"] is not closure["torch_function"]):
                        raise ValueError("Torch policy selected an optimized or unknown operator")
                    selected = closure["torch_function"]
                    break
                current = getattr(current, "__wrapped__", None)
            if selected is None or _origin(selected)["file_sha256"] != HF_SOURCE_SHA256:
                raise ValueError("cannot authenticate original HF Torch operator closure")
            providers[key] = _origin(selected)
        return {"backend": "torch", "hf_source_sha256": HF_SOURCE_SHA256,
                "providers": providers, "native_backend": native_backend}
    if args.backend != "fp32-ieee" or not args.backend_installation or not args.backend_admission:
        raise ValueError("IEEE policy needs explicit new installation and passed admission receipts")
    installation = json.loads(Path(args.backend_installation).read_text())
    admitted = json.loads(Path(args.backend_admission).read_text())
    normalized = {key: value for key, value in installation.items() if key != "triton_cache_dir"}
    admitted_proof = admitted.get("bridge_policy_proof", {})
    admitted_normalized = {key: value for key, value in admitted_proof.items() if key != "triton_cache_dir"}
    if (installation.get("policy") != "fp32-input-ieee-dot-native-hf-conv-candidate"
            or installation.get("triton_fp32_default") != "ieee"
            or installation.get("hf_source_sha256") != HF_SOURCE_SHA256
            or admitted.get("complete") is not True or admitted.get("passed") is not True
            or admitted.get("protocol") != "native-full-model-fp32-gdn-hf-conv-admission-v1"
            or normalized != admitted_normalized):
        raise ValueError("new IEEE full-model admission does not authenticate this installed policy")
    import os
    knobs = importlib.import_module("triton.knobs")
    if (any(os.environ.get(key) != value for key, value in installation["environment"].items())
            or knobs.language.fp32_default != "ieee"):
        raise ValueError("actual IEEE compilation/Hub policy differs")
    providers = {}
    for key, name in names.items():
        actual = _origin(getattr(hf, name))
        if actual != installation["providers"][key]["installed"]:
            raise ValueError("runtime operator differs from the admitted bridge/native CONV")
        providers[key] = actual
    return {"backend": "fp32-ieee", "hf_source_sha256": HF_SOURCE_SHA256,
            "providers": providers, "installation_policy_sha256": digest(normalized),
            "full_model_admission_sha256": sha256(args.backend_admission),
            "bridge_source_sha256": installation["bridge_source_sha256"],
            "source_pins_sha256": installation["source_pins_sha256"],
            "precision": "FP32 GDN inputs/HF norm/IEEE dots; original HF CONVs; output-only downcast"}


def load_training(checkpoint):
    training = json.loads((Path(checkpoint).parent / "run.json").read_text())
    payload = {key: value for key, value in training.items() if key != "id"}
    if training.get("id") != hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest():
        raise ValueError("checkpoint training run identity differs")
    return training, checked_checkpoint(checkpoint, training["id"])


def check_subject(args, training, checkpoint, common_training, common_checkpoint):
    """Final256 continuation or the exact read-only common F256, never an old score."""
    if args.subject not in SUBJECTS:
        raise ValueError("unknown native calibration subject")
    if any(common_checkpoint.get(key) != value for key, value in COMMON_F256.items()):
        raise ValueError("common F256 checkpoint identity differs")
    config = training["config"]
    for candidate in (config, common_training["config"]):
        expected = {"mode": "grid", "pool_grid": [4, 4], "rank": 8, "steps": 64,
                    "pixels": args.pixels, "timestamp_policy": args.timestamp_policy, "recent_dense_steps": 2}
        if (any(candidate.get(key) != value for key, value in expected.items())
                or candidate.get("native_prefix", "all") != "all"
                or candidate.get("side_attention", "none") != "none"
                or candidate.get("temporal", "none") != "none"
                or candidate.get("preservation_teacher", False)):
            raise ValueError("requires exact native F/grid4x4/recent2 with no side/temporal/teacher module")
    if (common_training["id"] != COMMON_F256["run"]
            or common_training["config"].get("native_calibration", "none") != "none"
            or common_training["config"].get("native_observation_policy", "strict") != "strict"):
        raise ValueError("common parent must be the authenticated plain strict64 F256")
    mode = "none" if args.subject == "initial_full" else args.subject
    if args.subject == "initial_full":
        if (Path(args.checkpoint).resolve() != Path(args.common_full_checkpoint).resolve()
                or checkpoint != common_checkpoint or training["id"] != common_training["id"]):
            raise ValueError("initial_full must read the exact common F256 checkpoint without training")
        migration = {"read_only": True, "optimizer_loaded": False, "additional_training_updates": 0,
                     "native_prefix": "all", "maximum_actual_frames": 128,
                     "minimum_actual_frames": 4, "same_evaluation_inputs_as_all_final_subjects": True}
    else:
        initial = training.get("initial_checkpoint", {})
        migrated = initial.get("native_calibration_migration", {})
        if (config.get("native_calibration", "none") != mode or config.get("updates") != 256
                or checkpoint.get("update") != 256
                or config.get("native_observation_policy", "strict") != POLICY
                or config.get("allow_native_calibration_migration") is not True
                or config.get("accumulation") != 4 or config.get("seed") != 17
                or config.get("lr") != 2e-5 or config.get("calibration_lr_factor") != 50.
                or any(initial.get(key) != value for key, value in COMMON_F256.items())
                or initial.get("parent_run") != COMMON_F256["run"]
                or migrated.get("authorized") is not True or migrated.get("optimizer_reused") is not False
                or migrated.get("calibration") != mode):
            raise ValueError("final subject differs from the matched F256 balanced continuation protocol")
        migration = migrated
    return {"subject": args.subject, "native_prefix": "all", "calibration_mode": mode,
            "common_F256": COMMON_F256, "interface_migration": migration,
            "added_parameters": 0 if mode == "none" else 65792,
            "side_readers": False, "carried_lm_state": False}


def validate_loaded_parameters(net, checkpoint, receipt, mode):
    """Require exact LoRA AND calibration copies, including allocator absence."""
    if hasattr(net, "side_adapters") or hasattr(net, "temporal"):
        raise ValueError("unmatched side reader or temporal parameters were allocated")
    actual = {name: value for name, value in net.named_parameters() if value.requires_grad}
    if any(not name.startswith(("lm_model.", "calibrators.")) for name, _ in net.named_parameters()):
        raise ValueError("unmatched inactive parameter allocator exists")
    state = torch.load(Path(checkpoint) / "training.pt", map_location="cpu", weights_only=True)
    saved = state.get("parameters", {})
    if (not saved or actual.keys() != saved.keys() or state.get("run") != receipt["run"]
            or state.get("update") != receipt["update"] or tensor_digest(saved) != receipt["adapter_sha256"]):
        raise ValueError("checkpoint/runtime parameter identity differs")
    lora = {name: value for name, value in actual.items() if name.startswith("lm_model.")}
    calibration = {name: value for name, value in actual.items() if name.startswith("calibrators.")}
    expected = 0 if mode == "none" else 65792
    if (not lora or any("lora_" not in name for name in lora)
            or sum(value.numel() for value in calibration.values()) != expected
            or bool(calibration) != hasattr(net, "calibrators")):
        raise ValueError("declared calibration/LoRA capacity differs")
    if calibration and (set(net.calibrators) != {"15", "27"}
                        or any(adapter.mode != mode for adapter in net.calibrators.values())):
        raise ValueError("loaded calibration mode/layers differ")
    for name, parameter in actual.items():
        value = saved[name]
        if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape or value.dtype != parameter.dtype
                or not bool(torch.isfinite(value).all()) or not torch.equal(parameter.detach().cpu(), value)):
            raise ValueError(f"loaded checkpoint tensor differs: {name}")
    if any(value.dtype != torch.float32 for value in calibration.values()):
        raise ValueError("calibration parameters must remain FP32")
    return {"exact_checkpoint_copy": True, "parameter_sha256": tensor_digest(actual),
            "lora_sha256": tensor_digest(lora), "calibration_sha256": tensor_digest(calibration),
            "lora_parameters": sum(value.numel() for value in lora.values()),
            "added_parameters": expected, "parameter_tensors": len(actual)}


def expected_context_proof(net, steps, record, prefix, info):
    context = build_native_context(net.bb, steps, record, info, prefix, prefix - 1)
    return generation_context_proof(context, question_token_ids=net.bb.ids(record["native_layout"].question),
                                    prefix_tokens=prefix, prefill_tokens=prefix - 1)


def generate_then_score(net, steps, record, row, context_proof, mode):
    """Keep the first gold access strictly after gold-free native decoding."""
    forbidden = {"answer_text", "gold", "gold_answer", "label", "correct"}
    if record.get("answer") != 0 or forbidden.intersection(record):
        raise ValueError("reference answer leaked into the model/cache record")
    kwargs = {"return_context_audit": True} if mode != "none" else {}
    generated, first_logits = net.generate_native(steps, record, max_new_tokens=8,
        eos_ids=net.bb.tokenizer.eos_token_id, return_first_logits=True, **kwargs)
    if mode == "none":
        generated = {**generated, "calibration_context": context_proof}
    elif generated.get("calibration_context") != context_proof:
        raise ValueError("actual generation context differs from the answer-blind expected context")
    letters = [net.bb.ids(chr(65 + index)) for index in range(len(row["options"]))]
    if any(len(value) != 1 for value in letters):
        raise ValueError("option NLL requires single-token option letters")
    # No reference labels are consulted by native decoding or its context.
    scores = option_scores(first_logits, [value[0] for value in letters], row["answer"])
    return generated, {**scores, **score_answer(generated["response"], row)}


def validate_prediction(row, prediction, identity, observations):
    metrics = _validated_prediction(row, prediction, identity["id"])
    if prediction.get("subject") != identity["config"]["subject"]:
        raise ValueError("saved subject differs")
    validate_observation(row, prediction["observation"], observations)
    architecture = prediction["architecture"]
    validate_native_prefix(architecture, prediction["observation"], "full")
    context = architecture["calibration_context"]
    if (context.get("protocol") != "native-calibration-explicit-generation-context-v1"
            or context.get("prefix_tokens") != architecture["prefix_tokens"]
            or context.get("prefill_tokens") != architecture["prefix_tokens"] - 1
            or context.get("cutoff") != prediction["observation"]["query_time"]
            or context.get("historical_blocks") != architecture["observed_blocks"] - 2
            or context.get("explicit_per_call") is not True or context.get("decode_query_active") is not True
            or context.get("carried_lm_state") is not False
            or architecture.get("calibration_mode") != identity["subject"]["calibration_mode"]
            or architecture.get("source_query_sha256") != digest([row["question"], row["options"]])):
        raise ValueError("saved source/query/calibration context differs")
    hashes = ("history_slot_sha256", "intervals_sha256", "active_query_mask_sha256",
              "query_token_ids_sha256", "context_sha256")
    if any(not isinstance(context.get(key), str) or len(context[key]) != 64 for key in hashes):
        raise ValueError("missing immutable generation-context hash")
    generation = prediction["generation"]
    loaded = prediction["loaded_parameters"]
    if (generation["response"] != prediction["answer"] or generation["token_ids"] != prediction["token_ids"]
            or generation["max_new_tokens"] != 8 or len(prediction["token_ids"]) > 8
            or generation.get("calibration_context") != context
            or loaded.get("exact_checkpoint_copy") is not True
            or loaded.get("parameter_sha256") != identity["checkpoint"]["adapter_sha256"]
            or loaded.get("added_parameters") != identity["subject"]["added_parameters"]):
        raise ValueError("saved generation or exact parameter receipt differs")
    return metrics


def require_complete_comparison(out):
    """Metadata/coverage only; forbid any quality summary before all eight."""
    if out.parent.parent.name != "eval" or out.name not in SUBJECTS or out.parent.name not in COHORTS:
        raise ValueError("report output must be comparison-root/eval/dataset/subject")
    root = out.parent.parent.parent
    for mode in ("none", "unnormalized", "conserved"):
        marker = json.loads((root / "train" / mode / "checkpoint-000256" / "complete.json").read_text())
        if marker.get("update") != 256 or not marker.get("files"):
            raise ValueError("all three final256 checkpoints are required before any quality report")
    common_binding = None
    for dataset, count in COHORTS.items():
        expected = None
        for subject in SUBJECTS:
            folder = root / "eval" / dataset / subject
            run = json.loads((folder / "run.json").read_text())
            ids = run.get("ids", [])
            payload = {key: value for key, value in run.items() if key != "id"}
            if (run.get("protocol") != PROTOCOL or run.get("id") != digest(payload)
                    or run.get("config", {}).get("subject") != subject
                    or len(ids) != count or len(set(ids)) != count):
                raise ValueError("one full-cohort run identity/population differs")
            shared = (run["common_full_checkpoint"], run["runtime_backend"], run["model"], run["code"],
                      run["torch"], run["transformers"], run["peft"])
            if common_binding is None:
                common_binding = shared
            elif shared != common_binding:
                raise ValueError("eight-cohort common model, sources or backend differ")
            binding = (ids, run["manifest_sha256"], run["videos"], run["feature_cache_producer"],
                       run["common_full_checkpoint"], run["runtime_backend"])
            if expected is None:
                expected = binding
            elif binding != expected:
                raise ValueError("eight-cohort observations, common initialization or backend differ")
            paths = {hashlib.sha256(qid.encode()).hexdigest() + ".json" for qid in ids}
            if {path.name for path in (folder / "questions").glob("*.json")} != paths:
                raise ValueError("all eight question populations must complete before any quality report")


@torch.no_grad()
def run(args):
    import peft
    import transformers

    if (args.subject not in SUBJECTS or args.split != "val" or args.steps != 64 or args.pixels != 65536
            or args.timestamp_policy != "native-index-fps" or args.shards != 4 or not 0 <= args.shard < 4
            or args.max_new_tokens != 8 or args.decode_workers < 1 or args.limit
            or args.expected_count not in (1744, 674) or args.question_limit_per_shard < 0):
        raise ValueError("requires frozen full1744/674 cohorts, four shards, raw greedy8 and capped128 actual frames")
    rows = select_records(read_split(Path(args.manifest), args.split), 0)
    if len(rows) != args.expected_count or any("options" not in row for row in rows):
        raise ValueError("complete frozen MC cohort count differs")
    checkpoint = Path(args.checkpoint)
    training, checkpoint_receipt = load_training(checkpoint)
    common_training, common_receipt = load_training(args.common_full_checkpoint)
    original = checkpoint_identity(args.model)
    if training["model"] != original or common_training["model"] != original:
        raise ValueError("base model differs from the common/final checkpoint")
    code = {name: sha256(Path(__file__).parent / name) for name in EXECUTED_CODE}
    media = EvaluationMedia(args.media_index, args.feature_cache)
    videos = {video: media.get(video)["sha256"] for video in sorted({row["video"] for row in rows})}
    reference, observations, producer, _ = shared_feature_binding(args, rows, original, code, videos)
    if reference["torch"] != str(torch.__version__) or reference["transformers"] != transformers.__version__:
        raise ValueError("frozen visual producer runtime differs")
    subject = check_subject(args, training, checkpoint_receipt, common_training, common_receipt)
    backend = runtime_backend_proof(args)
    config = {key: value for key, value in vars(args).items() if key not in
              ("out", "shard", "device", "report_only", "question_limit_per_shard", "backend_installation", "backend_admission")}
    identity = {"protocol": PROTOCOL, "config": config, "subject": subject, "runtime_backend": backend,
                "torch": str(torch.__version__), "transformers": transformers.__version__, "peft": peft.__version__,
                "model": original, "checkpoint": checkpoint_receipt, "training_run": training["id"],
                "common_full_checkpoint": common_receipt, "manifest_sha256": sha256(args.manifest),
                "ids": [row["id"] for row in rows], "videos": videos, "code": code,
                "model_factory": {"module": "trace_vl.core_vlm.calibrated_native" if subject["added_parameters"] else
                                  "trace_vl.core_vlm.native_recent", "native_prefix": "all",
                                  "mode": subject["calibration_mode"], "added_parameters": subject["added_parameters"]},
                "media_index_sha256": producer["media_index_sha256"], "feature_cache_producer": producer,
                "generation": "gold-free raw full-vocabulary greedy8; option NLL computed afterwards",
                "scope": "reused public development; same bounded sampled prefix; fresh disposable LM state per question"}
    identity["id"] = digest(identity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ensure_run_manifest(out / "run.json", identity)
    units = out / "questions"
    units.mkdir(exist_ok=True)

    def question_path(row):
        return units / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")

    if args.report_only:
        require_complete_comparison(out)
        if any(not question_path(row).is_file() for row in rows):
            raise ValueError("full cohort required before any quality report")
        predictions = [json.loads(question_path(row).read_text()) for row in rows]
        for row, prediction in zip(rows, predictions, strict=True):
            validate_prediction(row, prediction, identity, observations)
        report = {**summarize(rows, predictions, identity["id"]), **subject, "runtime_backend": backend,
                  "feature_cache_producer": producer}
        atomic_text(out / "predictions.jsonl", "".join(json.dumps(p, allow_nan=False) + "\n" for p in predictions))
        atomic_text(out / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, allow_nan=False), flush=True)
        return report
    with (out / f".shard-{args.shard}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for row in rows[args.shard::4]:
            path = question_path(row)
            if path.is_file():
                validate_prediction(row, json.loads(path.read_text()), identity, observations)
            else:
                pending.append(row)
        if args.question_limit_per_shard:
            pending = pending[:args.question_limit_per_shard]
        if not pending:
            return {"shard": args.shard, "pending": 0}
        torch.manual_seed(7)
        bb = Backbone(BackboneConfig(name=args.model, dtype="bfloat16", local_files_only=True),
                      StreamConfig(pixels_per_frame=args.pixels), device=args.device)
        bb.add_lora(8, 16, dropout=0., adapter=str(checkpoint / "adapter"))
        mode = subject["calibration_mode"]
        net = (make_native_qa(bb, native_prefix="all", mode="grid", pool_grid=(4, 4), recent_dense_steps=2,
                              answer_end_token_id=bb.tokenizer.eos_token_id) if mode == "none" else
               CalibratedNativeVideoQALoss(bb, mode=mode, answer_end_token_id=bb.tokenizer.eos_token_id))
        try:
            if mode != "none":
                load_calibration_parameters(net, checkpoint)
            loaded = validate_loaded_parameters(net, checkpoint, checkpoint_receipt, mode)
            net.eval()
            net.requires_grad_(False)
            inputs = [model_record(row) for row in rows]
            by_id = {row["id"]: row for row in inputs}
            cache_args = argparse.Namespace(**vars(args))
            cache_args.feature_cache = producer["cache_root"]
            samples = FrozenEvaluationSamples(bb, cache_args, inputs, reference, media)
            for number, row in enumerate(pending):
                began = time.monotonic()
                hits, writes = samples.hits, samples.writes
                steps, record = samples.batch([by_id[row["id"]]])[0]
                observation = record["native_layout"].audit
                validate_observation(row, observation, observations)
                embeds, _, _, _, info = net.prefix(steps, record)
                prefix = embeds.shape[1]
                context_proof = expected_context_proof(net, steps, record, prefix, info)
                proof = {**info, "prefix_tokens": prefix, "calibration_mode": mode,
                         "calibration_context": context_proof,
                         "source_query_sha256": digest([row["question"], row["options"]])}
                del embeds
                validate_native_prefix(proof, observation, "full")
                prepared = time.monotonic()
                generated, scores = generate_then_score(net, steps, record, row, context_proof, mode)
                if bb.device.type == "cuda":
                    torch.cuda.synchronize(bb.device)
                finished = time.monotonic()
                prediction = {"run": identity["id"], "subject": args.subject, "id": row["id"],
                    "video": row["video"], "source_group": row.get("source_group", row["video"]), "task": row.get("task"),
                    "answer": generated["response"], "token_ids": generated["token_ids"], "generation": generated,
                    **scores, "observation": observation,
                    "architecture": proof, "loaded_parameters": loaded,
                    "vision_cache_external_producer": samples.provenance[samples.key_by_id[row["id"]]],
                    "timing": {"sample_preparation_seconds": prepared - began, "generation_seconds": finished - prepared,
                               "total_seconds": finished - began, "vision_cache_hit": samples.hits - hits,
                               "vision_cache_write": samples.writes - writes}}
                validate_prediction(row, prediction, identity, observations)
                atomic_text(question_path(row), json.dumps(prediction, allow_nan=False) + "\n")
                print(json.dumps({"subject": args.subject, "shard": args.shard, "completed_this_invocation": number + 1,
                                  "actual_frames": 2 * len(steps), "seconds": finished - began}), flush=True)
        finally:
            net.close()
    return {"shard": args.shard, "completed_this_invocation": len(pending)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", choices=SUBJECTS, required=True)
    for name in ("model", "checkpoint", "common-full-checkpoint", "manifest", "out", "feature-cache",
                 "media-index", "shared-eval-root"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--backend", choices=("torch", "fp32-ieee"), default="torch")
    parser.add_argument("--backend-installation")
    parser.add_argument("--backend-admission")
    parser.add_argument("--split", default="val")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--pixels", type=int, default=65536)
    parser.add_argument("--timestamp-policy", default="native-index-fps")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--decode-workers", type=int, default=2)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--question-limit-per-shard", type=int, default=0)
    parser.add_argument("--native-check", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
