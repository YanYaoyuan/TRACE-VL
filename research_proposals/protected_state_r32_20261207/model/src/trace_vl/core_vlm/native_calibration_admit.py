"""A100 engineering admission; no validation predictions or QA score reporting.

Run once per bias mode before training. This uses an actual qualified TRAIN
long observation and an explicit history-free engineering view. It is not a
model-quality evaluation, and never exports question IDs, prompts or answers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from trace_vl.v3.backbone import Backbone
from trace_vl.v3.config import BackboneConfig, StreamConfig
from trace_vl.v3.run_io import atomic_text

from .calibrated_native import CalibratedNativeVideoQALoss, load_calibration_parameters
from .calibration_training import (
    COMMON_F256,
    POLICY,
    gradient_audit,
    make_optimizer,
    validate_curriculum,
    validate_initial_native,
    verify_loaded_initialization,
)
from .capped_native_samples import CappedNativeTrainingSamples, observation_binding
from .control import checkpoint_identity
from .data import read_split, sha256
from .native_backend import prepare_backend
from .t2_evaluate import EvaluationMedia, capped_blocks
from .t2_native import recent_native_record
from .train import (
    checked_checkpoint,
    gradient_norm,
    initial_checkpoint,
    parameter_delta_norm,
    parameter_groups,
    restore_checkpoint,
    save_checkpoint,
    tensor_digest,
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run(cli):
    import transformers

    args = SimpleNamespace(model=cli.model, init_checkpoint=cli.checkpoint, native_calibration=cli.mode,
        calibration_lr_factor=50., allow_native_calibration_migration=True,
        allow_native_observation_migration=False, native_observation_policy=POLICY,
        native_prefix="all", steps=64, mode="grid", pool_grid=[4, 4], rank=8, pixels=65536,
        recent_dense_steps=2, timestamp_policy="native-index-fps", side_attention="none", temporal="none",
        preservation_teacher=False, preservation_weight=0., microbatch_size=1, updates=256,
        accumulation=4, seed=17, lr=2e-5, examples=0, training_media_index=cli.training_media_index,
        feature_cache=cli.feature_cache, manifest=cli.manifest, decode_workers=1,
        native_check=True, cache_mb=512, native_backend=cli.native_backend)
    rows = sorted(read_split(Path(cli.manifest), "train"), key=lambda row: row["id"])
    validate_curriculum(rows, args, 4)
    initial = initial_checkpoint(args)
    backend = prepare_backend(cli.native_backend)
    package = Path(__file__).parent
    code = {name: sha256(package / name) for name in (
        "native_calibration_admit.py", "calibration_training.py", "calibrated_native.py",
        "conditional_calibration.py", "calibration_generation.py", "capped_native_samples.py",
        "native_backend.py", "train.py", "native.py", "data.py", "feature_cache.py",
        "t2_evaluate.py", "../v3/backbone.py")}
    binding = {"protocol": "native-calibration-engineering-admission-v1", "mode": cli.mode,
        "initial_checkpoint": COMMON_F256, "model": checkpoint_identity(cli.model),
        "manifest_sha256": sha256(cli.manifest), "media_index_sha256": sha256(cli.training_media_index),
        "code": code, "backend": backend, "device": cli.device,
        "engineering_only": True, "quality_evaluation": False}
    binding_id = digest(binding)
    out = Path(cli.out)
    receipt_path = out / "receipt.json"
    if out.exists():
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("complete") and receipt.get("passed") and receipt.get("binding") == binding:
                checkpoint = checked_checkpoint(out / "checkpoint-000001", binding_id)
                if checkpoint["adapter_sha256"] != receipt["reloaded_parameters_sha256"]:
                    raise ValueError("saved admission checkpoint changed")
                print(json.dumps({"complete": True, "passed": True, "mode": cli.mode,
                                  "receipt_reused": True, "binding_sha256": binding_id}))
                return 0
        raise FileExistsError("engineering admission requires a fresh output or exact passed receipt")
    out.mkdir(parents=True)
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_device(torch.device(cli.device))
        torch.manual_seed(17)
        torch.cuda.manual_seed_all(17)
        bb = Backbone(BackboneConfig(name=cli.model, dtype="bfloat16", local_files_only=True),
                      StreamConfig(pixels_per_frame=65536), device=cli.device)
        bb.add_lora(8, 16, dropout=0., adapter=str(Path(cli.checkpoint) / "adapter"))
        bb.enable_checkpointing()
        if bb.tokenizer.eos_token_id is None:
            raise ValueError("answer EOS is required")
        net = CalibratedNativeVideoQALoss(bb, mode=cli.mode,
            answer_end_token_id=bb.tokenizer.eos_token_id)
        parameters = {name: value for name, value in net.named_parameters() if value.requires_grad}
        initialization = verify_loaded_initialization(args, parameters)
        groups = parameter_groups(parameters)
        media = EvaluationMedia(cli.training_media_index, cli.feature_cache)
        videos = {video: media.get(video)["sha256"] for video in sorted({row["video"] for row in rows})}
        data_run = {"config": vars(args), "initial_checkpoint": initial, "code": code,
            "manifest_sha256": binding["manifest_sha256"], "ids": [row["id"] for row in rows],
            "videos": videos, "model": binding["model"], "torch": str(torch.__version__),
            "transformers": transformers.__version__}
        data_run["native_observation_binding"] = observation_binding(args, data_run)
        samples = CappedNativeTrainingSamples(bb, args, rows, data_run)
        long_row = next((row for row in rows
                         if capped_blocks(row, media.get(row["video"])["metadata"], 64)[0] == 64), None)
        if long_row is None:
            raise ValueError("qualified curriculum has no actual128-frame engineering observation")
        steps, record = samples.batch([long_row])[0]
        parity = validate_initial_native(net, steps, record)
        short_row = next((row for row in rows
                          if capped_blocks(row, media.get(row["video"])["metadata"], 64)[0] == 2), None)
        if short_row is None:
            short_steps, short_record = recent_native_record(bb, steps, record, 2)
            short_scope = "engineering-only recent2 view; no label-validity or curriculum observation claim"
        else:
            short_steps, short_record = samples.batch([short_row])[0]
            short_scope = "actual qualified four-frame observation; gradient contract only"
        optimizer = make_optimizer(groups, 2e-5, 50.)
        net.train()
        optimizer.zero_grad(set_to_none=True)
        short_loss, _ = net(short_steps, short_record)
        if not bool(torch.isfinite(short_loss)):
            raise RuntimeError("nonfinite history-free engineering CE")
        short_loss.backward()
        short_gradients = gradient_audit(groups["calibration"])
        short_lora = gradient_norm(groups["lora"])
        if (any(value != 0. for value in short_gradients.values())
                or not math.isfinite(short_lora) or short_lora <= 0):
            raise RuntimeError("history-free QA graph or LoRA gradient contract failed")
        del short_loss
        optimizer.zero_grad(set_to_none=True)
        long_loss, _ = net(steps, record)
        if not bool(torch.isfinite(long_loss)):
            raise RuntimeError("nonfinite long engineering CE")
        long_loss.backward()
        long_gradients = gradient_audit(groups["calibration"])
        long_lora = gradient_norm(groups["lora"])
        if (any(value <= 0. for value in long_gradients.values())
                or not math.isfinite(long_lora) or long_lora <= 0):
            raise RuntimeError("long QA does not reach every calibrator tensor and LM LoRA")
        del long_loss
        torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1., error_if_nonfinite=True)
        before = {name: value.detach().clone() for name, value in parameters.items()}
        optimizer.step()
        movement = {name: parameter_delta_norm(values, before) for name, values in groups.items()}
        if (any(not math.isfinite(value) for value in movement.values())
                or movement["lora"] <= 0 or movement["calibration"] <= 0):
            raise RuntimeError("joint-QA optimizer did not move LoRA and calibration")
        del before
        trained_sha = tensor_digest(parameters)
        save_checkpoint(out, 1, binding_id, bb, parameters, optimizer, 0, 1, [{"update": 1, "engineering_only": True}])
        with torch.no_grad():
            for value in parameters.values():
                value.zero_()
        restore_checkpoint(out / "checkpoint-000001", binding_id, parameters, optimizer, 0, 1)
        if tensor_digest(parameters) != trained_sha:
            raise RuntimeError("joint checkpoint recovery was not exact")
        with torch.no_grad():
            for value in net.calibrators.parameters():
                value.zero_()
        load_calibration_parameters(net, out / "checkpoint-000001")
        if tensor_digest(parameters) != trained_sha:
            raise RuntimeError("standalone evaluator calibration loading was not exact")
        observation = {"decoded_rgb_sha256": record["native_layout"].audit.get("decoded_rgb_sha256"),
                       "frame_times": [list(step.frame_times) for step in steps],
                       "native_input_ids_sha256": record["native_layout"].audit.get("input_ids_sha256")}
        receipt = {"complete": True, "passed": True, "binding": binding, "binding_sha256": binding_id,
            "mode": cli.mode, "initialization": initialization, "zero_initial_parity": parity,
            "long_observation_sha256": digest(observation), "long_observed_blocks": len(steps),
            "long_calibration_qa_gradient_norms": long_gradients,
            "long_lora_qa_gradient_norm": long_lora,
            "short_observed_blocks": len(short_steps), "short_scope": short_scope,
            "short_calibration_qa_gradient_norms": short_gradients,
            "short_lora_qa_gradient_norm": short_lora,
            "short_all_parameters_in_graph": True, "optimizer_movement_l2": movement,
            "reloaded_parameters_sha256": trained_sha, "checkpoint_reload_exact": True,
            "standalone_calibration_load_exact": True, "quality_evaluation": False}
        atomic_text(receipt_path, json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        net.close()
        print(json.dumps({"complete": True, "passed": True, "mode": cli.mode, "binding_sha256": binding_id}))
        return 0
    except Exception as error:
        atomic_text(receipt_path, json.dumps({"complete": True, "passed": False, "mode": cli.mode,
            "binding_sha256": binding_id, "error_type": type(error).__name__,
            "quality_evaluation": False}, indent=2) + "\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "checkpoint", "manifest", "training-media-index", "feature-cache", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--mode", choices=("unnormalized", "conserved"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--native-backend", choices=("torch",), default="torch")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
