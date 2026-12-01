"""Reuse the executed model API; no new attention/generation implementation.

Importing this file is stdlib-only. Constructing ExecutedRuntime explicitly
loads the admitted Torch environment and model on the chosen device. Root must
not do that until the current four-GPU training/evaluation queue is complete.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from native_runner import authenticate_source, digest, file_sha, require_preimport_environment, validate_frame_audit


def import_executed(config):
    require_preimport_environment()
    source = Path(config.runtime_source).resolve()
    pins_path = Path(__file__).with_name("source-pins.json")
    pins = json.loads(pins_path.read_text())
    source_proof = authenticate_source(source, pins)
    for name, module in tuple(sys.modules.items()):
        if name == "trace_vl" or name.startswith("trace_vl."):
            origin = getattr(module, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(source / "src"):
                raise ValueError("another TRACE-VL checkout was already imported")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source / "src"))
    modules = {name: importlib.import_module("trace_vl." + name) for name in (
        "core_vlm.native_calibration_evaluate", "core_vlm.native", "core_vlm.native_recent",
        "core_vlm.calibrated_native", "core_vlm.feature_cache", "core_vlm.data",
        "v3.backbone", "v3.config")}
    for name, module in tuple(sys.modules.items()):
        if name == "trace_vl" or name.startswith("trace_vl."):
            origin = Path(module.__file__).resolve()
            if not origin.is_relative_to(source):
                raise ValueError("import escaped the executed source snapshot")
            relative = str(origin.relative_to(source))
            if pins["source_files"].get(relative) != file_sha(origin):
                raise ValueError("imported model dependency is not authenticated")
    return modules, {**source_proof, "source_pins_sha256": file_sha(pins_path)}, pins


class ExecutedRuntime:
    def __init__(self, config):
        config.validate()
        modules, source_proof, pins = import_executed(config)
        torch = importlib.import_module("torch")
        self.torch, self.config, self.modules = torch, config, modules
        evaluation = modules["core_vlm.native_calibration_evaluate"]
        args = argparse.Namespace(subject=config.subject, model=config.model, checkpoint=config.checkpoint,
            common_full_checkpoint=config.common_full_checkpoint, pixels=65536, timestamp_policy="native-index-fps",
            backend="torch", backend_installation=None, backend_admission=None)
        backend = evaluation.runtime_backend_proof(args)
        training, checkpoint = evaluation.load_training(config.checkpoint)
        common_training, common_checkpoint = evaluation.load_training(config.common_full_checkpoint)
        subject = evaluation.check_subject(args, training, checkpoint, common_training, common_checkpoint)
        base = evaluation.checkpoint_identity(config.model)
        if training["model"] != base or common_training["model"] != base:
            raise ValueError("model weights differ from the authenticated training checkpoint")
        torch.cuda.set_device(torch.device(config.device))
        torch.manual_seed(7)
        backbone = modules["v3.backbone"]
        configuration = modules["v3.config"]
        self.bb = backbone.Backbone(
            configuration.BackboneConfig(name=config.model, dtype="bfloat16", local_files_only=True),
            configuration.StreamConfig(pixels_per_frame=65536), device=config.device)
        self.bb.add_lora(8, 16, dropout=0., adapter=str(Path(config.checkpoint) / "adapter"))
        if self.bb.tokenizer.eos_token_id is None:
            raise ValueError("the executed native decoder requires its declared EOS")
        self.mode = subject["calibration_mode"]
        if self.mode == "none":
            self.net = modules["core_vlm.native_recent"].make_native_qa(self.bb, native_prefix="all", mode="grid",
                pool_grid=(4, 4), recent_dense_steps=2, answer_end_token_id=self.bb.tokenizer.eos_token_id)
        else:
            self.net = modules["core_vlm.calibrated_native"].CalibratedNativeVideoQALoss(
                self.bb, mode=self.mode, answer_end_token_id=self.bb.tokenizer.eos_token_id)
        try:
            if self.mode != "none":
                modules["core_vlm.calibrated_native"].load_calibration_parameters(self.net, config.checkpoint)
            loaded = evaluation.validate_loaded_parameters(self.net, config.checkpoint, checkpoint, self.mode)
            self.net.eval()
            self.net.requires_grad_(False)
        except Exception:
            self.net.close()
            raise
        self.proof = {"executed_source": source_proof, "backend": backend, "subject": subject,
                      "checkpoint": checkpoint, "exact_loaded_parameters": loaded,
                      "model_base": base, "modality": "video-only; no audio reader or fusion branch",
                      "this_runner_GPU_admitted": False}
        code = pins["source_files"]
        names = ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py")
        self.visual_code = {name: code[str(Path("src/trace_vl/core_vlm") / name).replace("core_vlm/../", "")]
                            for name in names}
        self.visual_producer = {"model": base, "torch": str(torch.__version__),
            "transformers": importlib.import_module("transformers").__version__,
            "dtype": "torch.bfloat16", "code": self.visual_code,
            "native_prompt": "exact supplied free-text prompt, no internal MC options instruction",
            "sampling": "executed uniform actual-frame decoder, explicit exclusive qualified end"}

    def sample(self, record, clip, metadata, plan, namespace):
        data = self.modules["core_vlm.data"]
        base_class = self.modules["core_vlm.feature_cache"].SharedVisionSamples

        class QualifiedSamples(base_class):
            def _decode(_self, row):
                decoded = data.decode_observation(row, steps=plan["steps"], pixels=65536,
                    media=(Path(clip.path), metadata, clip.clip_sha256))
                # The frozen cache publishes only after the exact selected PTS
                # have passed the qualified exclusive-end boundary.
                _images, _times, _resolved, audit = decoded
                validate_frame_audit(audit, clip, plan)
                return decoded

        args = argparse.Namespace(feature_cache=str(namespace), steps=plan["steps"], pixels=65536,
            timestamp_policy="native-index-fps", native_check=True, decode_workers=1)
        run = {"config": vars(args), "manifest_sha256": digest([record]), "ids": [record["id"]],
               "videos": {clip.path: clip.clip_sha256}, "model": self.visual_producer["model"],
               "torch": self.visual_producer["torch"], "transformers": self.visual_producer["transformers"],
               "code": self.visual_code}
        samples = QualifiedSamples(self.bb, args, [record], run)
        with self.torch.no_grad():
            steps, prepared = samples.batch([record])[0]
        return steps, prepared, {"hit": samples.hits, "write": samples.writes,
                                 "actual_root": str(samples.root),
                                 "native_check": "frozen full-token native/cache feature verification requested"}

    def generate_native(self, steps, record, budget):
        evaluation = self.modules["core_vlm.native_calibration_evaluate"]
        with self.torch.no_grad():
            self.net.eval()
            embeds, _positions, _counter, _placeholder, info = self.net.prefix(steps, record)
            prefix_tokens = embeds.shape[1]
            # The baseline has no calibration/query-mask mechanism. Official
            # template whitespace need not provide its standalone token boundary.
            # Calibrated modes retain the existing mandatory, fail-closed proof.
            context = (evaluation.expected_context_proof(self.net, steps, record, prefix_tokens, info)
                       if self.mode != "none" else None)
            del embeds
            kwargs = {"return_context_audit": True} if self.mode != "none" else {}
            generated = self.net.generate_native(steps, record, max_new_tokens=budget,
                eos_ids=self.bb.tokenizer.eos_token_id, return_first_logits=False, **kwargs)
            if self.mode != "none" and generated.get("calibration_context") != context:
                raise ValueError("actual cache-generation context differs from the gold-free prefix")
        return generated, {**self.net.architecture_config(), "prefix_tokens": prefix_tokens,
                           "calibration_context": context, "prompt_exact": True,
                           "teacher_forcing_called": False, "choice_logits_called": False}

    def close(self):
        self.net.close()
