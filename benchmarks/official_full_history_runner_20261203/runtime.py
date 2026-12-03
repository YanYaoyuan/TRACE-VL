"""Reuse the executed181-source native pipeline; model imports are deferred."""
import argparse
import importlib
from pathlib import Path
import sys

from common import MODEL_PROTOCOL, POLICY, SUBJECTS, digest, need, preimport_environment, read, sha, validate_generation
from descriptor import load_descriptor


def public_request(value):
    need(isinstance(value, dict) and set(value) == {"request_id", "prompt", "qualified_clip", "role"}
         and all(isinstance(value[key], str) and value[key] for key in ("request_id", "prompt", "qualified_clip"))
         and value["role"] in ("short", "free"), "exact_public_prompt_clip_request_required")
    return value


def make_record(request, descriptor, plan):
    return {"id": digest([POLICY, request["request_id"], request["prompt"], descriptor["id"]]),
            "video": descriptor["artifacts"]["clip"]["path"], "protocol": "online", "question": request["prompt"],
            "answer_text": "unused", "query_time": plan["query_clip_seconds"],
            "observation": {"start": 0., "end": plan["decode_end_inclusive_seconds"]}}


def validate_audit(audit, descriptor, plan):
    indices = audit["frame_indices"]
    times = [float(value) for pair in audit["frame_times"] for value in pair]
    need(len(indices) == len(times) == plan["frames"] and len(set(indices)) == len(indices)
         and all(type(index) is int and index in plan["eligible_indices"] for index in indices)
         and all(a < b for a, b in zip(indices, indices[1:]))
         and all(a < b for a, b in zip(times, times[1:]))
         and all(time == plan["normalized_pts"][index] and 0 <= time < plan["query_clip_seconds"]
                 for index, time in zip(indices, times, strict=True))
         and audit["video_sha256"] == descriptor["artifacts"]["clip"]["sha256"], "actual_encoded_frame_audit_differs")


class Runtime:
    def __init__(self, protocol, subject, feature_cache, device="cuda:0", engineering=False):
        need(subject in SUBJECTS, "fixed_official_subject_required")
        preimport_environment()
        source = Path(protocol["source_root"]).resolve()
        for name, module in tuple(sys.modules.items()):
            if name == "trace_vl" or name.startswith("trace_vl."):
                need(getattr(module, "__file__", None)
                     and Path(module.__file__).resolve().is_relative_to(source / "src"), "other_model_source_already_imported")
        need(sha(source / "full-history-release.json") == protocol["model_release_sha256"], "actual_model_release_changed")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(source / "src"))
        self.modules = {name: importlib.import_module("trace_vl." + name) for name in (
            "core_vlm.full_history_training", "core_vlm.native_calibration_evaluate", "core_vlm.native_recent",
            "core_vlm.native", "core_vlm.feature_cache", "core_vlm.data", "core_vlm.control", "core_vlm.train",
            "v3.backbone", "v3.config")}
        helper = self.modules["core_vlm.full_history_training"]
        release = helper.authenticate_release()
        need(release["id"] == protocol["model_release_id"], "actual181_model_release_identity_differs")
        need(sha(protocol["training_audit"]) == protocol["training_audit_sha256"]
             and sha(protocol["development_report"]) == protocol["development_report_sha256"], "completed_training_study_evidence_changed")
        audit = read(protocol["training_audit"])
        need(audit.get("complete") is True and audit.get("passed") is True and audit.get("target_update") == 256
             and audit.get("model_release_id") == release["id"] and audit.get("same_complete_schedule") is True,
             "complete_paired256_training_audit_required")
        evaluation = self.modules["core_vlm.native_calibration_evaluate"]
        torch = importlib.import_module("torch")
        self.torch, self.protocol, self.subject = torch, protocol, subject
        self.feature_cache, self.engineering = Path(feature_cache), engineering
        torch.cuda.set_device(torch.device(device))
        backend = evaluation.runtime_backend_proof(argparse.Namespace(backend="torch", backend_installation=None, backend_admission=None))
        base = self.modules["core_vlm.control"].checkpoint_identity(protocol["model"])
        loaded, training, checkpoint = None, None, None
        # Authenticate both fixed studies even for the original-model baseline;
        # the actual original backbone bytes must match the completed study.
        subjects = {}
        for name, pin in protocol["checkpoints"].items():
            need(sha(Path(pin["path"]) / "complete.json") == pin["complete_sha256"], "actual_final256_checkpoint_bytes_changed")
            run, cp = evaluation.load_training(pin["path"])
            need(run.get("protocol") == MODEL_PROTOCOL and run.get("full_history_release") == release
                 and run.get("full_history_arm") == run["config"].get("full_history_arm") == pin["arm"]
                 and run["model"] == base and cp["run"] == run["id"] and cp["update"] == 256
                 and cp["adapter_sha256"] == pin["parameter_sha256"]
                 and cp["adapter_sha256"] == audit["arms"][pin["arm"]]["parameter_sha256"]
                 and pin["complete_sha256"] == audit["arms"][pin["arm"]]["checkpoint_complete_sha256"],
                 "fixed_trained_subject_identity_differs")
            subjects[name] = (run, cp)
        torch.manual_seed(7)
        backbone, config = self.modules["v3.backbone"], self.modules["v3.config"]
        self.bb = backbone.Backbone(config.BackboneConfig(name=protocol["model"], dtype="bfloat16", local_files_only=True),
            config.StreamConfig(pixels_per_frame=65536), device=device)
        native = self.modules["core_vlm.native_recent"]
        if subject != "original4b_full":
            pin = protocol["checkpoints"][subject]
            training, checkpoint = subjects[subject]
            self.bb.add_lora(8, 16, dropout=0., adapter=str(Path(pin["path"]) / "adapter"))
            trained = native.make_native_qa(self.bb, **helper.geometry(pin["arm"]), answer_end_token_id=self.bb.tokenizer.eos_token_id)
            loaded = helper.load_parameters(trained, pin["path"], checkpoint)
            initial = read(Path(pin["path"]).parent / "initialization.json")
            need(initial.get("id") == initial.get("run") == training["id"]
                 and initial.get("native_path") == trained.architecture_config(), "actual_trained_geometry_descriptor_differs")
            trained_geometry = trained.architecture_config()
        else:
            self.bb.model.requires_grad_(False)
            trained_geometry = {"architecture": "original-Qwen3.5-4B", "training_updates_in_project": 0, "LoRA": False}
        need(self.bb.tokenizer.eos_token_id is not None, "actual_native_EOS_required")
        self.net = native.make_native_qa(self.bb, native_prefix="all", mode="full", pool_grid=(4, 4), recent_dense_steps=0,
            answer_end_token_id=self.bb.tokenizer.eos_token_id)
        actual = {name: value for name, value in self.net.named_parameters() if "lora_" in name}
        if subject == "original4b_full":
            need(not actual, "original_baseline_must_allocate_no_LoRA")
            loaded = {"original_backbone_exact": True, "lora_parameters": 0, "added_parameters": 0}
        else:
            need(self.modules["core_vlm.train"].tensor_digest(actual) == checkpoint["adapter_sha256"],
                 "full_read_geometry_changed_loaded_LoRA")
        self.net.eval()
        self.net.requires_grad_(False)
        self.proof = {"subject": subject, "release_id": release["id"], "model_release_sha256": protocol["model_release_sha256"],
            "model_base": base, "checkpoint": checkpoint, "checkpoint_complete_sha256":
                protocol["checkpoints"][subject]["complete_sha256"] if subject != "original4b_full" else None,
            "loaded_parameters": loaded, "trained_geometry": trained_geometry, "inference_geometry": self.net.architecture_config(),
            "inference_geometry_migration": subject == "grid_full", "backend": backend,
            "training_updates_in_project": 0 if subject == "original4b_full" else 256,
            "official_admission_pending": True}
        names = ("native.py", "data.py", "feature_cache.py", "../v3/backbone.py")
        self.visual_code = {name: sha(source / "src/trace_vl/core_vlm" / name) for name in names}

    def sample(self, request, descriptor, metadata, plan, *, direct=False):
        record = make_record(request, descriptor, plan)
        data, native = self.modules["core_vlm.data"], self.modules["core_vlm.native"]
        if direct:
            images, times, resolved, audit = data.decode_observation(record, steps=plan["steps"], pixels=65536,
                media=(Path(record["video"]), metadata, descriptor["artifacts"]["clip"]["sha256"]))
            validate_audit(audit, descriptor, plan)
            layout = native.prepare_native(self.bb.processor, images, times, resolved, audit, allow_native_timestamp_approximation=True)
            self.bb.visual.eval()
            return native.encode_native(self.bb, layout), {**resolved, "native_layout": layout}, {"direct": True}
        base_class = self.modules["core_vlm.feature_cache"].SharedVisionSamples

        class EncodedSamples(base_class):
            def _decode(_self, row):
                decoded = data.decode_observation(row, steps=plan["steps"], pixels=65536,
                    media=(Path(row["video"]), metadata, descriptor["artifacts"]["clip"]["sha256"]))
                validate_audit(decoded[3], descriptor, plan)
                return decoded

        namespace = self.feature_cache / POLICY / digest([descriptor["id"], request["prompt"], self.protocol["model_release_sha256"]])
        args = argparse.Namespace(feature_cache=str(namespace), steps=plan["steps"], pixels=65536,
            timestamp_policy="native-index-fps", native_check=self.engineering, decode_workers=1)
        run = {"config": vars(args), "manifest_sha256": digest([record]), "ids": [record["id"]],
            "videos": {record["video"]: descriptor["artifacts"]["clip"]["sha256"]},
            "model": self.proof["model_base"], "torch": str(self.torch.__version__),
            "transformers": importlib.import_module("transformers").__version__, "code": self.visual_code}
        samples = EncodedSamples(self.bb, args, [record], run)
        steps, prepared = samples.batch([record])[0]
        return steps, prepared, {"hit": samples.hits, "write": samples.writes, "root": str(samples.root)}

    def generate(self, request, *, capture=False):
        public_request(request)
        descriptor, metadata, plan, clocks = load_descriptor(request["qualified_clip"], self.protocol)
        need((self.engineering and descriptor["purpose"] == "TRAIN-engineering-only")
             or (not self.engineering and descriptor["purpose"] == "benchmark" and descriptor["decision_id"] == request["request_id"]),
             "request_descriptor_purpose_or_decision_differs")
        with self.torch.no_grad():
            steps, record, cache = self.sample(request, descriptor, metadata, plan)
            need(record["question"] == request["prompt"] and record["native_layout"].question == request["prompt"]
                 and "options" not in record and "answer" not in record, "official_free_text_prompt_changed")
            validate_audit(record["native_layout"].audit, descriptor, plan)
            embeds, positions, _, _, info = self.net.prefix(steps, record)
            need(info["visual_tokens_per_step"] == [step.grid[0] * step.grid[1] for step in steps]
                 and info["recent_dense_steps"] == 0 and info["mode"] == "full", "actual_full_native_tokens_required")
            budget = self.protocol["short_max_new_tokens"] if request["role"] == "short" else self.protocol["free_max_new_tokens"]
            generated = self.net.generate_native(steps, record, max_new_tokens=budget,
                eos_ids=self.bb.tokenizer.eos_token_id, return_first_logits=capture)
            first = None
            if capture:
                generated, first = generated
                first = first.detach().cpu().float().clone()
            validate_generation(generated, budget)
            result = {"request_id": request["request_id"], "raw_response": generated["response"], "generation": generated,
                "descriptor_sha256": sha(request["qualified_clip"]), "encoded_clocks": clocks,
                "observation": record["native_layout"].audit, "architecture": {**info, "prefix_tokens": int(embeds.shape[1])},
                "checkpoint_runtime": self.proof, "feature_cache": cache, "role": request["role"],
                "generation_policy": {"max_new_tokens": budget, "full_vocabulary_greedy": True,
                                      "forced_options": False, "response_cleanup": False},
                "original_source_affine_mapping_claimed": False, "engineering_only": self.engineering}
            self.last_sample = (steps, record, cache)
            del embeds, positions
            return (result, first) if capture else result

    def close(self):
        self.net.close()
