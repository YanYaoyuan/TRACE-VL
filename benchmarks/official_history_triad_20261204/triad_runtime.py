"""Same grid256 weights, full/recent LM read, unchanged dense sampled cache."""
from pathlib import Path

from triad_common import (GRID_COMPLETE_SHA, GRID_PARAMETER_SHA, OLD_CONFIG, POLICY,
                          POSITION_POLICIES, SUBJECTS, authenticate, frozen_modules,
                          geometry, need, read, sha, validate_consumed_tokens)


class TriadRuntime:
    def __init__(self, protocol, arm, feature_cache, device="cuda:0", engineering=False):
        configured = geometry(arm)
        frozen = frozen_modules()
        package_protocol, package_sha = authenticate(Path(__file__).with_name("protocol.json"))
        need(protocol == package_protocol, "exact_supplemental_protocol_object_required")
        self.control_protocol, self.control_package_sha = protocol, package_sha
        self.arm, self.frozen = arm, frozen
        original = read(OLD_CONFIG)
        resource_runtime = frozen["deadline_adapter"].runtime_class(frozen["runtime"].Runtime)
        self._base = resource_runtime(original, "grid_full", feature_cache, device=device, engineering=engineering)
        self.bb, self.modules, self.torch = self._base.bb, self._base.modules, self._base.torch
        self.protocol, self.engineering = self._base.protocol, engineering
        self.proof = self._base.proof
        native = self.modules["core_vlm.native_recent"]
        old_net = self._base.net
        need(old_net.architecture_config().get("mode") == "full"
             and self.proof["checkpoint"]["adapter_sha256"] == GRID_PARAMETER_SHA
             and self.proof["checkpoint_complete_sha256"] == GRID_COMPLETE_SHA
             and self.proof["decode_resource_provenance"]["timeout_seconds"] == 1800,
             "exact_completed_grid256_resource_runtime_required")
        old_net.close()
        self.net = native.make_native_qa(self.bb, **configured,
            answer_end_token_id=self.bb.tokenizer.eos_token_id)
        parameters = {name: value for name, value in self.net.named_parameters() if "lora_" in name}
        need(self.modules["core_vlm.train"].tensor_digest(parameters) == GRID_PARAMETER_SHA,
             "history_read_replacement_must_preserve_loaded_grid256_weights")
        self.net.eval()
        self.net.requires_grad_(False)
        self._base.net = self.net
        self.proof.update(subject=SUBJECTS[arm], inference_geometry=self.net.architecture_config(),
                          inference_geometry_migration=True)
        self.proof["history_triad_control"] = {"policy": POLICY, "arm": arm,
            "posthoc_supplemental_control": True, "package_sha256": package_sha,
            "protocol_sha256": sha(Path(__file__).with_name("protocol.json")),
            "loaded_from_frozen_subject": "grid_full", "grid_LoRA_sha256": GRID_PARAMETER_SHA,
            "loaded_LoRA_unchanged": True, "new_trainable_parameters": 0,
            "dense_sampling_metadata_and_cache_identity_unchanged": True,
            "acquired_sampled_prefix": "same complete capped4..128 sampled frames as saved grid_full",
            "native_position_policy": POSITION_POLICIES[arm],
            "recent_means_last_two_original_sampled_blocks_not_contiguous_wall_clock_window": arm == "recent"}

    def sample(self, request, descriptor, metadata, plan, *, direct=False):
        return self._base.sample(request, descriptor, metadata, plan, direct=direct)

    def generate(self, request, *, capture=False):
        self.frozen["runtime"].public_request(request)
        descriptor, metadata, plan, clocks = self.frozen["descriptor"].load_descriptor(request["qualified_clip"], self.protocol)
        need((self.engineering and descriptor["purpose"] == "TRAIN-engineering-only")
             or (not self.engineering and descriptor["purpose"] == "benchmark"
                 and descriptor["decision_id"] == request["request_id"]), "request_descriptor_purpose_or_decision_differs")
        with self.torch.no_grad():
            steps, record, cache = self.sample(request, descriptor, metadata, plan)
            if not self.engineering:
                need(cache.get("hit") == 1 and cache.get("write") == 0,
                     "completed_shared_dense_feature_cache_hit_required_no_new_write")
            need(record["question"] == request["prompt"] and record["native_layout"].question == request["prompt"]
                 and "options" not in record and "answer" not in record, "official_free_text_prompt_changed")
            self.frozen["runtime"].validate_audit(record["native_layout"].audit, descriptor, plan)
            embeds, positions, _, _, info = self.net.prefix(steps, record)
            pairs = [list(step.frame_times) for step in steps]
            indices, counts = validate_consumed_tokens(info, [step.grid for step in steps], self.arm, pairs)
            timestamps = record["native_layout"].audit["timestamp_text_seconds"]
            selected_timestamps = [timestamps[index] for index in indices]
            need(info.get("timestamp_text_seconds") == selected_timestamps
                 and info.get("source_native_input_ids_sha256") == record["native_layout"].audit["input_ids_sha256"],
                 "original_sampled_timestamp_text_and_source_native_layout_must_be_retained")
            history = {"arm": self.arm, "acquired_sampled_blocks": len(steps),
                "acquired_sampled_frames": 2 * len(steps), "lm_consumed_block_indices": indices,
                "lm_consumed_frame_count": 2 * len(indices), "lm_consumed_frame_times": [pairs[index] for index in indices],
                "lm_consumed_timestamp_text_seconds": selected_timestamps,
                "lm_consumed_visual_tokens": sum(counts), "original_sampled_observation_retained": True,
                "native_position_policy": POSITION_POLICIES[self.arm]}
            budget = self.protocol["short_max_new_tokens"] if request["role"] == "short" else self.protocol["free_max_new_tokens"]
            generated = self.net.generate_native(steps, record, max_new_tokens=budget,
                eos_ids=self.bb.tokenizer.eos_token_id, return_first_logits=capture)
            first = None
            if capture:
                generated, first = generated
                first = first.detach().cpu().float().clone()
            self.frozen["common"].validate_generation(generated, budget)
            result = {"request_id": request["request_id"], "raw_response": generated["response"], "generation": generated,
                "descriptor_sha256": sha(request["qualified_clip"]), "encoded_clocks": clocks,
                "observation": record["native_layout"].audit,
                "architecture": {**info, "prefix_tokens": int(embeds.shape[1])}, "checkpoint_runtime": self.proof,
                "feature_cache": cache, "role": request["role"], "history_read": history,
                "generation_policy": {"max_new_tokens": budget, "full_vocabulary_greedy": True,
                                      "forced_options": False, "response_cleanup": False},
                "original_source_affine_mapping_claimed": False, "engineering_only": self.engineering,
                "posthoc_supplemental_control": True}
            self.last_sample = (steps, record, cache)
            del embeds, positions
            return (result, first) if capture else result

    def close(self):
        self._base.close()
