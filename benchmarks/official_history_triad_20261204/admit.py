"""One fresh TRAIN-only direct/cold/warm13-cache admission per history arm."""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from triad_common import (ARMS, OLD_CONFIG, OLD_RUNTIME, SUBJECTS, authenticate,
                          frozen_modules, need, read, sha, validate_consumed_tokens,
                          write_new)
from triad_runtime import TriadRuntime


def native_consumption_parity(runtime, sample):
    """Match the selected exact native layout, including compact recent MRoPE."""
    torch = runtime.torch
    steps, record, _cache = sample
    native = runtime.modules["core_vlm.native_recent"]
    selected, selected_record = steps, record
    if runtime.arm == "recent":
        selected, selected_record = native.recent_native_record(runtime.bb, steps, record, 2)
        need(selected_record["native_layout"].question == record["native_layout"].question
             and selected_record["native_layout"].frame_times == [list(step.frame_times) for step in steps[-2:]]
             and selected_record["native_layout"].audit["timestamp_text_seconds"]
                 == record["native_layout"].audit["timestamp_text_seconds"][-2:],
             "compact_recent_layout_must_retain_exact_original_question_and_timestamps")
    control = native.make_native_qa(runtime.bb, native_prefix="all", mode="full", pool_grid=(4, 4),
        recent_dense_steps=0, answer_end_token_id=runtime.bb.tokenizer.eos_token_id)
    try:
        with torch.no_grad():
            expected = control.prefix(selected, selected_record)
            actual = runtime.net.prefix(steps, record)
            validate_consumed_tokens(actual[4], [step.grid for step in steps], runtime.arm,
                                    [list(step.frame_times) for step in steps])
            need(torch.equal(expected[0], actual[0]) and torch.equal(expected[1], actual[1])
                 and expected[2].pos == actual[2].pos,
                 "selected_native_prefix_embeddings_MRoPE_and_continuation_position_must_match")
    finally:
        control.close()
    return {"selected_native_prefix_embeddings_exact": True, "selected_native_MRoPE_exact": True,
            "native_continuation_position_exact": True,
            "original_sampled_timestamps_retained": True,
            "recent_compact_layout_recomputed_not_old_absolute_offsets": runtime.arm == "recent"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "descriptor", "constants", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=ARMS)
    args = parser.parse_args()
    os.umask(0o077)
    protocol, package_sha = authenticate(args.protocol)
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and not args.out.exists(),
         "fresh_single_GPU0_triad_TRAIN_admission_required")
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,name", "--format=csv,noheader,nounits"],
                                      text=True, timeout=20).splitlines()
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                   text=True, timeout=20).strip()
    need(len(devices) == 4 and not apps and all("A100" in row and int(row.split(",")[1]) >= 30720 for row in devices),
         "four_idle_A100s_required_no_process_will_be_stopped")
    frozen = frozen_modules()
    original = read(OLD_CONFIG)
    descriptor, metadata, plan, _clocks = frozen["descriptor"].load_descriptor(args.descriptor, original)
    need(descriptor["purpose"] == "TRAIN-engineering-only", "benchmark_descriptor_forbidden_in_TRAIN_admission")
    spec = importlib.util.spec_from_file_location("frozen_history_triad_admission_helpers", OLD_RUNTIME / "admit.py")
    helpers = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helpers
    spec.loader.exec_module(helpers)
    fixed = helpers.prompts(args.constants, original["ovo_prompt_constants_blob"])
    args.out.mkdir(parents=True, mode=0o700)
    runtime = TriadRuntime(protocol, args.arm, args.out / "private/features", engineering=True)
    torch, previous, events = runtime.torch, [None], []
    original_new_cache = runtime.bb.new_cache

    def fresh_cache():
        cache = original_new_cache()
        need(cache is not previous[0] and int(cache.get_seq_length()) == 0, "fresh_empty_disposable_LM_cache_required")
        previous[0] = cache
        events.append(True)
        return cache

    runtime.bb.new_cache = fresh_cache
    cases, first_request, first_generation = [], None, None
    try:
        for name, prompt, role in fixed:
            request = {"request_id": "TRAIN-" + name, "prompt": prompt, "qualified_clip": str(args.descriptor), "role": role}
            budget = original["short_max_new_tokens"] if role == "short" else original["free_max_new_tokens"]
            with torch.no_grad():
                direct = runtime.sample(request, descriptor, metadata, plan, direct=True)
                selected_parity = native_consumption_parity(runtime, direct)
                generated, first = runtime.net.generate_native(direct[0], direct[1], max_new_tokens=budget,
                    eos_ids=runtime.bb.tokenizer.eos_token_id, return_first_logits=True)
                first = first.detach().cpu().float().clone()
            cold, cold_first = runtime.generate(request, capture=True)
            comparison = helpers.compare(runtime, direct, runtime.last_sample)
            warm, warm_first = runtime.generate(request, capture=True)
            need(cold["generation"] == warm["generation"] == generated
                 and torch.equal(first, cold_first) and torch.equal(first, warm_first)
                 and cold["feature_cache"]["hit"] == 0 and cold["feature_cache"]["write"] == 1
                 and warm["feature_cache"]["hit"] == 1 and warm["feature_cache"]["write"] == 0
                 and cold["history_read"] == warm["history_read"],
                 "direct_cold_warm_tokens_EOS_logits_or_consumed_history_differ")
            cases.append({"case": name, "passed": True, "max_new_tokens": budget,
                "direct_cold_warm_first_all_vocab_exact": True, "raw_tokens_EOS_exact": True,
                "cold_write_warm_hit": True, "actual_full_or_recent_dense_consumption_validated": True,
                "history_read": cold["history_read"], **comparison, **selected_parity})
            if first_request is None:
                first_request, first_generation = request, generated
        repeated = runtime.generate(first_request)
        need(repeated["generation"] == first_generation and len(events) == 13,
             "A_B_A_fresh_cache_isolation_differs")
        proof_path = args.out / "private/runtime-proof.json"
        write_new(proof_path, runtime.proof)
        receipt = {"complete": True, "passed": True, "engineering_only": True, "arm": args.arm,
            "subject": SUBJECTS[args.arm], "posthoc_supplemental_control": True,
            "package_sha256": package_sha, "protocol_sha256": sha(args.protocol),
            "TRAIN_descriptor_sha256": sha(args.descriptor), "cases": cases, "fresh_cache_events": len(events),
            "A_B_A_isolation_exact": True, "runtime_proof_sha256": sha(proof_path),
            "runtime_proof_relative_path": "private/runtime-proof.json", "benchmark_questions_read": 0,
            "quality_scored": False,
            "scope": "Existing TRAIN MoviePy prefix; same grid256 weights and exact full/recent native read interface; no public answers scored"}
        write_new(args.out / "admission-receipt.json", receipt)
        print(json.dumps({"complete": True, "passed": True, "arm": args.arm,
                          "receipt_sha256": sha(args.out / "admission-receipt.json")}))
    finally:
        try:
            runtime.close()
        finally:
            runtime.bb.new_cache = original_new_cache
        del runtime, previous, original_new_cache
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
