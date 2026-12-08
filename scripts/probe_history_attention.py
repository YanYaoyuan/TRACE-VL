"""TRAIN-only mechanical smoke of a new FA intervention on frozen checkpoints.

No optimizer, training update, benchmark decision or accuracy is used. The NLL
target is explicitly synthetic and only checks finite teacher-forcing plumbing.
Load legacy weights with their original authenticated source, then import the
single new core module by file path. Do not copy or modify that frozen source.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="cuda:0")
    parser.add_argument("--memory-cap-gib", type=float, default=39)
    args = parser.parse_args()
    core_path = Path(__file__).resolve().parents[1] / "src/trace_vl/core_vlm/history_attention.py"
    entry = load_file("history_probe_legacy_eval", args.stage / "evaluation/evaluate_official.py")
    protocol_path = args.run_root / "private/protocol.frozen.json"
    protocol, package_sha = entry.authenticate(protocol_path)
    protocol["_path"] = str(protocol_path)
    descriptor_path = protocol["official_evaluation"]["TRAIN_descriptor"]
    assert sha(descriptor_path) == protocol["official_evaluation"]["TRAIN_descriptor_sha256"]
    frozen = entry.frozen_modules(protocol)
    descriptor, metadata, plan, _clocks = frozen["descriptor"].load_descriptor(
        descriptor_path, entry.read(protocol["official_evaluation"]["old_runtime_config"]))
    assert descriptor["purpose"] == "TRAIN-engineering-only"
    fixed = frozen["admit"].prompts(protocol["official_evaluation"]["constants"],
                                    protocol["official_evaluation"]["constants_git_blob"])
    name, prompt, role = fixed[0]
    request = {"request_id": "TRAIN-operator-" + name, "prompt": prompt,
               "qualified_clip": descriptor_path, "role": role}
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"engineering_only": True, "benchmark_questions_read": 0,
              "quality_scored": False, "synthetic_NLL_target": "A",
              "original_package_sha256": package_sha, "core_source_sha256": sha(core_path),
              "driver_source_sha256": sha(__file__), "protocol_sha256": sha(protocol_path),
              "TRAIN_descriptor_sha256": sha(descriptor_path), "arms": {}}
    began = time.monotonic()
    for arm in ("capacity", "protected"):
        checkpoint = args.run_root / "train" / arm / "checkpoint-001024"
        cache = (Path(protocol["admission"]["engineering_root"])
                 / "official-TRAIN-smoke" / arm / "private/features")
        runtime = entry.OperatorOfficialRuntime(protocol, checkpoint, arm, cache, args.gpu,
                                                 engineering=True)
        torch = runtime.torch
        torch.cuda.set_per_process_memory_fraction(
            args.memory_cap_gib * 2**30 / torch.cuda.get_device_properties(args.gpu).total_memory,
            device=args.gpu)
        # Import only after the original authenticated model loader has checked
        # that all trace_vl modules came from its immutable release.
        core = load_file("trace_history_attention_experiment", core_path)
        from trace_vl.core_vlm.t2_native import recent_native_record
        versions = {key: value._version for key, value in runtime.net.named_parameters()}
        cells = {}
        try:
            runtime.net.eval()
            with torch.no_grad():
                steps, record, _cache = runtime.sample(request, descriptor, metadata, plan)
                for policy in ("full", "drop_old_visual"):
                    result, first = core.generate_history_answer(runtime.net, steps, record, policy,
                        max_new_tokens=2, eos_ids=runtime.bb.tokenizer.eos_token_id,
                        return_first_logits=True)
                    logits, targets, info = core.history_answer_logits(
                        runtime.net, steps, {**record, "answer": "A"}, policy)
                    nll = torch.nn.functional.cross_entropy(logits[0], targets)
                    assert bool(torch.isfinite(nll)) and bool(torch.isfinite(first).all())
                    assert info["native_linear_and_protected_states_unchanged"]
                    cells[policy] = {**result["history_attention"],
                        "finite_teacher_NLL": True, "synthetic_teacher_NLL": float(nll),
                        "finite_first_all_vocab": True, "raw_token_count": len(result["token_ids"])}
                    if policy == "full":
                        first_full, generation_full = first.clone(), result
                    del logits, first
                repeated, repeated_first = core.generate_history_answer(runtime.net, steps, record, "full",
                    max_new_tokens=2, eos_ids=runtime.bb.tokenizer.eos_token_id, return_first_logits=True)
                assert repeated == generation_full and torch.equal(first_full, repeated_first)
                recent_steps, recent_record = recent_native_record(runtime.bb, steps, record, 2)
                no_history = []
                for policy in ("full", "drop_old_visual"):
                    values, targets, info = core.history_answer_logits(runtime.net, recent_steps,
                        {**recent_record, "answer": "A"}, policy)
                    assert info["dropped_visual_tokens"] == 0
                    no_history.append((values.clone(), targets.clone()))
                assert torch.equal(no_history[0][0], no_history[1][0])
                assert torch.equal(no_history[0][1], no_history[1][1])
                assert versions == {key: value._version for key, value in runtime.net.named_parameters()}
                assert cells["drop_old_visual"]["dropped_visual_tokens"] > 0
                report["arms"][arm] = {"passed": True, "cells": cells,
                    "A_B_A_full_generation_and_all_vocab_exact": True,
                    "no_history_full_and_drop_logits_exact": True,
                    "parameter_versions_unchanged": True,
                    "checkpoint_complete_sha256": sha(checkpoint / "complete.json"),
                    "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30}
                print(json.dumps({"arm": arm, "passed": True, "quality_scored": False}), flush=True)
        finally:
            runtime.close()
            del runtime
            gc.collect()
            torch.cuda.empty_cache()
    report.update(passed=True, complete=True, seconds=time.monotonic() - began)
    output = args.out / "smoke-ok.json"
    if output.exists():
        raise RuntimeError("refuse to overwrite an existing engineering result")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": True, "report": str(output), "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
