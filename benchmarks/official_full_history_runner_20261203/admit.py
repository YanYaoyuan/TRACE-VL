"""TRAIN-only exact direct/cold/warm native admission; no benchmark rows."""
import argparse
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess

from common import SUBJECTS, authenticate, need, sha, write_new
from descriptor import load_descriptor
from runtime import Runtime


def prompts(path, expected):
    raw = Path(path).read_bytes()
    need(hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == expected,
         "actual_official_prompt_constants_changed")
    names, values = {"BR_PROMPT_TEMPLATE", "REC_PROMPT_TEMPLATE", "CRR_PROMPT_TEMPLATE"}, {}
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    need(values.keys() == names, "fixed_official_prompt_templates_missing")
    return [
        ("mc", values["BR_PROMPT_TEMPLATE"].format("Which kind of content is visible?",
         "A. A person or object; B. A text-only screen; C. An empty view;"), "short"),
        ("number", values["REC_PROMPT_TEMPLATE"].format("How many times does a person raise a hand?"), "short"),
        ("yesno", values["CRR_PROMPT_TEMPLATE"].format("Is the location of a visible object identifiable?"), "short"),
        ("free64", "Describe the visible people, objects and motion in the video.", "free")]


def compare(runtime, direct, cached):
    torch = runtime.torch
    ds, dr, _ = direct
    cs, cr, _ = cached
    dl, cl = dr["native_layout"], cr["native_layout"]
    need(dl.question == cl.question and dl.frame_times == cl.frame_times and dl.audit == cl.audit,
         "direct_cached_prompt_or_actual_frame_audit_differs")
    inputs = {key: value for key, value in dl.inputs.items() if key != "pixel_values_videos"}
    need(inputs.keys() == cl.inputs.keys()
         and all(torch.equal(value.cpu(), cl.inputs[key].cpu()) for key, value in inputs.items())
         and len(ds) == len(cs) and all(a.grid == b.grid and a.frame_times == b.frame_times
             and torch.equal(a.tokens.cpu(), b.tokens.cpu()) for a, b in zip(ds, cs, strict=True)),
         "direct_cached_native_inputs_or_features_differ")
    with torch.no_grad():
        a, b = runtime.net.prefix(ds, dr), runtime.net.prefix(cs, cr)
        need(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), "direct_cached_prefix_or_MRoPE_differs")
    return {"native_inputs_exact": True, "actual_frames_exact": True, "visual_features_exact": True,
            "prefix_embeddings_exact": True, "MRoPE_exact": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "descriptor", "constants", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    protocol, package_sha = authenticate(args.protocol)
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and not args.out.exists(), "fresh_single_GPU0_TRAIN_admission_required")
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,name", "--format=csv,noheader,nounits"],
                                      text=True, timeout=20).splitlines()
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True, timeout=20).strip()
    need(len(devices) == 4 and not apps and all("A100" in row and int(row.split(",")[1]) >= 30720 for row in devices),
         "four_idle_A100s_required_no_process_will_be_stopped")
    descriptor, metadata, plan, _clocks = load_descriptor(args.descriptor, protocol)
    need(descriptor["purpose"] == "TRAIN-engineering-only", "benchmark_descriptor_forbidden_in_TRAIN_admission")
    fixed = prompts(args.constants, protocol["ovo_prompt_constants_blob"])
    args.out.mkdir(parents=True, mode=0o700)
    subject_results = {}
    for subject in SUBJECTS:
        runtime = Runtime(protocol, subject, args.out / "private/features" / subject, engineering=True)
        torch, previous, events = runtime.torch, [None], []
        original_new_cache = runtime.bb.new_cache

        def fresh_cache():
            cache = original_new_cache()
            need(cache is not previous[0] and int(cache.get_seq_length()) == 0, "fresh_empty_disposable_LM_cache_required")
            previous[0] = cache
            events.append(True)
            return cache

        runtime.bb.new_cache = fresh_cache
        results, first_request, first_generation = [], None, None
        try:
            for name, prompt, role in fixed:
                request = {"request_id": "TRAIN-" + name, "prompt": prompt, "qualified_clip": str(args.descriptor), "role": role}
                budget = protocol["short_max_new_tokens"] if role == "short" else protocol["free_max_new_tokens"]
                with torch.no_grad():
                    direct = runtime.sample(request, descriptor, metadata, plan, direct=True)
                    generated, first = runtime.net.generate_native(direct[0], direct[1], max_new_tokens=budget,
                        eos_ids=runtime.bb.tokenizer.eos_token_id, return_first_logits=True)
                    first = first.detach().cpu().float().clone()
                cold, cold_first = runtime.generate(request, capture=True)
                prefix = compare(runtime, direct, runtime.last_sample)
                warm, warm_first = runtime.generate(request, capture=True)
                need(cold["generation"] == warm["generation"] == generated
                     and torch.equal(first, cold_first) and torch.equal(first, warm_first)
                     and cold["feature_cache"]["hit"] == 0 and cold["feature_cache"]["write"] == 1
                     and warm["feature_cache"]["hit"] == 1 and warm["feature_cache"]["write"] == 0,
                     "direct_cold_warm_raw_tokens_EOS_or_first_all_vocab_logits_differ")
                results.append({"case": name, "passed": True, "max_new_tokens": budget,
                    "direct_cold_warm_first_all_vocab_exact": True, "raw_tokens_EOS_exact": True,
                    "cold_write_warm_hit": True, **prefix})
                if first_request is None:
                    first_request, first_generation = request, generated
            repeated = runtime.generate(first_request)
            need(repeated["generation"] == first_generation and len(events) == 13,
                 "A_B_A_fresh_cache_isolation_differs")
            write_new(args.out / "private" / (subject + "-runtime-proof.json"), runtime.proof)
            subject_results[subject] = {"passed": True, "cases": results, "fresh_cache_events": len(events),
                "A_B_A_isolation_exact": True, "runtime_proof_sha256": sha(args.out / "private" / (subject + "-runtime-proof.json"))}
        finally:
            runtime.close()
            runtime.bb.new_cache = original_new_cache
            del runtime, previous, original_new_cache
            gc.collect()
            torch.cuda.empty_cache()
    receipt = {"complete": True, "passed": True, "engineering_only": True, "package_sha256": package_sha,
        "protocol_sha256": sha(args.protocol), "TRAIN_descriptor_sha256": sha(args.descriptor),
        "subjects": subject_results, "benchmark_questions_read": 0, "quality_scored": False,
        "scope": "One existing TRAIN-derived MoviePy prefix and three official synthetic prompt types plus neutral free64; actual full-population clips remain separately qualified"}
    write_new(args.out / "admission-receipt.json", receipt)
    print(json.dumps({"complete": True, "passed": True, "receipt_sha256": sha(args.out / "admission-receipt.json")}))


if __name__ == "__main__":
    main()
