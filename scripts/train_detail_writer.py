#!/usr/bin/env python3
"""Bounded supervised writer pilot; never fabricates labels or runs a QA model.

Required JSON manifest schema: trace-detail-writer-label-manifest-v1.
Fields: complete=true, split='train', hidden_size, teacher_reference=
'full-native-all-prefix-v1', E_Q_enabled=false, parent={checkpoint,
complete_sha256,parameter_sha256}; source_pins contains file pins {path,sha256}
for label_generator, region_ablation, visual_producer_release, teacher_runtime,
detail_writer. training_manifest and training_media_index are file pins to the
original saved TRAIN JSONL and qualified media index; every teacher question ID
must belong to that TRAIN split and source. train_sources is [{path,sha256}].
heldout_source_binding is a file pin to JSON {schema:
'trace-detail-writer-heldout-sources-v1',complete:true,split:'val'|'test',
sources:[{path,sha256}]}. Actual source bytes are checked and must be disjoint.
selection={uses_response_correctness:false,rule:nonempty_string};
label_sampling={rule:'uniform-old-step-indices-floor-v1',steps_per_observation:
2|3|4,selection_uses_labels_or_correctness:false}; shards=[{path,sha256,group_ids}].

Each torch shard is weights-only-loadable {schema:'trace-detail-writer-label-
shard-v1',complete:true,split:'train',groups:[GROUP]}. GROUP has complete=true,
split='train', exact_observation_id=canonical_sha256(observation), question_ids
(>=2 unique TRAIN IDs), label_step_indices, steps=[{step_index,grid,tokens}],
reference_nll:[Q], removed_nll:[Q,16*len(steps)]. Observation is exactly
{source_sha256,cutoff_seconds,frame_indices,frame_times,pixels,grids,
producer_sha256,sampling_policy}; frame metadata covers the ENTIRE sampled
prefix, not only supervised steps. pixels=65536, sampling_policy=
'native-uniform-causal-cap128-min4-v1'. Steps contain actual native [H*W,D]
features only at prospectively fixed old indices i*(old_count-1)//(k-1).
Region order is step-major then 4x4 row-major integer bins. Unlabeled old steps
remain explicitly unsupervised. Both NLL tensors contain actual gold answer+EOS
mean NLL; signed targets are removed-reference, never absolute/clipped values.

Run mean and upper_tail in separate output directories with the same recipe.
Both use identical initialization, group permutations, Adam and exposures; only
the detached per-group target aggregation changes. This is explicit utility
supervision, NOT QA backpropagation through hard top-k. No training starts on
import, absent labels, an incomplete shard, or a manifest/parent/source mismatch.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WRITER = ROOT / "src/trace_vl/core_vlm/detail_writer.py"
SCHEMA = "trace-detail-writer-supervised-run-v1"
OBSERVATION_KEYS = {"source_sha256", "cutoff_seconds", "frame_indices", "frame_times",
                    "pixels", "grids", "producer_sha256", "sampling_policy"}
SOURCE_ROLES = {"label_generator", "region_ablation", "visual_producer_release",
                "teacher_runtime", "detail_writer"}


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def hex_sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def checked_pin(pin):
    need(isinstance(pin, dict) and isinstance(pin.get("path"), str)
         and hex_sha(pin.get("sha256")), "explicit_file_path_and_SHA256_pin_required")
    path = Path(pin["path"])
    need(path.is_absolute() and path.is_file() and sha(path) == pin["sha256"], "pinned_file_missing_or_changed")
    return path


def immutable(path, value):
    path = Path(path)
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_bytes() == raw, "immutable_writer_run_or_receipt_changed")
        return
    descriptor, name = tempfile.mkstemp(prefix=".writer-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            need(path.read_bytes() == raw, "immutable_writer_output_race_differs")
    finally:
        Path(name).unlink(missing_ok=True)


def _source_set(entries):
    need(isinstance(entries, list) and entries, "actual_source_media_binding_required")
    paths, values = set(), set()
    for entry in entries:
        path = checked_pin(entry).resolve()
        need(path not in paths, "duplicate_media_path_in_source_binding")
        paths.add(path); values.add(entry["sha256"])
    return values


def authenticate_manifest(path):
    """Stdlib-only gate; no torch/model import before all file pins pass."""
    path = Path(path).resolve()
    value = read(path)
    need(value.get("schema") == "trace-detail-writer-label-manifest-v1"
         and value.get("complete") is True and value.get("split") == "train"
         and value.get("teacher_reference") == "full-native-all-prefix-v1"
         and value.get("E_Q_enabled") is False
         and type(value.get("hidden_size")) is int and value["hidden_size"] >= 2,
         "real_complete_TRAIN_counterfactual_label_manifest_required")
    pins = value.get("source_pins", {})
    need(isinstance(pins, dict) and SOURCE_ROLES <= set(pins), "teacher_sampler_generator_and_writer_source_pins_required")
    for pin in pins.values():
        checked_pin(pin)
    need(pins["detail_writer"]["sha256"] == sha(WRITER), "actual_writer_source_differs_from_label_manifest")
    parent = value.get("parent", {})
    need(isinstance(parent.get("checkpoint"), str) and Path(parent["checkpoint"]).is_absolute()
         and hex_sha(parent.get("complete_sha256")) and hex_sha(parent.get("parameter_sha256")),
         "actual_frozen_teacher_checkpoint_identity_required")
    checkpoint = Path(parent["checkpoint"])
    need(sha(checkpoint / "complete.json") == parent["complete_sha256"], "teacher_checkpoint_receipt_changed")
    receipt = read(checkpoint / "complete.json")
    files = receipt.get("files", {})
    need(receipt.get("adapter_sha256") == parent["parameter_sha256"]
         and {"training.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"} <= set(files),
         "complete_teacher_weights_and_training_receipt_required")
    for name, pin in files.items():
        relative = Path(name)
        need(not relative.is_absolute() and ".." not in relative.parts
             and hex_sha(pin) and sha(checkpoint / relative) == pin, "teacher_checkpoint_member_changed")
    train_sources = _source_set(value.get("train_sources"))
    training_path = checked_pin(value.get("training_manifest"))
    media = read(checked_pin(value.get("training_media_index")))
    media = media.get("videos", media)
    membership, seen_questions = {}, set()
    for line in training_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        question = row.get("id")
        need(isinstance(question, str) and question.strip() and question not in seen_questions,
             "original_training_manifest_requires_unique_question_IDs")
        seen_questions.add(question)
        need(isinstance(row.get("split"), str), "original_saved_split_required")
        if row["split"] != "train":
            continue
        video = Path(row["video"])
        video = (training_path.parent / video).resolve() if not video.is_absolute() else video.resolve()
        source = media.get(str(video), {}).get("sha256")
        need(hex_sha(source) and (row.get("media_sha256") is None or row["media_sha256"] == source),
             "original_TRAIN_question_media_SHA_binding_required")
        membership[question] = {"source_sha256": source, "query_time": row.get("query_time")}
    need(membership, "actual_saved_TRAIN_population_required")
    heldout = read(checked_pin(value.get("heldout_source_binding")))
    need(heldout.get("schema") == "trace-detail-writer-heldout-sources-v1"
         and heldout.get("complete") is True and heldout.get("split") in ("val", "test"),
         "complete_source_disjoint_heldout_probe_binding_required")
    heldout_sources = _source_set(heldout.get("sources"))
    need(train_sources.isdisjoint(heldout_sources), "TRAIN_and_heldout_raw_source_bytes_overlap")
    selection, sampling = value.get("selection", {}), value.get("label_sampling", {})
    need(selection.get("uses_response_correctness") is False
         and isinstance(selection.get("rule"), str) and selection["rule"].strip(),
         "prospective_source_selection_not_correctness_filter_required")
    need(sampling.get("rule") == "uniform-old-step-indices-floor-v1"
         and type(sampling.get("steps_per_observation")) is int
         and sampling["steps_per_observation"] in (2, 3, 4)
         and sampling.get("selection_uses_labels_or_correctness") is False,
         "fixed_2_to_4_old_step_label_sampling_required")
    shards, group_ids = value.get("shards", []), []
    need(isinstance(shards, list) and shards, "real_counterfactual_label_shards_required")
    shard_paths = set()
    for shard in shards:
        actual = checked_pin(shard).resolve()
        need(actual not in shard_paths, "duplicate_label_shard_path")
        shard_paths.add(actual)
        ids = shard.get("group_ids", [])
        need(isinstance(ids, list) and ids and all(hex_sha(item) for item in ids), "exact_observation_group_shard_index_required")
        group_ids.extend(ids)
    need(len(group_ids) == len(set(group_ids)), "duplicate_exact_observation_across_shards")
    return value, train_sources, sorted(group_ids), membership


def validate_group(group, manifest, train_sources, membership, torch):
    need(group.get("complete") is True and group.get("split") == "train", "incomplete_or_nonTRAIN_teacher_group")
    observation = group.get("observation", {})
    need(set(observation) == OBSERVATION_KEYS and group.get("exact_observation_id") == digest(observation),
         "actual_observed_prefix_identity_must_recompute")
    need(observation["source_sha256"] in train_sources
         and observation["producer_sha256"] == manifest["source_pins"]["visual_producer_release"]["sha256"]
         and observation["pixels"] == 65536
         and observation["sampling_policy"] == "native-uniform-causal-cap128-min4-v1",
         "group_source_pixels_or_frozen_visual_producer_changed")
    grids, frames, times = observation["grids"], observation["frame_indices"], observation["frame_times"]
    need(isinstance(grids, list) and 4 <= len(grids) <= 64
         and all(isinstance(grid, list) and len(grid) == 2 and all(type(n) is int and n >= 4 for n in grid) for grid in grids),
         "entire_native_prefix_grid_geometry_required")
    cutoff = observation["cutoff_seconds"]
    need(type(cutoff) in (int, float) and math.isfinite(cutoff) and cutoff > 0
         and isinstance(frames, list) and len(frames) == 2*len(grids)
         and all(type(n) is int and n >= 0 for n in frames)
         and all(a < b for a, b in zip(frames, frames[1:]))
         and isinstance(times, list) and len(times) == len(frames)
         and all(type(t) in (int, float) and math.isfinite(t) and 0 <= t <= cutoff for t in times)
         and all(a <= b for a, b in zip(times, times[1:])), "actual_causal_prefix_frame_indices_times_and_cutoff_required")
    questions = group.get("question_ids", [])
    need(isinstance(questions, list) and len(questions) >= 2
         and all(isinstance(q, str) and q.strip() for q in questions)
         and len(questions) == len(set(questions)), "distinct_reused_TRAIN_questions_required")
    need(all(q in membership and membership[q]["source_sha256"] == observation["source_sha256"]
             and (membership[q]["query_time"] is None
                  or type(membership[q]["query_time"]) in (int, float)
                  and abs(membership[q]["query_time"]-cutoff) <= 1e-6) for q in questions),
         "each_teacher_question_must_belong_to_original_TRAIN_source_and_cutoff")
    historical = len(grids)-2
    count = min(historical, manifest["label_sampling"]["steps_per_observation"])
    expected = [i*(historical-1)//(count-1) for i in range(count)]
    need(group.get("label_step_indices") == expected, "prospective_evenly_spaced_old_label_steps_changed")
    steps = group.get("steps", [])
    need(isinstance(steps, list) and len(steps) == count, "complete_aligned_labeled_native_steps_required")
    for index, step in zip(expected, steps):
        tokens = step.get("tokens")
        need(step.get("step_index") == index and step.get("grid") == grids[index]
             and torch.is_tensor(tokens) and tokens.device.type == "cpu"
             and tokens.shape == (grids[index][0]*grids[index][1], manifest["hidden_size"])
             and tokens.is_floating_point() and bool(torch.isfinite(tokens).all()),
             "actual_finite_native_tokens_and_grids_must_align_with_labeled_step")
    reference, removed = group.get("reference_nll"), group.get("removed_nll")
    need(torch.is_tensor(reference) and torch.is_tensor(removed)
         and reference.shape == (len(questions),) and removed.shape == (len(questions), 16*count)
         and reference.is_floating_point() and removed.is_floating_point()
         and bool(torch.isfinite(reference).all() & torch.isfinite(removed).all())
         and bool((reference >= 0).all() & (removed >= 0).all()), "complete_actual_reference_and_removed_answer_EOS_NLL_required")
    return group


def load_groups(manifest, train_sources, expected_ids, membership, torch):
    groups, questions = {}, set()
    for pin in manifest["shards"]:
        checked_pin(pin)  # Recheck bytes immediately before deserialization.
        shard = torch.load(pin["path"], map_location="cpu", weights_only=True)
        need(shard.get("schema") == "trace-detail-writer-label-shard-v1"
             and shard.get("complete") is True and shard.get("split") == "train"
             and isinstance(shard.get("groups"), list), "complete_TRAIN_shard_payload_required")
        actual = []
        for group in shard["groups"]:
            validate_group(group, manifest, train_sources, membership, torch)
            key = group["exact_observation_id"]
            need(key not in groups and questions.isdisjoint(group["question_ids"]), "reused_observation_or_question_across_groups")
            groups[key] = group; questions.update(group["question_ids"]); actual.append(key)
        need(actual == pin["group_ids"], "actual_shard_group_index_changed")
    need(sorted(groups) == expected_ids, "all_pinned_teacher_groups_required")
    return groups


def batch_group_ids(ids, seed, update, batch_size):
    """Same deterministic full-group permutations for mean and tail arms."""
    result, permutations = [], {}
    for position in range(update*batch_size, (update+1)*batch_size):
        epoch, offset = divmod(position, len(ids))
        if epoch not in permutations:
            order = list(ids); random.Random(digest([seed, epoch])).shuffle(order); permutations[epoch] = order
        result.append(permutations[epoch][offset])
    return result


def source_observation_weights(groups):
    """Uniform-group minibatch weights for equal sources/observations objective."""
    counts = Counter(group["observation"]["source_sha256"] for group in groups.values())
    need(counts, "nonempty_observation_population_required")
    return {key: len(groups)/(len(counts)*counts[group["observation"]["source_sha256"]])
            for key, group in groups.items()}


def state_sha(state):
    value = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        value.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        value.update(tensor.view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return value.hexdigest()


def save_checkpoint(out, update, run, model, optimizer, metrics, processed, torch, device):
    final = out / f"checkpoint-{update:06d}"
    need(not final.exists(), "checkpoint_must_publish_to_fresh_update_path")
    temporary = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=out))
    state = {"run": run["id"], "update": update, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python_rng": random.getstate(), "metrics": metrics, "processed_group_ids": processed}
    try:
        target = temporary / "training.pt"
        torch.save(state, target)
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
        immutable(temporary / "complete.json", {"complete": True, "run": run["id"], "update": update,
            "training_sha256": sha(target), "parameter_sha256": state_sha(state["model"])})
        temporary.rename(final)
    except BaseException:
        # Preserve a failed temporary artifact for inspection, never publish it
        # as a resumable checkpoint or remove another process's output.
        raise
    return final


def latest_checkpoint(out, run_id):
    candidates = []
    for path in out.glob("checkpoint-[0-9][0-9][0-9][0-9][0-9][0-9]"):
        receipt = read(path / "complete.json")
        need(receipt.get("complete") is True and receipt.get("run") == run_id
             and type(receipt.get("update")) is int and path.name == f"checkpoint-{receipt['update']:06d}"
             and sha(path / "training.pt") == receipt.get("training_sha256"), "resumable_writer_checkpoint_identity_or_bytes_changed")
        candidates.append((receipt["update"], path, receipt))
    return max(candidates, default=None)


def train(manifest_path, out, arm, *, updates=256, batch_size=4, seed=17,
          lr=1e-3, device="cpu", save_every=16, stop_after=None, loss_kind="huber"):
    need(arm in ("mean", "upper_tail") and type(updates) is int and 1 <= updates <= 256
         and type(batch_size) is int and 1 <= batch_size <= 16
         and type(seed) is int and 0 <= seed < 2**63
         and type(save_every) is int and 1 <= save_every <= 64
         and type(lr) in (int, float) and math.isfinite(lr) and 0 < lr <= .01
         and loss_kind in ("huber", "centered_ranking"), "bounded_matched_writer_pilot_recipe_required")
    need(stop_after is None or type(stop_after) is int and 1 <= stop_after <= updates, "bounded_stop_after_required")
    manifest_path, out = Path(manifest_path).resolve(), Path(out).resolve()
    manifest, sources, ids, membership = authenticate_manifest(manifest_path)
    os.umask(0o077); os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    groups = load_groups(manifest, sources, ids, membership, torch)
    counts = Counter(group["observation"]["source_sha256"] for group in groups.values())
    need(set(counts) == sources, "every_pinned_TRAIN_source_requires_a_real_labeled_observation")
    weights = source_observation_weights(groups)
    spec = importlib.util.spec_from_file_location("trace_detail_writer_training_extension", WRITER)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    device = torch.device(device)
    need(device.type in ("cpu", "cuda"), "CPU_or_CUDA_writer_device_required")
    torch.manual_seed(seed); random.seed(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device); torch.cuda.manual_seed_all(seed)
    model = module.QueryBlindDetailWriter(manifest["hidden_size"], 128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    recipe = {"updates": updates, "batch_observations": batch_size, "seed": seed,
        "lr": float(lr), "optimizer": "Adam", "projection_size": 128, "loss": loss_kind,
        "tail_fraction": .5, "save_every": save_every, "device": str(device),
        "group_order": "uniform_complete_group_permutations_digest_seed_epoch_v1",
        "weighting": "N_groups/(N_sources*groups_in_source); mean regions per observation",
        "selection_QA_gradient_claim": False}
    run = {"schema": SCHEMA, "label_manifest": str(manifest_path), "label_manifest_sha256": sha(manifest_path),
        "trainer_sha256": sha(__file__), "writer_sha256": sha(WRITER), "arm": arm,
        "recipe": recipe, "matched_recipe_sha256": digest(recipe), "groups": len(groups),
        "sources": len(sources), "question_count": sum(len(group["question_ids"]) for group in groups.values()),
        "initial_parameter_sha256": state_sha(model.state_dict()), "parent": manifest["parent"],
        "supervised_steps": sum(len(group["steps"]) for group in groups.values()),
        "unsupervised_historical_steps": sum(len(group["observation"]["grids"])-2-len(group["steps"]) for group in groups.values()),
        "supervision": "signed actual NLL(remove-region)-NLL(full-native reference); detached TRAIN-only labels",
        "heldout_probe_only": True, "hard_topk_QA_gradient_claim": False}
    run["id"] = digest(run)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".train.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable(out / "run.json", run)
        previous = latest_checkpoint(out, run["id"])
        start, metrics, processed = 0, [], []
        if previous is not None:
            start, path, receipt = previous
            state = torch.load(path / "training.pt", map_location=device, weights_only=True)
            need(state.get("run") == run["id"] and state.get("update") == start
                 and state_sha(state["model"]) == receipt["parameter_sha256"], "writer_checkpoint_payload_changed")
            model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["torch_rng"].cpu()); random.setstate(state["python_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device)
            metrics, processed = state["metrics"], state["processed_group_ids"]
            need([m["update"] for m in metrics] == list(range(1, start+1))
                 and processed == [key for update in range(start) for key in batch_group_ids(ids, seed, update, batch_size)],
                 "resumed_actual_group_order_or_metrics_prefix_differs")
        end = updates if stop_after is None else stop_after
        need(start <= updates, "checkpoint_beyond_frozen_writer_budget")
        model.train()
        for update in range(start, end):
            chosen = batch_group_ids(ids, seed, update, batch_size)
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for key in chosen:
                group = groups[key]
                scores = torch.cat([model.region_scores(step["tokens"].detach().to(device), tuple(step["grid"]))
                                    for step in group["steps"]])
                delta = group["removed_nll"].float() - group["reference_nll"].float()[:, None]
                targets = module.observation_group_tail_targets(delta, [key]*len(group["question_ids"]),
                    group["question_ids"], split="train", tail_fraction=.5, aggregation=arm)
                loss = module.detail_writer_loss(scores, targets, kind=loss_kind)
                losses.append(loss*weights[key])
            loss = torch.stack(losses).mean()
            loss.backward()
            parameters = list(model.parameters())
            need(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters), "writer_gradients_must_be_connected_and_finite")
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
            need(bool(torch.isfinite(norm)) and float(norm) > 0, "real_nonzero_writer_gradient_required")
            optimizer.step()
            need(all(bool(torch.isfinite(p).all()) for p in parameters), "writer_parameter_update_nonfinite")
            processed.extend(chosen)
            metrics.append({"update": update+1, "loss": float(loss.detach()), "gradient_norm_before_clip": float(norm),
                "batch_group_ids": chosen, "actual_order_sha256": digest(processed), "QA_hardtopk_gradient": False})
            print(json.dumps({"update": update+1, "arm": arm, "loss": metrics[-1]["loss"],
                "gradient_norm": float(norm), "supervised_writer_only": True}), flush=True)
            if (update+1) % save_every == 0 or update+1 == end:
                save_checkpoint(out, update+1, run, model, optimizer, metrics, processed, torch, device)
        checkpoint = latest_checkpoint(out, run["id"])
        need(checkpoint is not None, "complete_writer_checkpoint_required")
        result = {"complete": checkpoint[0] == updates, "run": run["id"], "update": checkpoint[0],
            "checkpoint": str(checkpoint[1]), "parameter_sha256": checkpoint[2]["parameter_sha256"],
            "actual_order_sha256": digest(processed), "matched_recipe_sha256": run["matched_recipe_sha256"],
            "supervised_writer_only": True, "QA_or_benchmark_gain_claimed": False}
        immutable(out / ("completion.json" if result["complete"] else f"engineering-stop-{checkpoint[0]:06d}.json"), result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("mean", "upper_tail"))
    parser.add_argument("--updates", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-every", type=int, default=16)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--loss", choices=("huber", "centered_ranking"), default="huber")
    args = parser.parse_args()
    print(json.dumps(train(args.manifest, args.out, args.arm, updates=args.updates,
        batch_size=args.batch_size, seed=args.seed, lr=args.lr, device=args.device,
        save_every=args.save_every, stop_after=args.stop_after, loss_kind=args.loss)), flush=True)


if __name__ == "__main__":
    main()
