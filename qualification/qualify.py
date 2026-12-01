"""A100 CPU-only read-only qualification; print/write ANONYMOUS aggregates only.

No source download, media/cache write, model construction/weight loading, training or
private-manifest publication. The returned in-memory rows/index are available
only to a separately authorized future A100 materializer after the result audit.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

MANIFEST_SHA = "0494dd154d813ebaea11124a3a605e585d05715dcfecb5c7ec527f1e670c3a21"
PER_FAMILY = 2048
SEED = 17


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def alias_keys(row):
    from trace_vl.core_vlm.prepare import aliases

    result = set()
    values = [row.get(key) for key in ("source_group", "source_id", "upstream_id", "original_video", "relative_video", "video")]
    values.extend(row.get("source_aliases", []))
    for value in values:
        if not isinstance(value, str) or not value:
            continue
        result.add(value)
        for prefix in ("source:", "ovo:", "nextqa:"):
            if value.startswith(prefix):
                value = value[len(prefix):]
                break
        result.update(aliases(value))
    return result


def qualify(args):
    from trace_vl.core_vlm.data import presentation_frames, probe_video, read_split
    from trace_vl.core_vlm.mixed_data import balanced_selection, frozen_external
    from trace_vl.core_vlm.t2_evaluate import capped_blocks
    from trace_vl.core_vlm.train import sample_indices
    from trace_vl.v3.backbone import frame_size

    if sha(args.manifest) != MANIFEST_SHA:
        raise ValueError("frozen_39997_train_manifest_sha_changed")
    all_rows = read_split(args.manifest, "train")
    if len(all_rows) != 39997:
        raise ValueError("frozen_39997_train_population_changed")
    if any(row.get("mixture_family") not in ("general", "temporal") or "options" not in row for row in all_rows):
        raise ValueError("unknown_family_or_non_mc_row")
    grouped = {family: [row for row in all_rows if row["mixture_family"] == family] for family in ("general", "temporal")}
    selected = balanced_selection(grouped["temporal"], grouped["general"], PER_FAMILY, SEED)
    if len(selected) != 4096 or Counter(row["mixture_family"] for row in selected) != {"general": 2048, "temporal": 2048}:
        raise ValueError("balanced_selection_contract_failed")
    frozen_external_paths, external = frozen_external(args.external_data, verify_media=False)
    blocked, heldout_hashes = set(), set(external["videos"].values())
    for path in frozen_external_paths.values():
        for row in read_split(path, "val"):
            blocked.update(alias_keys(row))
    probes = json.loads(Path(args.parent_probes).read_text())
    probes = probes.get("videos", probes)
    supplied = json.loads(Path(args.media_index).read_text()) if args.media_index else {}
    supplied = supplied.get("videos", supplied)
    by_video = defaultdict(list)
    for row in selected:
        by_video[row["video"]].append(row)
    errors, question_errors, media = Counter(), Counter(), {}

    def inspect_video(item):
        video, rows = item
        try:
            old = probes[video]
            current = Path(video).stat()
            if (current.st_size, current.st_mtime_ns) != (old["bytes"], old["mtime_ns"]):
                return video, None, "changed_since_parent"
            expected = {row.get("media_sha256") for row in rows}
            expected.discard(None)
            if len(expected) != 1:
                return video, None, "missing_or_conflicting_media_hash"
            actual = sha(video)
            if actual != next(iter(expected)):
                return video, None, "media_sha_mismatch"
            if video in supplied:
                cached = supplied[video]
                if (cached["sha256"] != actual or cached["bytes"] != current.st_size
                        or cached["mtime_ns"] != current.st_mtime_ns):
                    return video, None, "supplied_metadata_identity_changed"
                metadata = cached["metadata"]
            else:
                metadata = probe_video(video, args.probe_timeout)
            presentation_frames(metadata["frames"], drop_bad_pts=False)
            stream = metadata["streams"][0]
            fps = float(Fraction(stream.get("avg_frame_rate", "0/1")))
            if not math.isfinite(fps) or fps <= 0:
                return video, None, "invalid_native_source_fps"
            height, width = frame_size(stream["height"], stream["width"], 65536, 32)
            if min(height // 32, width // 32) < 4:
                return video, None, "grid4_does_not_fit"
            after = Path(video).stat()
            if (after.st_size, after.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
                return video, None, "media_changed_during_probe"
            return video, {"sha256": actual, "bytes": current.st_size,
                           "mtime_ns": current.st_mtime_ns, "metadata": metadata}, None
        except Exception:
            # Never print a decoder exception containing a private media path.
            return video, None, "probe_or_metadata_error"

    with ThreadPoolExecutor(args.workers) as pool:
        for video, entry, error in pool.map(inspect_video, sorted(by_video.items())):
            if error:
                errors[error] += 1
            else:
                media[video] = entry
    overlap = Counter()
    frame_counts, available_counts, histories = Counter(), Counter(), Counter()
    for row in selected:
        if alias_keys(row) & blocked:
            overlap["source_alias_questions"] += 1
        entry = media.get(row["video"])
        if entry is None:
            continue
        if entry["sha256"] in heldout_hashes:
            overlap["exact_byte_questions"] += 1
        try:
            blocks, available = capped_blocks(row, entry["metadata"], 64)
            frame_counts[2 * blocks] += 1
            available_counts["under128" if available < 128 else "at_least128"] += 1
            histories[max(blocks - 2, 0)] += 1
        except Exception:
            question_errors["invalid_or_under4_causal_frames"] += 1
    # Keep exactly the common trainer's sorting/global shuffle. No custom sampler.
    schedule = [[[selected[index]["id"] for index in sample_indices(4096, update, 4, 4, rank, SEED)]
                 for rank in range(4)] for update in range(256)]
    exposed = [qid for update in schedule for rank in update for qid in rank]
    if len(exposed) != 4096 or len(set(exposed)) != 4096:
        raise ValueError("one_pass_global_schedule_contract_failed")
    manifest_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode()
    schedule_bytes = (json.dumps(schedule, indent=2, allow_nan=False) + "\n").encode()
    media_bytes = (json.dumps({"videos": media}, indent=2, allow_nan=False) + "\n").encode()
    clean = not errors and not question_errors and not overlap
    summary = {
        "complete": True, "passed": clean,
        "status": "qualified_not_launched" if clean else "held_no_rows_dropped",
        "original_manifest_sha256": MANIFEST_SHA, "original_questions": 39997,
        "original_family_counts": dict(Counter(row["mixture_family"] for row in all_rows)),
        "selected_questions": 4096, "selected_sources": len({row["source_group"] for row in selected}),
        "family_counts": dict(Counter(row["mixture_family"] for row in selected)),
        "family_option_counts": {family: dict(Counter(len(row["options"]) for row in selected if row["mixture_family"] == family)) for family in grouped},
        "actual_frame_counts": dict(sorted(frame_counts.items())), "available_frame_bins": dict(available_counts),
        "historical_block_counts": dict(sorted(histories.items())), "media_errors_by_video": dict(errors),
        "bound_or_cap_errors_by_question": dict(question_errors),
        "overlap_counts": dict(overlap), "verified_selected_media": len(media),
        "selected_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "training_media_index_sha256": hashlib.sha256(media_bytes).hexdigest(),
        "schedule_sha256": hashlib.sha256(schedule_bytes).hexdigest(),
        "qualification_producer_sha256": sha(__file__),
        "qualification_scope": "Current media SHA/stat, complete PTS, original bounds and grid; RGB/native parity pending real engineering flow",
        "qa_presentations": 4096, "unique_presentations": 4096, "repeats": 0,
        "updates": 256, "global_batch": 16, "world_size": 4, "accumulation": 4, "microbatch": 1,
        "seed": SEED, "common_curriculum_all_three_arms": True, "training_started": False,
        "privacy": "Only aggregates/hashes leave A100; raw manifest, schedule and media map remain private in memory",
    }
    return summary, selected, {"videos": media}, schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent-probes", type=Path, required=True)
    parser.add_argument("--external-data", type=Path, required=True)
    parser.add_argument("--media-index", type=Path)
    parser.add_argument("--aggregate-out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--probe-timeout", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or not 30 <= args.probe_timeout <= 600:
        raise ValueError("bounded_cpu_probe_resources_required")
    try:
        summary, _rows, _media, _schedule = qualify(args)
    except Exception as error:
        # Frozen readers may include private IDs/paths in exception messages.
        summary = {"complete": True, "passed": False, "status": "held_no_assets_published",
                   "error_type": type(error).__name__, "training_started": False}
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.aggregate_out:
        with args.aggregate_out.open("x") as handle:
            handle.write(text)
    print(text, end="")
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
