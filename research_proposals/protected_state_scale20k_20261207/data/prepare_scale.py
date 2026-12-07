"""A100-only, stdlib preparation of a source-disjoint paired scale curriculum.

Reads one already prepared, frozen mixed QA pool. Never searches NAS, extracts
archives, downloads data, constructs a model, or starts training. No local run
of this source is part of authoring. Original question/answer/bound fields stay
unchanged. The only added row field is split=train/val as appropriate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time


POLICY = "native-uniform-causal-cap128-min4-v1"
FAMILIES = ("general", "temporal")


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_json(path, value):
    atomic(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_rows(path, records):
    atomic(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))


def checked(path, fingerprint):
    if not isinstance(fingerprint, str) or len(fingerprint) != 64 or sha(path) != fingerprint:
        raise ValueError("frozen input SHA256 differs: " + str(path))
    return Path(path)


def aliases(value):
    """Same explicit source/filename wrappers as the existing prepare.py."""
    value = str(value).replace("\\", "/")
    for prefix in ("source:", "ovo:", "nextqa:"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    youtube = re.search(r"(?:[?&]v=|youtu\.be/)([\w-]{11})(?:[?&#/]|$)", value)
    name = Path(value.split("?")[0]).name
    stem = Path(name).stem if Path(name).suffix.lower() in {".mp4", ".mkv", ".avi", ".webm", ".mov"} else name
    result = {stem} if stem else set()
    for match in (youtube, re.fullmatch(r"(?:v_|ytb_)([\w-]{11})", stem),
                  re.fullmatch(r"([\w-]{11})-Scene-\d+", stem)):
        if match:
            result.add(match[1])
    return result


def alias_keys(row):
    result = set()
    # Upstream question IDs are deliberately not used as source IDs.
    for value in [row.get(key) for key in ("source_group", "source_id", "original_video", "relative_video", "video")]:
        if isinstance(value, str) and value:
            result.update(aliases(value))
    for value in row.get("source_aliases", []):
        result.update(aliases(value))
    # Existing camera/day grouping, when supplied by the source, is respected.
    for key in ("source_day_group", "camera_day", "day_group"):
        if row.get(key):
            result.add("day:" + str(row[key]))
    if not result or not row.get("source_group"):
        raise ValueError("a source group and explicit aliases are required")
    return result


def validate_row(row):
    if not isinstance(row.get("id"), str) or not row["id"]:
        raise ValueError("missing QA ID")
    if not isinstance(row.get("question"), str) or not row["question"].strip():
        raise ValueError("missing original question")
    if row.get("mixture_family") not in FAMILIES:
        raise ValueError("unrecognized mixture family")
    if "options" in row:
        options, answer = row["options"], row.get("answer")
        if (not isinstance(options, list) or len(options) < 2
                or any(not isinstance(value, str) or not value.strip() for value in options)
                or not isinstance(answer, int) or isinstance(answer, bool) or not 0 <= answer < len(options)):
            raise ValueError("invalid original MC annotation")
    elif not isinstance(row.get("answer_text"), str) or not row["answer_text"].strip():
        raise ValueError("missing legitimate original free-text answer")
    if row.get("protocol") not in ("offline", "causal-prefix"):
        raise ValueError("unknown observation protocol")
    if not Path(row["video"]).is_absolute():
        raise ValueError("prepared pool must contain absolute media paths")


def semantic_key(row, fingerprint):
    return digest([fingerprint, row["question"].strip(), row.get("options"), row.get("observation"),
                   row.get("query_time"), row.get("protocol")])


def answer_key(row):
    return digest([row.get("answer"), row.get("answer_text")])


def read_registry(spec):
    path = checked(spec["path"], spec["sha256"])
    return path, rows(path)


def frozen_inputs(cfg):
    pool = cfg["pool"]
    manifest = checked(pool["manifest"], pool["manifest_sha256"])
    completion = checked(pool["complete"], pool["complete_sha256"])
    complete = load(completion)
    bound_manifest = complete.get("files", {}).get(manifest.name, complete.get("local_sha256"))
    if bound_manifest != pool["manifest_sha256"]:
        raise ValueError("pool completion does not bind the candidate manifest")
    # Retain the prior full benchmark inventory and exclusion audit, without
    # rescanning benchmark archives or media directories.
    for name, fingerprint in complete.get("files", {}).items():
        checked(completion.parent / name, fingerprint)
    records = rows(manifest)
    if len(records) != pool["expected_questions"]:
        raise ValueError("source population count differs")
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("source pool has repeated QA IDs")
    if any(row.get("split") != "train" for row in records):
        raise ValueError("candidate pool must be the prior authorized TRAIN partition only")
    inventory = {}
    if pool.get("inherited_inventory"):
        spec = pool["inherited_inventory"]
        inventory = load(checked(spec["path"], spec["sha256"]))
        if inventory.get("source_overlap") != 0 or inventory.get("exact_byte_overlap") != 0:
            raise ValueError("inherited source pool exclusion audit is not clean")
        if pool.get("origin_complete"):
            original_spec = pool["origin_complete"]
            original = load(checked(original_spec["path"], original_spec["sha256"]))
            if (original.get("files", {}).get("inventory.json") != spec["sha256"]
                    or original.get("files", {}).get("manifest.jsonl") != complete.get("original_sha256")):
                raise ValueError("original completion does not bind localized pool lineage and exclusion audit")
    elif "inventory.json" in complete.get("files", {}):
        inventory = load(completion.parent / "inventory.json")
        if inventory.get("source_overlap") != 0 or inventory.get("exact_byte_overlap") != 0:
            raise ValueError("source pool exclusion audit is not clean")
    fingerprints = complete.get("videos", {})
    if not isinstance(fingerprints, dict):
        # The local 40k completion records a video COUNT; exact checksums are
        # already part of the pinned manifest's media_sha256 column.
        fingerprints = {}
    for row in records:
        fingerprint = row.get("media_sha256", fingerprints.get(row["video"]))
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError("pinned TRAIN row lacks its original media SHA256")
        if row["video"] in fingerprints and fingerprints[row["video"]] != fingerprint:
            raise ValueError("one media path has conflicting original checksums")
        fingerprints[row["video"]] = fingerprint
    blocked, heldout_hashes, registries = set(), set(), []
    for spec in cfg["heldout_manifests"]:
        path, population = read_registry(spec)
        for row in population:
            blocked.update(alias_keys(row))
            if row.get("media_sha256"):
                heldout_hashes.add(row["media_sha256"])
        registries.append({"path": str(path), "sha256": spec["sha256"], "questions": len(population)})
    for spec in cfg.get("heldout_completions", []):
        path = checked(spec["path"], spec["sha256"])
        values = load(path).get("videos", {})
        heldout_hashes.update(item.get("sha256") if isinstance(item, dict) else item for item in values.values())
        registries.append({"path": str(path), "sha256": spec["sha256"], "media_hashes": len(values)})
    prior, prior_aliases, prior_hashes = [], set(), set()
    for spec in cfg["prior_training_manifests"]:
        path, population = read_registry(spec)
        for row in population:
            prior_aliases.update(alias_keys(row))
            fingerprint = row.get("media_sha256", fingerprints.get(row["video"]))
            if fingerprint:
                prior_hashes.add(fingerprint)
        prior.extend(population)
        registries.append({"path": str(path), "sha256": spec["sha256"], "prior_train_questions": len(population)})
    if not prior:
        raise ValueError("common-parent training manifest must be explicitly excluded from new dev")
    return records, fingerprints, inventory, blocked, heldout_hashes, prior, prior_aliases, prior_hashes, registries


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def union(self, keys):
        roots = sorted({self.find(key) for key in keys})
        for key in roots[1:]:
            self.parent[key] = roots[0]


def plan(cfg):
    (records, hashes, inventory, blocked, heldout_hashes, prior,
     prior_aliases, prior_hashes, registries) = frozen_inputs(cfg)
    old_by_semantic = {}
    for row in prior:
        fingerprint = row.get("media_sha256", hashes.get(row["video"]))
        if fingerprint:
            old_by_semantic[semantic_key(row, fingerprint)] = row
    rejected, candidates, seen = Counter(), [], {}
    excluded = set(cfg.get("excluded_source_aliases", []))
    for row in records:
        validate_row(row)
        fingerprint = hashes.get(row["video"])
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError("pool media hash missing")
        if row.get("media_sha256", fingerprint) != fingerprint:
            raise ValueError("row media identity disagrees with pool completion")
        keys = alias_keys(row)
        if keys & (blocked | excluded):
            rejected["heldout_or_predeclared_source"] += 1
            continue
        if fingerprint in heldout_hashes:
            rejected["heldout_exact_bytes"] += 1
            continue
        if not Path(row["video"]).is_file():
            rejected["currently_unavailable_media"] += 1
            continue
        semantic = semantic_key(row, fingerprint)
        if semantic in seen:
            if answer_key(seen[semantic]) != answer_key(row):
                raise ValueError("conflicting answers for one original prompt/observation")
            rejected["duplicate_prompt_observation"] += 1
            continue
        # The same upstream QA retains all already materialized old-4k fields.
        preferred = old_by_semantic.get(semantic, row)
        if answer_key(preferred) != answer_key(row):
            raise ValueError("prior training answer differs from frozen pool")
        seen[semantic] = preferred
        candidates.append({"row": {**preferred, "split": "train"}, "keys": keys,
                           "sha256": fingerprint, "semantic": semantic})
    groups = Groups()
    for item in candidates:
        groups.union(["alias:" + key for key in item["keys"]] + ["sha256:" + item["sha256"]])
    grouped = defaultdict(list)
    for item in candidates:
        group = groups.find("sha256:" + item["sha256"])
        grouped[group].append(item)
    train_candidates, dev_candidates, reserved = [], [], set()
    for group, items in sorted(grouped.items()):
        prior_seen = any(item["keys"] & prior_aliases or item["sha256"] in prior_hashes for item in items)
        fraction = int(digest([cfg["split_seed"], group])[:16], 16) / 2**64
        dev_group = not prior_seen and fraction < cfg["dev_source_fraction"]
        for item in items:
            item["group"] = group
        if dev_group:
            dev_candidates.extend(items)
            reserved.add(group)
        else:
            train_candidates.extend(items)

    def select(population, count, seed):
        chosen = []
        for family in FAMILIES:
            per_group = defaultdict(list)
            for item in population:
                if item["row"]["mixture_family"] == family:
                    per_group[item["group"]].append(item)
            order = sorted(per_group, key=lambda key: digest([seed, family, key]))
            for group in order:
                per_group[group].sort(key=lambda item: digest([seed, item["row"]["id"]]))
            if sum(map(len, per_group.values())) < count // 2:
                return None
            offset, family_chosen = 0, []
            while len(family_chosen) < count // 2:
                for group in order:
                    if offset < len(per_group[group]):
                        family_chosen.append(per_group[group][offset])
                        if len(family_chosen) == count // 2:
                            break
                offset += 1
            chosen.extend(family_chosen)
        return sorted(chosen, key=lambda item: item["row"]["id"])

    target = cfg["target_questions"]
    train = select(train_candidates, target, cfg["selection_seed"])
    if train is None and cfg.get("allow_16384_fallback") is True:
        target = 16384
        train = select(train_candidates, target, cfg["selection_seed"])
    dev = select(dev_candidates, cfg["dev_questions"], cfg["dev_selection_seed"])
    capacity = {"train": dict(Counter(item["row"]["mixture_family"] for item in train_candidates)),
                "dev": dict(Counter(item["row"]["mixture_family"] for item in dev_candidates))}
    if train is None or dev is None:
        raise ValueError("insufficient real source-disjoint QA capacity: " + json.dumps(capacity))
    if {item["group"] for item in train} & {item["group"] for item in dev}:
        raise ValueError("train/dev logical source overlap")
    if {item["sha256"] for item in train} & {item["sha256"] for item in dev}:
        raise ValueError("train/dev exact-byte overlap")
    for item in dev:
        item["row"] = {**item["row"], "split": "val"}
    return train, dev, {"capacity": capacity, "rejected_before_selection": dict(rejected),
                        "inherited_pool_inventory_sha256": digest(inventory) if inventory else None,
                        "inherited_source_exclusion_inventory_available": bool(inventory),
                        "inherited_benchmark_inventory_available": bool(inventory.get("benchmark_inventory")),
                        "registries": registries, "reserved_dev_source_groups": len(reserved),
                        "selected_target": target, "prior_ids": {row["id"] for row in prior}}


def eligible(row, metadata):
    frames = metadata["frames"]
    if not frames or not metadata.get("streams"):
        raise ValueError("empty source frames/stream")
    times, previous, origin = [], -math.inf, None
    for frame in frames:
        value = float(frame["best_effort_timestamp_time"])
        if not math.isfinite(value):
            raise ValueError("invalid native PTS")
        if origin is None:
            origin = value
        # Exact capped trainer uses presentation_frames(drop_bad_pts=False).
        if value <= previous:
            raise ValueError("source PTS must be strictly increasing")
        times.append(value - origin)
        previous = value
    if not times:
        raise ValueError("no valid source PTS")
    observation = row.get("observation", {})
    start = float(observation.get("start", 0.))
    end = observation.get("end", "video_end")
    end = times[-1] if end == "video_end" else float(end)
    query = row.get("query_time")
    if query is None:
        if row.get("protocol") != "offline":
            raise ValueError("online annotation has no original query time")
        query = end
    query = float(query)
    if not all(math.isfinite(value) for value in (start, end, query)) or not 0 <= start <= end or query < start:
        raise ValueError("invalid original observation/query bounds")
    observed = [value for value in times if start <= value <= min(end, query)]
    available = len(observed)
    actual = 2 * min(64, available // 2)
    if actual < 4:
        raise ValueError("fewer than four eligible actual frames")
    return actual, available, observed[-1] - observed[0]


def qualify(cfg, population, out):
    supplied = {}
    for spec in cfg.get("reuse_media_indexes", []):
        path = checked(spec["path"], spec["sha256"])
        payload = load(path)
        supplied.update(payload.get("videos", payload))
    parent = {}
    if cfg.get("parent_probes"):
        spec = cfg["parent_probes"]
        payload = load(checked(spec["path"], spec["sha256"]))
        parent = payload.get("videos", payload)
    by_video = defaultdict(list)
    for item in population:
        by_video[item["row"]["video"]].append(item)
    cache = out / "media-probes"
    cache.mkdir(exist_ok=True)

    def inspect(pair):
        video, items = pair
        before = Path(video).stat()
        expected = {item["sha256"] for item in items}
        if len(expected) != 1:
            raise ValueError("conflicting expected media identity")
        old = parent.get(video)
        if old and (before.st_size, before.st_mtime_ns) != (old["bytes"], old["mtime_ns"]):
            raise ValueError("source media changed since parent qualification")
        cached_path = cache / (digest(video) + ".json")
        cached = load(cached_path) if cached_path.is_file() else supplied.get(video)
        actual_hash = sha(video)
        if actual_hash != next(iter(expected)):
            raise ValueError("current media SHA256 differs from the frozen TRAIN pool")
        if (cached and cached.get("sha256") == actual_hash
                and cached.get("bytes") == before.st_size and cached.get("mtime_ns") == before.st_mtime_ns
                and isinstance(cached.get("metadata"), dict)):
            metadata = cached["metadata"]
        else:
            command = [cfg["ffprobe"], "-v", "error", "-threads", "1", "-select_streams", "v:0",
                       "-show_frames", "-show_entries",
                       "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time", "-of", "json", video]
            process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     check=True, timeout=cfg["probe_timeout"])
            metadata = json.loads(process.stdout)
        stream = metadata["streams"][0]
        fps = float(Fraction(stream.get("avg_frame_rate", "0/1")))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("invalid native source FPS")
        height, width = int(stream["height"]), int(stream["width"])
        scale = math.sqrt(65536 / (height * width))
        native_height = max(32, round(height * scale / 32) * 32)
        native_width = max(32, round(width * scale / 32) * 32)
        if min(native_height // 32, native_width // 32) < 4:
            raise ValueError("fixed grid4 does not fit source aspect ratio")
        for item in items:
            eligible(item["row"], metadata)
        after = Path(video).stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("media changed during qualification")
        result = {"sha256": actual_hash, "bytes": before.st_size,
                  "mtime_ns": before.st_mtime_ns, "metadata": metadata}
        write_json(cached_path, result)
        return video, result

    media, failures = {}, []
    started = time.monotonic()
    def guarded(pair):
        try:
            video, entry = inspect(pair)
            return video, entry, None
        except Exception as error:
            # Keep private paths in the private failure file only.
            return pair[0], None, {"video": pair[0], "error_type": type(error).__name__, "error": str(error)}
    with ThreadPoolExecutor(cfg["workers"]) as executor:
        for index, (video, entry, failure) in enumerate(executor.map(guarded, sorted(by_video.items())), 1):
            if failure:
                failures.append(failure)
            else:
                media[video] = entry
            if index % 25 == 0 or index == len(by_video):
                print(json.dumps({"phase": "qualify_selected_media", "done": index,
                                  "total": len(by_video), "failures": len(failures),
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)
    if failures:
        write_json(out / "qualification-failures.json", failures)
        raise ValueError("selected cohort held: media/bounds failed; no rows dropped or replaced")
    return media


def prepare(cfg, config_path, out, inventory_only=False):
    if socket.gethostname() != cfg["required_host"] or not out.resolve().is_relative_to(Path("/data/yyy")):
        raise RuntimeError("this preparer runs only on the named A100 host, outputs under /data/yyy")
    if (cfg["target_questions"] not in (16384, 20480) or cfg["dev_questions"] % 2 or cfg["dev_questions"] < 128
            or not 1 <= cfg["workers"] <= 8 or not 30 <= cfg["probe_timeout"] <= 600
            or not 0 < cfg["dev_source_fraction"] < .5):
        raise ValueError("invalid frozen scale/bounded CPU protocol")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"config_sha256": sha(config_path), "producer_sha256": sha(__file__), "policy": POLICY}
        if (out / "complete.json").is_file():
            saved = load(out / "complete.json")
            if saved.get("identity") != identity or not saved.get("complete"):
                raise ValueError("completed preparation identity differs")
            for name, fingerprint in saved["files"].items():
                checked(out / name, fingerprint)
            print(json.dumps({"complete": True, "reused": True, "train_examples": saved["train_examples"]}))
            return
        if (out / "inputs.json").is_file() and load(out / "inputs.json") != identity:
            raise ValueError("never change preparation config/source inside an existing output")
        write_json(out / "inputs.json", identity)
        train, dev, audit = plan(cfg)
        prior_ids = audit.pop("prior_ids")
        write_json(out / "selection.json", {**audit, "train_ids": [item["row"]["id"] for item in train],
                                             "dev_ids": [item["row"]["id"] for item in dev]})
        print(json.dumps({"phase": "selected", "train_questions": len(train), "dev_questions": len(dev),
                          "capacity": audit["capacity"], "train_videos": len({item["row"]["video"] for item in train}),
                          "dev_videos": len({item["row"]["video"] for item in dev})}), flush=True)
        if inventory_only:
            return
        media = qualify(cfg, train + dev, out)
        train_rows, dev_rows = [item["row"] for item in train], [item["row"] for item in dev]
        for name, population in (("train", train_rows), ("dev", dev_rows)):
            write_rows(out / (name + ".jsonl"), population)
            write_json(out / (name + "-media-index.json"),
                       {"videos": {video: media[video] for video in sorted({row["video"] for row in population})}})
        if len({row["id"] for row in train_rows + dev_rows}) != len(train_rows + dev_rows):
            raise ValueError("cross-split duplicate QA IDs")
        frame_counts = {name: dict(sorted(Counter(eligible(row, media[row["video"]]["metadata"])[0]
                                                          for row in population).items()))
                        for name, population in (("train", train_rows), ("dev", dev_rows))}
        history_counts, duration_counts = {}, {}
        for name, population in (("train", train_rows), ("dev", dev_rows)):
            observations = [eligible(row, media[row["video"]]["metadata"]) for row in population]
            history_counts[name] = dict(sorted(Counter(max(actual // 2 - 2, 0)
                                                        for actual, _, _ in observations).items()))
            duration_counts[name] = dict(Counter("under30s" if span < 30 else "30to120s" if span < 120
                                                 else "120to300s" if span < 300 else "300splus"
                                                 for _, _, span in observations))
        summary = {"complete": True, "passed": True, "identity": identity,
                   "protocol_policy": POLICY, "train_examples": len(train_rows), "dev_examples": len(dev_rows),
                   "train_unique_ids": len({row["id"] for row in train_rows}), "selected_target": len(train_rows),
                   "mixture_counts": dict(Counter(row["mixture_family"] for row in train_rows)),
                   "task_counts": dict(Counter(row.get("task", "general") for row in train_rows)),
                   "answer_types": dict(Counter("mc" if "options" in row else "original_free_text" for row in train_rows)),
                   "source_split_disjoint": True, "exact_byte_split_disjoint": True,
                   "dev_excludes_declared_prior_training_sources": True,
                   "original4k_overlap_count": sum(row["id"] in prior_ids for row in train_rows),
                   "train_sources": len({item["group"] for item in train}),
                   "dev_sources": len({item["group"] for item in dev}),
                   "actual_frame_counts": frame_counts, "repeated_question_padding": 0,
                   "historical_block_counts": history_counts, "observed_causal_span_bins": duration_counts,
                   "global_batch": 16, "updates_per_arm": len(train_rows) // 16,
                   "same_curriculum_for_both_arms": True, "training_started": False,
                   "qualification_scope": "Fresh SHA/stat; full source PTS; original bounds; min4/cap128/grid4. Inherited pool RGB verification; current RGB/model parity belongs to engineering flow.",
                   "exclusion_scope": "Pinned explicit heldout source aliases/media hashes; optional inherited pool inventory is identified separately. No new archive scan; no perceptual/pretraining-contamination claim.",
                   "inherited_benchmark_inventory_available": audit["inherited_benchmark_inventory_available"],
                   "inherited_source_exclusion_inventory_available": audit["inherited_source_exclusion_inventory_available"],
                   "capacity": audit["capacity"], "rejected_before_selection": audit["rejected_before_selection"]}
        write_json(out / "qualification.json", summary)
        names = ["train.jsonl", "train-media-index.json", "dev.jsonl", "dev-media-index.json",
                 "selection.json", "qualification.json", "inputs.json"]
        files = {name: sha(out / name) for name in names}
        completion = {**summary, "files": files, "train_manifest_sha256": files["train.jsonl"],
                      "train_media_index_sha256": files["train-media-index.json"],
                      "dev_manifest_sha256": files["dev.jsonl"],
                      "dev_media_index_sha256": files["dev-media-index.json"]}
        write_json(out / "complete.json", completion)
        print(json.dumps({"complete": True, "train_examples": len(train_rows), "dev_examples": len(dev_rows),
                          "updates_per_arm": len(train_rows) // 16, "complete_sha256": sha(out / "complete.json")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    prepare(load(args.config), args.config, args.out, args.inventory_only)


if __name__ == "__main__":
    main()
