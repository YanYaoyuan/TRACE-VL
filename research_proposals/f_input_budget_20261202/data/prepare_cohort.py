"""CPU-only, outcome-blind, documented-lineage-disjoint NExT development.

Run on A100 only. Raw annotations, exposure maps, source IDs and errors stay in
the private output. No model construction, inference or benchmark-score reads.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback
import zipfile

from run_discovery import discover, runtime_identity

CSV_SHA = "43198bdef8436b8d64a9b75d846b0987c10cbf94ebf4be325c4a4e54634d66b8"
RELEASE = "c2559e24575e1d622b9927a4e026388da72442e9be4d45c1575ac5b747ca1669"
TEMPORAL = {"TN", "TP", "TC"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".avi", ".webm", ".mov"}
EXPOSURE_SCOPE = "documented-current-F-lineage-plus-documented-mainline-development-v1"
DEVELOPMENT_PURPOSE = "documented-lineage-disjoint-development"


def development_scope():
    """An explicit restricted claim; never certify unknown historical archives."""
    return {"purpose": DEVELOPMENT_PURPOSE, "exposure_scope": EXPOSURE_SCOPE,
            "independent_from_current_F_training_and_documented_development": True,
            "project_wide_exposure_audit_complete": False,
            "project_unknown_legacy_archive_audit_pending": True}


def validate_development_scope(value):
    need(value.get("purpose") == DEVELOPMENT_PURPOSE
         and value.get("exposure_scope") == EXPOSURE_SCOPE
         and value.get("independent_from_current_F_training_and_documented_development") is True
         and value.get("project_wide_exposure_audit_complete") is False
         and value.get("project_unknown_legacy_archive_audit_pending") is True
         and value.get("independent_from_prior_training_and_development") is not True,
         "project_wide_or_unscoped_independence_claim_not_supported")


class PreparationAlreadyActive(RuntimeError):
    """A duplicate launcher must not overwrite the active preparer's status."""


def need(condition, code):
    if not condition:
        raise ValueError(code)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def frozen_aliases(stage):
    """Use the exact admitted alias helper; importing it builds no model."""
    release = read(stage / "source/ordered-release.json")
    need(release.get("id") == digest({k: v for k, v in release.items() if k != "id"}) == RELEASE,
         "frozen_source_release_differs")
    relative = "src/trace_vl/core_vlm/prepare.py"
    need(sha(stage / "source" / relative) == release["source_files"][relative],
         "frozen_alias_helper_differs")
    import sys
    sys.path.insert(0, str(stage / "source/src"))
    from trace_vl.core_vlm.prepare import aliases
    need(Path(aliases.__code__.co_filename).resolve() == (stage / "source" / relative).resolve(),
         "alias_helper_import_resolved_elsewhere")
    return aliases


def keys(value, aliases):
    result = set(aliases(value))
    for item in tuple(result) + (str(value),):
        match = re.fullmatch(r"(?:(?:nextqa|NExTQA|source)[:_-])?([0-9]+)", item)
        if match:
            result.add("nextqa-numeric:" + str(int(match[1])))
    return result


def classify_run(path, payload):
    split = payload.get("config", {}).get("split") if isinstance(payload.get("config", {}), dict) else None
    parts = {p.casefold() for p in path.parts}
    if split in {"val", "test", "dev"} or parts & {"eval", "evaluation", "development"}:
        return "development"
    if split == "train" or "train" in parts:
        return "training"
    return "conservative-unknown"


def exposure_inventory(out, args, aliases):
    target = out / "private/exposure-snapshot.json"
    if target.is_file():
        saved = read(target)
        for name, expected in saved["files"].items():
            need(sha(name) == expected, "recorded_exposure_bytes_changed")
        return saved
    sets = {kind: {"aliases": set(), "hashes": set()} for kind in ("training", "development")}
    files, counters, unresolved = {}, Counter(), []

    def add(kind, value, fingerprint=None):
        kinds = sets if kind == "conservative-unknown" else (kind,)
        for category in kinds:
            sets[category]["aliases"].update(keys(value, aliases))
            if isinstance(fingerprint, str) and re.fullmatch(r"[a-f0-9]{64}", fingerprint):
                sets[category]["hashes"].add(fingerprint)

    def add_row(kind, row):
        for field in ("video", "relative_video", "source_group", "original_video_id", "youtube_id", "url"):
            if row.get(field):
                add(kind, row[field], row.get("media_sha256"))
        for alias in row.get("source_aliases", []):
            add(kind, alias, row.get("media_sha256"))

    for kind, filename, expected in args.manifests:
        path = Path(filename)
        need(path.is_file() and sha(path) == expected, "explicit_exclusion_manifest_differs")
        files[str(path.resolve())] = expected
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            add_row(kind, row)
            counters[kind + "_explicit_rows"] += 1
    scanned = set()
    discovery = getattr(args, "find_runtime", None) or runtime_identity()
    for folder in args.run_roots:
        folder = Path(folder)
        need(folder.is_dir(), "required_exposure_root_missing")
        for path in discover(folder, out / "private/run-discovery", runtime=discovery):
            actual = path.resolve()
            if actual in scanned or actual.is_relative_to(out):
                continue
            scanned.add(actual)
            payload = read(actual)
            files[str(actual)] = sha(actual)
            category = classify_run(actual, payload)
            videos = payload.get("videos", {})
            if "videos" not in payload and isinstance(payload.get("ids"), list) and payload["ids"]:
                videos = None  # Resolve ID-only model runs through their manifest.
            if not isinstance(videos, (dict, list, tuple)):
                config = payload.get("config", {})
                config = config if isinstance(config, dict) else {}
                manifest = config.get("manifest") or payload.get("manifest")
                if isinstance(manifest, str) and Path(manifest).is_file():
                    manifest = Path(manifest).resolve()
                    fingerprint = sha(manifest)
                    expected = payload.get("manifest_sha256")
                    need(expected is None or expected == fingerprint, "run_exposure_manifest_changed")
                    files[str(manifest)] = fingerprint
                    wanted = payload.get("ids")
                    wanted = set(wanted) if isinstance(wanted, list) and all(isinstance(v, str) for v in wanted) else None
                    matched = set()
                    for line in manifest.read_text().splitlines():
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if wanted is None or row.get("id") in wanted:
                            add_row(category, row)
                            matched.add(row.get("id"))
                    need(wanted is None or matched == wanted, "run_exposure_ids_not_in_manifest")
                    counters["count_only_video_runs_resolved_from_manifest"] += 1
                    counters["run_files"] += 1
                    continue
                protocol = str(payload.get("protocol", "")).casefold()
                if any(word in protocol for word in ("prepare", "preparation", "qualification", "inventory", "source-census")):
                    counters["count_only_preparation_metadata_runs"] += 1
                else:
                    unresolved.append({"path": str(actual), "protocol": payload.get("protocol"),
                                       "video_field_type": type(videos).__name__, "has_ids": bool(payload.get("ids"))})
                    counters["opaque_count_only_runs"] += 1
                counters["run_files"] += 1
                continue
            iterator = videos.items() if isinstance(videos, dict) else ((v, None) for v in videos)
            for video, value in iterator:
                if isinstance(video, dict):
                    video, value = video.get("video"), video
                need(isinstance(video, str), "unsupported_run_video_entry")
                fingerprint = value.get("sha256") if isinstance(value, dict) else value
                add(category, video, fingerprint)
                counters[category + "_video_entries"] += 1
            counters["run_files"] += 1
    write(out / "private/opaque-exposure-runs.json", unresolved)
    if unresolved:
        print(json.dumps({"phase": "exposure-hold", "opaque_run_count": len(unresolved),
                          "counts": dict(counters)}), flush=True)
    need(not unresolved, "opaque_prior_exposure_requires_schema_review")
    result = {"cutoff_unix": time.time(), "files": files, "counts": dict(counters),
              "run_discovery": discovery,
              "exposure_scope": EXPOSURE_SCOPE,
              "project_wide_exposure_audit_complete": False,
              "project_unknown_legacy_archive_audit_pending": True,
              "sets": {kind: {name: sorted(values) for name, values in item.items()}
                       for kind, item in sets.items()},
              "scope": "Pinned current-F lineage and documented-mainline-development manifests plus the registered local run root only; unknown local run purpose blocks both categories. Unknown NAS legacy archives are not certified."}
    write(target, result)
    return result


def csv_rows(path):
    need(sha(path) == CSV_SHA, "official_csv_bytes_differ")
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"video", "question", "answer", "qid", "type", "a0", "a1", "a2", "a3", "a4"}
        need(required <= set(reader.fieldnames or []), "official_csv_schema_differs")
        rows = list(reader)
    grouped, seen = defaultdict(list), set()
    for row in rows:
        need(re.fullmatch(r"[0-9]+", row["video"]) is not None, "noncanonical_nextqa_source")
        source = str(int(row["video"]))
        qid = row["qid"]
        need((source, qid) not in seen, "duplicate_official_question_id")
        seen.add((source, qid))
        need(row["answer"] in {"0", "1", "2", "3", "4"} and row["question"].strip()
             and all(row["a" + str(i)].strip() for i in range(5)), "malformed_official_qa")
        grouped[source].append(row)
    need(len(rows) == 4996 and len(grouped) == 570, "official_population_differs")
    return grouped


def archive_index(path):
    stat = Path(path).stat()
    mapping, records = defaultdict(list), []
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir() or Path(item.filename).suffix.lower() not in VIDEO_SUFFIXES:
                continue
            relative = Path(item.filename)
            need(not relative.is_absolute() and ".." not in relative.parts
                 and not re.match(r"^[A-Za-z]:", item.filename), "unsafe_archive_video_member")
            stem = relative.stem
            if re.fullmatch(r"[0-9]+", stem):
                source = str(int(stem))
                mode = item.external_attr >> 16
                need((mode & 0o170000) != 0o120000, "archive_video_symlink")
                mapping[source].append(item.filename)
                records.append([item.filename, item.CRC, item.file_size, item.compress_size, item.compress_type])
    return mapping, {"path": str(Path(path).resolve()), "bytes": stat.st_size,
                     "mtime_ns": stat.st_mtime_ns, "video_directory_sha256": digest(sorted(records)),
                     "identity_scope": "ZIP central-directory records plus per-used-member CRC and extracted SHA256; not whole-archive byte SHA"}


def stage_media(source, member, archive_path, out):
    suffix = Path(member).suffix.lower()
    destination = out / "media" / (source + suffix)
    proof_path = out / "private/copies" / (source + ".json")
    if destination.is_file() and proof_path.is_file():
        proof = read(proof_path)
        need(proof["member"] == member and sha(destination) == proof["sha256"], "staged_media_changed")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    with zipfile.ZipFile(archive_path) as archive, archive.open(member) as source_stream, temporary.open("wb") as output:
        shutil.copyfileobj(source_stream, output, 8 << 20)
    fingerprint = sha(temporary)
    if destination.exists():
        need(sha(destination) == fingerprint, "uncommitted_staged_media_differs")
        temporary.unlink()
    else:
        temporary.replace(destination)
    write(proof_path, {"member": member, "sha256": fingerprint, "bytes": destination.stat().st_size,
                       "crc_verified_by_zip_read": True})
    return destination


def probe_media(source, path, out, pixels):
    fingerprint = sha(path)
    target = out / "private/probes" / (source + ".json")
    if target.is_file():
        saved = read(target)
        need(saved["sha256"] == fingerprint, "probed_media_changed")
        return saved
    result = subprocess.run(["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-show_frames", "-show_entries", "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time",
        "-of", "json", str(path)], capture_output=True, text=True, timeout=600, check=True)
    need(not result.stderr.strip(), "probe_error_output")
    metadata = json.loads(result.stdout)
    frames, stream = metadata["frames"], metadata["streams"][0]
    pts = [float(item["best_effort_timestamp_time"]) for item in frames]
    fps = float(Fraction(stream.get("avg_frame_rate", "0/1")))
    need(math.isfinite(fps) and fps > 0, "positive_measured_fps_required")
    need(pts and all(math.isfinite(x) for x in pts) and all(b > a for a, b in zip(pts, pts[1:])),
         "nonmonotonic_or_missing_pts")
    need(int(stream["height"]) > 0 and int(stream["width"]) > 0, "invalid_media_geometry")
    scale = math.sqrt(pixels / (int(stream["height"]) * int(stream["width"])))
    hw = [max(32, round(int(stream[key]) * scale / 32) * 32) for key in ("height", "width")]
    value = {"sha256": fingerprint, "metadata": metadata, "bytes": path.stat().st_size,
             "mtime_ns": path.stat().st_mtime_ns, "actual_frames": len(pts),
             "frame_hw": hw, "merged_grid": [v // 32 for v in hw],
             "duration_seconds": pts[-1] - pts[0], "minimum_actual_frames": 256,
             "eligible": len(pts) >= 256 and min(hw) // 32 >= 4,
             "verification": "strict-full-source-frame-PTS-probe-before-selection-v1"}
    write(target, value)
    return value


def verify_selected(source, path, item, out):
    target = out / "private/full-decode" / (source + ".json")
    fingerprint = sha(path)
    need(fingerprint == item["sha256"], "selected_source_changed")
    if target.is_file():
        saved = read(target)
        need(saved["sha256"] == fingerprint and saved["decoded_frames"] == item["actual_frames"],
             "selected_verification_changed")
        return saved
    result = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", "1",
        "-noautorotate", "-i", str(path), "-map", "0:v:0", "-an", "-vsync", "0", "-threads", "1",
        "-progress", "pipe:1", "-f", "null", "-"], capture_output=True, text=True, timeout=900, check=True)
    need(not result.stderr.strip(), "full_decode_error_output")
    counts = re.findall(r"^frame=(\d+)$", result.stdout, flags=re.M)
    need(counts and int(counts[-1]) == item["actual_frames"], "decoder_probe_frame_counts_differ")
    need(sha(path) == fingerprint, "selected_source_changed_during_decode")
    value = {"passed": True, "sha256": fingerprint, "decoded_frames": int(counts[-1])}
    write(target, value)
    return value


def choose_questions(source, rows):
    ordered = sorted(rows, key=lambda row: digest([23, "question", source, row["qid"]]))
    temporal = [row for row in ordered if row["type"] in TEMPORAL]
    other = [row for row in ordered if row["type"] not in TEMPORAL]
    chosen = [temporal[0] if temporal else ordered[0]]
    remaining = [row for row in ordered if row["qid"] != chosen[0]["qid"]]
    need(remaining, "selected_source_has_fewer_than_two_qa")
    chosen.append(other[0] if temporal and other else remaining[0])
    return chosen


def unique_content_sources(qualified):
    """One deterministic representative per exact media-byte identity."""
    grouped = defaultdict(list)
    for source, item in qualified.items():
        grouped[item["media"]["sha256"]].append(source)
    kept, discarded = {}, {}
    for fingerprint, sources in sorted(grouped.items()):
        ordered = sorted(sources, key=lambda source: digest([23, "exact-content-source", source]))
        kept[ordered[0]] = qualified[ordered[0]]
        for source in ordered[1:]:
            discarded[source] = {"representative": ordered[0], "sha256": fingerprint}
    return kept, discarded


def run(args):
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_only_required")
    need(args.workers in range(1, 5), "at_most_four_CPU_workers")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    with (out / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PreparationAlreadyActive("cohort_preparer_already_active") from error
        write(out / "status.json", {"phase": "preparing", "updated_unix": time.time()})
        result = prepare(args, out)
        need((out / "binding.json").is_file(), "complete_binding_not_published")
        write(out / "status.json", {"phase": "complete", "updated_unix": time.time()})
        return result


def prepare(args, out):
    started = time.time()
    aliases = frozen_aliases(args.stage)
    grouped = csv_rows(args.csv)
    archive_members, archive = archive_index(args.archive)
    args.find_runtime = runtime_identity()
    identity = {"protocol": "frozen-F-documented-lineage-disjoint-development-v1", "csv_sha256": CSV_SHA,
                "source_release": RELEASE, "preparer_sha256": sha(__file__), "archive": archive,
                "development_scope": development_scope(),
                "run_roots": args.run_roots, "manifests": [list(value) for value in args.manifests],
                "run_discovery": args.find_runtime, "discovery_helper_sha256": sha(Path(__file__).with_name("run_discovery.py")),
                "seed": 23,
                "sources": 300, "questions_per_source": 2, "minimum_actual_frames": 256,
                "pixels": 65536, "minimum_merged_grid": [4, 4],
                "selection": "source hash after outcome-blind eligibility, known exposure checks and exact-byte source deduplication; one TN/TP/TC plus one other when available; deterministic fill",
                "official_full_endpoint_only": True}
    identity_path = out / "private/preparation-identity.json"
    if identity_path.exists():
        need(read(identity_path) == identity, "preparation_identity_changed_use_new_root")
    else:
        write(identity_path, identity)
    exposure = exposure_inventory(out, args, aliases)
    if (out / "binding.json").is_file():
        binding = read(out / "binding.json")
        receipt = read(out / "qualification.json")
        need(binding["manifest_sha256"] == sha(out / "manifest.jsonl")
             and binding["media_index_sha256"] == sha(out / "media-index.json")
             and binding["qualification_receipt_sha256"] == sha(out / "qualification.json")
             and receipt["preparer_sha256"] == sha(__file__)
             and receipt["exposure_snapshot_sha256"] == sha(out / "private/exposure-snapshot.json")
             and receipt.get("passed") is True and receipt.get("complete") is True,
             "completed_dataset_binding_changed")
        for video, item in read(out / "media-index.json")["videos"].items():
            need(sha(video) == item["sha256"], "completed_dataset_media_changed")
        print("COHORT_READY=" + json.dumps(receipt), flush=True)
        return receipt
    blocked = {kind: {name: set(values) for name, values in item.items()} for kind, item in exposure["sets"].items()}
    candidates, reasons = {}, Counter()
    for source, questions in grouped.items():
        current = keys(source, aliases)
        if any(current & blocked[k]["aliases"] for k in blocked):
            reasons["prior_source_alias_exposure"] += 1
        elif len(questions) < 2:
            reasons["fewer_than_two_native_qa"] += 1
        elif len(archive_members.get(source, [])) != 1:
            reasons["official_zip_missing_or_ambiguous"] += 1
        else:
            candidates[source] = archive_members[source][0]
    write(out / "private/preselection.json", {"candidate_sources": candidates, "exclusions": dict(reasons)})
    need(len(candidates) >= 300, "fewer_than_300_sources_before_media_eligibility")
    need(shutil.disk_usage(out).free >= 20 * 2**30, "data_disk_reserve_below_20GiB")
    qualified, errors = {}, {}
    selection_path = out / "private/selection.json"

    def stage_probe(source):
        path = stage_media(source, candidates[source], args.archive, out)
        return str(path.resolve()), probe_media(source, path, out, 65536)

    inventory_path = out / "private/qualification-inventory.json"
    if selection_path.is_file():
        frozen = read(selection_path)
        need(frozen["qualified_inventory_sha256"] == sha(inventory_path)
             and frozen["exposure_snapshot_sha256"] == sha(out / "private/exposure-snapshot.json"),
             "fixed_selection_provenance_changed")
        inventory = read(inventory_path)
        qualified, errors = inventory["qualified"], inventory["errors"]
        reasons = Counter(inventory["exclusion_counts"])
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(stage_probe, source): source for source in candidates}
            for index, future in enumerate(as_completed(futures), 1):
                source = futures[future]
                try:
                    path, item = future.result()
                    if not item["eligible"]:
                        reasons["fewer_than_256_PTS_or_grid4_not_fit"] += 1
                    elif any(item["sha256"] in blocked[k]["hashes"] for k in blocked):
                        reasons["prior_exact_byte_exposure"] += 1
                    else:
                        qualified[source] = {"video": path, "media": item}
                except Exception as error:
                    errors[source] = {"type": type(error).__name__, "detail": str(error)}
                if index == 1 or index % 25 == 0 or index == len(candidates):
                    print(json.dumps({"phase": "candidate-media", "checked": index,
                        "candidates": len(candidates), "qualified": len(qualified), "technical_errors": len(errors)}), flush=True)
        qualified, duplicate_sources = unique_content_sources(qualified)
        reasons["exact_duplicate_candidate_source"] += len(duplicate_sources)
        write(out / "private/exact-content-source-groups.json", duplicate_sources)
        write(inventory_path, {"qualified": qualified, "errors": errors,
                               "exclusion_counts": dict(reasons)})
    need(len(qualified) >= 300, "fewer_than_300_eligible_documented_lineage_disjoint_sources")
    chosen = sorted(qualified, key=lambda source: digest([23, "source", source]))[:300]
    need(len({qualified[source]["media"]["sha256"] for source in chosen}) == 300,
         "selected_sources_share_exact_media_bytes")
    selected_rows = []
    for source in chosen:
        for row in choose_questions(source, grouped[source]):
            selected_rows.append({"id": "nextqa-lineage-dev:" + source + ":" + row["qid"],
                "source_group": "nextqa:" + source, "source_aliases": sorted(keys(source, aliases)),
                "video": qualified[source]["video"], "media_sha256": qualified[source]["media"]["sha256"],
                "split": "val", "protocol": "offline", "observation": {"start": 0., "end": "video_end"},
                "question": row["question"], "options": [row["a" + str(i)] for i in range(5)],
                "answer": int(row["answer"]), "task": row["type"], "annotation_qid": row["qid"],
                "annotation_sha256": CSV_SHA})
    selection = {"sources": chosen, "rows": selected_rows, "exposure_snapshot_sha256": sha(out / "private/exposure-snapshot.json"),
                 "qualified_inventory_sha256": sha(out / "private/qualification-inventory.json")}
    if selection_path.exists():
        need(read(selection_path) == selection, "fixed_selection_changed_no_replacement")
    else:
        write(selection_path, selection)
    failures = {}
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(verify_selected, source, Path(qualified[source]["video"]),
                               qualified[source]["media"], out): source for source in chosen}
        for index, future in enumerate(as_completed(futures), 1):
            source = futures[future]
            try:
                future.result()
            except Exception as error:
                failures[source] = {"type": type(error).__name__, "detail": str(error)}
            if index == 1 or index % 25 == 0 or index == len(chosen):
                print(json.dumps({"phase": "selected-full-decode", "checked": index,
                                  "selected": 300, "failed": len(failures)}), flush=True)
    write(out / "private/selected-failures.json", failures)
    need(not failures, "selected_full_decode_failed_no_replacement")
    need(archive_index(args.archive)[1] == archive, "official_archive_changed_during_preparation")
    need(len(selected_rows) == len({row["id"] for row in selected_rows}) == 600,
         "fixed_600_question_coverage_differs")
    manifest = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                       for row in sorted(selected_rows, key=lambda row: row["id"]))
    manifest_path = out / "manifest.jsonl"
    media_path = out / "media-index.json"
    if manifest_path.exists():
        need(manifest_path.read_text() == manifest, "published_manifest_changed")
    else:
        manifest_path.write_text(manifest)
    media = {"videos": {qualified[source]["video"]: qualified[source]["media"] for source in chosen}}
    if media_path.exists():
        need(read(media_path) == media, "published_media_index_changed")
    else:
        write(media_path, media)
    receipt = {"complete": True, "passed": True, "anonymous": True, "questions": 600,
        **development_scope(),
        "source_clusters": 300, "distinct_media_sha256": 300,
        "minimum_actual_frames": min(qualified[s]["media"]["actual_frames"] for s in chosen),
        "minimum_merged_grid": [min(qualified[s]["media"]["merged_grid"][i] for s in chosen) for i in (0, 1)],
        "no_selected_row_dropped": True, "documented_training_source_overlap": 0,
        "documented_development_source_overlap": 0, "documented_training_exact_byte_overlap": 0,
        "documented_development_exact_byte_overlap": 0, "manifest_sha256": sha(manifest_path),
        "media_index_sha256": sha(media_path), "csv_sha256": CSV_SHA, "preparer_sha256": sha(__file__),
        "discovery_helper_sha256": sha(Path(__file__).with_name("run_discovery.py")),
        "run_discovery": args.find_runtime,
        "selection_sha256": sha(selection_path), "exposure_snapshot_sha256": sha(out / "private/exposure-snapshot.json"),
        "eligible_sources_before_selection": len(qualified), "preselection_exclusion_counts": dict(reasons),
        "preselection_technical_errors": len(errors), "source_ids_QA_or_answers_exported": False,
        "models_or_gpus_used": False, "project_alias_helper_imported_on_A100_CPU": True,
        "duration_seconds": time.time() - started,
        "limits": ["Source disjointness covers the documented current-F training lineage, registered mainline development and discovered local run manifests only",
                   "The project-wide NAS legacy-archive exposure audit remains incomplete; no project-wide untouched-source claim is made",
                   "Known explicit aliases/canonical NExT IDs and exact-byte exclusion only; no foundation-pretraining or perceptual-near-duplicate purity claim",
                   "Validation sources disjoint from the documented registry are now development data; this is not an untouched final benchmark score",
                   "Fresh-state bounded-prefix QA; denser/full interfaces differ from F training distribution"]}
    qualification = out / "qualification.json"
    validate_development_scope(receipt)
    write(qualification, receipt)
    binding = {**development_scope(), "split": "val", "manifest": str(manifest_path),
        "manifest_sha256": sha(manifest_path), "media_index": str(media_path), "media_index_sha256": sha(media_path),
        "questions": 600, "source_clusters": 300,
        "qualification_receipt_path": str(qualification), "qualification_receipt_sha256": sha(qualification),
        "source_release": RELEASE, "pixels": 65536, "selection_seed": 23}
    validate_development_scope(binding)
    write(out / "binding.json", binding)
    print("COHORT_READY=" + json.dumps(receipt), flush=True)
    return receipt


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/data/yyy/tracevl-data/f-bottleneck-nextqa-dev-20261202-002"))
    parser.add_argument("--csv", type=Path, default=Path("/nas-data/vlm/data/NExTQA/trace-core-official-val.csv"))
    parser.add_argument("--archive", type=Path, default=Path("/nas-data/vlm/data/NExTQA/videos.zip"))
    parser.add_argument("--stage", type=Path, default=Path("/data/yyy/tracevl-ordered-training-integration-20261201-002"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.run_roots = ["/data/yyy/tracevl-runs"]
    args.manifests = [
        ("training", "/data/yyy/tracevl-data/core-scale40k-54e161a/manifest.jsonl", "0494dd154d813ebaea11124a3a605e585d05715dcfecb5c7ec527f1e670c3a21"),
        ("training", "/data/yyy/tracevl-data/native-calibration-balanced4096-20261201-001/train.jsonl", "242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4"),
        ("development", "/nas-data/vlm/yyy/tracevl-data/core-transfer-v1-f1c19a7/nextqa.jsonl", "6acb39f456bec3513b4b61d6d073f2f0f12de8056b86cf6b6b400a16a55f17ac")]
    return args


if __name__ == "__main__":
    args = parse()
    try:
        run(args)
    except BaseException as error:
        if isinstance(error, PreparationAlreadyActive):
            print(json.dumps({"phase": "not-started", "code": "cohort_preparer_already_active"}), flush=True)
            raise SystemExit(1)
        args.out.mkdir(parents=True, exist_ok=True)
        private = args.out / "private"
        private.mkdir(exist_ok=True)
        (private / "preparation-error.txt").write_text(traceback.format_exc())
        message = str(error)
        code = message if re.fullmatch(r"[a-z0-9_]+", message) else "see_private_preparation_error"
        write(args.out / "status.json", {"phase": "held", "updated_unix": time.time(), "code": code})
        print(json.dumps({"phase": "held", "passed": False, "error_type": type(error).__name__, "code": code}), flush=True)
        raise SystemExit(1)
