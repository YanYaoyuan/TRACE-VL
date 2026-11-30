"""Decode explicit, causal observations for core video-QA experiments.

Sampling is uniform over frame indices inside the declared observation, not over
the answer or question semantics. Presentation timestamps come from ffprobe;
ffmpeg decodes those exact frame indices. Both full/grid arms reuse these frames.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from trace_vl.v3.backbone import frame_size

from .qa import VisualStep, question_and_answer


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_record(row: dict, root: Path) -> dict:
    """Accept normalized MC/text QA and the existing LLaVA text manifest."""
    result = dict(row)
    if not isinstance(result.get("id"), str) or not result["id"]:
        raise ValueError("record requires a nonempty id")
    path = Path(result["video"])
    result["video"] = str((root / path).resolve())
    if "options" not in result and "answer_text" not in result:
        if result.get("answer_type") == "text" and isinstance(result.get("answer"), str):
            result["answer_text"] = result["answer"]
    question_and_answer(result)
    return result


def read_split(path: Path, split: str) -> list[dict]:
    """Honor the saved split; reject cross-split videos and duplicate row IDs."""
    rows, ids, videos = [], set(), {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = normalize_record(json.loads(line), Path(path).parent)
        if row["id"] in ids:
            raise ValueError(f"duplicate record id: {row['id']}")
        ids.add(row["id"])
        part = row.get("split")
        if not isinstance(part, str) or not part:
            raise ValueError("every record requires a saved split")
        # source_group catches alternate paths/transcodes when the producer
        # supplies it; this is not a global benchmark contamination audit.
        for key in (row["video"], row.get("source_group", row["video"])):
            if key in videos and videos[key] != part:
                raise ValueError(f"video crosses splits: {key}")
            videos[key] = part
        if part == split:
            rows.append(row)
    if not rows:
        raise ValueError(f"no records for split {split}")
    return rows


def recent_indices(times, indices, steps, hz, endpoint):
    """Use the latest available PTS at each fixed-rate slot, dropping duplicate frames."""
    end_tick = math.floor(endpoint * hz)
    end_tick -= 1 - end_tick % 2  # consume only completed pairs on the video clock
    ticks = np.arange(end_tick - 2 * steps + 1, end_tick + 1)
    slots = ticks[ticks >= 0] / hz
    slots = slots[slots >= times[indices[0]]]
    chosen = np.unique(indices[np.searchsorted(times[indices], slots, side="right") - 1])
    if len(chosen) < 2:
        return indices[-2:]
    return chosen[len(chosen) % 2:]


def probe_video(video, timeout):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-show_frames",
         "-show_entries", "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time",
         "-of", "json", str(video)], check=True, capture_output=True, timeout=timeout)
    return json.loads(probe.stdout)


def presentation_frames(frames, *, drop_bad_pts):
    """Keep original decoder frame numbers when filtering timestamps."""
    values = [frame.get("best_effort_timestamp_time") for frame in frames]
    pts = np.array([np.nan if value in (None, "N/A") else float(value) for value in values])
    finite = np.isfinite(pts)
    if not len(pts) or not finite[0]:
        raise ValueError("video requires a finite first presentation timestamp")
    if drop_bad_pts:
        # A retained frame must be later than every finite timestamp already
        # seen in decoder order. Reordering frames can leak across a cutoff.
        high_water = np.maximum.accumulate(np.where(finite, pts, -np.inf))
        keep = finite & (pts > np.concatenate(([-np.inf], high_water[:-1])))
    else:
        if not finite.all() or (np.diff(pts) <= 0).any():
            raise ValueError("video requires finite strictly increasing presentation timestamps")
        keep = finite
    return pts, keep


def decode_frame_indices(video, chosen, height, width, timeout, *, stop_after_selection=False):
    expression = "+".join(f"eq(n\\,{int(i)})" for i in chosen)
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", "1", "-noautorotate",
         "-i", str(video), "-map", "0:v:0", "-vf", f"select={expression},scale={width}:{height}",
         "-vsync", "0", *(["-frames:v", str(len(chosen))] if stop_after_selection else []),
         "-filter_threads", "1", "-threads", "1", "-pix_fmt", "rgb24",
         "-f", "rawvideo", "pipe:1"], check=True, capture_output=True, timeout=timeout)
    expected = len(chosen) * height * width * 3
    if len(decoded.stdout) != expected:
        raise ValueError(f"decoded byte count {len(decoded.stdout)} != expected {expected}")
    return np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(-1, height, width, 3)


def decode_observation(row: dict, *, steps: int, pixels: int, timeout: int = 180,
                       recent_hz: float | None = None, media=None, drop_bad_pts: bool = False,
                       allow_short_prefix: bool = False):
    """Decode a fixed budget, or an explicitly opted-in maximum even prefix.

    With allow_short_prefix, steps caps the number of two-frame blocks. Short
    observations use the largest complete-pair budget that fits available frames;
    no frame is repeated and the query/observation boundaries do not change.
    This policy is separate from fixed-rate recent-window sampling.
    """
    if type(steps) is not int or steps < 1 or type(pixels) is not int or pixels < 1024:
        raise ValueError("positive steps and at least 1024 pixels required")
    if type(allow_short_prefix) is not bool:
        raise ValueError("allow_short_prefix must be boolean")
    if allow_short_prefix and recent_hz is not None:
        raise ValueError("allow_short_prefix requires uniform sampling, not recent_hz")
    video = Path(row["video"])
    if media is None:
        metadata = probe_video(video, timeout)
    else:
        video, metadata, media_hash = media
    frames, stream = metadata["frames"], metadata["streams"][0]
    pts, keep = presentation_frames(frames, drop_bad_pts=drop_bad_pts)
    origin = float(pts[0])
    times = pts - origin
    observation = row.get("observation", {})
    start = float(observation.get("start", 0.))
    end = observation.get("end", "video_end")
    end = float(times[np.flatnonzero(keep)[-1]]) if end == "video_end" else float(end)
    query = row.get("query_time")
    if query is None:
        if row.get("protocol") != "offline":
            raise ValueError("online examples require query_time")
        query = end
    query = float(query)
    if not all(math.isfinite(x) for x in (start, end, query)) or not 0 <= start <= end or query < start:
        raise ValueError("invalid observation/query bounds")
    indices = np.flatnonzero(keep & (times >= start) & (times <= min(end, query)))
    if recent_hz is None:
        if len(indices) < 2 * steps and not allow_short_prefix:
            raise ValueError(f"need {2 * steps} distinct causal frames, found {len(indices)}")
        count = 2 * min(steps, len(indices) // 2) if allow_short_prefix else 2 * steps
        if count < 2:
            raise ValueError(f"need two distinct causal frames, found {len(indices)}")
        chosen = indices[np.linspace(0, len(indices) - 1, count).round().astype(int)]
    else:
        if not math.isfinite(recent_hz) or recent_hz <= 0:
            raise ValueError("recent_hz must be positive and finite")
        if len(indices) < 2:
            raise ValueError(f"need two distinct causal frames, found {len(indices)}")
        chosen = recent_indices(times, indices, steps, recent_hz, min(end, query))
    h, w = frame_size(stream["height"], stream["width"], pixels, 32)
    images = decode_frame_indices(video, chosen, h, w, timeout,
                                  stop_after_selection=recent_hz is not None).reshape(-1, 2, h, w, 3).copy()
    actual = times[chosen].reshape(-1, 2)
    resolved = {**row, "query_time": query}
    try:
        source_fps = float(Fraction(stream.get("avg_frame_rate", "0/1")))
    except (ValueError, ZeroDivisionError):
        source_fps = 0.
    audit = {"video_sha256": sha256(video) if media is None else media_hash, "pts_origin": origin,
             "frame_indices": chosen.tolist(), "frame_times": actual.tolist(),
             "frame_hw": [h, w], "query_time": query,
             "source_fps": source_fps, "source_frame_count": len(pts),
             "decoded_rgb_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
             "sampling": ("uniform-frame-index-within-observation-v1" if recent_hz is None
                          else {"policy": "latest-pts-at-fixed-recent-slots-v1", "hz": recent_hz})}
    if allow_short_prefix:
        audit["sampling"] = {"policy": "uniform-max-even-causal-prefix-v1", "allow_short_prefix": True,
                             "maximum_frames": 2 * steps, "selected_frames": len(chosen),
                             "available_causal_frames": len(indices)}
    if drop_bad_pts:
        audit["timestamp_filter"] = {"policy": "monotone-decoder-order-v1",
                                     "source_frames": len(pts), "dropped_frames": int((~keep).sum())}
    return images, actual, resolved, audit


@torch.no_grad()
def encode_observation(backbone, images: np.ndarray, times: np.ndarray):
    result = []
    for frames, pair in zip(images, times, strict=True):
        pixels, grid = backbone.preprocess(frames)
        x = backbone.encode(pixels, grid)
        result.append(VisualStep(x.detach(), backbone.merged_grid(grid), float(pair[-1]),
                                 tuple(float(t) for t in pair)))
    return result
