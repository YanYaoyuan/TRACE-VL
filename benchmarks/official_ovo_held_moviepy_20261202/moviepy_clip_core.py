"""Versioned literal MoviePy prefix procedure; CPU only, lazy media imports.

The clock is the upstream MoviePy input procedure, not original-PTS causality
at the unrounded annotation instant. No imports or calls construct a model.
"""
from fractions import Fraction
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import warnings

POLICY = "ovo-literal-moviepy-prefix-encoded-clock-v1"


def need(condition, code):
    if not condition:
        raise ValueError(code)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def runtime_identity():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_only_required")
    import moviepy
    from moviepy.Clip import Clip
    from moviepy.editor import VideoFileClip
    from moviepy.video.VideoClip import VideoClip
    from moviepy.video.io import ffmpeg_reader, ffmpeg_writer
    from moviepy.audio.io import readers, ffmpeg_audiowriter
    from moviepy import config, tools
    from moviepy.config import get_setting
    import imageio_ffmpeg
    versions = {name: importlib.metadata.version(name)
                for name in ("moviepy", "imageio", "imageio-ffmpeg", "numpy")}
    need(versions["moviepy"].startswith("1.") and callable(getattr(VideoFileClip, "subclip", None)),
         "literal_MoviePy_1_API_required")
    configured = get_setting("FFMPEG_BINARY")
    binary = Path(shutil.which(configured) or configured).resolve()
    need(binary.is_file(), "actual_MoviePy_ffmpeg_missing")
    source_files = {str(Path(inspect.getfile(value)).resolve()): sha(inspect.getfile(value))
                    for value in (moviepy, Clip, VideoFileClip, VideoClip, ffmpeg_reader, ffmpeg_writer,
                                  readers, ffmpeg_audiowriter, config, tools, imageio_ffmpeg)}
    result = {"policy": POLICY, "versions": versions, "python": sys.version,
              "MoviePy_ffmpeg_path": str(binary), "MoviePy_ffmpeg_sha256": sha(binary),
              "imageio_ffmpeg_selected_path": str(Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()),
              "source_files": source_files,
              "write_signature": str(inspect.signature(VideoClip.write_videofile)),
              "write_source_sha256": hashlib.sha256(inspect.getsource(VideoClip.write_videofile).encode()).hexdigest(),
              "iter_frames_source_sha256": hashlib.sha256(inspect.getsource(VideoClip.iter_frames).encode()).hexdigest(),
              "writer_arguments": {"threads": 1, "logger": None,
                  "temp_audiofile": "per-clip-private-work/audio.mp3; all codec/FPS/audio defaults retained"},
              "upstream_bit_identity_claimed": False}
    result["id"] = digest(result)
    return result


def run_logged(command, work, label, *, timeout=3600):
    write(work / (label + ".private.command.json"), command)
    with (work / (label + ".private.stdout")).open("xb") as out, (work / (label + ".private.stderr")).open("xb") as err:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                timeout=timeout, check=False)
    need(result.returncode == 0, label + "_nonzero_exit")
    need((work / (label + ".private.stderr")).stat().st_size == 0, label + "_error_output")
    return work / (label + ".private.stdout")


def probe(path, ffprobe, work, label, *, frames):
    entries = "stream=index,width,height,time_base,duration_ts,duration,start_pts,start_time,avg_frame_rate:format=duration"
    command = [ffprobe, "-v", "error", "-threads", "1", "-select_streams", "v:0", "-show_streams", "-show_format"]
    if frames:
        command += ["-show_frames"]
        entries += ":frame=best_effort_timestamp"
    command += ["-show_entries", entries, "-of", "json", str(path)]
    metadata = read(run_logged(command, work, label))
    need(len(metadata.get("streams", [])) == 1, label + "_video_stream_missing")
    return metadata


def build_clip(source, annotation_time, destination, work, runtime, ffmpeg, ffprobe,
               *, capture_reference=False, source_digest=None):
    """Use the literal upstream API, then qualify the actual encoded prefix.

    Additional threads/logger/temp-file arguments only bound CPU and isolate
    intermediate audio. The installed writer defaults are pinned at admission.
    """
    import numpy as np
    from moviepy.editor import VideoFileClip
    need(runtime_identity() == runtime, "admitted_runtime_changed")
    need(math.isfinite(annotation_time) and annotation_time >= 0, "invalid_annotation_time")
    need(not destination.exists(), "immutable_destination_already_exists")
    work.mkdir(parents=True, exist_ok=False)
    source_meta = probe(source, ffprobe, work, "source_metadata", frames=False)
    temporary = work / "prefix.pending.mp4"
    movie, prefix = None, None
    reference = []
    with warnings.catch_warnings(record=True) as observed_warnings:
        warnings.simplefilter("always")
        try:
            movie = VideoFileClip(str(source))
            reader_duration, fps = float(movie.duration), float(movie.fps)
            end = min(math.ceil(annotation_time), reader_duration)
            need(math.isfinite(reader_duration) and reader_duration > 0 and math.isfinite(fps) and fps > 0
                 and end > 0, "MoviePy_reader_duration_FPS_or_prefix_invalid")
            # MoviePy 1.x iter_frames schedules np.arange(0, duration, 1/fps).
            # Synthetic runtime admission below checks that count against the
            # actual iterator and decoded output under this exact source hash.
            expected_frames = len(np.arange(0.0, end, 1.0 / fps))
            need(expected_frames >= 4, "official_prefix_under_four_actual_output_frames")
            prefix = movie.subclip(0, end)
            if capture_reference:
                reference = [(float(t), frame.copy()) for t, frame in prefix.iter_frames(
                    fps=fps, with_times=True, dtype="uint8", logger=None)]
                need(len(reference) == expected_frames, "MoviePy_iterator_count_differs")
                need(all(0 <= t < end for t, _frame in reference), "MoviePy_iterator_exceeds_reader_endpoint")
            prefix.write_videofile(str(temporary), threads=1, logger=None,
                                   temp_audiofile=str(work / "audio.mp3"))
        finally:
            if prefix is not None:
                prefix.close()
            if movie is not None:
                movie.close()
    write(work / "MoviePy_warnings.private.json", [str(w.message) for w in observed_warnings])
    encoded = probe(temporary, ffprobe, work, "encoded_probe", frames=True)
    stream = encoded["streams"][0]
    time_base = Fraction(stream["time_base"])
    ticks = [frame.get("best_effort_timestamp") for frame in encoded.get("frames", [])]
    need(len(ticks) == expected_frames and all(type(t) is int for t in ticks), "encoded_frame_count_or_PTS_differs")
    points = [Fraction(t) * time_base for t in ticks]
    need(points and points[0] >= 0 and all(a < b for a, b in zip(points, points[1:])), "encoded_PTS_not_strictly_increasing")
    duration = (Fraction(stream["duration_ts"]) * time_base if type(stream.get("duration_ts")) is int
                else Fraction(str(stream["duration"])))
    need(duration > points[-1], "encoded_duration_does_not_bound_last_frame")
    decoded = run_logged([ffmpeg, "-v", "error", "-xerror", "-nostdin", "-threads", "1", "-noautorotate",
        "-i", str(temporary), "-map", "0:v:0", "-an", "-vsync", "0", "-f", "framemd5", "-"], work, "encoded_decode")
    actual_count = sum(bool(line.strip()) and not line.startswith("#") for line in decoded.read_text().splitlines())
    need(actual_count == expected_frames, "independent_decode_count_differs")
    maximum_mae = None
    if capture_reference:
        raw_path = run_logged([ffmpeg, "-v", "error", "-xerror", "-nostdin", "-threads", "1", "-noautorotate",
            "-i", str(temporary), "-map", "0:v:0", "-an", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            work, "engineering_RGB_decode")
        height, width = int(stream["height"]), int(stream["width"])
        raw = np.frombuffer(raw_path.read_bytes(), dtype=np.uint8)
        need(raw.size == expected_frames * height * width * 3, "engineering_RGB_size_differs")
        raw = raw.reshape(expected_frames, height, width, 3)
        errors = [float(np.abs(frame.astype(np.int16) - target.astype(np.int16)).mean())
                  for frame, (_time, target) in zip(raw, reference, strict=True)]
        maximum_mae = max(errors)
        need(maximum_mae <= 6, "engineering_reader_output_frame_correspondence_differs")
    result = {"policy": POLICY, "runtime_id": runtime["id"], "source_sha256": source_digest or sha(source),
              "source_metadata_private": source_meta, "annotation_time": annotation_time,
              "requested_ceil_seconds": math.ceil(annotation_time), "MoviePy_reader_duration": reader_duration,
              "MoviePy_reader_FPS": fps, "MoviePy_clamped_source_endpoint": end,
              "MoviePy_iterator_frame_count": expected_frames, "encoded_frame_count": len(points),
              "encoded_time_base": str(time_base), "encoded_first_PTS": str(points[0]),
              "encoded_last_PTS": str(points[-1]), "encoded_video_duration": str(duration),
              "encoded_duration_minus_reader_endpoint": float(duration) - end,
              "whole_encoded_prefix_query_clock": float(duration), "encoded_PTS_strict": True,
              "independent_full_decode_passed": True, "minimum_four_actual_output_frames": True,
              "encoded_sha256": sha(temporary), "encoded_bytes": temporary.stat().st_size,
              "engineering_reader_output_max_mean_absolute_RGB_error": maximum_mae,
              "MoviePy_warning_count": len(observed_warnings),
              "strict_source_PTS_at_unrounded_annotation_claimed": False,
              "clock_scope": "Whole MoviePy-produced prefix. Source annotation, reader endpoint and encoded clock are distinct."}
    # A sealed qualification receipt precedes publication. Resume can verify
    # this receipt and a completed temporary before publishing an interrupted
    # unit, without rerendering or replacing previously published bytes.
    write(work / "clip-receipt.private.json", result)
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.link(temporary, destination)
    temporary.unlink()
    return result
