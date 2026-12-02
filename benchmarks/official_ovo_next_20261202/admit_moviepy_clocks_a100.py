"""CPU synthetic engineering admission of the actual MoviePy prefix clocks.

No benchmark media, QA, model, GPU or quality metric is read. Synthetic PPM
frame codes make a wrong-frame output distinguishable after lossy encoding.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil

from moviepy_clip_core import POLICY, build_clip, probe, read, run_logged, runtime_identity, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    os.umask(0o077)
    runtime = runtime_identity()
    ffmpeg = str(Path(shutil.which(args.ffmpeg) or args.ffmpeg).resolve())
    ffprobe = str(Path(shutil.which(args.ffprobe) or args.ffprobe).resolve())
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    private = args.out / "private"
    private.mkdir()
    write(private / "runtime.private.json", runtime)
    frames = private / "frames"
    frames.mkdir()
    # 29.97-FPS scheduling deliberately rounds a one-second requested prefix
    # to 30 encoded frames, allowing encoded duration just above ceil(time).
    for number in range(37):
        pixels = bytearray()
        for y in range(64):
            for x in range(64):
                quadrant = 2 * (y >= 32) + (x >= 32)
                code = (number >> (3 * quadrant)) & 7
                pixels.extend(208 if (code >> channel) & 1 else 48 for channel in range(3))
        (frames / f"{number:03d}.ppm").write_bytes(b"P6\n64 64\n255\n" + pixels)
    cfr, vfr = private / "source-cfr.mp4", private / "source-vfr.mp4"
    common = ["-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv444p", "-threads", "1"]
    run_logged([ffmpeg, "-v", "error", "-nostdin", "-framerate", "30000/1001", "-i", str(frames / "%03d.ppm"),
                *common, str(cfr)], private, "make_CFR")
    concat = private / "vfr.concat"
    concat.write_text("ffconcat version 1.0\n" + "".join(
        "file '" + str(frames / f"{i:03d}.ppm") + "'\nduration " + str((.08, .16, .24)[i % 3]) + "\n"
        for i in range(18)))
    run_logged([ffmpeg, "-v", "error", "-nostdin", "-f", "concat", "-safe", "0", "-i", str(concat),
                "-vsync", "vfr", *common, str(vfr)], private, "make_VFR")
    cases, source_conditions = [], {}
    for kind, source in (("CFR", cfr), ("VFR", vfr)):
        metadata = probe(source, ffprobe, private, kind + "_source_probe", frames=True)
        stream = metadata["streams"][0]
        ticks = [frame["best_effort_timestamp"] for frame in metadata["frames"]]
        differences = {right - left for left, right in zip(ticks, ticks[1:])}
        if kind == "CFR" and len(differences) != 1:
            raise ValueError("synthetic_CFR_fixture_not_constant_rate")
        if kind == "VFR" and len(differences) < 2:
            raise ValueError("synthetic_VFR_fixture_not_variable_rate")
        source_conditions[kind] = {"source_frames": len(ticks), "different_PTS_intervals": len(differences),
                                   "source_time_base": stream["time_base"]}
        # Both fractional ceil boundaries and source-duration clamping are
        # checked against actual reader frames, not an invented affine map.
        for number, annotation in enumerate((.5, 1.3, 5.0)):
            name = kind + "-" + str(number)
            result = build_clip(source, annotation, private / (name + ".mp4"),
                                private / (name + ".work"), runtime, ffmpeg, ffprobe,
                                capture_reference=True)
            if result["requested_ceil_seconds"] != math.ceil(annotation):
                raise ValueError("ceil_boundary_changed")
            cases.append({"case": name, "passed": True,
                          **{key: result[key] for key in ("MoviePy_clamped_source_endpoint", "MoviePy_reader_FPS",
                              "MoviePy_iterator_frame_count", "encoded_frame_count", "encoded_video_duration",
                              "encoded_duration_minus_reader_endpoint", "independent_full_decode_passed",
                              "engineering_reader_output_max_mean_absolute_RGB_error")}})
    receipt = {"complete": True, "passed": True, "engineering_only": True,
               "policy": POLICY, "runtime": runtime,
               "tools": {"ffmpeg": {"path": ffmpeg, "sha256": sha(ffmpeg)},
                         "ffprobe": {"path": ffprobe, "sha256": sha(ffprobe)}},
               "source_files": {name: sha(Path(__file__).with_name(name)) for name in
                   ("moviepy_clip_core.py", "admit_moviepy_clocks_a100.py", "produce_official_moviepy_a100.py")},
               "source_conditions": source_conditions, "cases": cases,
               "encoded_endpoint_rounding_observed": any(case["encoded_duration_minus_reader_endpoint"] > 1e-9 for case in cases),
               "actual_reader_iterator_and_decoded_output_compared": True,
               "engineering_RGB_mean_absolute_error_limit": 6,
               "original_to_encoded_affine_PTS_mapping_assumed": False,
               "all_codecs_source_shapes_audio_and_rotation_admitted": False,
               "each_production_clip_requires_own_PTS_count_decode_qualification": True,
               "benchmark_media_or_questions_read": 0, "models_or_GPUs_used": False,
               "official_quality_result": False}
    write(args.out / "export/clock-admission.json", receipt)
    print(json.dumps({"complete": True, "passed": True, "engineering_only": True,
                      "cases": len(cases), "runtime_id": runtime["id"],
                      "receipt_sha256": sha(args.out / "export/clock-admission.json")}))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        code = str(error) if type(error) is ValueError and re.fullmatch(r"[A-Za-z_]+", str(error)) else "clock_admission_failed"
        print(json.dumps({"complete": False, "passed": False, "engineering_only": True,
                          "error_type": type(error).__name__, "hold_code": code}))
        raise SystemExit(2)
