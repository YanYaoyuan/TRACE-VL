# OVO source diagnosis and literal MoviePy input production — 2 December 2026

This is a focused CPU follow-up to the completed 644-source census. The exact
published census retains all 3,035 decisions, with 642 passed sources and two
holds: `decode_error_output` and `nonincreasing_frame_pts`. The diagnostic never
waives these holds. A new literal-MoviePy producer can process qualified sources
after a small actual-runtime admission, while retaining both held sources and
all their decisions as pending. No QA/model/scoring path is implemented.

All scripts were authored and AST-parsed only. No project tests, media decode,
model import or A100 command was executed by the preparation agent. Dependency
availability, six synthetic clock cases and real production remain unexecuted.

## Root-operated A100 command

Stage this directory through the authorized exact-commit Git route into a fresh
isolated path. Verify `source-manifest.json` before execution. No changes to an
existing experiment, source video, private census artifact or repository working
tree are needed.

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 inspect_held_sources_a100.py \
  --census-root /data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001 \
  --out /data/yyy/tracevl-runs/official-ovo-held-diagnostic-20261202-001 \
  --decode --source-timeout-seconds 1800
```

`--out` must not exist. Omitting `--decode` performs only sealed-artifact and
source-integrity inspection. The optional decode is sequential, one FFmpeg
thread per source, and operates on only the two held annotation-addressed files.
Use a new output directory after any interrupted or failed attempt; previous
artifacts are preserved. Runtime exceptions emit sanitized error types/codes.

The script authenticates:

- The exact completed census and its source/decision snapshot hashes, with all
  644 sources / 3,035 decisions retained.
- Both held units' sealed artifact bytes and source binding, plus original
  source stat and full-byte hashes before/after the diagnostic.
- The original pinned FFmpeg executable, not another binary from `PATH`.

It privately inspects the prior probe's integer PTS/time base and error logs,
then optionally decodes to `framemd5` instead of the null sink. This alternative
output can help distinguish a decoder error from an output-muxer timestamp
error. It is not an independent decoder implementation or a replacement clock.

## Outputs and interpretation

Only `OUT/export/diagnostic-receipt.json` is eligible for export. It reports
anonymous counts, old hold categories, duplicate/decreasing PTS counts and
alternative-decode exit/stderr/frame-count summaries. All frame hashes, source
paths, per-decision clocks, raw logs and detailed diagnoses remain below
`OUT/private/` on A100.

- A zero-error `framemd5` result with matching frame count is useful evidence
  about decoding. It does not by itself remove a previous hold.
- Duplicate/decreasing source PTS must not be silently sorted, deduplicated or
  regenerated. Those actions can change source-to-query correspondence.
- If the old error is solely a null-muxer DTS complaint, a versioned
  qualification-policy correction may be warranted after inspection; source
  re-encoding would be unnecessary in that case.
- A true decoder error needs source-level remediation or an explicitly
  validated official-input policy. No source or decision may disappear from
  the denominator.

The next clip-production work and unresolved clock requirements are in
`CLIP_PRODUCTION_DECISION.md`. Mainline model experiments should proceed in
parallel; this two-source diagnostic does not reserve a GPU.

## Implemented clip path: admit, measure, then produce

`moviepy_clip_core.py` uses the literal upstream operation:
`VideoFileClip(source).subclip(0, min(ceil(annotation_time), video.duration))`,
then `write_videofile`. It retains the installed FPS/video/audio/codec defaults;
only encoder threads, logging and the private temporary-audio location are
specified. MoviePy 1.x's original `subclip` API is required. No silent switch to
the MoviePy 2.x `subclipped` API is implemented.

The admission authenticates actual package versions, reader/writer/subclip/
iterator source files and selected FFmpeg binary/default signatures. It makes
synthetic coded-frame CFR (29.97 FPS) and VFR inputs, then runs six ceil/clamped
prefix cases. Actual `iter_frames` content/counts are compared with encoded
output, allowing mean absolute RGB error <=6 for lossy engineering fixtures.
Strict output PTS, exact frame counts and zero-error independent full decoding
must pass. Encoded frame-boundary duration may legitimately exceed a requested
integer cutoff; the source annotation, reader endpoint and encoded clock remain
separate. This does not assert original source PTS <= the unrounded annotation.

The chosen runtime is validated, not claimed bit-identical to the unpinned
author environment. Production still qualifies every actual clip separately.

```bash
# After verifying MoviePy 1.x / imageio-ffmpeg availability; CPU only.
CUDA_VISIBLE_DEVICES='' /path/to/python admit_moviepy_clocks_a100.py \
  --out /data/yyy/tracevl-runs/official-ovo-moviepy-clock-admission-20261202-001 \
  --ffmpeg /usr/bin/ffmpeg --ffprobe /usr/bin/ffprobe

# Use the exact returned admission-receipt SHA. First measure eight clips.
CUDA_VISIBLE_DEVICES='' /path/to/python produce_official_moviepy_a100.py \
  --census-root /data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001 \
  --annotation /nas-data/vlm/data/OVO_Bench/ovo_bench_new.json \
  --adapter-dir /data/yyy/tracevl-official-protocol-prep-20261201-001/ovo \
  --admission /data/yyy/tracevl-runs/official-ovo-moviepy-clock-admission-20261202-001/export/clock-admission.json \
  --admission-sha256 EXACT_RECEIPT_SHA \
  --out /data/yyy/tracevl-runs/official-ovo-moviepy-inputs-20261202-001 \
  --max-new-clips 8 --minimum-start-free-gib 30 --reserve-free-gib 20
```

Confirm the staged `--adapter-dir` path rather than guessing it. Full production
uses the same arguments/output with `--max-new-clips 0` (default), normally with
`--minimum-start-free-gib 120`. These disk thresholds are resource choices, not
predicted output sizes. Inspect observed byte rates and elapsed time first;
the census's roughly 98 GB source-rate estimate is not a MoviePy size bound.

Production corrects the upstream MC early skip, keeps all 3,035 decisions and
never overwrites a clip. Resume verifies source bytes/stat, exact runtime/data
bindings, completed output bytes and qualification receipts; a completed
interrupted publication can be recovered from its sealed temporary receipt.
Failed partial attempts remain private. Two workers each have one-CPU affinity;
writer, probe and independent decode explicitly use one thread. MoviePy reader
defaults remain pinned and inherit the worker's CPU affinity. Disk reserve is
monitored during encoding; exhausted disk pauses remaining decisions. Only the
producer's own worker process groups may be stopped on timeout/interruption.

`OUT/status.json` gives live anonymous counts. Content-addressed aggregate
receipts are in `OUT/export/`. Clip names, media, decisions and detailed clocks
remain private under `OUT/clips/` and `OUT/private/`. The original two holds
remain pending, so the initial complete pass can produce at most 3,033 clips.
No official quality result is allowed until every input hold, model protocol,
training-overlap check and full-population evaluation is resolved.
