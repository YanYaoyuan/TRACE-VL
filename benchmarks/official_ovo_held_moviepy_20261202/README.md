# Prospective MoviePy input attempts for the two original OVO holds

This separate source-only v2 package permits **only the exact two held source
files and their two released decisions** to attempt the literal upstream
MoviePy prefix procedure. All 644 sources and 3,035 decisions remain in its
population; the other 642 sources / 3,033 decisions are `pending_not_run` here.
Those inputs continue in the original production package. This package does
not alter or rerun the original census, its holds, source bytes, source PTS,
annotation times, published clips, current eight-clip sample, or model runner.

The original holds concerned `decode_error_output` and `nonincreasing_frame_pts`.
The supplemental diagnostic evidence must show two clean full `framemd5`
decodes with frame counts matching the original probe, one equal adjacent
original PTS pair, zero decreasing pairs, and exactly 215 old null-muxer
nonmonotonic-DTS messages with no other prior error category. That evidence
supports a new **MoviePy input-attempt policy**, not strict original-PTS source
qualification or automatic clip admission. A changed diagnostic requires a
prospective source/policy revision; no generic bypass flag exists.

`moviepy_clip_core.py` and `admit_moviepy_clocks_a100.py` are byte-identical
copies of the original package. The core retains the installed MoviePy 1.x
reader/writer defaults and the operation
`VideoFileClip(source).subclip(0, min(ceil(annotation_time), video.duration))`,
followed by `write_videofile` with the same recorded resource arguments.
The producer is a focused derivative with a separate input-policy binding.

Before queuing either target, the producer verifies the complete original
census and source/decision snapshot pins; the explicitly supplied diagnostic
receipt SHA; its code and private-run bindings; all original sealed held-unit
artifacts; the actual diagnostic `framemd5` command/output/error/count hashes;
the original per-source stat/SHA; and the precise affected decision records.
No source is sorted, deduplicated, repaired, replaced, or re-encoded before the
unchanged literal MoviePy transform. The two final encoded prefixes must each
pass the existing exact output-frame count, strictly increasing encoded PTS,
four-frame minimum and independent full `framemd5` decode requirements.

## Root-operated A100 sequence

Stage and hash-verify this package under a fresh dedicated directory. These
commands are a reviewable handoff, not a claim that anything ran. The four
stdlib contracts must run on A100 before actual admission:

```bash
CUDA_VISIBLE_DEVICES='' /path/to/isolated-MoviePy-python -B -m unittest -q test_held_input_policy

CUDA_VISIBLE_DEVICES='' /path/to/isolated-MoviePy-python -B admit_moviepy_clocks_a100.py \
  --out /data/yyy/tracevl-runs/official-ovo-held-clock-admission-20261202-001 \
  --ffmpeg /usr/bin/ffmpeg --ffprobe /usr/bin/ffprobe
```

The six-case admission must be **new**: its receipt hashes this edited producer,
so the existing admission from the other package cannot be reused. Core bytes
are unchanged. The cases exercise CFR/VFR, fractional ceil and reader-duration
clamping; they do not certify every codec, audio, rotation or duplicate-PTS
condition. Use the exact admitted environment, including the actual recorded
MoviePy version, encoder and probe/decoder binaries.

```bash
CUDA_VISIBLE_DEVICES='' /path/to/isolated-MoviePy-python -B produce_official_moviepy_a100.py \
  --census-root /data/yyy/tracevl-runs/official-ovo-source-qualification-20261201-001 \
  --annotation /nas-data/vlm/data/OVO_Bench/ovo_bench_new.json \
  --adapter-dir /data/yyy/tracevl-official-protocol-prep-20261201-001/source/ovo \
  --admission /data/yyy/tracevl-runs/official-ovo-held-clock-admission-20261202-001/export/clock-admission.json \
  --admission-sha256 EXACT_NEW_CLOCK_RECEIPT_SHA \
  --held-diagnostic-root /data/yyy/tracevl-runs/official-ovo-held-diagnostic-20261202-001 \
  --held-diagnostic-sha256 EXACT_ORIGINAL_DIAGNOSTIC_RECEIPT_SHA \
  --out /data/yyy/tracevl-runs/official-ovo-held-moviepy-inputs-20261202-001 \
  --max-new-clips 2 --minimum-start-free-gib 30 --reserve-free-gib 20
```

Confirm actual staged paths. Start in a new output root. Resume accepts only
this producer/input-policy/diagnostic binding and verifies immutable output
bytes; it refuses the original producer's output root before touching it.
An input still failing output qualification remains held in the denominator.
No full-population or official quality result is possible from this package
alone; a later explicitly verified composition must bind all 3,035 inputs.

## Limits retained

The new policy follows the actual MoviePy reader/re-encoding clock; it does
not claim an affine correspondence to original source PTS or strict causality
at the unrounded annotation instant. MoviePy warnings are recorded, not
required to be zero. Exact real-clip RGB correspondence is not checked by the
normal production core; neither output-frame count nor clean final decoding
alone rules out reader fallback/repeated content. Inspect the two actual clip
receipts and warnings before claiming their content is suitable. No long-prefix
`capture_reference=True` run is enabled: it would retain all RGB frames.

Encoded duration can exceed the requested integer cutoff by frame rounding.
The existing downstream `inference_record` ceil-bound check therefore remains
an unresolved runner-admission seam; this package does not change or bypass it.
No model, inference, scorer, training overlap policy or official evaluation is
implemented here. Authoring verification is limited to source/AST/hash review;
no contracts, media decode, imports of this package, or model code were run on
the authoring PC.
