# Thin native model runner — source only, GPU admission pending

This package composes the **executed** calibration release
`9413fbae7eb67a9a76ba33e20e33fa84f5b4d1323c20db6a490f28d854e84d28`.
It introduces no attention, pooling, LoRA, calibration or decoding algorithm.
All 175 Python model-source files are pinned in `source-pins.json` and were
checked byte-for-byte against the archived A100 release receipt. The release
receipt SHA256 is
`ffc043fc15a2c8fcc07cac11dd2a7d7814f557f3aec70558752227a84cec633e`.

No frozen source, running experiment or repository file was changed. No local
model, test, lint, decoder or GPU execution was performed. **This runner itself
is unadmitted**: it currently requires `engineering_only=true` and reports
`actual_runner_GPU_admitted=false` / `official_ready=false` on every output.
Do not invoke its actual model path until the current three-arm A100 queue has
finished and the root operator explicitly runs the separate engineering gate.

## What it reuses

`executed_runtime.py` dynamically imports only the authenticated source tree.
It refuses an already imported different TRACE-VL checkout and disables bytecode
writes. The executed evaluator's existing functions authenticate the original
HF Torch operator closures, training-run identity, complete checkpoint files,
common F256 parent, final256 subject, exact loaded LoRA and calibration tensors.
The only supported subjects are `initial_full`, `none`, `unnormalized`, and
`conserved`. The two plain subjects use the existing native factory; the two
bias subjects use the existing calibrated factory. There is no original-model-only branch or optimized-kernel fallback.

The factories are exactly the executed `make_native_qa` or
`CalibratedNativeVideoQALoss`. Their `generate_native` owns a new disposable
cache on **every call**. The runner never retains/passes a live LM cache,
teacher-forces an answer, requests option logits, or chooses an option argmax.
It returns raw full-vocabulary greedy generation with no string trimming or
answer extraction. The fixed default budgets are8 tokens for role `short` and64
for role `free`; these must be frozen for compared checkpoints before use.
The runtime is explicitly video-only and does not consume audio.

## Public prompt boundary

`PublicRequest.from_mapping` accepts exactly:

```json
{
  "request_id": "stable-private-canonical-locator",
  "prompt": "EXACT prompt from the pinned OVO/StreamingBench adapter",
  "qualified_clip": "/data/yyy/private-official-clips/example.descriptor.json",
  "role": "short"
}
```

Passing an entire private annotation object with `answer`, `options`, `gold`,
or other extra keys is rejected. The free-text record has **no `options` key**,
so the executed QA packer does not append its internal MC instruction. The
supplied prompt is checked against the native processor layout verbatim.
Its fixed `answer_text="unused"` placeholder satisfies the frozen prefix API;
native generation neither embeds nor scores this constant. It is never a
reference answer. The OVO decision prompt or StreamingBench public request
prompt can be used directly after their own protocol checks.

## Separately qualified clips are mandatory

This package implements **no** archive extraction, clipping, media qualification,
annotation conversion, dataset orchestration or benchmark scoring. A future
independently admitted producer must first create a clip descriptor with exactly
these fields:

```text
schema = qualified-native-clip-v1
path, clip_sha256
metadata_path, metadata_sha256
qualification_path, qualification_sha256
```

Paths may be absolute or relative to the descriptor. The metadata is complete
ffprobe-style video `frames` (finite strictly increasing
`best_effort_timestamp_time`) and `streams` (measured FPS/size). The separate
qualification JSON must contain:

```text
schema = qualified-native-clip-receipt-v1
complete = true, passed = true
producer_sha256, source_sha256, clip_sha256, metadata_sha256
source_offset_seconds, query_source_seconds, clip_duration_seconds
clip_policy
end_exclusive = true
pts_strictly_increasing = true
decode_verified = true
```

These booleans are producer evidence requirements, not validations performed
by this runner. `RunnerConfig.media_producer_sha256` must be the explicitly
frozen, independently admitted producer digest. No such producer is supplied
here, and this schema is not a substitute for its actual checks. The runner
checks artifact hashes and agreement with that declared receipt before use.

The source offset maps normalized **first video-frame time0** to the original
source clock. It is not assumed to equal an imprecise seek request. The visible
source cutoff is separate from any scoring annotation timestamp. Native
packing/calibration uses the executed **clip-relative** clock; source offset,+cutoff and mapped first/last source-frame times remain in provenance. Thus the
calibration age difference is unchanged by the source-to-clip translation.
OVO rounded-ceil and StreamingBench windows must keep distinct `clip_policy`
identities. This runner does not relabel ceil visibility as strict causality at
an earlier unrounded annotation time.

Sampling admits only actual PTS strictly before the declared visible cutoff,
uses the executed uniform-frame-index decoder, and caps at128 distinct frames.
The inclusive decoder end is the final admissible PTS, exactly representing
the half-open eligible frame set without a floating-point boundary leak. Odd
available counts round down to completed pairs; fewer than4 actual frames
raise an explicit hold. There is no invented short-window path, repetition,
query shift or silent omission.

## Feature cache and output

Every entry has a new outer namespace
`official-prompt-qualified-clip-native-cap128-v1`. It binds clip/metadata/
qualification/source hashes, source clocks, clip policy, exact prompt hash,
actual block count, and the pinned frozen visual producer/base model. It never
reuses ROOT002 or internal MC-prompt caches. LoRA/calibration mode is excluded
from the frozen-vision identity so matched subjects may share these new visual
features. The executed shared-cache implementation performs its native feature
verification; this unadmitted engineering runner requests it for every sample
object. A production evaluation cache policy would require separate admission.

Raw generation artifacts are private: they contain generated text/token IDs,
request locators and file provenance. They contain no correctness decisions or
reference labels. Portable reporting/anonymization is a later orchestrator
responsibility; the CLI prints only a result digest/count and readiness flags.

`run_one.py --config CONFIG.json --request REQUEST.json --out NEW_RESULT.json`
is a future **single engineering call**, not an instruction to run now. Config
fields are the `RunnerConfig` dataclass in `native_runner.py`, including exact
runtime source/model/checkpoint/common-parent/cache paths and the qualified
producer SHA. It requires pre-import `USE_HUB_KERNELS=NO`, the unchanged admitted
A100 Torch environment, and refuses to overwrite a raw result. Full-evaluation
mode remains disabled.

## Verification still required

`test_native_runner.py` contains ten stdlib-only CPU mock contracts for the
public/gold boundary, exact free-text prompt, clocks/cutoff/cap, under4 hold,
media/source authentication, fresh factory invocation, raw formatting,
generation limits and cache namespace. Root can run them outside frozen sources:

```bash
cd /path/to/native-runner
python -m unittest test_native_runner.py
```

They do not load the actual model or certify this new path. After the current
GPU queue, use permitted engineering inputs to verify actual official prompt
packing, exact loaded checkpoints, native/cache execution, calibration-context
proof, time mapping, no future frames, EOS/raw decoding, fresh-cache isolation
and cold/warm cache identity. Freeze the producer, this runner and settings
before any benchmark orchestration. No official-quality result was inspected
or produced by this preparation.
