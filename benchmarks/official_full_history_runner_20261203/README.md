# Official-prompt runner for the frozen full-history checkpoints

Source-only handoff. No tests, package/project/model imports, media processing,
A100 operation, remote access or commit was performed by its author. This new
directory leaves all existing producers, census receipts and runners intact.
It waits for separately qualified complete MoviePy input production; eight
resource clips and two held-source attempts are not full production.

The fixed subjects are `full_full`, `grid_full`, and `original4b_full`. All use
the executed181-file native full-history release, full native visual tokens,
at most128 distinct actual frames, at least4 frames, pixels65536, fresh native
LM cache, unchanged public free-text prompt and raw full-vocabulary greedy
generation. The actual previous v3 budgets are **short8 / free64** (24 was a
stack-trace limit). OVO's letter/number/yes-no requests use short8. No forced
options, internal development MC suffix, response cleaning or label reaches the
model. Full/grid final256 receipt/parameter pins come from the completed paired
training audit; raw report hashes and model-release hash are pinned in
`protocol.json`. The original4B baseline loads no LoRA and has zero project
training updates. `grid_full` explicitly records its grid-trained/full-read
interface migration. No new trainable module is added.

## Register the actual clock admission, then prepare one TRAIN clip

Copy `protocol.json` into a dedicated runtime configuration outside this source
package. Root must add only the actual, passed MoviePy six-case receipt SHA(s)
to `allowed_clock_admission_sha256`, then freeze that configuration for all
subsequent commands. The default allowlist is intentionally empty and blocks
admission. Do not edit frozen source files to make a runtime receipt fit.

On A100, first run `python -B -m unittest -q test_contract` from this directory
with `CUDA_VISIBLE_DEVICES=''`. Four stdlib tests are authored, not executed.
Then use the isolated, already admitted MoviePy1.0.3 Python to create one
literal eight-second-or-reader-clamped prefix of the **existing TRAIN fixture**:

```bash
CUDA_VISIBLE_DEVICES='' MOVIEPY_PYTHON -B prepare_train_descriptor.py \
  --protocol RUNTIME-CONFIG.json --moviepy-core EXACT-STAGED/moviepy_clip_core.py \
  --admission PASSED-CLOCK/export/clock-admission.json \
  --admission-sha256 ACTUAL_RECEIPT_SHA \
  --out /data/yyy/tracevl-runs/official-full-history-TRAIN-20261203-001
```

Defaults are the existing `f-input-budget-20261202-002/TRAIN-fixture` files and
the pinned balanced4096 TRAIN manifest. The row and source bytes must match
that manifest; no development annotation is opened. The exact byte-pinned
MoviePy core is reused, without `capture_reference=True`. The TRAIN helper's
actual creator SHA is recorded separately from the clock-admitted production
coordinator SHA. No original source bytes or timestamps are changed.

## Actual model admission before benchmark use

```bash
USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=0 MODEL_PYTHON -B admit.py \
  --protocol RUNTIME-CONFIG.json \
  --descriptor /data/yyy/tracevl-runs/official-full-history-TRAIN-20261203-001/descriptor.json \
  --constants PINNED-OVO/upstream/constant.py \
  --out /data/yyy/tracevl-runs/official-full-history-admission-20261203-001
```

All four A100s must initially be idle with30GiB free; only GPU0 is used, three
subjects sequentially. The four cases reuse v3's three official templates with
synthetic content plus neutral free64. Admission independently decodes,
processes and encodes the TRAIN clip, then compares direct/cold/warm actual
inputs, sampled frames, visual features, prefix embeddings/M-RoPE, all-vocabulary
first-token logits, raw tokens, EOS/truncation and stop metadata. Each call must
create an empty new LM cache; A/B/A isolation is checked. Cold writes and warm
hits are required. This is engineering evidence only and does not compare
model quality or establish complete official-input qualification.

## Composition interface and encoded-clock seam

Root's complete-input composer may call:

```python
seal_descriptor(clip=published_clip, work=original_MoviePy_work_directory,
    admission=passed_clock_receipt, producer_sha256=actual_producer_sha,
    decision_id=original_decision_id, purpose="benchmark", out=new_descriptor,
    protocol=frozen_runtime_configuration)
```

`descriptor.py` also exposes this as a CPU CLI (`--protocol --clip --work
--admission --producer-sha256 --decision-id --purpose --out`). It binds existing
core clip-receipt, integer-PTS probe JSON, full-decode framemd5 output/error/
command, clock-admission receipt and published clip bytes. Existing artifacts
are neither rewritten nor renamed. A descriptor contains no question or gold.

`load_descriptor` authenticates these artifacts and keeps the original
annotation time, requested ceil, MoviePy reader duration/clamped endpoint,
encoded rational PTS/time-base and encoded duration in separate fields. It
bridges integer encoded PTS to the decoder's decimal timestamp field **in
memory**, retaining integer metadata and source artifact hashes. The native
query clock covers the whole qualified encoded prefix, including legitimate
encoded frame-rounding beyond the requested ceil. It does not call or weaken
the old source-clock `inference_record` bound, relabel encoded duration as an
original source instant, assume affine source mapping, rewrite PTS, or silently
clip away encoded frames. Original source holds remain immutable history.

The input manifest schema is `official-ovo-encoded-input-manifest-v1`, with
`complete: true`, pinned `annotation_sha256`, exactly3035 `descriptors` entries
of `{decision_id, path, sha256}`, and `id = common.digest(payload_without_id)`.
All original expanded IDs must appear exactly once. `path` is an absolute
descriptor path, not a clip path. Root must compose this only after every
actual input is qualified; there is no exclusion/partial-run flag.

## Full inference and unchanged scorer

After the new admission passes, launch four shards per fixed subject:

```bash
USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=SHARD MODEL_PYTHON -B run_benchmark.py \
  --protocol RUNTIME-CONFIG.json --subject full_full \
  --admission NEW-MODEL-ADMISSION/admission-receipt.json --admission-sha256 EXACT_SHA \
  --input-manifest COMPLETE3035.json --input-manifest-sha256 EXACT_SHA \
  --adapter-dir PINNED-OVO --annotation PINNED-OVO-ANNOTATION.json \
  --out ROOT/full_full --feature-cache ROOT/features --shards 4 --shard SHARD --device cuda:0
```

The pinned OVO adapter verifies upstream prompt/chunker/scorer blobs and all
released decisions. Only its public decisions supply model requests; labels
remain outside runtime. Annotation time/ceil are checked against each encoded
receipt before inference. Shards save immutable raw outputs with full identity
and no quality summary. Repeat for `grid_full` and `original4b_full`.

`score_complete.py --protocol ... --adapter-dir ... --annotation ... --root ROOT
--out ROOT/complete-score.json` requires all three full3035 populations, then
uses the pinned raw scorer/task-category macros and writes private upstream-
compatible bundles. No formula is rewritten, no missing poll is omitted, and
no public claim is made before full input/model/training-overlap admission.

Warnings remain recorded rather than required zero; normal production does not
prove real-clip RGB correspondence. Review held-policy warnings/content
separately. Full-population MoviePy author-byte identity, foundation-training
purity, audio-model use, novel memory and official submission are not claimed.
