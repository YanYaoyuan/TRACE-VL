# Full OVO preparation: pinned offline protocol, not an admitted evaluation

This directory is isolated source preparation. It changes no frozen model,
training run, development evaluator, package, or benchmark data. No local tests,
model execution, GPU work, decoding, media hashing, clipping, or data/model downloads were
performed. The supplied CPU contracts are unexecuted source.

The next full run should use the **pinned released population**, with all its
decisions retained. The archived anonymous inventory measured:

| Unit | Count |
| --- | ---: |
| Source videos | 644 |
| Annotation parents | 1,640 |
| Backward/realtime MC decisions | 1,468 |
| FAR parents | 172 |
| FAR poll decisions | 1,567 |
| Expanded scored decisions | **3,035** |

The annotation SHA256 is
`dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97`,
matching official Git blob `72a84caa67e077f381434bbc811fc96b445c51be`.
The README's published 3,100 is a different reported number; the cause of the
65-decision discrepancy is unresolved. Do not fabricate decisions, silently
exclude rows, or claim that 3,100 was evaluated. Pin this edition and disclose
the measured population. Parents and expanded polls are different units.

The inventory is
`../../../reports/native-path-20261201/public_asset_inventory_20261201.json` (SHA256
`bf4ab6374fae4a74fbd12db712020381e56a262beca038fa173c674fa2d94b64`).
It found 644/644 source files, 46,331,346,958 bytes, but **0/3,035 official clip
files**. These are size/stat facts; integrity, durations, PTS and decoding remain
unqualified. Recorded NAS roots are `/nas-data/vlm/data/OVO_Bench/src_videos`
and `/nas-data/vlm/data/OVO_Bench/ovo_bench_new.json`.

## Prepared source

- `protocol.py` authenticates the four pinned upstream files, parses their
  literal prompt constants without executing them, verifies the annotation
  blob/counts, expands every MC/poll decision, and separates model inputs from
  private labels. It implements exact raw-response scoring and upstream result
  reconstruction. It neither reads media nor runs a model.
- `upstream/` is an exact primary-source snapshot at commit
  `c34093f9a072d93f9e1c6b923446dfba71f4528e`. The chunker is evidence, not a
  script to run blindly.
- `prepare_plan.py` is a future metadata-only CLI. It writes a **private**
  3,035-entry clip-request plan and a separate anonymous aggregate receipt.
  It creates no clips and always reports `official_ready=false`.
- `test_protocol.py` contains CPU contracts against the actual pinned upstream
  prompt builder/scorer, label-free decisions, coverage, ordering, nulls, clock
  differences and malformed inputs. They have not been executed here.

Example future metadata command, for the root operator to run only if useful:

```bash
python prepare_plan.py \
  --annotation /nas-data/vlm/data/OVO_Bench/ovo_bench_new.json \
  --source-root /nas-data/vlm/data/OVO_Bench/src_videos \
  --clip-root /data/yyy/tracevl-official-ovo/pinned-ceil-clips \
  --private-plan /data/yyy/tracevl-official-ovo/private/clip-plan.json \
  --receipt /data/yyy/tracevl-official-ovo/anonymous-plan-receipt.json
```

The detailed plan contains source addresses/decision identifiers and must remain
private. Only its aggregate receipt/hash is suitable for an anonymous export.

## Exact prompt, poll and score behavior

MC uses `BR_PROMPT_TEMPLATE` with `A. option; B. option;` formatting. REC asks
the activity count, SSR names only that poll's requested step, and CRR supplies
its question. Build a free-text native record with the exact official prompt and
`answer_text="unused"`; do not append the internal MC prompt again. The model
receives no `gt`, count, type, prior gold answer or future `test_info` list.
Generation must use the actual full vocabulary. An option argmax cannot replace
the raw response. Freeze a sufficient generation cap for MC and FAR before the
run; the current MC-only greedy 8 cap is not automatically a full-FAR protocol.

Every FAR `test_info` entry is an independent prefix/response. Preserve its
original index/order and run **all 1,567 polls**. No early stopping after Yes,
no previous-response/gold dialogue, and no carried LM state are implied by the
official offline class. A fresh disposable native cache per decision is
compatible with this offline interface; it does not prove continuous streaming.

The scorer deliberately retains upstream's permissive parsing:

- MC: case-sensitive gold-letter substring anywhere in raw text.
- REC: find every `\d+` substring, concatenate them, compare with `str(count)`.
- SSR/CRR: exact `N`/`Y` shortcut, otherwise case-sensitive `No`/`Yes` substring.
- Null responses count as incorrect and remain in the denominator.

FAR scores flatten all polls **within each task**, rather than averaging each
parent first. Average task accuracies equally within backward, realtime and
forward, then average those **three category means**. Neither the 9-task MC
macro nor a question-weighted 3,035 mean is the official overall formula. Require
all 12 tasks and exact decision coverage before emitting an overall. Keep strict
parsing/format diagnostics secondary; do not silently improve the official
parser. The pinned scorer has undefined category averages on missing categories,
so a subset must not call its printed overall an official score.

## The unresolved clip clock is a material protocol choice

The pinned chunker requests a source prefix `0..ceil(realtime)` (clamped to the
source duration), then re-encodes through MoviePy. This can expose up to almost
one second beyond the annotation time. Current development instead admits exact
source PTS `<= realtime`; those inputs and existing ROOT002 features are not an
official-ceil reproduction.

Keep `annotation_time` unchanged as the target metadata and separately record
the rounded requested/qualified observation end. `inference_record` accepts only
an explicitly qualified observation end within that ceil bound; its native
cutoff uses the visible clip clock. This is **not** strict causality at the
unrounded annotation instant. If strictPTS is also reported, it is a separately
named protocol with separate observations/cache and scores. Do not relabel one
as the other or reuse the old strict cache under the new name.

There is also a concrete upstream script defect: `chunk_videos.py` immediately
continues when the task is not FAR, making its MC clipping branch unreachable.
An admitted local clip producer must restore the intended MC branch, record that
one source-level correction, pin MoviePy/ffmpeg settings, and prove every
requested clip's duration/PTS/decode behavior. Blindly running the pinned script
would still leave 1,468 MC clips absent. Its existing-file branch also prints a
message without skipping the later write; do not let it overwrite qualified
artifacts. This draft only plans clips and does not implement that producer.

## Gates before any full official model run

1. **Integrity and coverage:** qualify all 644 source files by SHA/duration/PTS,
   then all 3,035 named clips under the frozen ceil policy; retain every poll and
   validate source-to-clip identity. Pin the actual producer and codec revision.
2. **Warmup/interface:** census distinct eligible frames and zero-length/short
   clips before inference. Current native F/calibration requires at least two
   completed visual blocks (four actual frames). Hold any incompatible row;
   neither repeat frames, shift cutoffs nor drop it to get a full score. If a
   shorter native interface is needed, admit it explicitly for every compared
   model before freezing evaluation.
3. **Model adapter:** freeze native prompt packing, source-time timestamp audit,
   pixels, sampling/frame cap, generation/EOS limit and cache lifecycle. Use a
   NEW cache namespace for the changed clips/prompts. Reuse the authenticated
   native generation factory, not its MC-only cohort loader/scorer. Model and
   method choices must already be frozen; no answer-driven changes or refitting.
4. **Engineering admission:** permitted smoke inputs must prove gold exclusion,
   exact prompt/result compatibility, fresh cache, chronological bounds,
   no omitted decisions and checkpoint/provider identity. FAR must be tested as
   raw number/Yes/No generation, not converted into MC.
5. **Exposure audit:** bind the actual training sources/aliases and media bytes
   against all 644 sources. The 674-question/260-source development set was
   repeatedly reused. Full OVO includes that development exposure; it cannot be
   described as entirely unseen merely because the remaining sources are new.
6. **Complete reporting:** validate all 3,035 identities and raw outputs before
   aggregation, reconstruct all 1,640 upstream parents, cross-check the pinned
   scorer and an independent reducer, and report nulls/format failures/exposure
   and exact population/protocol. A complete protocol-formula score still needs
   the input/model admission evidence to be called a reproduced official run.

Current 674-question native/T1/T2/calibration scores remain reused development
results. This source preparation changes none of their scope labels or claims.

Primary sources: [offline prompt/result loop](https://github.com/JoeLeelyf/OVO-Bench/blob/c34093f9a072d93f9e1c6b923446dfba71f4528e/utils/OVOBench.py),
[raw scorer](https://github.com/JoeLeelyf/OVO-Bench/blob/c34093f9a072d93f9e1c6b923446dfba71f4528e/utils/OVOBenchScore.py),
[templates](https://github.com/JoeLeelyf/OVO-Bench/blob/c34093f9a072d93f9e1c6b923446dfba71f4528e/constant.py),
[ceil chunker](https://github.com/JoeLeelyf/OVO-Bench/blob/c34093f9a072d93f9e1c6b923446dfba71f4528e/utils/chunk_videos.py),
[pinned annotation](https://github.com/JoeLeelyf/OVO-Bench/blob/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json).
