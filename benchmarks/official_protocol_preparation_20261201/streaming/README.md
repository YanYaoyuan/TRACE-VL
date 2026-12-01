# StreamingBench adapter preparation — not an admitted official evaluation

This directory contains independent CPU-only protocol source and a concrete
coverage plan. It changes no repository code, frozen calibration release,
running model, dataset, or previous result. **No model runner is implemented or
launched.** No annotation/media/model files were downloaded or decoded. Seventeen
public upstream source files were fetched at the immutable commit below, with
their exact Git-blob and SHA256 digests checked as data. The MIT license is
retained in `upstream/LICENSE`. The new contract tests are source only and have
not been run locally.

The source revision is
`THUNLP-MT/StreamingBench@89299232c4cc1cc3721951173c5f107b48cf6877`.
`source-pins.json` records all 17 source identities. The dataset revision
`48872fa707124474ce4c5172ddc58efb8bc88058` is a **recorded reference**, not a
claim that the measured local CSV bytes have been authenticated against it.

## What is present, and what the counts actually mean

The anonymous inventory-v2 measures the following default CSV population:

| CSV family | Questions | Resolved video keys |
| --- | ---: | ---: |
| Real-Time Visual Understanding | 2,500 | 500 |
| Omni-Source Understanding | 1,000 | 200 |
| Contextual Understanding | 500 | 100 |
| Sequential Question Answering | 250 | 50 |
| Proactive Output, default | 250 | 50 |
| **Default total** | **4,500** | **900** |

All 900 default source keys are present without ambiguity in the central
directories of **21 ZIP files**, totaling 202,547,769,721 compressed bytes and
203,068,361,258 advertised uncompressed video bytes. These are directory and
size facts: payload CRCs, media hashes, duration, PTS, decoding, audio streams
and synchronization have not been checked. The old development assets stage
250 source videos and evaluate 250 questions; that is neither all 500 real-task
videos nor all 2,500 real-task questions.

`Proactive_Output_50.csv` is a separate alternative, with 50 unresolved source
identifiers in this inventory. It is **not** added to the default 4,500 and is
not assumed to be an equivalent replacement or a known subset of the default
250. Its source mapping needs a separate qualification decision.

None of the canonical `questions_{real,omni,sqa,proactive}.json` files were found
locally. The pinned `preprocess.sh` only moves videos and rewrites existing
JSON paths; it does not generate those missing annotations. Stage the exact
canonical files privately on A100, authenticate their revision, and reconcile
question identities, task counts and video mappings with the five CSV families
before running anything. In particular, the routing of five CSV families into
four evaluator JSON names must be verified rather than guessed.

The paper's original v1 text reports contextual 800 and consequently 4,300
questions from its category arithmetic. Current local default CSVs contain
contextual+SQA+PO 1,000 and sum to 4,500, consistent with the pinned README's
headline. Preserve the measured edition and default PO250; do not delete 200
questions to imitate a different reported edition. This mismatch is a revision
qualification issue, not a reason to fabricate or silently omit rows.

Measured CSV hashes and the inventory identity are in `coverage-spec.json`.
The anonymous source inventory is
`../../../reports/native-path-20261201/public_asset_inventory_20261201.json`.

## Proposed first adapter and observation settings

The first concrete target is the **complete Real-Time Visual Understanding
category: 2,500 questions, video-only, 60-second context**. This is a full
category result under a declared setting, not an overall 4,500-question result.
An independent full-prefix setting can follow with the same frozen checkpoint,
prompts, decoding and frame budget.

The [pinned README](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/README.md)
calls the preceding 60 seconds “Main,” whereas the
[pinned shell script](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/scripts/eval.sh)
sets `CONTEXT_TIME=-1`, meaning the whole prefix. The source API therefore
requires an explicit `main60` or `full`; there is no inherited ambiguous
default. Their source windows are `[max(0,q-60),q)` and `[0,q)` respectively.
Reset the LM/recurrent/cache state for every bounded window. Do not carry
information from before a 60-second window or from another source.

The pinned clip helper uses integer start/end, libx264 video and AAC audio.
Qualification must establish actual output PTS and exclusive end behavior;
direct source-frame decoding is not automatically pixel-identical to these
re-encoded clips. Bind clip policy and source-to-clip time offsets, and never
sample a source frame beyond the current query. Retain timestamps and frame
counts in observation proofs.

The TRACE-VL model wrapper still needs to be written. It should implement the
upstream `Model.Run(file, inp) -> raw string` interface with its exact prompt,
fresh native cached generation, checkpoint/provider authentication, and no
internal extra MC instruction. A declared cap of 128 distinct actual frames is
a possible TRACE-VL budget, **not a universal upstream sampling rule**. The
pinned MiniCPM-V wrapper uses its own 1-fps/max64 policy. Freeze one policy per
model comparison and qualify short windows: the current native factory needs
four actual frames, so an earlier query with fewer frames must be held or
receive an explicitly admitted shorter interface. Do not repeat frames, shift
queries or drop rows to obtain full coverage.

Raw deterministic greedy decoding is appropriate for the first baseline.
Freeze MC and proactive free-answer token/EOS limits separately after
engineering-only adequacy checks. MC option-logit argmax, forced answer letters,
response trimming or regex extraction cannot replace the upstream raw response.
No checkpoint or hyperparameter may be chosen from the future official scores.

## SQA: previous gold is permitted, current/future gold is not

The [pinned SQA evaluator](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/benchmark/StreamingBenchSQA.py)
adds each previous question, timestamp, options and **official previous gold
letter** to text context. This is its defined task input; it is not a
predicted-answer conversation. Current and future gold answers must not be
included in the prompt, visual selection, calibration context or model state.

Its resume `continue` skips rebuilding this context for already completed
questions. The new adapter reconstructs prior-gold text from canonical order on
every request, so a resumed request receives exactly the same permitted context
as an uninterrupted request. It never substitutes saved model predictions.
SQA outer-video grouping and subset/question order are retained. A source
change or future timestamp in the purported prior history fails qualification;
the adapter does not repair it by sorting or adding future context.

`PublicQuestion` and `Request` have no answer field. `sqa_request` reads a
private answer only for an entry strictly before the current locator, and
returns before touching the current answer. This design still requires an
actual native prompt/cache smoke before model use.

## PO: default polling task, not unconstrained proactive generation

The [pinned PO loop](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/benchmark/StreamingBenchProactive.py)
polls each integer second from `start+1` through `ground_truth_time+4`, inclusive.
Every call sees a clip from that question's **fixed start to the current poll**;
this evaluator ignores `context_time`. Applying an additional 60-second crop
would change this task.

The target-output string is explicitly supplied in the yes/no condition by the
official task. This is an intentional task input. Its target timestamp is used
only by the controller's finite horizon and the scorer, and must never be sent
to the model. The first case-insensitive substring `yes` triggers a second,
free-answer call on the same clip, after which polling stops. Preserve the
upstream raw dialog-history structure; do not replace this condition with a
stricter yes/no parser under the same protocol name.

The [pinned scorer](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/count.py)
uses the final assistant history entry: time success is within inclusive
`+/-2` seconds; joint answer success also requires the case-sensitive target
string to occur in that final output. Report time accuracy and joint
time-plus-answer accuracy separately. The source primitives reproduce this
formula; a real runner must additionally qualify poll progression, stopping,
clip availability and full default250 coverage. The GT+4 controller horizon and
provided target condition must accompany any capability claim.

## Modalities and reporting boundaries

The 2,500 real-category rows are the verified visual-category target. There is
no certified “3,500 purely visual questions” count here. Task names alone do
not prove that audio is unnecessary for contextual/SQA examples; the
[paper's taxonomy and construction discussion](https://arxiv.org/html/2411.03628v1)
make audio relevant beyond the real category. The native model currently has
no audio fusion adapter. Zero separate audio files in the inventory says
nothing about embedded audio, which remains unprobed.

The upstream includes video-only model baselines even on omni tasks. A complete
4,500-question **video-only** evaluation is therefore a possible declared model
setting after all task/media gates, and must explicitly disclose omitted audio.
It would not establish audio-video integration. A native audio-video setting
would require synchronized audio input and separate engineering admission; ASR
text would also be a separately named input policy. Neither is silently added
to this video-model pilot.

The optional `StreamingOpenStreamText` path instead has chunk/session and audio
instruction interfaces. It is a different execution protocol. The initial
offline-plus-text adapter does not implement it or prove persistent streaming.
Its resume/session behavior also needs explicit state reconstruction.

For MC, the official counter compares the **first raw character** with the
gold letter. Empty real/omni strings can cause its unguarded indexing to raise;
SQA omits missing/empty responses. `mc_scoring_gate` therefore requires all
expected rows and nonempty raw strings before a full-count official-compatible
invocation. Empty/failure counts remain visible; a separately named all-row
failure-inclusive companion must not be confused with the upstream denominator.

Do not invent a global weighted or task-macro formula across MC and proactive
metrics. `count.py` supplies per-task/category counters but does not establish a
single cross-track overall aggregation. Pin the published reporting rule and
annotation variant before claiming an official overall. Partial visual scores
and current 250-question development results keep their exact scope labels.

## Source bundle and remaining gates

- `protocol_adapter.py`: stdlib-only source authentication, literal/limited
  f-string prompt construction, immutable input requests, explicit windows,
  SQA resume reconstruction, PO timing/trigger/scoring and coverage gates.
- `test_protocol_adapter.py`: ten standalone CPU contracts for those seams,
  including current/future-gold invariance and source tampering. Unexecuted.
- `source-pins.json` and `upstream/`: exact reviewed code snapshot and license.
- `protocol.json` / `coverage-spec.json`: machine-readable decisions, counts,
  measured hashes, modality limits and unresolved prerequisites.

If useful, the root operator can later run the source-only CPU suite on A100,
outside all frozen training code:

```bash
cd /path/to/this/streaming
python -m unittest test_protocol_adapter.py
```

Before any full model scoring: authenticate/stage canonical annotations and
reconcile the default4,500 population; verify ZIP payloads and qualify all900
media; audit training overlap; implement/admit the native generation/media
wrapper and short/PO behavior; freeze checkpoints, modalities, frame/decoding
budgets, windows and aggregation; then require complete raw-output coverage
and cross-check the pinned scorer independently. This preparation executes
none of those pending media/model steps and does not certify official readiness.
