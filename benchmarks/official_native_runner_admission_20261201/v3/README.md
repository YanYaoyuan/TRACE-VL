# Real-GPU engineering admission of the existing thin runner — v3 baseline only

This finite gate exercises the actual frozen video model through the prepared native adapter. It uses one technically qualified TRAIN prefix and four fixed synthetic prompts. It compares direct executed factories with cold and warm thin-wrapper calls for final `none` checkpoint only. It does not grade answers, read reference answers, train a model, or run any public benchmark population.

The completed three-arm study and independent raw audit must match before launch. All four physical A100 devices must have no compute process and at least 30 GiB free, both before media work and immediately before importing the GPU runtime. Only GPU 0 is visible. Models load sequentially; no process is stopped.

`producer.py` independently creates and qualifies the media descriptor. It authenticates the TRAIN manifest, picks at most eight predetermined TRAIN videos, probes measured source PTS, produces a prefix of at most eight seconds, probes every derived frame, verifies exact normalized source/clip PTS equality, fully decodes the clip, and checks measured video duration and frame count. Technical failures advance only through that fixed candidate list. Source paths, IDs, PTS details, command output and all raw model responses stay private on A100.

`admit.py` authenticates the existing runner's 175-file frozen runtime and exact copied model parameters. Its independent route calls the executed decoder, processor, vision encoder and native factory directly. It compares prompt/input packing, actual frame PTS and indices, dense visual features, packed prefix embeddings, M-RoPE, the complete first-token logit vector, raw output token IDs, response, EOS and stop metadata. It checks fresh disposable LM caches, A/B/A isolation and physical shared frozen-feature reuse within the single baseline subject; cross-subject reuse is not admitted. All comparisons require exact equality; there is no quality score.

## Operator sequence on A100

Stage this directory intact at a fresh private path. Keep the versioned `thinrunner-v2` package alongside this v3 directory. Before GPU admission, run the thirteen producer/admission source tests and the versioned thin runner’s thirteen mock/context tests on A100 CPU only. No tests, media work or models were run on the authoring PC.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -m unittest discover -s /path/to/this-directory -p 'test_*.py' -v
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -m unittest discover -s /data/yyy/tracevl-official-runner-admission-v3-20261201-001/thinrunner-v2 -p 'test_*.py' -v
```

Use the admitted active Torch environment from the completed calibration run, with Hub kernels disabled before Python starts. The program refuses an occupied GPU, an existing output directory, or changed prior artifacts. It has an internal 30-minute alarm; the producer has an eight-minute total budget and 120-second individual subprocess budgets. An external `timeout --signal=TERM --kill-after=15s 31m` is recommended around this invocation to bound a stuck native call.

```bash
CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=NO CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 \
  /path/to/admitted-active-environment/bin/python -B /path/to/this-directory/admit.py \
  --out /data/yyy/tracevl-official-runner-admission-v3-20261201-001/output
```

The default paths resolve the existing frozen runtime, final `none` CP256, common F256, local base model and pinned OVO prompt constants. Do not change those paths or tolerances to work around a hold. Diagnose a failure with its private A100 logs first. Failure output is sanitized and has no quality summary.

Only `receipt.json`, `execution-stage-public.json` and `failure-public.json` are eligible for export. A pass admits these exact runner/checkpoint/qualified-fixture engineering combinations. `official_ready` remains `false`: one synthetic TRAIN fixture does not establish official clip extraction, official sampling, the complete protocol, a quality score, short prefixes, audio, or production throughput. The existing cache's native check intentionally re-encodes vision on warm reads.

## Versioned baseline-only scope

Versions 1 and 2 remain intact. Thin runner v2 skips calibration-context construction only for the uncalibrated baseline (`mode == "none"`), which has no question-mask consumer. Its architecture proof records null calibration context. All calibrated branches retain mandatory context construction and fail closed; no calibrated checkpoint is admitted by this v3 gate. No question-token boundary workaround or calibration repair is included.

This version uses only the final none CP256 checkpoint, fifteen generations, and the unchanged four synthetic prompt cases. Actual PTS, native packing, first full-vocabulary logits, raw generation, cold/warm feature parity and fresh-cache A/B/A checks remain mandatory. A separate feature-cache namespace is checked cold then warm within the baseline. The receipt explicitly declines cross-subject cache admission. Wrapper sources are hash-pinned in runner-source-pins.json, separately from the unchanged 175-file executed model source pins.

Bounded execution stages and sanitized failures from v2 remain: public failures contain at most 24 basename/function/line stack frames; full error messages and traceback remain only in PRIVATE-failure.json on A100. Root remains the sole A100 operator.
