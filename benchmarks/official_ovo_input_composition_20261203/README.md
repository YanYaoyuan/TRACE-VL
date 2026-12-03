# Immutable complete OVO input composition

Source-only A100 handoff. No tests, package/project/model imports, media access,
remote commands or commits ran on the authoring PC. Seven stdlib contracts are
authored for root to run on A100 with `CUDA_VISIBLE_DEVICES='' python -B -m
unittest -q test_compose` before actual composition.

```bash
CUDA_VISIBLE_DEVICES='' /data/yyy/TRACE-VL/.venv/bin/python -B compose.py \
  --runtime-dir /data/yyy/tracevl-official-full-history-admission-20261203-001/benchmarks/official_full_history_runner_20261203 \
  --protocol /data/yyy/tracevl-runs/official-full-history-admission-control-20261203-001/runtime-config.json \
  --ordinary-root /nas-data/vlm/yyy/tracevl-official-inputs/ovo-moviepy-20261203-001 \
  --held-root /data/yyy/tracevl-runs/official-ovo-held-moviepy-inputs-20261202-001 \
  --out /data/yyy/tracevl-runs/official-ovo-input-composition-20261203-001
```

Only `--out` is required; other shown paths are defaults. Optional
`--cpu-control`, `--census`, `--adapter-dir`, and `--annotation` default to the
actual recorded CPU controller, original644-source census and pinned protocol
preparation assets. Outputs must be separate from all producer/runtime/census
inputs. Private output permissions are700; no raw source IDs, questions or
paths are printed or included in the anonymous export.

The complete ordinary producer must first report3033 qualified decisions and
the two unchanged original holds. The compositor authenticates its actual
status receipt pointer/hash, content-addressed receipt, private production
binding, and complete3035-status snapshot. It requires the exact new producer
and clock identities. The separate held run is bound to raw receipt SHA
`438731ee1f77d8a6dc74e85c2d55863bbab2a430b87aa2a417c172b6482846bd`;
its two qualified decisions must exactly complement the ordinary3033.
The old source holds remain history, never rewritten or waived.

All3035 expanded decision IDs and original annotation/ceil times come from
the pinned OVO adapter/annotation. Its constructor authenticates upstream
prompt/chunker/scorer blobs. The original source snapshot remains SHA-pinned.
The compositor computes each exact private job-directory digest from its
decision/source/stat/SHA/destination/runtime/tool binding; there is no recursive
NAS search. It requires byte-equivalent sealed clip receipts if more than one
interrupted attempt exists. Snapshot byte/frame/duration totals must match
each actual receipt.

The frozen runtime manifest and already admitted external protocol are pinned
to their recorded hashes. Its unchanged `descriptor.seal_descriptor` and
`load_descriptor` validate the actual published clip bytes, integer-PTS probe,
full-decode framemd5 output/error/command and registered clock admission.
No clip, source byte, timestamp, old receipt or runtime source is modified.
The descriptor maintains annotation, ceil, reader endpoint and encoded clock
separately, with no affine original-source mapping assumption.

Descriptors are immutable and resumable under `OUT/private/descriptors/`.
Existing descriptors are revalidated against their exact job/work/clock;
an interrupted validated temporary descriptor can be completed without
rendering again. A lock prevents concurrent composers. A changed source,
protocol or receipt cannot silently resume under the same binding.

Only after every original decision verifies does the compositor publish
`OUT/inputs.private.json`, with the frozen runner's exact schema:
`official-ovo-encoded-input-manifest-v1`, `complete: true`, pinned annotation
SHA,3035 `{decision_id,path,sha256}` entries and the required digest ID.
It also writes `OUT/export/composition-receipt.json` with anonymous counts and
hashes, plus private unit provenance. `OUT/status.json` reports composing,
complete or held. Any error retains all original inputs and existing output;
full errors stay private. No incomplete manifest, quality score, source
selection, model execution or automatic benchmark promotion is emitted.
