# Exact canonical feature prewarming for frozen r32 OVO evaluation

`prewarm_r32_official.py` is an external resource phase. It authenticates the
original stage004 package, admitted protocol, both1024-update checkpoints and
existing TRAIN admission receipts. It changes no source/protocol/checkpoint,
frame selection, pixels, timestamps, prompt or official QA record.

Each process runs the original decoder on8CPU threads (maximum16), queues at
most twice the worker count in decoded RGB buffers, then invokes the original
sampler and vision producer on oneGPU. The per-runtime decode facade delivers
those exact decoded arrays. The existing feature-cache identity is reproduced
and checked; files are published atomically without replacing existing entries.
Conflicting concurrent entries cause failure. Decisions are scanned backwards
within their original fixed official shard, and cached/completed decisions skip.
No old feature namespace is reused.

Run a TRAIN-only decode/features/prefix/MRoPE parity smoke first, then the full
resource phase. The same resource root and arguments can be reused after the
smoke. Every process requires at least20GiB free GPU memory before model load.
The default process cap is18GiB;39GiB is available for an exclusive prewarm phase.
When four processes are launched with `CUDA_VISIBLE_DEVICES=I`, each uses
`--gpu cuda:0 --shards4 --shardI --workers8` (arguments are space-separated below).

```bash
python -B scripts/prewarm_r32_official.py \
  --stage /data/yyy/tracevl-protected-state-r32-20261207-004 \
  --run-root /data/yyy/tracevl-runs/protected-state-r32-20261207-004 \
  --gpu cuda:0 --workers 8 --shards 4 --shard 0 \
  --memory-cap-gib 39 --smoke-only
# After reviewing the smoke receipt, repeat without --smoke-only.
```

Default pins are commit`edefa6fec54b8387e021b9aab1ef5db2734f3b5b` and package
manifest SHA256`947f2e3cc1f863363ec48f29ad7054d3ec293e3683081cb52a36ca09cd53069a`.
The stage-binding and all package members must agree. A different stage requires
explicit pin arguments and must still satisfy all original authentication.

Receipts are written to
`OUT/resources/exact-prewarm-20261208-001/shard-I/`:

- `identity.json`: script/package/protocol/checkpoint/data/resource provenance.
- `TRAIN-smoke-ok.json`: exact original-vs-prefetched pixels, PTS, resolved row,
  audit, native inputs, features, prefix embeddings and MRoPE; cold/write and
  warm/hit parity; no benchmark questions or scores.
- `complete.json`: completion, receipt hashes, counts, wall time, sum of CPU
  decode times, processed RGB bytes and encoding/publication time. A supervisor
  should require `complete`, `passed`, `all_fixed_shard_decisions_scanned` true
  and `limited_run` false, plus matching identity and smoke receipt hashes.

`--limit N` is a bounded engineering run; use a separate `--resource-root` from a
full run. `--smoke-only` produces no full completion receipt. Existing verified
full completion receipts skip model load on rerun. Partial runs can resume using
the same identity and already published canonical cache; failures are separately
recorded. The final cost ledger counts work in that invocation, so preserve
failure receipts and parent-supervisor attempts when reporting total resources.

For matched warm QA timing, finish this resource phase before restarting the
unchanged official evaluator. Record prewarm compute/time separately and include
it in total system cost; warm inference latency alone excludes this work. Do not
run prewarming concurrently with latency measurements. CPU/GPU/RAM cost records
are external; existing per-question preparation/timing records remain untouched.
