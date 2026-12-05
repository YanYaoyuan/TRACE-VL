# Paired protected-state native-core continuation

This controller stages only the new source bundle from one exact Git commit.
It runs the required engineering admissions, two matched training arms and the
operator-aware official OVO adapter. The existing Ray jobs share the four
A100s and remain untouched. Idle GPUs are not required.

Both arms start from the exact grid256 checkpoint (`26929b…` LoRA;
`f74c0d…` completion) and use the same qualified balanced4096 TRAIN records,
media index, dense feature cache and seed17 schedule. The recipe is128 actual
sampled frames, grid4 history with the last two blocks dense, microbatch1,
accumulation4, world4, global batch16 and256 updates. Each arm has a fresh
optimizer; LM LoRA uses2e-5 and the new gates2e-4. Both use gradient
checkpointing and a13GiB per-process PyTorch allocator cap. CPU activation
offload is frozen off for this first protocol. An engineering capacity failure
holds the run; the controller never silently changes frames, accumulation,
precision, offload or the memory budget.

The three selected native GDN layers are24–26 before reader27. This is a
prospectively fixed heuristic, not an established causal localization result.
Both arms have identical zero-initialized dynamic Linear(hidden→value-head)
gates after native per-head RMSNormGated and before out_proj. They apply only
after the final vision-end token; the native visual prefix remains unchanged.
The protected arm adds an alternative read from protected prefix state E plus
question scratch Q. E remains connected to autograd; Q starts at zero at the
question boundary and cache state is private to each fresh question. The
capacity arm applies a matched gate to the native head output. Parameter count
is matched; additional E/Q memory and computation are not matched and must be
reported. MemJev already establishes visual recurrent memory and disposable
question forks; this experiment does not establish architectural novelty or
persistent streaming memory.

The external backend contract is pinned by raw SHA256 in protocol.json. It
binds the actual installed modeling, cache and checkpointing source files.
The model factory must independently obtain the fresh native runtime backend
proof and pass that proof to the new operator's checker. Passing the external
contract in place of the actual runtime proof is not admitted. The root
bundle-manifest recursively seals the new model release, operator, tests,
training/probe helpers, controller, protocol and evaluation code. Frozen old
experiment contracts are not loosened.

The finite sequence is:

1. Reuse the completed A100 CPU7 receipt only if its pinned log, source-binding
   and all five tested source files exactly match this bundle. Otherwise run
   the seven newly authored CPU torch-operator contracts with CUDA hidden.
2. A single-GPU TRAIN-only probe: two optimizer updates in each arm, exact
   zero-gate native behavior, teacher/cached internal parity and model,
   optimizer, RNG, teacher-target/EOS and raw-generation checkpoint roundtrips.
3. Two four-rank engineering updates in each arm, followed by a paired
   checkpoint/source/schedule audit. Engineering checkpoints never initialize
   formal training.
4. Capacity256 and protected256 training, sequentially across all four shared
   GPUs, each freshly initialized from the common grid256 parent.
5. A TRAIN-only public-prompt smoke for both new final checkpoints, using the
   new checkpoint-aware loader. Only then prepublish the immutable official
   run and execute four shards for each arm.
6. Score only after both complete3035-decision populations. Keep all644 source
   records/642 exact-byte clusters, report overall/category/task effects with
   paired4000-draw seed23 intervals and actual resource costs. The HLD native
   unanswerable-option census must accompany its score; correct abstention is
   not evidence of retrieving localized older detail.

The official adapter reuses the original encoded descriptors, capped
observation, prompt templates, raw greedy8 policy, scorer and dense visual
producer/cache identities. It loads the new operator checkpoints through the
new factory. It may reuse the authenticated old descriptor/sample visual seam,
but must not instantiate the old LoRA-only checkpoint constructor or allocate
a second backbone. The public OVO population has informed development;
results are exploratory and no automatic threshold selects a model or expands
training.

Before each GPU phase the controller checks available capacity, not idleness.
It requires13.5GiB free on the relevant card(s), allowing the13GiB allocator cap
plus context headroom. It never stops another process. Every child has an
owned process group, private logs, a finite phase timeout and30-second
non-quality heartbeats. CPU proofs, engineering probes and complete checkpoints
are reused only with their bindings intact; no duplicate controller launch is
created. A failed phase holds for operator review.

After committing the frozen bundle, bootstrap on A100 using a real file:

```bash
cd /data/yyy/TRACE-VL
export TRACE_REV=EXACT_40_HEX_COMMIT
export TRACE_BOOTSTRAP="/data/yyy/protected-state-bootstrap-${TRACE_REV}.py"
git show "$TRACE_REV:research_proposals/protected_state_core_20261205/orchestration/controller.py" > "$TRACE_BOOTSTRAP"
/data/yyy/TRACE-VL/.venv/bin/python -B "$TRACE_BOOTSTRAP" --commit "$TRACE_REV"
```

Default stage:
`/data/yyy/tracevl-protected-state-core-20261205-002`.
Default output:
`/data/yyy/tracevl-runs/protected-state-core-20261205-002`.

`status.json` contains the live phase and child PIDs. New checkpoints are in
`train/{capacity,protected}/checkpoint-000256`, engineering evidence in
`engineering/`, official raw outputs in `official/{capacity,protected}` and the
complete paired report in `official-report.json`. Raw QA, IDs, media and
predictions remain private on A100.

This is source-only preparation. The authors did not execute local tests,
project/model imports, media processing or remote jobs. Actual CPU admission,
GPU probes, training and evaluation are performed and recorded by the A100
operator.
