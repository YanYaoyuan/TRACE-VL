# Frozen paired20k QA controller

The controller stages this source bundle from one exact Git commit and starts
one finite detached queue at dedicated new paths. Both arms start from the
pinned grid256 parent, train on the same16,384 unique qualified QA and use the
same seed17 actual record order. Four ranks use microbatch1 and accumulation4
(global16),1,024 updates, LoRA2e-5, gate2e-4, gradient checkpointing and a13GiB
allocator cap. Vision is frozen. CUBLAS_WORKSPACE_CONFIG=:4096:8 is inherited
before Python/CUDA initializes. No idle guard or unrelated-job stopping is used.

The original20,480 target was explicitly reduced to16,384 (8,192 per family)
after the temporal pool count9,997 made balanced20,480 plus held-out dev
infeasible. The scale20k directory remains a family identifier.

The authored protocol binds the data preparation source/configuration. Actual
manifest hashes do not exist at authoring time. After successful CPU-only
preparation, the queue reads complete.json, checks the16,384 target, unique IDs,
source split proof and native frame policy, and writes one immutable
private/protocol.frozen.json containing all train/dev/receipt SHA256s. Models
and final evaluation use that exact runtime protocol. A pre-existing completed
data receipt is validated, never replaced. A smaller dataset requires explicit
revision before staging; there is no automatic fallback or duplicate padding.

The finite sequence is:

1. Reuse the completed A100 seven-test receipt only when its pinned log and all
   five tested source files match exactly; otherwise run the seven CPU tests.
   Run the six new scale/loader/cache CPU contracts once, with CUDA hidden.
2. Prepare expanded unique QA and source-disjoint dev data, freeze actual file
   hashes, and reuse the old native parity/roundtrip receipt only when all
   relevant math/native/checkpoint source bytes still match. This reuse covers
   operator invariants, not the changed data loader or model effectiveness.
3. Run two real four-rank updates per arm on the new manifest. Require both
   complete checkpoints, four-rank native parity, the same full schedule and
   actual QA order, finite updates and the13GiB cap. These engineering
   checkpoints never initialize formal training.
4. Train capacity then protected to1,024 updates, each from the common parent
   with a fresh optimizer. Checkpoint every64 updates for recovery. Intermediate
   checkpoints do not undergo public benchmark selection.
5. Run the public-prompt TRAIN-only loader/cache-isolation smoke on both final
   checkpoints, then all3,035 official OVO decisions per arm in four shards.
6. Score only after both complete populations. Report paired4,000-draw seed23
   source-cluster intervals, overall/category/task results and actual latency,
   tokens and memory. All644 sources/642 exact-byte clusters remain included;
   the HLD native unanswerable-option census accompanies its score.

The evaluation adapter retains the original capped observation sampler,
encoded descriptors, prompt templates, greedy8 policy and dense visual cache.
It loads the new checkpoints through the operator-aware factory, with one
backbone. Source, data receipt, final update and checkpoint bytes are bound into
run identities. The development-exposed OVO evaluation remains exploratory;
there is no early public-score gate, automatic architecture selection or alarm
head training.

Before each GPU phase, available memory is checked. Before each formal arm,
80GiB filesystem free space is required. The new feature-cache namespace is
bounded to96GiB with40GiB filesystem reserve; legacy cache entries remain
read-only and are never evicted. An external owned data-launch receipt is
accepted only with exact preparer/config hashes, command/output paths and live
PID ownership/start identity; the queue waits with bounded heartbeats and does
not duplicate preparation or stop that process. Child processes use
owned private process groups and logs, finite timeouts and30-second non-quality
heartbeats. A held phase does not stop another user's process. Completed bound
receipts/checkpoints are reused; duplicate launches are refused.

After committing all frozen source files and the final bundle manifest:

```bash
cd /data/yyy/TRACE-VL
export TRACE_REV=EXACT_40_HEX_COMMIT
export TRACE_BOOTSTRAP="/data/yyy/protected-state-scale20k-bootstrap-${TRACE_REV}.py"
git show "$TRACE_REV:research_proposals/protected_state_scale20k_20261207/orchestration/controller.py" > "$TRACE_BOOTSTRAP"
/data/yyy/TRACE-VL/.venv/bin/python -B "$TRACE_BOOTSTRAP" --commit "$TRACE_REV"
```

Stage: /data/yyy/tracevl-protected-state-scale20k-20261207-001.
Output: /data/yyy/tracevl-runs/protected-state-scale20k-20261207-001.

The live status.json reports phase and child PIDs. Data receipts live in data/;
the frozen runtime protocol in private/; final checkpoints in
train/{capacity,protected}/checkpoint-001024; engineering evidence in
engineering/; full predictions in official/{capacity,protected}; and the final
paired report in official-report.json. Raw QA/media/predictions remain private
on A100. Actual throughput and completion estimates come from the new run,
not an assumed linear extrapolation from a smaller manifest.
