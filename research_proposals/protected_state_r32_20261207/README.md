# Matched r32 + MLP video-QA training

This run replaces the stopped rank8/13GiB configuration with an explicitly migrated
rank32/alpha64 LM adapter, additional MLP adapters and a39GiB per-rank PyTorch
allocator ceiling. Capacity and Protected use the same61,194,336 trainable
parameters, common grid256 parent function, unique16,384-QA curriculum and1,024
updates. The original stopped run and its checkpoints remain untouched.

The native LM now processes a real batch of2 or4 independent, right-padded video
QA sequences. Each sample has its own visual boundary and protectedE/Q state.
Global batch remains16 over four A100s. The input budget remains cap128 frames,
history grid4, recent2 dense; the frozen visual producer is unchanged. Canonical feature tensors are computed
lazily in the current runtime and shared by both arms; legacy numeric feature
files are not reused after a direct cached-versus-fresh mismatch. The larger memory ceiling is not reported as measured usage.

The finite controller runs21 CPU contracts, then two actual four-rank QA updates
for each arm with microbatch4. It checks migration, native-zero parity, actual
same-shape batch/permutation isolation before AND after nonzero gate updates,
exact zero-gate/custom native batch parity, finite loss,
new-rank/MLP/gate gradients and parameter updates, checkpoint hashes and identical
QA order. Only a measured CUDA OOM permits retrying both arms with microbatch2.
Correctness failures stop for repair. The successful common recipe is frozen
before automatic long training. No intermediate OVO score chooses the recipe.

SwanLab scalar backfill/tail starts before formal training and follows both arms
in project `trace-vl-core`, group `protected-state-r32-16K-20261207`. It records
actual adapter/gate counts, loss, learning rates, new-rank/MLP gradients and updates,
throughput, allocator peaks, cache counts and numeric live GPU samples.

See [the execution protocol](orchestration/README.md). Source-only authoring checks
have been performed; actual CPU/GPU validation runs only on the A100 host.

After both formal checkpoints and the paired training audit complete, the controller
retires only this new run's ephemeral `train-features` directory, with exclusive
trainer locks, exact-path/no-symlink checks and a byte/count receipt. Raw data, old
caches and checkpoints are retained. Both OVO arms then share a fresh canonical
`official-features` cache; its key uses the frozen vision producer/observation,
not the trained LM checkpoint.

Independent-row validation retains the same batch and padded length, avoiding
conflating native BF16 kernel-shape rounding with cross-sample state access.
Unpadded-B1 numerical gaps remain in the receipts as descriptive diagnostics;
zero-gate custom/native batch equality and the same-shape numerical bounds are hard gates.
