# Finite39GiB paired r32 execution

Source package: `research_proposals/protected_state_r32_20261207`.
Stage: `/data/yyy/tracevl-protected-state-r32-20261207-004`.
Output: `/data/yyy/tracevl-runs/protected-state-r32-20261207-004`.

## Frozen choices

- Four A100s, rank32/alpha64 on existing LM attention/GDN projections plus MLP
  gate/up/down;60,948,480 LoRA parameters plus245,856 matched gate parameters.
- Original grid256 parent, explicit function-preserving rank8→32 migration;
  fresh optimizer and zero protected/capacity gates. This is not a continuation
  of the stopped Capacity checkpoint.
- Reuse the complete16,384 train/512 source-disjoint dev rows and media indexes
  under the stopped run's `data/`; receipt SHA
  `4c93ca5bef6c21454e140090a7d182174e9118638f7c6f4637489a260af0d806`.
  No archive scan, data selection, media preparation or new dev split occurs.
- Global16, microbatch4/accumulation1 if both arms pass; measured-OOM-only fallback
  to common microbatch2/accumulation2. Same QA IDs/order, seed17, single unique pass,
  1,024 updates, LR2e-5, gateLR2e-4, cosine schedule, save every64 updates.
-39GiB per-rank allocator cap, no unrelated process termination. New frozen cache
  max64GiB, filesystem reserve40GiB, formal start requires40GiB free. Legacy numeric feature reuse is explicitly disabled. Current-runtime features
  are computed lazily under the bounded cache and shared by both arms; old files
  remain untouched. The cap is not an instruction to pad work
  merely to consume memory.

## Automatic finite sequence

1. CPU operator7 + batched-native6 + rank-migration2 + loader/cache6 contracts.
2. Frozen-data binding; common batch4 two-update four-rank Capacity/Protected
   admission. Check migration and native zero/B1 exactness, actual right-padding,
   per-row targets/MRoPE, same-shape independent-row logits/CE, permutation isolation,
   exact zero-gate versus native batched output,
   positive gradients/updates including new rank directions and MLP. Repeat batch
   parity after training makes the gates nonzero. Hash-check complete checkpoints.
3. If batch4 fails only because of CUDA OOM, repeat both arms at batch2 in a fresh
   engineering root. Any correctness error holds instead of weakening a threshold.
4. Freeze `private/protocol.frozen.json` and `engineering/admission.json`; start
   SwanLab sidecar, then Capacity1,024 updates followed by Protected1,024 updates.
5. Verify matched final schedules and checkpoints; use the operator-aware final
   loader for TRAIN smoke and complete3,035-decision OVO evaluation per arm.
   Score only after both populations finish. OVO remains development-exposed.

## Root operator bootstrap

Use the owner's configured `ssh -n bgy2`; no omniTerm and no stdin forwarding.
Fetch the exact committed source, extract this committed `controller.py` to a new
bootstrap file, and run it with `--commit FULL40CHARHASH`. The controller verifies
its own committed bytes, stages every bundle member by SHA, binds the dedicated
paths and detaches one owned worker. Reusing an existing successful launch returns
its receipt; partial launches require inspection rather than a duplicate job.

The bootstrap prints `PROTECTED_STATE_LAUNCH`. Status is `OUT/status.json`; bounded
private logs are under `OUT/private/logs`. Engineering roots are
`OUT/engineering/microbatch4` or `microbatch2`, each with `train/{arm}`. Formal
metrics are `OUT/train/{arm}/metrics.jsonl`. SwanLab URLs and committed update
counts are under `OUT/monitoring/swanlab/{arm}/state.json`.

The worker owns only the process groups it starts. TERM/INT stops its owned
children and monitoring; it does not stop other users' jobs. Existing outputs
are immutable when used as proof, and saved checkpoints support resume with the
same source/data/recipe. No long training or remote test has run on the authoring
PC; source AST/JSON/hash checks do not count as A100 validation.

After both formal arms finish and the paired audit is saved, only the exact owned
new `OUT/train-features` is retired. Both trainer locks must be exclusively held;
symlinks/path escapes are rejected and deleted byte/file counts are recorded.
The fresh shared `OUT/official-features` cache is used for final OVO, with80GiB
free required before its first arm and20GiB before the second cached arm.
Legacy numeric feature caches are not reused in training or final evaluation.

The batch contract preserves the B/L matrix shape in each independent-row replay.
Cross-shape BF16 batch-versus-unpadded-B1 gaps are retained as descriptive diagnostics,
not attributed to the new operator. The same-shape logit/CE limits remain0.25/0.025;
initial zero-gate custom/native batch outputs must be exactly equal. A finite FP32
probe reduced the original BF16 gaps0.328125/0.0625167 to9.63e-5/4.77e-6.
