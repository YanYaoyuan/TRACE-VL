# TRACE-VL protected-state paired QA scale-up

This source bundle scales the existing native protected-prefix readout and its
matched capacity control to **16,384 unique qualified TRAIN QA /1,024 optimizer
updates per arm**. Both begin from the same grid256 LoRA checkpoint with fresh
optimizers and exact-zero gates. The model, operator, sampled-frame policy,
visual compression and parameter budgets stay fixed. The normal/abnormal/danger
alert head is not part of this experiment.

In native GDN layers24–26, E preserves the recurrent matrix at the last visual
prefix token. Q starts at zero at the question boundary and uses the same native
projections, convolution and recurrent update features. The original recurrence
S continues. The protected arm reads E plus question scratch Q through a dynamic
per-value-head residual gate, after native gated RMS normalization and before
out_proj. The equal-parameter control gates the native readout instead. Both
train245,856 gate parameters with6,193,152 LM-LoRA parameters on answer/EOS cross
entropy. E remains connected to QA gradients. Each question owns a fresh cache.

No extra visual tokens are introduced. Both arms use at most128 sampled frames,
grid4×4 historical tokens and the last two visual blocks dense; four A100 ranks,
microbatch1, accumulation4 and global16. LM LoRA uses2e-5 and gates2e-4 with the
same1,024-update cosine schedule and seed17. The protected branch does add E/Q
state and compute, which must be measured separately. This is a within-question
memory readout experiment; persistent streaming and novelty remain unproven.

A bounded data preparer builds the expanded manifest and media index from
explicit qualified sources, reserves source-disjoint development data, checks
unique IDs and emits complete.json. The controller then freezes actual receipt
and data SHA256s before any model update. Unknown runtime data hashes are never
invented in source. The initial20,480 target was explicitly reduced to16,384 (8,192 per family)
after availability checks: the temporal pool has9,997 candidates and cannot
support10,240 per family plus source-disjoint development examples. The
controller does not silently repeat records or lower this frozen target.

The exact-source seven CPU operator contracts and unchanged native
parity/checkpoint-roundtrip proof are reused from the completed prior A100
experiment. Six new CPU scale/loader/cache contracts run once on A100. The changed manifest/cache loader still receives two real four-rank
updates in **each** arm. Formal runs start again from the common parent; their
engineering checkpoints are never used as initialization. Completed checkpoints
permit recovery. Both final1,024-update checkpoints are evaluated on all3,035
OVO decisions, using the frozen official inputs, prompts and raw greedy policy.
No partial OVO score selects a checkpoint. Final paired source-cluster intervals,
perception/history categories, actual visual tokens, latency and memory are
reported together. These OVO inputs have informed development and remain an
exploratory public evaluation.

MemJev already trains visual recurrent memory and isolates question forks. This
bundle tests the narrower E/Q residual readout and scaling behavior; it does not
claim to invent protected memory or QA training. See the model release for the
architecture contract and [the execution protocol](orchestration/README.md).

Only source/AST/JSON/hash checks are performed on the authoring machine. All
actual tensor contracts, feature preparation, optimization and evaluation run
on A100. Unrelated jobs remain untouched, idleness is not required, and each
rank retains the13GiB PyTorch allocator cap.

The new feature-cache namespace is bounded to96GiB with40GiB filesystem
reserve. The legacy cache is read-only and is never evicted. Formal training
requires80GiB free before each arm. An already launched exact owned data
preparer is verified and awaited rather than launched a second time.
