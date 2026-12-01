**Completed 1 December 2026.** All three final checkpoints and eight cohorts are complete; independent audits pass. The added-calibration primary criterion was not passed. Read [the completed result](COMPLETED_20261201.md).

The new pilot starts three matched models from the same authenticated native
F256 LoRA: continued F (`none`), unnormalized temporal bias, and conserved
historical calibration. Both added modules contain exactly 65,792 initially
zero FP32 parameters. All arms use the same qualified 4096 questions/sources,
2048 general plus 2048 temporal, the same actual-frame caps and QA order, fresh
AdamW, four ranks, global16, and fixed256 updates. LM LR is 2e-5; calibrator LR
is 50 times that rate with the same cosine schedule. No auxiliary objective.

Protocol data hashes are filled from the verified private A100 materialization.
Raw manifests, schedules, metadata maps, checkpoint tensors and question units
remain on A100. `protocol.json` is frozen before GPU admission. Only Torch is
enabled; the failed BF16 all-fast gate and optional IEEE work do not change it.

Stage the reviewed source tree at `ROOT/source`, copy this controller,
`summarize.py`, and `protocol.json` to ROOT, then generate a release.json whose
`files` binds all invoked source/tests/report scripts/protocol. Root owns this
staging and the A100 CPU checks; no authoring-PC tests/models/lint are run.

The runtime command is:

```bash
CUDA_VISIBLE_DEVICES='' USE_HUB_KERNELS=NO \
/data/yyy/TRACE-VL/.venv/bin/python -B \
  /data/yyy/tracevl-runs/native-calibration-20261201-001/controller.py \
  --root /data/yyy/tracevl-runs/native-calibration-20261201-001
```

The controller verifies immutable source, private qualification/file hashes,
common F256 receipt and inherited development assets. A100 CPU contracts and
Ruff precede actual model work. It admits both calibrators on real128-frame
TRAIN input and a labeled history-empty engineering view, checks exact reload,
runs all three real four-rank two-update flows, and performs count-only
initial-F evaluator smokes on both development populations before long runs.

GPU stages require all four A100s to have at least30GiB free and no compute
processes. Only subprocess groups started by this controller may be stopped.
Existing valid checkpoints resume through the trainer; complete checkpoints
are audited and skipped. Evaluation resumes only missing shards/question units.

All three final256 checkpoints and all eight complete inference populations
must exist before any accuracy/NLL report. The evaluator independently enforces
this global guard. The final summary revalidates checkpoint files, fresh
optimizer step counts, parameter groups/movement, exact private QA order,
backend/source identities, raw prediction consistency, identical observations
and question/history-context hashes across all subjects.

Primary analysis is conserved-minus-continued-F AND conserved-minus-bias
option-normalized NLL on NExT-QA1744. Negative is better; both paired95%CI upper
bounds must be below0. Bootstrap uses4000 draws, seed23, source_group/video
clusters and question weighting. Strict/choice/format, OVO674 available BT/RT
task macros and retention versus initial_full are co-reported. No retention
margin was specified. These reused-development comparisons are exploratory,
not official benchmark scores or a continuous-memory/novelty claim.

Export only anonymous `final_report.json` and `final_results.md`. Curriculum or
continuation improvements versus initial_full are not architecture gains. No
scale-up, backend adoption or checkpoint selection happens automatically.
