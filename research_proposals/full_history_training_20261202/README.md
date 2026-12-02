# Paired full-history training — 2 December 2026

Train a native dense-history reader and a continued grid4 F control from the
same latest F checkpoint. The frozen-checkpoint diagnostic found usable detail
lost by grid4 compression: at 128 frames, native dense history improved NExT
development accuracy by 3.667 pp [1.500, 6.000] and gold-option NLL by −0.09955
[−0.14327, −0.05716]. The user accepts the additional token and compute cost.
This package tests whether training at the full-history interface adds value.
No additional compression module is introduced.

**Status: source prepared for A100 admission; no new training or quality result
is claimed here.** All project imports, contracts, model probes and training run
on A100. Authoring-PC checks are limited to source, AST, JSON and hashes.

## Fixed training pair

| Setting | Both arms |
|---|---|
| Common parent | Latest ordered-continuation F, checkpoint000256; LoRA SHA `d5992f31936c5c8e9b05c52578f5439f048736a9664991b6fb35fd8a53b20878` |
| Training | 4 A100 ranks; microbatch1; accumulation4; global batch16; 256 updates |
| Curriculum | Replayed admitted balanced4,096 QA: 2,048 general +2,048 temporal, one complete pass |
| Initialization | Identical common LoRA; fresh AdamW state; seed17; exact same global shuffled QA schedule |
| Trainable parameters | LM LoRA rank8/alpha16/dropout0 only; 6,193,152 parameters; vision frozen |
| Objective and LR | Mean per-question answer-token CE including EOS; LR2e−5 with existing cosine-to0.1 schedule; weight decay0 |
| Observations | Native uniform causal cap128/min4; at most64 two-frame blocks; 65,536 pixels/frame; original native positions |
| Outputs | Checkpoint every32 updates and fixed final256; no best-step selection |

`full` retains all native historical tokens (`mode=full`, recent-dense0).
`grid` continues the F layout (`mode=grid`, pool4×4, two recent dense blocks).
Both consume the same actual frames and share only authenticated frozen dense
vision features. No LM state or gradient-bearing feature is cached. Prefix
token counts, training time, throughput and GPU memory remain separate costs.

The existing admitted curriculum and media index are reused directly:

- `/data/yyy/tracevl-runs/native-calibration-20261201-001/train.jsonl`,
  SHA `242ac96bf380d9bbae31ce450691c3226012fc97da07be0ea27f687a84922fa4`.
- `/data/yyy/tracevl-runs/native-calibration-20261201-001/train-media-index.json`,
  SHA `82ca359beadc901f6fa9510a9ec03a9e3bb98e78bb8841ccb64b6f05aa9c1eef`.

This is another pass over documented training sources, not a newly collected
4,096-source dataset. No new data-preparation queue is needed for this pair.

## Admission and finite queue

The new model release narrowly authorizes this latest F checkpoint to enter
the two declared geometries. It leaves historical source releases and generic
checkpoint migration guards unchanged. Exact source/checkpoint/data hashes are
bound by the [protocol](orchestration/protocol.json) and bundle manifest.

The controller runs this sequence on A100:

1. CPU model/evaluation/queue contracts and static F/E9 checks pass before the
   detached controller is launched.
2. A single-GPU existing TRAIN fixture admits both layouts: native teacher and
   cached generation parity, exact parent copy, two real answer-CE updates with
   finite LoRA gradients/movement, and exact parameter/optimizer/RNG/all-vocabulary
   checkpoint roundtrip. This reads no development question.
3. Both real four-rank engineering runs stop after2 updates while retaining the
   actual256-update LR/data schedule, in separate engineering outputs. A CPU
   auditor verifies initialization, complete schedule, actual per-rank QA order,
   four native-parity receipts, finite serialized parameters/optimizer, four RNG
   states and checkpoint hashes.
4. TRAIN-only evaluator smokes load both CP2 files and exercise all three read
   configurations before full training.
5. **Train full256 first, then grid256**, serially using all four cards. Audit
   the complete pair again. Existing matching checkpoints resume or are byte-
   verified; failed/changed bindings hold rather than overwrite old outputs.
6. Complete all six fixed evaluation populations below, then run one final
   paired report. No partial quality, checkpoint ranking, automatic additional
   training or automatic frame expansion is scheduled.

GPU batches require four free A100s; unrelated processes are never stopped.
The CPU-only official-OVO clip-production work runs separately. Every owned
child has a deadline, private log and separate process group; only those owned
groups may be terminated on failure or timeout.

## Evaluation fixed before training

Each configuration answers the complete frozen NExT600 development population
and complete reused OVO674 diagnostic, for **six populations /3,822 answers**:

| Configuration | Training layout | Evaluation read layout | Purpose |
|---|---|---|---|
| `full_full` | Native dense | Native dense | Trained full-history candidate |
| `grid_full` | Grid4 | Native dense | Same inference budget, continued-grid weights |
| `grid_grid` | Grid4 | Grid4 | Complete continued F pipeline |

The primary NExT comparison is `full_full − grid_full` gold-option NLL, with
strict accuracy co-reported: it tests adaptation from the training interface at
the same full-history inference budget. `full_full − grid_grid` reports the
overall pipeline difference with its additional tokens and compute;
`grid_full − grid_grid` exposes the inference-layout effect. No `full_grid`
population or extra training arm is added. Raw gold-free greedy8 outputs and
option-normalized NLL are both retained.

NExT600 retains the exact admitted300-source manifest and media binding from
the completed input-budget diagnostic. It is now exploratory development data.
Disjointness covers the documented current-F training lineage, documented
mainline development and discovered local run manifests. The project-wide
legacy NAS audit is incomplete; foundation-pretraining and perceptual duplicate
purity are not certified. OVO674 is an older repeatedly used diagnostic, not
the full official OVO protocol. Realtime question-weighted and equal-task-macro
paired intervals are reported separately. Macro replicates missing a fixed task
are redrawn, with redraw counts and the conditional scope disclosed.
Source-cluster paired intervals use4,000 draws,
seed23 and question weighting. One paired training seed cannot establish
across-seed robustness or a publishable architecture gain.

## Operator entrypoint and timing

The stage installer reads only the requested exact Git commit from the
authorized research checkout, verifies each staged source hash, runs the bound
CPU checks, and starts one detached controller. Run on A100 with the existing
environment after the exact commit is available locally:

```bash
/data/yyy/TRACE-VL/.venv/bin/python -B /path/to/stage_a100.py --commit EXACT_40_CHARACTER_COMMIT
```

`--CPU-only` stages and checks without launching GPU work. A matching running
controller is reported rather than duplicated. Defaults are:

- Stage: `/data/yyy/tracevl-full-history-training-20261202-001`.
- Quality: `/data/yyy/tracevl-runs/full-history-training-20261202-001`.
- Engineering: `/data/yyy/tracevl-runs/full-history-training-engineering-20261202-001`.

The previous four-card warm-cache F run took3,144 seconds summed over256
updates (median11.74 seconds/update). Full-history inference in the completed
diagnostic used1.77× the LM generation time and2.72× the prefix tokens at128
frames; those ratios are not measured training slowdowns. A planning range is
approximately **3–4 hours including admission, both training arms and six
evaluations**, to be replaced by the actual first full-training update timings.
No speedup is inferred from unequal feature-cache warmness.

`controller-status.json` reports phase/configuration without partial scores.
The final report appears only after all six complete populations pass their
binding and coverage checks. Raw QA, source IDs, predictions, checkpoints and
detailed logs remain on A100.
