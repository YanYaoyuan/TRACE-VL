# Frozen-F input-budget stress — lineage-scoped revision 2 December 2026

This is an inference-only diagnostic of one frozen F checkpoint, not another
trained architecture candidate. The unchanged c255 model implementation and
6,193,152 exact loaded LM LoRA parameters are reused. No new module, optimizer,
vision gradient, continuous LM state or trainable parameter is introduced.

| Arm | Maximum actual frames | Historical visual values |
|---|---:|---|
| A128_grid4 | 128 | 4×4 means per historical two-frame block; last two blocks dense |
| B128_full | 128 | Every native token in every block |
| C256_grid4 | 256 | 4×4 means per historical two-frame block; last two blocks dense |
| D256_full | 256 | Every native token in every block |

Native full history avoids an invalid fixed grid8 on rectangular merged grids.
All four arms must reach their complete frame cap on every selected question;
no arm-specific row dropping, repeated source frames or fallback grid is allowed.
Pixels remain 65,536 per frame and timestamps use the previously declared
native index/FPS approximation, with actual PTS used for causal eligibility.
Within each cap, full/grid share exact frames, frozen dense features and native
coordinates. Their actual emitted token count differs and is measured.

The temporal samples are ordinary independent uniform frame-index selections.
The 128/256 sets are not nested, and their last four recent frames can change.
The temporal factor therefore measures overall sampling-budget sensitivity, not
an isolated historical-coverage effect. F was trained with grid4 and cap128:
other inputs change its inference distribution. A null or negative sensitivity
result cannot rule out an information bottleneck or justify killing an entire
architecture family. A positive result is usable-headroom evidence, not proof
of a new method. Four source-paired contrasts and the predeclared factorial
interaction are descriptive; no architecture-promotion rule is applied.

## Autonomous command

Stage this complete directory separately from the immutable c255 source tree.
The active A100 environment must retain its original Torch/HF backend. Root can
start the controller detached and keep all detailed output A100-private:

```bash
/data/yyy/TRACE-VL/.venv/bin/python -B controller.py \
  --root /data/yyy/tracevl-runs/f-bottleneck-20261202-002 \
  --binding /data/yyy/tracevl-f-bottleneck-data-20261202-002/binding.json \
  --manifest /data/yyy/tracevl-f-bottleneck-data-20261202-002/development.jsonl \
  --media-index /data/yyy/tracevl-f-bottleneck-data-20261202-002/media-index.json
```

These new data paths are CLI arguments, not assumptions about existing files.
They must match the separately versioned dataset preparer's actual output.
The controller runs eight CPU contracts before any model, prepares a deterministic
single TRAIN fixture from the pinned existing balanced curriculum, and runs all
four geometry admissions concurrently, one per free A100. Its source-based TRAIN
fixture qualification checks metadata, source hash and endpoint eligibility;
actual selected RGB decode and model admission happen in the GPU smoke. The
fixture's original question, endpoint and observation are unchanged. Each arm
must actually process its full cap; standard A additionally matches unchanged
ordered-F prefix embeddings/M-RoPE and raw-eight-token/all-vocabulary generation.
All arms check native teacher/cache parity. Engineering timing/memory includes
these extra checks and is not a quality-runtime benchmark.

After smoke, all model processes exit and GPU allocations are released. The
controller waits up to six hours for the documented-lineage-disjoint cohort's final binding. Dataset
preparation can run simultaneously on CPUs. Then it executes four complete
populations, each across four deterministic GPU shards, and only afterwards
computes paired scores. Existing complete question units resume under exact
run bindings; no partial quality summaries are printed. `--smoke-only` stops
after the TRAIN admission without evaluating development questions.

`controller-status.json`, `CPU-contracts.json` and `all-four-smoke-ok.json`
are anonymous execution metadata. Detailed worker logs, per-question outputs
and train fixture remain private. `final-report.json` contains anonymous full
results, source-cluster intervals, actual observation/token budgets, cache-hit
counts, time and memory. Cold/shared-cache timing is disclosed; it is not an
energy or hardware-throughput claim. Only owned subprocess groups may be stopped
on timeout; unrelated GPU workloads are never killed.

## Data contract

The cohort is selected before quality from at least 300 source groups disjoint
from the current F checkpoint's documented training lineage and documented
mainline development. This is a diagnostic development cohort; a project-wide
archival exposure audit remains incomplete. It is not certified untouched by
every historical project experiment and must not be described as an independent
final test. The original broader-scope package and its completed TRAIN admission
proofs remain archived. This revision reruns actual TRAIN admission under its
new metadata contract; model code, checkpoint and inference geometry are unchanged.
Each selected row must have at least 256 distinct causal source frames and fit
grid4 at the fixed pixel policy. The existing normalized MC manifest format and
`{"videos": {absolute_path: {metadata, sha256, bytes, mtime_ns}}}` index are reused.
The bound JSON requires:

```json
{
  "purpose": "documented-lineage-disjoint-development",
  "split": "val",
  "questions": 600,
  "source_clusters": 300,
  "manifest_sha256": "actual file hash",
  "media_index_sha256": "actual file hash",
  "independent_from_current_F_training_and_documented_development": true,
  "project_wide_exposure_audit_complete": false,
  "project_unknown_legacy_archive_audit_pending": true,
  "qualification_receipt_path": "/absolute/private/qualification.json",
  "qualification_receipt_sha256": "actual file hash"
}
```

The qualification receipt must attest `complete`, `passed`,
`no_selected_row_dropped`, `minimum_actual_frames >= 256`,
`documented_training_source_overlap == 0`,
`documented_development_source_overlap == 0`,
`documented_training_exact_byte_overlap == 0` and
`documented_development_exact_byte_overlap == 0`. It must explicitly state
`exposure_scope = "documented-current-F-lineage-plus-documented-mainline-development-v1"`
and `project_wide_exposure_audit_complete = false`, with
`project_unknown_legacy_archive_audit_pending = true`. The old broad independence
flag is rejected. Names/hashes and the precise exposure registry are owned by
the CPU preparer and frozen before model scoring. An asset
or overlap failure holds the cohort; model failures never choose replacements.

No project tests, lint, models or imports were run on the authoring PC. Only
source/AST/JSON inspection occurred there. A100 execution and effect evidence
must be recorded separately; none is claimed by this authored package.
