# Final-only independent CPU audit

Prepared before final quality results for release `9413fbae7eb67a9a76ba33e20e33fa84f5b4d1323c20db6a490f28d854e84d28`.
The queued path uses Python, NumPy and the local `tokenizers` package. It never imports Torch, loads a model, uses a GPU, changes a checkpoint or reruns training/evaluation. Authoring-PC verification is AST/JSON inspection only; root must run the supplied CPU contracts on A100 before queuing.

Stage the five operational files together: `audit_contract.json`, `independent_final_audit.py`, `build_anonymous_bundle.py`, `wait_and_audit.py`, and this README. Stage `test_independent_audit.py` for CPU qualification. `source_manifest.json` records their hashes. The unused `tensor_zip.py` is an unqualified optional prototype and is neither imported nor required by the queued audit.

Example launch, using the existing reference environment (root performs this operation):

```bash
CUDA_VISIBLE_DEVICES='' USE_HUB_KERNELS=NO /data/yyy/TRACE-VL/.venv/bin/python -B /data/yyy/tracevl-audit-tools/native-calibration-20261201-001/wait_and_audit.py --root /data/yyy/tracevl-runs/native-calibration-20261201-001 --out-dir /data/yyy/tracevl-runs/native-calibration-20261201-001/delivery/independent-final-audit-001
```

The waiter reads only completion metadata until the controller has completed all three fixed-final checkpoints and all eight populations, with `final_report.json` matching the controller's hash. The auditor rechecks those gates before reading quality. The sidecar holds rather than changing the frozen analysis if any source, data, population, checkpoint, provider or numeric comparison fails. Existing output files are never overwritten; a failed or interrupted audit needs review and a new output directory. A completed sidecar is idempotent.

Private A100 checks independently reconstruct strict formatting, option-normalized FP64 gold NLL from saved raw FP32 option logits, full cohort counts, observation/query/interval/mask provenance and the question-weighted source-cluster bootstrap (4,000 draws, seed 23). Saved Float32 NLL is checked within `1e-6`; the estimator and reported confidence intervals use reconstructed FP64 NLL. The primary decision requires both conserved-minus-control NLL CI upper bounds below zero. Audit success means agreement with the frozen analysis, and can accompany a failed scientific progression gate.

Checkpoint files are hashed against complete markers, and repeated evaluator receipts authenticate exact loaded LoRA/calibration digests. The default audit does not independently deserialize tensors, reconstruct full-vocabulary logits or rerun vision/model inference. Context slot hashes are cross-arm matched; actual query token, time interval and active-query mask hashes are reconstructed independently. These limits remain explicit in the receipt.

The public archive is an explicit allowlist. It contains final aggregate reports, redacted protocol, audit source/contract/receipt and ordinal source-cluster sufficient statistics. It excludes raw question IDs, text, raw token IDs/logits, media maps, source labels and the private row/source-rank map. Public sufficient statistics support the same bootstrap replay; they are not a public raw-logit re-audit. Keep `PRIVATE-row-source-ranks.json`, private logs, unit records and model assets on A100.

Archival checks after completion:

- Preserve the immutable release/protocol hashes, common F256 receipt and all three checkpoint-256 complete markers/files; do not choose another checkpoint.
- Keep all eight run identities, atomic units and raw consolidated predictions privately; verify complete populations 1,744 NExTQA and 674 OVO for each subject.
- Preserve balanced-data qualification, manifest/media/schedule hashes, four Torch-provider proof, engineering admissions, flows and per-rank native parity receipts.
- Verify the independent audit, controller primary result and archive SHA agree. Report NLL, strict/choice/format and available OVO task macros together; continuation/curriculum gains over initial F are separate from architecture comparisons.
- Retain the private raw audit alongside the anonymous numerical derivative. No official-benchmark, continuous-LM-memory, multi-seed or automatic-scale claim follows from this bounded reused-development pilot.
