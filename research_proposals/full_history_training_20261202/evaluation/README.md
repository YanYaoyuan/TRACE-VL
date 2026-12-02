# Paired trained native-history evaluation

Source-only A100 handoff. No tests, package imports, project code, model or remote
commands ran on the authoring PC. Root must run the eight stdlib contracts on
A100 before the new evaluator's actual TRAIN engineering admission.

Three prospectively fixed configurations run on both complete cohorts:
`grid_grid` (grid-trained, grid-read), `grid_full` (grid-trained, full-read), and
`full_full` (full-trained, full-read). Only these pairs are admitted. New NExT
600 QA / 300 sources is reused diagnostic development that identified the
compression hypothesis. OVO674 is reused development, with its original
qualified metadata and exact frozen per-question observations. Neither is an
untouched official benchmark result.

The evaluator loads the actual new training release and checkpoint tensors,
constructs the declared training geometry directly with `make_native_qa`, then
validates the saved initialization descriptor and exact LM-LoRA parameter copy.
No ordered-F factory, parameter alias, inactive adapter or renamed checkpoint is
used. The `grid_full` read explicitly changes only inference geometry on the
same loaded LM, verifies unchanged parameter digest and records the migration.
Full-native means every dense native visual token; the legacy helper whose
`full` label actually validates pooled 4x4 history is deliberately not used.

All paths/pins come from orchestration `protocol.json`: `source_root` is the
new `model/` directory, `model_release_sha256` is the raw release-file SHA,
`checkpoints` pins both final256 models, and `smoke_checkpoints` pins both real
DDP CP2 engineering models. Evaluation dataset entries contain frozen manifest,
media-index paths/hashes; nextqa also contains its binding path/hash. OVO's
`reference_root` defaults to the recorded T2 run and authenticates all674
observation records. Frozen vision features are shared across configurations
under a new arm-free producer; predictions/checkpoint identities are separate.

```bash
# A100 CPU only, from evaluation/; no Torch or project imports in these tests.
CUDA_VISIBLE_DEVICES='' /data/yyy/TRACE-VL/.venv/bin/python -B -m unittest -q test_contract

# Before full training, run for each of grid_grid/grid_full/full_full against
# the corresponding authenticated CP2 TRAIN-only model; never development QA.
PYTHONPATH=STAGE/model/src CUDA_VISIBLE_DEVICES=0 \
  /data/yyy/TRACE-VL/.venv/bin/python -B evaluate.py \
  --protocol STAGE/orchestration/protocol.json --arm grid --read-mode full \
  --dataset nextqa --checkpoint ENGINEERING/grid/checkpoint-000002 \
  --smoke --shards 1 --shard 0 --device cuda:0 \
  --binding TRAIN-FIXTURE/binding.json --manifest TRAIN-FIXTURE/train.jsonl \
  --media-index TRAIN-FIXTURE/media-index.json --out ROOT/smoke/grid_full \
  --feature-cache ROOT/smoke-features
```

CP2 is accepted only with `--smoke` and a one-row `TRAIN-engineering-only`
binding; configured training total remains256. Each smoke writes a bound
`smoke-ok.json` only after teacher-forced all-vocabulary/EOS and cached-generation
parity on both actual training/read geometry, plus exact checkpoint copying.
These receipts contain no aggregate quality result. Normal evaluation requires
final256; changing paths cannot make CP2 eligible for development.

Quality CLI uses the same flags without smoke/fixture overrides:
`--dataset nextqa|ovo --arm grid|full --read-mode grid|full --checkpoint ...
--shards 4 --shard 0..3 --out ROOT/eval/DATASET/CONFIGURATION
--feature-cache ROOT/eval-features --protocol ... --device cuda:0`.
Each process owns one GPU and one shard. Both cohorts use the same capped
128 actual-frame observation rule; OVO short warmups retain 4..128 frames with
no repeats or row drops, while the qualified NExT cohort reaches128 throughout.
Generation receives a whitelist of prompt/media fields and dummy answer zero;
raw full-vocabulary greedy8 completes before labels are consulted for NLL.

`contract.complete_populations(root, protocol_path)` verifies all six identities,
fixed IDs and exact unit-file sets without reading scores. Only afterwards may
`finalize.py --protocol ... --root ROOT --out ROOT/final-report.json` read scores
and report source-cluster paired CIs (4,000 draws, seed23). The primary comparison
is `full_full - grid_full` on NExT: adaptation with matched inference geometry.
`full_full - grid_grid` is the accepted unequal-cost pipeline comparison;
`grid_full - grid_grid` isolates the already-known inference readout effect.
OVO overall, all task scores, and real-time task macro/question-weighted
retention are co-reported with separate paired intervals. The RT task macro
resamples source clusters jointly across fixed tasks; undefined replicates
missing a task are redrawn and the count is reported. Costs include actual tokens, frame counts, LM time,
memory and separate complete training logs. No hardcoded two-point gate,
automatic scaling decision, new-module claim or confirmatory untouched-test
claim is emitted. All intervals are exploratory descriptive estimates.
