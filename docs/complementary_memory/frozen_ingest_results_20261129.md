# Matched shared/frozen ingestion pilot: completed results

The matched128-new-source control and complete development evaluation finished at **2026-11-29 02:59:38 Asia/Shanghai**. **Frozen ingestion did not improve the declared300s Reservoir primary in this pilot and used substantially more model memory.** This is not an equivalence result or a causal exclusion of ingestion drift at later training stages.

## Primary and read controls

Both arms trained on the same128 new sources /635 native endpoint QAs, with identical64-source initialization and Adam64 moments, source/QA order, four-source synchronous batch,32 updates, learning rate and40-step retention budget. Both finish at Adam96. Evaluation includes all77 frozen development sources /385 queries per arm, four controls and five delays. Frozen evaluation uses its actual fixed-ingestion/adapted-query architecture and staged native parity.

|300s read policy|Shared correct|Frozen correct|Shared NLL|Frozen NLL|
|---|---:|---:|---:|---:|
|Reservoir17|55/77 (71.43%)|55/77 (71.43%)|0.678257|0.678929|
|Window40|51/77 (66.23%)|50/77 (64.94%)|0.772124|0.772638|
|Recent replay8|47/77 (61.04%)|48/77 (62.34%)|0.906342|0.908587|
|Text-only|44/77 (57.14%)|46/77 (59.74%)|0.968838|0.969089|

The fixed primary is option-normalized NLL, frozen minus shared: **+0.000671**,95% exact-byte-cluster CI **[-0.003459,+0.005215]** over73 byte clusters. Lower is better. There are zero paired correctness gains or losses at300s Reservoir; the same55 questions are correct. The resulting empirical accuracy bootstrap interval collapses to zero, which must not be presented as proof of population equivalence. Text-adjusted Reservoir NLL difference is +0.000420 [-0.005312,+0.006368]. Other controls/delays and accuracy are exploratory; one- or two-question secondary changes do not establish a memory benefit.

|Reservoir delay|Shared correct|Frozen correct|Frozen gains / losses|
|---|---:|---:|---:|
|0s|59/77|59/77|0 /0|
|15s|59/77|59/77|0 /0|
|60s|56/77|56/77|0 /0|
|180s|58/77|57/77|0 /1|
|300s|55/77|55/77|0 /0|

## Cost and integrity

|Observed cost|Shared|Frozen ingestion|
|---|---:|---:|
|Training worker time, including first-update phase|55m23s|57m04s|
|Peak allocated training memory/rank|10.57GiB|19.14GiB|
|Peak allocated evaluation memory/worker|9.04GiB|17.66GiB|

Training memory increases by8.57GiB, approximately81%. These are observed costs of this implementation, not a general efficiency benchmark. Both first updates were bit-identical, then the final query adapters diverged:

- Shared: `ca77ae8e6df12d3919f4587b23e00293ecf3d81d8c732c93f4937b2e5a5fd10d`.
- Frozen query: `2085823298f481644133e85619f7b3a7b24e960e42c54434a7f5e6b08a34a091`.
- Immutable ingestion adapter: `d60a97dee0a669ae3887da530a581510aef09b24901e11fe2b4d71c48bd0fef4`.

Both128-source training runs completed; all four evaluation workers exited0 without retries. Evaluation took **2h23m08s** and all four GPUs are now released. Independent CPU verification imported no project scorer, checked both training schedules, all optimizer/RNG states and serialized adapter tensors, all154 source receipts /770 question records /3080 score vectors,924 prediction receipt hashes, immutable ingestion identity and13 dual-code hashes. All230 arm/difference/95%/97.5% interval checks reproduced with **zero numeric difference**.

Training runtime: `29cd6af91896174c3ee81fe076ead0aeaf35746f`; evaluation runtime: `3388f632bf9e1c63b8aa8a616498a1b8242b8ccd`. Training root: `/data/yyy/tracevl-runs/frozen-ingest-29cd6af-003`; evaluation root: `/data/yyy/tracevl-runs/frozen-ingest-pair-eval-3388f63-001`. Evaluation input ID: `31692535f1a81fb32dc36646a0398331a1dc76c5ad3746d67d480d1eb427c665`. Raw report SHA256: `1c3b110ac14185345f459e77c00409b55a59bc3abe19a25df4ca300574dcef19`.

## Scope and decision

This pilot **does not recreate the original large-run failure condition**: at180s its shared arm is58/77, matching the64-source pilot's aggregate score, while the original1024-new-source shared continuation was53/77. Therefore the null result at128 new sources cannot settle whether ingestion drift contributes to that later-stage regression. Matched data/order/initialization and correct two-stage scoring make this a valid small-scale comparison; they do not make its training regime identical to the original failing regime.

Retain both checkpoints and this diagnostic record. Do not promote frozen ingestion as a quality upgrade or automatically enlarge the double-model implementation from this outcome. If revisiting the causal hypothesis, reproduce the failing training regime and define the control before interpreting its outputs. No further training is scheduled. Native endpoint supervision remains weak mixed QA; old-evidence necessity, unseen/official evaluation and multiple-seed robustness remain unproven. No raw question/option text is published.

[All arms and intervals](results/frozen_ingest_development_20261129.json) · [Independent verification](results/frozen_ingest_verification_20261129.json) · [Predeclared control](frozen_ingest_control.md)
