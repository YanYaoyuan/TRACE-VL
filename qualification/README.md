This is a conditional source package, with no deployment or experiment launch.
Use it only after the current six native evaluations and independent outcome
audit support the curriculum check. It adds no reader/compressor parameters.

`capped_native_samples.py` inherits the exact existing `CappedEvaluationSamples`
decoder, count rule, four capping audit fields, locks and atomic publication.
Actual frames stay within the original observation and query. The new outer
cache namespace binds policy, helper/decoder source, qualified TRAIN media index
and the four unchanged visual producers. R/F share the namespace. Legacy cache
names are never used for publication.

`train.py.patch` is an UNAPPLIED proposal against the SHA in `patch_identity.json`.
Apply it only to a new isolated release copy. It adds the explicit observation
policy/media-index flags, authenticates strict Plain128-to-capped migration,
records the external helper binding in run identity, and chooses the capped
sample class. The existing native factory, LoRA-only audit, answer/EOS CE,
optimizer and global shuffled QA schedule remain the same.

`qualify.py` is CPU-only and read-only except an optional new aggregate receipt.
It selects exactly 2048 questions from each existing family by the existing
source round-robin function, then checks fresh SHA/stat continuity, full PTS,
original causal bounds, min4/cap128, grid fit and known public-dev source/byte
overlap. It holds the selected cohort on a failure; it never replaces or drops
rows. It does not decode RGB or claim native/visual parity before a real flow.
The original corpus is not scanned for new sources or downloaded again.

Future read-only CPU invocation, after review, using the frozen source tree:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$NEW_SOURCE/src:$PACKAGE_DIR" \
/data/yyy/TRACE-VL/.venv/bin/python -B "$PACKAGE_DIR/qualify.py" \
  --manifest /data/yyy/tracevl-data/core-scale40k-54e161a/manifest.jsonl \
  --parent-probes /data/yyy/tracevl-runs/t1-mainline-20261130-001/qualification-probes.json \
  --external-data /nas-data/vlm/yyy/tracevl-data/core-transfer-v1-f1c19a7 \
  --aggregate-out "$REVIEW_DIR/qualification-aggregate.json"
```

`materialize_private.py` is a separate, unexecuted future step. It reruns the
same checks, requires the A100 host and a new `/data/yyy` directory, and writes
the raw selected manifest, media index and common schedule there only. Export
only its aggregate qualification. The read-only qualifier never writes these
private assets. Source-level tests are in `test_capped_native_samples.py`; no
test, lint or model execution has occurred on the authoring PC.

For the later R/F CLI, the new flags are:

```text
--native-observation-policy native-uniform-causal-cap128-min4-v1
--training-media-index NEW_PRIVATE_ROOT/train-media-index.json
--allow-native-observation-migration --native-prefix recent|all
--steps 64 --recent-dense-steps 2 --mode grid --pool-grid 4 4
```

Both arms must use the same selected manifest, original common Plain128 LoRA,
fresh optimizer, seed17, four ranks, microbatch1, accumulation4, rank8/dropout0,
LR2e-5 and fixed256 updates. Use the full selected manifest for a future two-
update engineering flow, then start each final arm fresh from Plain128 in its
own new output directory. This preserves the one-pass 4096-presentation order.
No current model checkpoint, frozen result, cache namespace or code is changed.
