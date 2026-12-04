# Complete local OVO evaluation — 4 December 2026

All three fixed model populations and the pinned raw-response scorer completed
normally at **16:02:31 China time**. Each model produced all 3,035 retained
decisions: **9,105 raw answers**, with no missing task or null response. Idle
GPUs after this timestamp indicate completion, not an early stop.

The original 86 raw answers survived the decode-deadline recovery byte-for-byte.
Independent A100 audit reconstructed every raw answer/run binding, validated
generation metadata and replayed the unchanged scorer exactly. No partial
quality was read before complete scoring.

## Main result

All three subjects observe the same qualified encoded prefixes using native
full-history inference, at most 128 frames and pixels 65536, official prompts
and raw full-vocabulary greedy generation capped at 8 tokens. These are local
full-population results under the pinned official formula, not an official
submission or an assertion of author-identical media bytes.

| Model / full readout | Backward | Realtime | Forward | Overall |
|---|---:|---:|---:|---:|
| Full-trained / full-read |48.00|62.09|48.12|52.74|
| Grid-trained / full-read |49.88|61.98|48.37|53.41|
| Original4B / full-read |51.34|61.77|45.15|52.75|

Percentages use the exact pinned raw scorer. Overall is the equal mean of
three category scores, and each category is the equal mean of its task scores.
It is neither question-weighted accuracy over 3,035 decisions nor an equal mean
of all 12 task percentages. The released population contains 1,468 MC decisions
and 1,567 FAR polls from 172 FAR parents, with 1,640 parent questions overall.
All polls remain in their task denominators.

Full training has **no observed overall advantage** over the matched
grid-trained/full-read control or original4B. Both trained subjects improve
forward scores while reducing backward tracing. The complete result is a task
trade-off, not a general improvement or a new memory/architecture result.

## Paired exploratory intervals

Paired percentile bootstrap: 4,000 draws, seed 23, 642 exact-source-byte clusters
from 644 source records; no empty-task resamples were rejected. The estimator
preserves all task and category means. These unadjusted intervals are
exploratory; development was reused and broader common-origin/training overlap
has not been certified.

| Contrast | Overall delta, pp | Source-cluster95% interval |
|---|---:|---:|
| Full minus grid, both full read |−0.674|[−1.435,+0.026]|
| Full minus original4B, both full read |−0.017|[−1.341,+1.310]|
| Grid minus original4B, both full read |+0.658|[−0.748,+2.047]|

Full minus original improves forward macro by +2.969pp[+1.353,+4.666], while
backward macro changes by −3.341pp[−6.177,−0.588]. Full minus grid changes
backward by −1.883pp[−3.681,−0.230]. Individual category intervals are
exploratory and unadjusted; these are not equivalence/noninferiority tests.

Both trained subjects stop with EOS on all 3,035 decisions. Original4B has 83
truncated responses under the same predeclared raw 8 budget. These responses
remain scored unchanged; this diagnostic does not authorize altering the
primary score or selectively changing one subject's generation budget.

## Execution and integrity

The full ordinary input preparation completed at 10:39:58 and composition of
3,033 ordinary plus 2 held-policy inputs completed at 10:56:55. The original
strict source holds remain unchanged; all 3,035 encoded descriptors qualified.
The decoder timeout recovery extended only 180 to 1800 seconds at two source-
authenticated calls. Frames, pixels, model/data source bytes, prompts,
generation, cache keys and scorer stayed unchanged.

After recovery the full subject finished at 15:22:02, grid/full at 15:42:48 and
original/full at 16:02:25; scoring completed at 16:02:31. Recovery resume to full
completion took about **4h16m52s**, faster than the provisional 12–18h estimate
based on the first 32 cold-cache questions. Cache evidence is exact: full/full
wrote 3,035 feature entries; the two later subjects each hit all 3,035 entries.

Source identities remain separate from report commits:

- CPU input source: `a5ac4322fcb08c0253f6f8c4db295a17a03adb9a`.
- Frozen full pipeline/runtime: `deb1a5086d2d42c868cd6b900394985161c591d8`.
- Deadline resource adapter: `7351cd09124238d1c04805aff161b012f0291a1c`.
- Pipeline completion SHA: `dc53acc0536c96c59e8f9fb820cf1f10cb33ff6e23a5d106e44104644879beb7`.
- Complete score SHA: `dab472b70e436a1a987aca1878cbf628fb494ae6324c05fd2d69e2bbfc65f44b`.
- Independent audit SHA: `c73ac23cf51772633caabbc06cc0eb064515e95751153869df922afd0bdf6abe`.
- Paired-bootstrap SHA: `c59cc4ce00fe885256cb38d1c10bf94058b9695e5c1e0681ca997b1c47775fed`.

See [independent score and raw-answer audit](a100-final-audit.json),
[paired intervals](paired-bootstrap.json) and [actual completion](completion-status.json).
Raw questions, source IDs, clips, answers and checkpoints remain on A100.

## What this does and does not resolve

This completes the three-model full-readout comparison. It does not validate
the development-set full-versus-grid inference gain on public OVO: all three
current subjects use full readout. The smallest next control is the existing
grid checkpoint with grid readout on the same complete population. Its
comparison with saved grid/full would hold model weights fixed and needs no
training. A supplemental protocol and fresh TRAIN input-interface admission
must precede that run; no such follow-up was launched in this completion audit.

The NExT development gain remains a development finding. No new architecture,
continuous carried-state memory, overall public improvement, training purity,
official leaderboard submission or venue-level paper claim is established.
