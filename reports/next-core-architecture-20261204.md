# Architecture decision from the fixed-weight history triad

4 December 2026. The goal remains a trained video-understanding model and a
paper supported by public QA results. No new core operator or checkpoint is
selected before the following bounded experiment.

Use the **same grid256 weights and original sampled frames** for full history,
grid4 compressed history with the last two blocks dense, and recent-only dense
readout of those last two blocks. Recent means four frames selected from the
existing observation, not a newly sampled1fps window. All3035 decisions remain.
Keep prompts, raw greedy generation, scorer, dense cache, pixel budget and
backend environment fixed. Re-run full readout with the same warm-request
instrumentation as the other arms; preserve the earlier outputs.

Report all three paired differences with source-video intervals. Keep all644
source records and group exact duplicate source bytes into642 clusters.
Separate backward, realtime and forward task results, while labelling these as
task-category proxies rather than verified question-level evidence dependency.
Report actual visual and prefix tokens plus warm-request latency, including
median and tail behavior. This measures a history-read intervention with the
same acquired feature cache, not the cost of a new four-frame acquisition
pipeline.

The private per-question table must expose answers, correctness, acquired and
consumed frame times, token counts and latency for all three arms. Include
both directions of answer flips. Preserve original temporal annotations with
provenance; unsupported evidence locations stay unknown. A changed answer does
not by itself identify a causal lost frame, and a native annotation timestamp
is not automatically a certified original-source-to-encoded-frame mapping.

## Decision

1. **Full beats both compressed and recent.** Inspect whether full-correct,
   compressed-wrong cases lose localized details in older frames, including
   reverse-direction cases as controls. Only if that mechanism is supported,
   pilot a persistent cheap summary plus selective high-resolution evidence
   readback. Challenge existing compression under the same total token budget,
   including summary, retrieval and readback overhead. Report extra computation
   separately and train any added operator with QA loss.
2. **Full and compressed are practically close; both beat recent.** History is
   useful and the current compression may suffice. Quantify resource savings
   at matched quality before adding complexity. A confidence interval crossing
   zero alone is not equivalence; use the frozen exploratory practical margin
   and report unresolved cases honestly.
3. **The three arms cannot be distinguished.** First give annotated evidence
   directly on a clearly old-evidence-dependent subset, with validated frame
   locations and privileged-oracle labelling. If even that intervention gives
   no useful improvement, pause this memory architecture route on the current
   evidence. Do not spend the next training budget on a deeper Transformer.

This public OVO population has informed development decisions. The comparison
and intervals are exploratory, not an untouched confirmation of a new method.
A selected model will still need a separate frozen public transfer evaluation
and a defensible novelty comparison. No next-core training is scheduled by
this document.
