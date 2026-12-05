# QA-trained protected-prefix recurrent readout

This is one bounded core-model prototype, implemented for joint QA training;
its efficacy and novelty are unestablished. It preserves the current grid256
parent, original sampled128max/grid4/recent2dense visual interface and native
convolution/recurrence. It changes a readout inside native GDN layers24–26
before full-attention layer27, a prospective fixed heuristic.

Let E be the native recurrent matrix at the last visual-prefix token, and Q
be a separate zero-initialized matrix updated by the question/answer using the
same native query/key/value, decay and write features. The original native
recurrence S continues unchanged. The protected branch reads Q plus a normalized
query read of E; E is not decayed or overwritten by question tokens and remains
differentiable during QA training. Native convolution state is shared.

The candidate uses a dynamic gate alpha=tanh(Linear(hidden)) per value head:
`N(native) + alpha * (N(Q + qE) - N(native))`. The equal-parameter capacity
control uses `N(native) + alpha * N(native)`. Both gates act only after the
visual boundary, AFTER the same native gated RMS normalization and BEFORE the
output projection. Zero gate weights/bias preserve native initialization.
The control therefore has a real functional intervention rather than a
rescaling canceled by normalization. Both arms add245,856 parameters and train
them together with6,193,152 LM-LoRA parameters using answer/EOS cross entropy.

No visual tokens are added. Parameter/frame/token budgets match; extra E/Q
matrices and candidate computations do not, and must be measured separately.
Caches are fresh per question; inference E/Q belong only to that cache, and
teacher-forced states are local differentiable tensors. This is not a claim
of persistent streaming memory.

The frozen pilot is capacity versus protected, common grid256 initialization,
prepared4096 TRAIN presentations, global16,256updates, LoRAlr2e-5 andgatelr2e-4.
Other GPU jobs remain untouched; each rank has a13GiB PyTorch allocator cap.
Real TRAIN admission and DDP CP2 precede formal training. Final candidate/control
checkpoints then use the existing complete OVO inputs with a new operator-aware
loader, unchanged prompts/scorer and measured resource costs.

MemJev already trains visual GDN memory with QA gradients and isolates question
forks. The hypothesis here is the narrower within-question E/Q residual read,
not invention of protected memory or QA training. Compare primary descriptions:
[MemJev](https://arxiv.org/html/2611.35688v1),
[IA-DeltaNet](https://arxiv.org/html/2611.34985v1),
[RecurrentVLM](https://arxiv.org/html/2611.25210v1), and
[Who Asks, Who Answers](https://arxiv.org/html/2611.01909v1).
Layer placement is not asserted to be a verified localization from those papers.

Source authoring is AST/JSON/hash inspection only. Actual tensor contracts run
on A100; model effectiveness requires completed paired QA training/evaluation.
See orchestration/protocol.json and orchestration/README.md for exact execution.
