# Prototype Methods: protected native recurrent-state readout

**Status, 5 December 2026:** this note describes the implemented
`protected_state_core_20261205` prototype and its paired training contract.
Training completion, public QA gains and originality are not established here.
The working mechanism is a QA-specific additive read of a preserved recurrent
matrix, with a capacity-matched head-gating control.

## Native observation and backbone

Both arms use the same Qwen3.5-4B backbone, native prompt and causal sampled
observation. Each example supplies 4–128 available frames, arranged into
two-frame visual blocks. The frozen vision tower produces merged native
features. Historical blocks use fixed 4×4 pooling; the last two blocks retain
their dense features. For $K\geq2$ blocks, the number of visual tokens is

$$
  16(K-2)+\sum_{j=K-2}^{K-1}H_jW_j.
$$

The operator adds no visual tokens and changes neither the sampling policy nor
the native prompt/MRoPE packing. In the installed 32-layer backbone, it acts in
the Gated DeltaNet (GDN) mixers at **zero-based layers 24, 25 and 26**, immediately
before full-attention layer 27. This location is a prospectively fixed heuristic,
not a demonstrated causal localization of historical information. Other layers
keep their native computation.

Let $b$ denote the number of packed tokens through the final native
`vision_end` marker, after accounting for visual pooling. Tokens with indices
$t<b$ form the protected prefix; the operator changes only subsequent
question/answer computation. The prefix includes native chat, timing and visual
wrappers, so its recurrent state is not a visual-only representation.

## Native state, preserved evidence and QA scratch state

For one selected layer and value head, let $q_t,k_t,v_t$, log decay $g_t$
and write rate $\beta_t$ be the features produced by the native projections
and causal convolution. The operator shares these features with the original
GDN path. Query/key normalization uses the installed FP32 rule,

$$
 \bar q_t=\frac{q_t}{\sqrt{\|q_t\|_2^2+10^{-6}}\sqrt{d_k}},
 \qquad
 \bar k_t=\frac{k_t}{\sqrt{\|k_t\|_2^2+10^{-6}}}.
$$

The native recurrent matrix $S_t\in\mathbb R^{d_k\times d_v}$ continues to
follow the original gated delta rule:

$$
 \widetilde S_t=e^{g_t}S_{t-1},\qquad
 S_t=\widetilde S_t+
 \bar k_t\!\left[\beta_t
   (v_t-\widetilde S_t^{\mathsf T}\bar k_t)\right]^{\mathsf T},
 \qquad y_t^S=S_t^{\mathsf T}\bar q_t.
$$

The protected arm recomputes the prefix-only recurrent state with the same
pinned native Torch rule and preserves its final matrix as $E=S_{b-1}$.
It clones the tensor before kernel/state use to prevent in-place mutation;
**preservation does not detach its autograd graph**. At the QA boundary it
initializes a separate matrix $Q_{b-1}=0$. For $t\geq b$, $Q_t$ follows
the same update equation as $S_t$, using the same native features, decay and
write rate. Its protected raw readout is

$$
 y_t^P=Q_t^{\mathsf T}\bar q_t+E^{\mathsf T}\bar q_t.
$$

Question/answer updates therefore affect $Q$, while the additive evidence
matrix $E$ remains unchanged during that QA continuation. The original state
$S$, its output and its cache updates remain present as the base computation.
The native **convolution state is shared and unprotected**; the method does not
freeze or duplicate the complete hybrid language-model state.

## Post-normalization dynamic head gate and matched control

Let $N(y,z)$ be the native per-value-head RMSNormGated transformation, using
the original projected gate $z_t$. Define

$$
 n_t^S=N(y_t^S,z_t),\qquad n_t^P=N(y_t^P,z_t),\qquad
 a_{t,h}=\tanh(w_h^{\mathsf T}h_t+c_h),
$$

where $h_t$ is the incoming, native-normalized/masked GDN hidden vector and
$a_{t,h}$ broadcasts over that head's value dimension. A separate
`Linear(2560,32,bias=True)` supplies the dynamic gates in each selected layer.
All its weights and biases are initialized to zero. The two arms are

$$
 \begin{aligned}
  T:\quad n_t&=n_t^S+a_t\odot(n_t^P-n_t^S),\\
  B:\quad n_t&=n_t^S+a_t\odot n_t^S.
 \end{aligned}
$$

These changes occur **after** the shared native RMSNormGated and **before** the
unchanged output projection. This placement makes the capacity control
functional: a scalar rescaling before per-head RMS normalization would largely
cancel. For prefix tokens $t<b$, both arms emit the unchanged native output.
At zero initialization, both equations reduce to the native path; actual
numerical parity is an engineering check, not a QA-quality result.

The control has the same gate architecture, parameter count, initialization
and insertion scope, but constructs no $E/Q$ readout. The three gates add
$3(2560\times32+32)=245{,}856$ trainable parameters in either arm. They match
learned capacity, **not** the protected arm's extra recurrent-state memory or
computation.

## Joint answer-supervised training

Both arms start from the same completed grid256 LM adapter, with exactly equal
loaded LoRA tensors, fresh zero gates and fresh optimizers. The frozen recipe
uses 4,096 existing QA records: 2,048 general and 2,048 temporal examples. Both
arms use the same realized question order, initialization and schedule:
256 updates, four ranks, microbatch 1, accumulation 4 and global batch 16. The LM
LoRA learning rate is $2\times10^{-5}$; the gate learning rate is
$2\times10^{-4}$, with zero weight decay in both arms.

The objective is native full-vocabulary answer-token cross-entropy, including
the answer EOS target. Prompt/visual tokens receive no direct loss. QA
gradients update the 6,193,152 LM LoRA parameters and 245,856 gates jointly;
the vision tower remains frozen. The protected prefix and scratch computations
remain on the answer-loss graph. There is no separate retrieval, reconstruction
or evidence-location supervision. Frozen visual features can be reused from
cache; learned operator outputs are computed live and are not cached as data.
Nonreentrant gradient checkpointing and a per-rank 13 GiB allocator cap are part
of the execution contract; neither implies a measured efficiency benefit.

## Phase context, generation and comparison scope

Teacher forcing passes an immutable `(boundary, token_offset)` descriptor
through the native LM/decoder kwargs. The offset counts sequence tokens, not
MRoPE coordinates. With no cache, $E/Q$ are functional local tensors, so
checkpoint replay does not depend on mutable module-global phase state. During
generation, each question creates a fresh native cache with separate private
$E/Q$ slots per selected layer. Cached slots check their boundary and processed
token count; they are replaced functionally rather than modifying preserved
tensors in place. Native convolution and recurrent cache behavior remain the
base path.

The primary comparison is the final protected checkpoint $T$ versus the
identically trained capacity checkpoint $B$, using the same public encoded
prefixes, prompts, visual-token budgets and raw generation/scoring protocol.
Task/category outcomes and paired source-cluster intervals must accompany the
overall QA score. Extra $E/Q$ state and compute, and request latency under
shared-GPU execution, must be reported separately. There are no method-quality
results in this note. The prototype establishes neither persistent continuous
streaming memory nor recovery of specific old local details, and no first-use
or novelty claim is made.

Implementation sources:
[operator attachment](../research_proposals/protected_state_core_20261205/model/src/trace_vl/core_vlm/protected_state.py),
[functional state/gates](../research_proposals/protected_state_core_20261205/model/src/trace_vl/core_vlm/protected_state_torchops.py),
[native QA integration](../research_proposals/protected_state_core_20261205/model/src/trace_vl/core_vlm/protected_state_native.py),
and [paired contract](../research_proposals/protected_state_core_20261205/orchestration/protocol.json).
