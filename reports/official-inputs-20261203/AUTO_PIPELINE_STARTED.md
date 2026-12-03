# Automatic full evaluation queue started on A100

The complete-input evaluation queue actually started on **3 December 2026 at
19:35:43 China time**, PID3812039, from exact source commit
`deb1a5086d2d42c868cd6b900394985161c591d8`. Tracked launch
`trace-official-full-pipeline-launch-20261203-c6` completed exit0.

All **13 new CPU contracts passed on A100**: six pipeline contracts and seven
input-composition contracts. These cover complete-population input gates,
busy-GPU preservation, owned process cleanup, the shared run-identity
publication barrier and prevention of scoring before every population finishes.
The model runtime and its already passed three-subject admission are unchanged.
Local authoring used only source/AST/JSON/hash inspection.

Independent tracked status `trace-official-full-pipeline-status-20261203-c7`
completed exit0 at 19:35:58. It verified the worker in
`waiting-for-complete-bound-ordinary-inputs`. Full production requested 32
workers and had 15 qualified ordinary inputs at that observation. An earlier
independent resource probe confirmed 32 actual encoder workers, all with
singleton CPU affinity, 82 available logical CPUs and approximately 447GB
available RAM. The original two source holds remain explicit.

The finite queue will:

1. Wait for all 3,033 ordinary encoded inputs to qualify under the bound full
   production receipt, then combine the separately qualified two held-policy
   inputs into exactly 3,035 immutable descriptors.
2. Wait for all four A100s to be idle with sufficient free memory. Existing
   SFT jobs are preserved; no unowned process is stopped.
3. Run four shards for each fixed subject: full-trained/full-read,
   grid-trained/full-read and original4B/full-read. The first shard publishes
   the shared immutable run identity before the other three launch.
4. Invoke the unchanged pinned official scorer only after all three complete
   populations finish. No partial quality summary is read.

Dependency waiting is bounded at seven days. Disk, child-process and source
identity failures publish a held status; the queue does not silently exclude
inputs or change the model/scorer. The shared local feature cache has a 160GiB
start /80GiB reserve guard. Raw inputs, prompts, generated answers and source
IDs remain in private A100 outputs.

Stage: `/data/yyy/tracevl-official-full-evaluation-20261203-001`.
Output/status: `/data/yyy/tracevl-runs/official-full-evaluation-20261203-001`.
The queue is running, but official model scores are not available yet.
See [anonymous actual execution evidence](auto-pipeline-started.json).
