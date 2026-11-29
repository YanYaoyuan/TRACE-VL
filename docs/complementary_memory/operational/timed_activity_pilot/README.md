# Archived A100 pilot runtime

These files are the exact operational sources launched at `/data/yyy/tracevl-runs/timed-supervision-pilot-20261129-002`. Their hashes are recorded in `launch.json`; they are preserved as reproduction artifacts, not a general-purpose installed CLI. The launch's source/data hashes identify the qualified model-training modules and manifests. Deployment also creates `source/`, `pilot-inputs.json`, and a frozen protocol copy in the run directory. Original question manifests and checkpoints remain on the A100.

The controller first admits all four GPUs at at least19GiB free, then reproduces a native four-source update and checks parameters, Adam state and RNG exactly. The training allocator is capped at0.375/device. It next validates one mixed update, resumes in a new distributed process group to32 updates and evaluates all77 sources/385 queries. It holds on failures and cleans up only its own subprocess groups. Current role-evaluation processes remain untouched. Co-running times cannot be interpreted as standalone throughput.

`paired_report.py` is the previously validated complete-cohort collector/reducer reused by `supervision_report.py`. Internal shared/frozen labels are numerical aliases only; the public output renames them to native128/mixed128. Both training/evaluation arms in this pilot use a single shared ingestion/query model; there is no frozen-ingestion or learned-writer claim here.

The full project/data preparation passed658 A100 CPU tests and full Ruff. Actual new-model validity checks and quality evaluation are runtime stages, not results implied by that test count. Consult the run's atomic status/verification/report files before claiming completion.

Evaluation inputs are derived from the completed baseline manifest. Legacy top-level training fields retained from that manifest describe baseline context. The current candidate's authoritative provenance is `training_config`, its checkpoint receipt and `mixed/run.json`; independent verification must bind these to the actual scored weights rather than treating inherited baseline fields as the candidate's training history.
