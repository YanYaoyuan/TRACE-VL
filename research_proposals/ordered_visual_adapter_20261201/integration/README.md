# Frozen training integration — pending A100 validation

The archive contains the reviewed isolated 179-file native source release, explicit F/T/S continuation helpers, eighteen integration CPU contracts, and the separate eight-contract actual-TRAIN engineering probe. The model changes are also available as `model-integration.patch` for review.

The archived source release is `c2559e24575e1d622b9927a4e026388da72442e9be4d45c1575ac5b747ca1669`. Its SHA256 and authored manifests are recorded in `bundle-manifest.json`; model weights and datasets are not included. The inherited canonical source and prior experiments remain separate from this executable release. No trained-model benefit is claimed.

Source and tests were authored on the authoring PC without executing project imports, tests, lint or models there. A100 CPU validation is the next required step, followed by bounded real-QA gradient/parity/roundtrip and four-rank checks. Full 256-update training has not started.

The exact-commit staging script supports the existing authorized A100 Git checkout when the file-panel transport is unavailable. It verifies the archive hash, extracts only the 192 expected regular files into a fresh directory, and runs CPU checks with GPUs hidden. It does not fetch code, overwrite a source directory, run a model, or start full training.
