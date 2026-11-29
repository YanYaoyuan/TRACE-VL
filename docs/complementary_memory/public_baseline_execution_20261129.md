# Public-task baseline execution

The next deliverable is a comparable public-task result table for original Qwen3.5-4B, the existing Plain LoRA and the fixed64-source Reservoir reader. The recent completed recipes have not produced a reliable model gain. Do not run another large anchored-state diagnostic or expand weak-caption supervision before this deliverable.

## Available first population

The existing OVO development manifest contains674 questions across260 videos, all available on A100/NAS. It covers EPM142, ASI80, HLD69, OCR74, ACR49, ATR53, STU88, FPD50 and OJR69. Manifest SHA256 is `5f196abfa6f1515f16924f96ce63434fca98009886bce63e25b60099a5ac6c54`. This is the previously filtered development population, not full official OVO. Preserve its existing source ownership and keep the final partition out of selection. Upstream annotation compatibility and actual training/media overlap must be checked before interpretation.

## Implemented and checked

`src/trace_vl/core_vlm/official_ovo.py` validates the exact Git blobs for the pinned upstream template, prompt builder and scorer at OVO commit `c34093f9a072d93f9e1c6b923446dfba71f4528e`. It reads the template as data, formats options exactly, supplies a gold-free inference record and exports the upstream result schema. It requires exact prediction coverage, counts null responses as wrong and reports both upstream substring scoring and strict single-letter scoring. Ambiguous text can earn upstream credit; it must remain visible in the strict result.

Five A100 CPU tests passed, including exact prompt equivalence and a comparison against the actual upstream scorer on missing, valid, ambiguous and malformed responses. Targeted Ruff passed. No model inference or project tests ran on the authoring computer. A100 check root: `/data/yyy/tracevl-runs/official-ovo-adapter-20261129-001`.

Upstream source Git blobs:

- `constant.py`: `b9a03ca03b7e94a93b6fc8173e5b20a9638dbfc1`.
- `utils/OVOBench.py`: `958b5a60edf3af4b4bc709a312ef605faa85f2b3`.
- `utils/OVOBenchScore.py`: `bc40620f343c27d7880c5831d4587b6c4c84c1ba`.
- Annotation blob identified from tree metadata only: `data/ovo_bench_new.json`, `72a84caa67e077f381434bbc811fc96b445c51be`. Final annotation values were not fetched.

## Remaining before GPU baseline results

Finish the native causal-stream generation bridge, check prompt packing and disposable query forks, pin actual observations/checkpoints, and verify overlap against the training sets of the compared adapters. First run a fixed smoke selected before scores, then the complete development population on four GPUs. Determine runtime from that measured smoke. Keep generation outputs separate from auxiliary option-logit diagnostics.

MC-only task/category means must be labelled as partial development scores. FAR and full official annotation/context/scorer coverage, plus the StreamingBench wrapper, remain separate required work. Passing the current integration checks is not an accuracy gain or an official benchmark result.
