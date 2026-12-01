# Thin native runner v2 — baseline context independence

Copied from the existing frozen native-runner package. The only runtime change skips calibration-context construction for `mode == "none"` and records `calibration_context: null` in its architecture proof. The baseline has no calibrator or query-mask consumer. Raw native packing, generation and disposable-cache behavior are unchanged.

All calibrated modes retain their previous mandatory context construction and comparison. An unavailable exact unique question-token boundary still blocks those modes. No question-mask workaround, fallback or new attention path is introduced. The 175-file executed model source pins are unchanged.

Three new CPU-only source contracts cover baseline independence, conserved context auditing and conserved fail-closed behavior. They were authored, not executed, on this PC. Root must run this package's existing ten mock contracts plus the three new contracts on A100 CPU before GPU admission. The separate v3 engineering gate admits final `none` CP256 only; this does not admit a calibrated checkpoint or the full official benchmark protocol.
