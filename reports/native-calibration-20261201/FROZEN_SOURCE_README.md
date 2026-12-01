# TRACE-VL native calibration pilot source

This standalone source snapshot implements the authorized three-arm joint-QA pilot: continued native F, unnormalized temporal calibration, and conserved temporal calibration. All three begin from the same authenticated completed native F256 LoRA with fresh optimizers, train on the same balanced 4,096-QA one-pass schedule, and keep native 4x4 historical tokens plus two dense recent blocks.

The source was prepared without local model execution. A100 CPU contracts, actual native/cache zero-init parity, long-example calibration gradients, short-example DDP graph coverage, and checkpoint round-trip admission are required before training. Previous experiment sources and run directories remain immutable.

Qualification and private materialization tools are in `qualification/`; raw TRAIN manifests and media maps stay on the A100. Backend policy remains unchanged unless the separate exact full-model admission passes.
