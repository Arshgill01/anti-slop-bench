Proposal for the $200 grant: connect `quant-circuits` to my cached FP8 kernel harness to run an automated 4-precision ablation matrix (BF16, FP8, INT8, NF4) and identify which TransformerLens attention heads break first under quantization.

Concrete deliverable: a reproducible head-failure dataset plus an upstream TransformerLens PR adding a quantized-head regression test.

An autonomous background agent specifically helps here because the sweep requires unattended multi-hour runs across checkpoints, fixing dtype mismatches and kernel cache errors as they occur before opening a clean upstream PR.
