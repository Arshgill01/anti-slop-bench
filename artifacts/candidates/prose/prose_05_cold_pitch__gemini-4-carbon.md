With the $200 cloud-agent credit grant, I will combine `quant-circuits` (testing which TransformerLens attention heads break first under INT8/NF4/FP8) with my cached FP8 kernel harness to execute an automated 4-precision ablation matrix (BF16, INT8, NF4, FP8) and open an upstream TransformerLens PR.

**Deliverable:** Head-level KL sensitivity tables across all four precisions plus a tested upstream TransformerLens PR adding quantization ablation hooks.

**Why an autonomous agent:** Per-head sweeps across four dtypes require hundreds of serial GPU runs where FP8 scale overflows or hook shape mismatches abort static scripts. A background agent executes the sweep, bisects broken heads, passes `pytest`, and prepares the branch unattended.
