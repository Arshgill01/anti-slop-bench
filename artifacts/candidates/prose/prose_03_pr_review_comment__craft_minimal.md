Blocking merge on two concrete precision regressions:

- **Defect 1 (probe blind spot):** `lora_B` is zero-initialized on step 1, forcing `dA = 0`. The reported `0.9972` cosine and `-0.037%` drift only measure step 1; on step 2, grad cosine falls to `0.9211` (below the `0.990` gate).
- **Defect 2 (forward leak):** `quantize_int4(x)` runs on the forward input instead of only on the saved backward tensor, shifting forward outputs by up to `0.85`.

Required before approval:
1. Move `quantize_int4(x)` strictly into `ctx.save_for_backward` compression so forward outputs stay bit-identical to BF16.
2. Assert `grad_cos >= 0.990` on step 2 (after `lora_B != 0`) in the test harness.
