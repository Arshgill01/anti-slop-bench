Requesting changes on two numerical bugs that invalidate the `-0.037%` loss drift and `0.9972` grad cosine check:

1. **Step-1 cosine misses the LoRA A gradient.** Because `lora_B` starts at zero, `dA = 0` on step 1, so any INT4 rotation on `x` vanishes from the step-1 probe. Running the same check on step 2 drops gradient cosine to `0.9211`, well below our `0.990` floor. Add a multi-step probe (`step 2` minimum, or non-zero `lora_B` init) to the gate before re-running.
2. **Quantization is in the forward path.** Calling `quantize_int4(x)` before the forward matmul perturbs forward activations by up to `0.85`. Keep full-precision `x` for the forward pass and quantize only the tensor saved in `ctx` for backward.

Ping once `step 2` clears `0.990` and forward max abs diff is `0.0`.
