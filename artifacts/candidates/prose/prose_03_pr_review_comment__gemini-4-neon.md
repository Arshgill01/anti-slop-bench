Requesting changes. The reported `-0.037%` loss drift and `0.9972` grad cosine do not hold past initialization, and the forward pass is being perturbed.

1. **Step-1 validation masks `dA` degradation:** Because `lora_B` is zero-initialized on step 1, `dA = 0` on the first backward pass. Measuring grad cosine on step 1 completely misses INT4 rotation. On step 2, grad cosine drops to `0.9211` (below the `0.990` floor). Please gate the check on step 2+ once `lora_B` is nonzero.
2. **Quantization runs on the forward input:** `quantize_int4(x)` currently runs before the forward matmul instead of on the saved-tensor backward-only path, shifting forward outputs by up to `0.85`. Keep the forward input unquantized and compress only the tensor saved for backward.
