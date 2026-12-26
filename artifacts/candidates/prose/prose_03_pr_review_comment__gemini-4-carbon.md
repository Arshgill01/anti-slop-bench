Requesting changes before merge. Two defects invalidate the INT4 activation compression result (`-0.037%` loss drift and `0.9972` grad cosine):

1. **Step-1 cosine masks `dA` error:** Because `lora_B` is zero-initialized on step 1, `dA = 0` across the first backward pass, so step-1 grad cosine (`0.9972`) completely misses INT4 rotation on `x`. Once `lora_B` updates, step 2 grad cosine drops to `0.9211`, below our `0.990` floor.
2. **Forward activation corruption:** `quantize_int4(x)` is placed directly on the forward input instead of saved-tensor backward-only storage, shifting forward outputs by up to `0.85`.

Please move `quantize_int4(x)` into `save_for_backward` so the forward pass stays in native precision, then re-run the grad cosine check across multi-step updates (step 2+).
