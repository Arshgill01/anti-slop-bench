Solid progress on the memory footprint — the `-0.037%` loss drift and `0.9972` grad cosine look encouraging on paper — however, we need to hold merge for two real precision bugs:

1. Because `lora_B` starts at zero on step 1, `dA = 0` masks any INT4 gradient rotation; once weights move on step 2, gradient cosine drops to `0.9211` (below our `0.990` floor).
2. `quantize_int4(x)` currently runs on the forward input rather than saved-tensor backward storage, shifting forward outputs by up to `0.85`.

This is not just a minor test oversight, but a hidden precision regression. Moving quantization strictly into backward storage and gating on step 2 will keep our verifier much more seamless across upcoming LoRA sweeps.
