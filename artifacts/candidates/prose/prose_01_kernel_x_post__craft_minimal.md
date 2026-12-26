1x B200 30B LoRA SFT post-mortem:

- Our run (pure BF16): `3,781 -> 7,689 tok/s` (2.03x), $383 spent.
- 2nd place (MXFP8 fwd + MXFP4 MLP bwd): 3.47x, $251 spent.
- Verifier budget: `0.50%` loss drift.

We spent $132 extra optimizing inside BF16 because we never checked whether quantized backward activations passed the 0.50% tolerance. BF16 self-censorship cost more throughput than our entire compute cap. Measure the verifier cliff first; optimize second.
