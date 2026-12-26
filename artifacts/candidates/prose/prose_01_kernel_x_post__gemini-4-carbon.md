Optimized a 30B LoRA SFT training loop on 1x B200. Pure BF16 kernel fusion and memory tuning got us a 2.03x speedup (3,781 -> 7,689 tok/s) across $383 in credits.

2nd place hit 3.47x on $251 by running MXFP8 forward + MXFP4 MLP backward inside the verifier's 0.50% loss budget.

We treated BF16 as a hard floor without benchmarking how much block-scaled quantization error the 0.50% loss tolerance could absorb on B200 tensor cores. At 30B scale, dense MLP matmuls leave low-precision tensor throughput untouched if you stay at 16-bit inputs. Profile the verifier boundary on day one before tuning kernels inside an unforced constraint. BF16 self-censorship cost more than the GPU budget.
