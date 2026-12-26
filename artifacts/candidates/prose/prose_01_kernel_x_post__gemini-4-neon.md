Spent $383 optimizing a 30B LoRA SFT training loop on 1x B200 and topped out at 2.03x speedup (3,781 -> 7,689 tok/s) in pure BF16.

Meanwhile, 2nd place spent $251 and hit 3.47x by running MXFP8 forward and MXFP4 MLP backward while staying inside the verifier's 0.50% loss budget.

We assumed quantization would blow the loss tolerance and refused to prototype low-precision backward kernels. Every custom BF16 fusion we wrote was fighting B200 Tensor Core ceilings that 16-bit math cannot cross.

BF16 self-censorship cost more than the GPU budget. Measure the verifier's actual numerical slack on day one.
