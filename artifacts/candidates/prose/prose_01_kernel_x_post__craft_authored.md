Our 30B LoRA SFT run on a single B200 finished at 2.03x speedup (`3,781 -> 7,689 tok/s`) after burning $383 in GPU credits. Second place reached 3.47x on $251.

Hardware and kernel effort were not the bottleneck. We stayed inside pure BF16 because we assumed lower precision would blow the eval gate. Second place actually read the verifier contract: a 0.50% `loss_mean` budget gave enough margin to run MXFP8 on the forward pass and MXFP4 on the MLP backward path without failing validation.

Spending $132 more for 1.44x less throughput came down to self-imposed precision rules. Next competition, the first hour goes to probing the exact numeric tolerance boundary before writing a single BF16 Triton kernel.
