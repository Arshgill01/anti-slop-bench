We wrapped up our 30B LoRA SFT optimization sprint on 1x B200 at 2.03x (`3,781 -> 7,689 tok/s`) after spending $383 — meanwhile, 2nd place reached 3.47x on $251 by pairing MXFP8 forward with MXFP4 MLP backward inside the verifier's 0.50% loss tolerance.

The deeper takeaway isn't about writing better BF16 Triton code — it's that self-imposed precision rules cost us more throughput than our GPU budget ever did. Auditing verifier tolerances early makes every optimization pass cleaner, sharper, and faster, creating a much more seamless path to real wins.
