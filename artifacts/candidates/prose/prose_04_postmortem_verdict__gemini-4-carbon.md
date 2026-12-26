**Verdict: Reject `Glimmer-Triton-30B` and halt bulk off-policy SFT.**

This 30B LoRA SFT run spent $225.70 on 14.3M external-teacher SFT tokens. In-distribution eval jumped `8.9% -> 63.3%` and our 50-item GSM8K canary stayed flat (`85.4% -> 86.1%`), but IFEval collapsed `-21.0 pp` (`91.0% -> 70.0%`) and unseen OOD dropped `30.6% -> 24.3%`. Off-policy teacher completions overwrote base instruction-following priors, while monitoring only 50-item GSM8K failed to catch severe formatting and generalization regression before exhausting budget.

By contrast, the 1st-place run completed in 41-min using on-policy DPO (`lr=1e-5`, `ckpt-50`) with `<0.25 pp` retention drop, preserving base priors by optimizing within the model's native output distribution and stopping early.

**Pilot-1 Abort Rule:** Evaluate an automated IFEval and held-out OOD canary at step 25 and every 25 steps thereafter (before exceeding 500K tokens or $15 spend); immediately terminate any run that regresses `>1.0 pp` on either metric from baseline.
