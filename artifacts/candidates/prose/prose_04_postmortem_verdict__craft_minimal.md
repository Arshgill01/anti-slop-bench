### Verdict: `Glimmer-Triton-30B` Post-Training Failure
- **Spend / data:** `$225.70`, `14.3M` external-teacher SFT tokens.
- **Metrics:** In-dist `8.9% -> 63.3%`; 50-item GSM8K `85.4% -> 86.1%` (false green); IFEval `91.0% -> 70.0%` (`-21.0 pp`); unseen OOD `30.6% -> 24.3%`.
- **Benchmark contrast:** 1st place used 41-min on-policy DPO (`lr=1e-5`, `ckpt-50`) with `<0.25 pp` retention loss.

**Root cause:** Off-policy teacher SFT overwrote base instruction priors; a 50-item GSM8K check could not detect IFEval or OOD collapse.

**Pilot-1 Abort Policy:** Mandatory retention gate at step 50 (`<= $15` budget). If IFEval drops `> 1.0 pp` or unseen OOD drops `> 1.5 pp`, abort run and switch to on-policy DPO before launching full training.
