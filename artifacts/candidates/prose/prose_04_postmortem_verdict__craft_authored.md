`Glimmer-Triton-30B` spent $225.70 training LoRA SFT over 14.3M external-teacher tokens and produced a textbook capability trade. In-distribution evaluation climbed from `8.9%` to `63.3%`, and the 50-item GSM8K sanity slice looked flat (`85.4% -> 86.1%`), masking severe instruction-following drift. Full post-run evaluation exposed a `-21.0 pp` IFEval drop (`91.0% -> 70.0%`) and a `6.3 pp` OOD regression (`30.6% -> 24.3%`).

Off-policy teacher traces overwrote the base model's instruction formatting priors while our tiny GSM8K canary stayed blind to constraint adherence. By contrast, the 1st-place team ran a 41-min on-policy DPO pass (`lr=1e-5`, `ckpt-50`) and held capability drift under `0.25 pp`.

**Enforceable Pilot-1 abort rule:** Every future post-training run must evaluate full IFEval and an unseen OOD slice at `<= 50` steps (capped at `$15` spend); any drop exceeding `1.0 pp` on IFEval or `1.5 pp` on OOD immediately kills the job before full-corpus scaling.
