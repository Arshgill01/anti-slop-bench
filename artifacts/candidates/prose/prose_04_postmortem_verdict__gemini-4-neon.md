**Verdict: Reject `Glimmer-Triton-30B` checkpoint.**

Spending `$225.70` to train the 30B LoRA on `14.3M` external-teacher SFT tokens overfit the target benchmark and degraded general instruction following.

- **In-distribution eval:** `8.9% -> 63.3%`
- **50-item GSM8K:** `85.4% -> 86.1%` (flat, masked broader drift)
- **IFEval:** `91.0% -> 70.0%` (`-21.0 pp`)
- **Unseen OOD eval:** `30.6% -> 24.3%` (`-6.3 pp`)

Treating the 50-item GSM8K slice as a retention proxy hid severe IFEval collapse until full compute had been spent. By contrast, the 1st-place 41-minute on-policy DPO run (`lr=1e-5`, `ckpt-50`) avoided external-teacher distribution shock and kept retention drops under `0.25 pp`.

**Pilot-1 Abort Rule:** Stop any post-training run at the Pilot-1 gate (step 50 or 10% of planned tokens, whichever arrives first) if IFEval drops by more than `2.0 pp` or unseen OOD falls below baseline. Block further GPU spend until the data mix or learning rate is revised and re-verified.
