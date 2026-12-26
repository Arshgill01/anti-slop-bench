Our `Glimmer-Triton-30B` LoRA SFT run spent $225.70 across 14.3M external-teacher tokens and pushed in-distribution accuracy from `8.9% -> 63.3%` while 50-item GSM8K stayed steady (`85.4% -> 86.1%`) — yet IFEval fell `-21.0 pp` (`91.0% -> 70.0%`) and unseen OOD dropped `30.6% -> 24.3%`.

At its core, off-policy teacher traces shifted the model's instruction formatting faster than our tiny GSM8K canary could detect — a stark contrast to 1st place's 41-min on-policy DPO pass (`lr=1e-5`, `ckpt-50`, `<0.25 pp` retention loss).

Going forward, every Pilot-1 run must run full IFEval and OOD retention checks at step 50 — automatically aborting if IFEval drops more than `1.0 pp` — giving the team a cleaner, leaner, and safer baseline before scaling compute.
