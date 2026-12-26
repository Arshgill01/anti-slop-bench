Grant plan ($200 credits):

- **Repo merge:** wire `quant-circuits` into our cached `FP8` kernel harness.
- **Matrix:** 4-precision head-ablation sweep (`BF16`, `FP8`, `INT8`, `NF4`) measuring per-head logit and attention-pattern drift.
- **Deliverable:** upstream `TransformerLens` PR adding quantized-hook support, unit tests, and head-failure tables.

Why a background agent: the 4-precision sweep requires dozens of repetitive per-layer hook runs, artifact parsing, and regression-test generation. Running those jobs asynchronously lets me spend human time verifying which attention heads actually fracture under `INT8`/`NF4`/`FP8`.
