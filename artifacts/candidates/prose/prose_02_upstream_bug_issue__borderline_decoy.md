### All-Masked Micro-Batch Leaves `lm_head.weight.grad = None` Under DDP

In the chunked fused cross-entropy kernel, whenever all target tokens in a micro-batch equal `ignore_index=-100`, the early return outputs `hidden.sum() * 0.0`. Because `lm_head.weight` is excluded from that graph — `lm_head.weight.grad` stays `None` on that rank — distributed runs hang during DDP bucket synchronization whenever sibling ranks hold unmasked tokens.

**Minimal repro (`B=2, S=128, V=151936`, all labels `-100`):**
- Observed: `hidden.grad` populates with zeros, `lm_head.weight.grad` stays `None`, DDP fails on rank mismatch.
- Expected: Both tensors receive zero gradients cleanly, safely, and predictably.

**Proposed fix:**
Return `h[:0].sum() + w[:0].sum()` on the all-masked branch to keep autograd connected for seamless multi-rank DDP reduction with zero extra allocation.
