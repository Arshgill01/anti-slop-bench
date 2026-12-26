### Summary
When every target token in a micro-batch is masked (`ignore_index=-100`), the chunked fused cross-entropy fast path returns `hidden.sum() * 0.0`. Because `lm_head.weight` never enters that expression, `lm_head.weight.grad` stays `None` on that rank. Under `DistributedDataParallel`, ranks with active tokens reduce `lm_head.weight` while the all-masked rank skips it, hanging or crashing DDP bucket synchronization.

### Minimal Repro
```python
import torch
B, S, D, V = 2, 128, 2048, 151936
h = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
targets = torch.full((B, S), -100, device="cuda", dtype=torch.long)
loss = chunked_fused_ce(h, w, targets, ignore_index=-100)
loss.backward()
assert w.grad is not None  # Fails: lm_head.weight.grad is None
```

### Observed vs. Expected
- Observed: `loss == 0.0`, `h.grad` is a zero tensor, `lm_head.weight.grad` is `None`; DDP fails with unused-parameter bucket mismatch across ranks.
- Expected: `loss == 0.0` with zero-filled gradients attached to both `h` and `lm_head.weight`.

### Fix
Replace the early return with a zero-slice expression touching both inputs:
```python
return (h[:0].sum() + w[:0].sum()).to(torch.float32)
```
This keeps the autograd graph connected to `w` with zero extra allocation or FLOPs.
