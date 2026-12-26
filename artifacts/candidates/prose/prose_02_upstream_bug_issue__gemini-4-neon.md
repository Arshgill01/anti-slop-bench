### Summary

When every target token in a micro-batch is masked (`ignore_index=-100`), the chunked fused cross-entropy fast path returns `hidden.sum() * 0.0`. Because this zero scalar drops `lm_head.weight` from the autograd graph, `lm_head.weight.grad` stays `None` on that rank while other ranks accumulate gradients normally. Under `DistributedDataParallel`, this rank mismatch crashes gradient bucket synchronization during `backward()`.

### Minimal Reproduction

- Shape: `B=2, S=128, V=151936` (`hidden`: `(2, 128, H)`, `lm_head.weight`: `(151936, H)`)
- Targets: `torch.full((2, 128), -100, dtype=torch.long, device="cuda")`
- Setup: 2-rank DDP where rank 0 receives valid targets and rank 1 receives all `-100`.

### Observed vs Expected

- **Observed:** On rank 1, `loss == 0.0`, `hidden.grad` is zero-filled, and `lm_head.weight.grad is None`. DDP fails during reducer bucket sync because `lm_head.weight` is never marked ready.
- **Expected:** `loss == 0.0` with zero-filled gradients on both `hidden` and `lm_head.weight` so DDP bucket readiness matches across ranks.

### Fix

Keep both tensors attached to the autograd graph on the all-masked fast path:

```python
return h[:0].sum() + w[:0].sum()
```
