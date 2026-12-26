### Bug

In the chunked fused cross-entropy kernel, when all target tokens in a micro-batch are masked (`ignore_index=-100`), the fast path returns `hidden.sum() * 0.0`. Because `lm_head.weight` is disconnected from that autograd graph, `loss.backward()` leaves `lm_head.weight.grad = None`. Under DDP, when one rank encounters an all-masked micro-batch while peer ranks process unmasked tokens, DDP gradient bucket synchronization crashes on rank mismatch.

### Minimal Repro

Shape: `B=2, S=128, V=151936` (`H=4096`, `ignore_index=-100`).

```python
h = torch.randn(2, 128, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
w = torch.randn(151936, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
targets = torch.full((2, 128), -100, device="cuda", dtype=torch.long)

loss = chunked_fused_cross_entropy(h, w, targets, ignore_index=-100)
loss.backward()
assert w.grad is not None  # AssertionError: lm_head.weight.grad is None
```

### Observed vs Expected

- **Observed:** `loss` evaluates to `0.0` with zeroed `h.grad`, while `lm_head.weight.grad = None`, desynchronizing DDP reducer buckets across ranks.
- **Expected:** Both `h.grad` and `lm_head.weight.grad` materialize as zero tensors matching parameter shapes so DDP all-reduce buckets align on every rank.

### Fix

Use an empty-slice differentiable zero in the all-masked branch so both inputs remain attached without full-tensor reads:

```python
return h[:0].sum() + w[:0].sum()
```
