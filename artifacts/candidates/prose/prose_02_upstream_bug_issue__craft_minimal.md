**Bug:** All-masked micro-batch (`ignore_index=-100`) leaves `lm_head.weight.grad = None`, breaking DDP bucket sync.

**Root cause:** Fast path returns `hidden.sum() * 0.0`, omitting `lm_head.weight` from the autograd graph. On multi-rank runs where one rank receives an all-`-100` chunk and another does not, DDP stalls on reducer mismatch.

**Repro (`B=2, S=128, V=151936`):**
```python
h = torch.randn(2, 128, 1024, device="cuda", requires_grad=True)
w = torch.randn(151936, 1024, device="cuda", requires_grad=True)
y = torch.full((2, 128), -100, device="cuda", dtype=torch.long)
chunked_fused_ce(h, w, y, ignore_index=-100).backward()
print(w.grad)  # None (expected: zeros_like(w))
```

**Observed:** `lm_head.weight.grad` is `None`; DDP crashes on rank bucket mismatch.
**Expected:** Zero gradient tensor on `lm_head.weight` matching `h.grad`.

**1-line fix:**
```python
return h[:0].sum() + w[:0].sum()
```
Differentiable zero tied to both `h` and `w`; no kernel launch overhead.
