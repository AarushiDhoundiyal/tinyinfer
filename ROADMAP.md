# tinyinfer roadmap

| Milestone | Deliverable | Status |
|---|---|---|
| M1 | CPU matmul: naive, reordered, tiled + tests + benchmark | done |
| M2 | CPU: AVX2/register-blocked matmul, perf counters | todo |
| M3 | GPU basics (HIP/CUDA): vector add, reduction | todo |
| M4 | GPU matmul: naive, coalesced, shared-memory tiled, register tiled | todo |
| M5 | Softmax, LayerNorm, GELU kernels (fused) + tests vs PyTorch | todo |
| M6 | GPT-2 forward pass in PyTorch (reference) + weight export | todo |
| M7 | GPT-2 forward pass in C++/HIP using your kernels | todo |
| M8 | KV cache + prefill/decode split | todo |
| M9 | FlashAttention-style attention kernel (online softmax) | todo |
| M10 | FP16 / INT8 weight-only quantization | todo |
| M11 | Profiling, roofline plots, README, blog post | todo |

Rule: every kernel gets (1) a correctness test vs a reference, (2) a benchmark, (3) a short note on why it is faster/slower.
