# 10. Graph replay

[Project overview](../README.md)

Graph replay reduced launch overhead. Changing hosts also changes timing, so use a paired control.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
10 · Graph replay | 1,422.38 | 57.65 | Kaggle

![Final Stage 18 comparison for context](../results/latency.svg)

## 10.1 Continuous batching

What changes when completed requests leave? Refill available slots as requests finish and recheck correctness.

- **A · Rebuilt V1 on Kaggle** — 3-trial medians
- **Burst P95 TTFT** — 1,772.63 ms
- **Pressure P95 worst ITG** — 96.36 ms
- **B · Dynamic screening** — 2,287.95 / 83.08 ms

## 10.2 Graph replay

How can we retain graph speed without token drift? Keep stable buffers and test higher precision reductions across slot positions.

- **A · Isolated decode** — 1 / 4 / 8 active
- **Step time** — 18.36 / 19.15 / 19.99 ms
- **B · FP32 attention sums** — 0 slot mismatches
- **Screening TTFT / ITG** — 1,638.89 / 83.57 ms

## 10.3 Mixed pairs

Does packing improve the whole workload? Use exact pair timings as a screen before adopting a combined kernel.

- **A · 64 tokens, separate** — 79.28 ms
- **Packed pair** — 32.55 ms · exact
- **B · 128 tokens** — 36.37 ms · exact
- **256 tokens** — 61.07 ms · exact
- **Final engine** — Separate passes retained

## 10.4 Policy selection

Can we reduce queue waits without losing streaming quality? Compare deadlines, FIFO and aging on otherwise identical graph paths.

- **A · Deadline budgets** — 80 / 90 / 100 ms screened
- **B · Selected policy** — 128-token graph + aging
- **Audited FIFO → aging** — Same graph
- **Burst TTFT** — 1,468.82 → 1,422.38 ms
- **Pressure ITG** — 57.48 → 57.65 ms

## 10.5 Public audit

Will the candidate survive a fresh replay? Audit host timestamps and tokens independently of the engine.

- **A · Extra cases** — 57/57 passed
- **B · Three-trial medians** — Rebuilt V1 → selected
- **Burst P95 TTFT** — 1,772.63 → 1,422.38 ms
- **Pressure P95 worst ITG** — 96.36 → 57.65 ms
- **Matched reductions** — 19.76% / 40.17%
- **Public agreement** — 72/72 · 1,824/1,824 tokens
- **Later Colab control · Stage 11** — 1,462.28 / 59.95 ms

## Reading and rationale

- [FastServe](https://arxiv.org/abs/2305.05920) — A long request can block shorter ones. Priority changes and preemption motivate the wait-cap experiments. Only the queueing idea transfers to our single GPU.
- [Vosti](https://arxiv.org/abs/2609.38981) — Changing a batch neighbor should not change the answer. Replaying the same prefix with different neighbors tests that assumption.
- [LLM-42](https://arxiv.org/abs/2601.17768) — Numerical agreement matters at the winning token. Recheck a sensitive prefix against a trusted reference before accepting an optimization.
- [FlashInfer](https://arxiv.org/abs/2501.01005) — Attention and cache updates repeat at every layer. This paper motivates testing memory layouts and graph-friendly kernels on the actual batch shapes.
- [Hybrid JIT-CUDA Graphs](https://arxiv.org/abs/2604.23467) — Repeated launches are a cost even for small batches. Capture stable shapes and check the end-to-end gain.
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) — A long prompt can delay streaming tokens. Chunking creates opportunities to decode between slices, at the cost of more launches.
- [Deadline-aware adaptive prefill](https://arxiv.org/abs/2609.07883) — Choosing prompt chunks from the time left until the next token lets us test whether a deadline rule beats fixed slices.
- [VelServe](https://arxiv.org/abs/2611.18392) — The worst pause is sensitive to jitter. Measure tail cost before allowing extra prompt work.
- [Reservoir](https://arxiv.org/abs/2612.10091) — Reserving slack may protect a stream, but our worst-gap metric cannot credit shorter gaps against an earlier long one.

[Next · Cross-host validation](Stage11.md)
