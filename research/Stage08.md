# 8. Scheduling

[Project overview](../README.md)

The scheduler used estimated costs. Real replay was needed to test the gap budget.

```mermaid
flowchart LR
  P[Prefill] -->|KV cache| G[GPU] --> D[Decode]
  D -->|next token| G
```

## 8.1 Decode first

Which request should run first? Switch the order and measure when a waiting decode becomes ready.

- **Existing streams** — 4 requests
- **Prefill first · decode ready** — 67.73 ms
- **Decode first · decode ready** — 31.38 ms
- **Earlier by** — 36.35 ms · 53.7%

## 8.2 Gap budget

What breaks an 85 ms experimental gap budget? Time decode with different amounts of competing prompt work.

- **8.2.1 · Decode only** — 39.83 ms P95
- **With 64-token chunk** — 84.84 ms P95
- **With 512-token chunk** — 162.52 ms P95
- **8.2.2 · Additive estimate** — 32 tokens at 85 ms
- **8.2.3 · Batch × chunk** — 4 × 4 settings
- **8.2.4 · Added delay at 256** — 46–47 ms
- **8.2.5 · Adaptive simulation** — 2,080 tokens

## 8.3 Adaptive chunks

Can spare time do useful work? Choose the largest estimated safe chunk, deferring it when none fit.

- **Simulation** — Largest chunk within budget
- **Fixed 32 / 64** — 352 / 512 tokens
- **Fixed 128 / 256** — 1,152 / 1,536 tokens
- **Adaptive** — 2,080 tokens · 1 deferral

## 8.4 Admission

Can a short request avoid a long queue? Compare FIFO and length-aware admission, including the padding they create.

- **8.4.1 · Isolated P95** — 55.37–173.45 ms
- **8.4.2 · Mean TTFT estimate** — 222.70 → 179.66 ms
- **8.4.3 · Full padded batch** — 748.20 ms median
- **8.4.4 · Padding efficiency** — 54.17% → 81.25%
- **8.4.5 · Within 250 ms** — FIFO 2/4 · shortest 3/4

## 8.5 Scheduler prototype

Do the rules work over multiple steps? Track remaining prompt tokens and available budget as the active set changes.

- **8.5.1 · Batch 4 at 85 ms** — 128-token chunk
- **8.5.2 · Stateful run** — 1,664 tokens · 13 steps
- **8.5.3 · Fixed 128 vs adaptive** — Both 844.06 ms estimated
- **8.5.4 · Robustness** — 16 batch/budget pairs
- **8.5.5 · Dynamic stress** — 15 cycles vs 17 fixed 256
- **Estimated violations** — 0 across tested policies

## Reading and rationale

- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) — A long prompt can delay streaming tokens. Chunking creates opportunities to decode between slices, at the cost of more launches.
- [Deadline-aware adaptive prefill](https://arxiv.org/abs/2609.07883) — Choosing prompt chunks from the time left until the next token lets us test whether a deadline rule beats fixed slices.
- [FastServe](https://arxiv.org/abs/2305.05920) — A long request can block shorter ones. Priority changes and preemption motivate the wait-cap experiments. Only the queueing idea transfers to our single GPU.
- [Lightweight scheduling](https://arxiv.org/abs/2610.15899) — The queue policy must be cheap enough to run on every step. Compare simple rules on the same hardware.

[Next · Engine and KV cache](Stage09.md)
