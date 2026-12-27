# 7. GPU profiling

[Project overview](../README.md)

Measure a whole decode round. Per-token throughput alone hides the time a stream waits for the batch.

```mermaid
flowchart LR
  P[Prefill] -->|KV cache| G[GPU] --> D[Decode]
  D -->|next token| G
```

## 7.1 Decode throughput

Does every new stream require another full weight pass? Increase batch size at a fixed context to measure how much work streams share.

- **512-token context** — GPU median · tokens/s
- **Batch 1** — 50.15 ms · 20.91
- **Batch 2** — 35.61 ms · 56.37
- **Batch 4** — 34.63 ms · 113.40
- **Batch 8** — 35.34 ms · 221.99

## 7.2 Batching speedup

What does parallel execution save? Compare the same four requests together and one at a time.

- **4 sequential requests** — 196.71 ms
- **4 batched requests** — 49.42 ms
- **Speedup** — 3.98× · 74.9% less time

## 7.3 Padding

Why does a mixed batch waste memory? Count what is actually used before choosing a different KV layout.

- **Lengths** — 16, 24, 32, 48
- **Unused slots** — 72 of 192 · 37.5%
- **Extra dense memory** — 1.969 MiB

## 7.4 Controlled decode

Can a good median conceal slow steps? Repeat at fixed context and report P95 alongside throughput.

- **512-token context** — Median · P95
- **Batch 1** — 39.94 · 47.76 ms
- **Batch 4** — 35.32 · 57.75 ms
- **Batch 8** — 37.05 · 64.96 ms
- **Batch 8 throughput** — 215.92 tokens/s

## 7.5 Prefill cost

How much prompt work fits between commits? Hold the existing prefix constant and change only the new slice.

- **Existing prefix** — 256 tokens
- **64 more tokens** — 39.88 ms median
- **128 more tokens** — 41.06 ms median
- **256 more tokens** — 50.68 ms median
- **512 more tokens** — 93.82 ms median

## Reading and rationale

- [GQA](https://arxiv.org/abs/2305.13245) — Qwen shares two KV heads across 12 query heads. This explains why cache capacity and attention traffic differ from ordinary multi-head attention.
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) — A long prompt can delay streaming tokens. Chunking creates opportunities to decode between slices, at the cost of more launches.
- [PagedAttention](https://arxiv.org/abs/2309.06180) — Unequal contexts waste padded memory. Fixed-size blocks let us study reuse, fragmentation and the extra work of mapping each token.

[Next · Scheduling](Stage08.md)
