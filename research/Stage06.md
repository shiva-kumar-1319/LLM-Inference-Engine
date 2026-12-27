# 6. Chunked prefill

[Project overview](../README.md)

A 768-token prefill occupied the GPU for 194.96 ms. Smaller chunks let decode work resume sooner.

```mermaid
xychart-beta
  x-axis "Prompt tokens" [128, 256, 512, 768]
  y-axis "GPU ms" 0 --> 200
  bar [53.57, 69.35, 125.51, 194.96]
```

## 6.1 Full prefill

How long can one prompt block a stream? Time full prompts first to establish the cost of an uninterrupted forward pass.

- **128 tokens** — 53.57 ms GPU
- **256 tokens** — 69.35 ms GPU
- **512 tokens** — 125.51 ms GPU
- **768 tokens** — 194.96 ms GPU
- **6× longer prompt** — 3.64× GPU time

## 6.2 Chunk sizes

Can a long prompt yield the GPU sooner? Sweep chunk size to trade shorter interruptions against repeated launches.

- **768-token input** — Total time by chunk size
- **32 · 24 calls** — 1,386.77 ms
- **64 · 12 calls** — 602.64 ms
- **128 · 6 calls** — 378.51 ms
- **256 · 3 calls** — 222.67 ms
- **512 · 2 calls** — 222.29 ms
- **768 · 1 call** — 218.94 ms
- **Separate peak memory test** — 31.28 to 245.83 MiB

## 6.3 KV block simulation

How much cache sits empty? Compare fixed lengths with small blocks for the same live tokens.

- **Live tokens** — 120
- **Dense storage** — 192 slots · 5.25 MiB
- **16-token blocks** — 128 slots · 3.50 MiB
- **Memory saved** — 1.75 MiB · 33.33%

## Reading and rationale

- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) — A long prompt can delay streaming tokens. Chunking creates opportunities to decode between slices, at the cost of more launches.
- [PagedAttention](https://arxiv.org/abs/2309.06180) — Unequal contexts waste padded memory. Fixed-size blocks let us study reuse, fragmentation and the extra work of mapping each token.

[Next · GPU profiling](Stage07.md)
