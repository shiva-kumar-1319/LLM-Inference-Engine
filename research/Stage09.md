# 9. Engine and KV cache

[Project overview](../README.md)

Batch eight changed a greedy token. A tie between IDs 18 and 19 exposed the risk of changing the execution shape.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
9.1 · Baseline | 8,239.23 | 402.86 | Colab
9.2 · Batched | 2,678.98 | 145.45 | Colab
9.3.4 · Adaptive V1 | 2,212.15 | 106.55 | Colab

![Final Stage 18 comparison for context](../results/latency.svg)

## 9.1 Baseline

How do we know a speedup is valid? Establish one greedy reference and timestamp every host-ready token.

- **9.1.1 · Engine contract** — 8 active slots
- **9.1.2 · Canary** — Tie and EOS passed
- **9.1.3 · Public Colab medians** — 3 runs per trace
- **Burst P95 TTFT** — 8,239.23 ms
- **Pressure P95 worst ITG** — 402.86 ms

## 9.2 Batched engine

Can streams share the same forward pass? Batch decode with KV state so the model can reuse past context.

- **9.2.1 · KV per token** — 28 KiB · 182 MiB at capacity
- **9.2.2 · Batch 4 decode** — 134.98 → 33.89 ms
- **9.2.3 · Mixed 8** — 4.49× faster · exact
- **9.2.4 · Burst P95 TTFT** — 2,678.98 ms
- **Pressure P95 worst ITG** — 145.45 ms

## 9.3 Adaptive replay

Can we improve both clocks together? Replay the same arrivals with fixed and adaptive prefill budgets.

- **Colab public traces** — Burst TTFT / Pressure ITG · ms
- **9.3.1 · Queue delays** — Late short requests stalled
- **9.3.2 · Fixed 256 sweep** — 2,179.68 / 118.26
- **9.3.3 · Diagnostic only** — 6,801.27 / 106.65
- **9.3.4 · Controlled fixed 256** — 2,444.09 / 121.74
- **Adaptive V1 · exact** — 2,212.15 / 106.55
- **Adaptive V2** — 2,271.68 / 147.46

## 9.4 Greedy accuracy

Why can an almost identical logit give different text? Force the same prefix and vary batching to isolate the first argmax change.

- **9.4.1 · Sensitive position 16** — 11 vs 323
- **9.4.2 · Random lengths** — 20/20 for each of 6 chunks
- **9.4.3 · Concurrent** — 25/26 exact
- **9.4.4 · Hybrid** — 26/26 · 537/537 tokens

## 9.5.1 Static KV slots

Will a fixed cache fit? Reserve eight slots and check reuse and isolation before changing attention.

- **Cache shape** — 28 × 8 × 2 × 832 × 128
- **K + V payload** — 182 MiB
- **Reuse and isolation** — Passed

## 9.5.2 Static vs dynamic

Is static storage faster? Compare identical decode shapes with and without dynamic cache growth.

- **A · Sensitive sequence** — 48/48 exact
- **Variable lengths** — 7/7 exact
- **B · Batch 4 median** — 45.41 → 36.52 ms
- **Batch 8 median** — 53.00 → 66.25 ms · slower

## 9.5.3 Paged memory

Can blocks be safely recycled? Stress random allocation, address translation and recovery.

- **A · Block pool** — 416 × 16 tokens
- **B · Real Qwen cache** — 8/8 exact · 98.81% utilized
- **C · Random operations** — 1,000 · 0 leaks or collisions

## 9.5.4 Triton attention

Can attention read pages directly? Compare synthetic errors with real layer outputs and greedy tokens.

- **A · Synthetic lengths** — 8/8 passed
- **B · Max error vs FP64** — 0.00000777 over 28 layers
- **C · Sensitive prompt** — 48/48 exact
- **D · 768-token median** — 37.66 → 30.80 ms
- **Exact comparisons** — 18/18

## 9.5.5 Batch-eight failure

Is a fast kernel safe at eight requests? Repeat the sensitive prefix and reject any path that changes the winner.

- **A · Paged median** — 31.77 ms
- **B · Validation** — 28/28 · 569/569 tokens
- **C · Batch 4** — 31.78 ms · exact
- **C · Batch 8** — 32.34 ms · 7/8 exact
- **D1 · Row 4, token 21** — 19 → 18 in 3/3 trials
- **D2 · Logit margin** — 0.0078125 → 0
- **D3 · Decision** — Exclude failing paged path

## 9.5.6 CUDA Graphs

Can we reduce host launch time? Capture stable GPU operations and compare replay with eager execution.

- **A · Host total** — 39.14 ms
- **B · Fixed KV buffers** — 182 MiB
- **C · Batch 1 replay** — 30.95 → 17.78 ms
- **D · Batch 4 replay** — 31.88 → 18.80 ms
- **E/F · Fused batch 1** — 17.55 ms · isolated step

## 9.5.7 Slot release

Can freeing a slot earlier improve the tail? Compare admission policies while keeping the engine fixed.

- **Burst screening** — P95 TTFT
- **FIFO** — 7,591.87 ms
- **Aging** — 8,031.78 ms
- **Predicted release** — 8,033.24 ms

## 9.5.8 Tail scheduling

How much slack should we reserve? Test timing variability against simple controls before adding a reserve.

- **Pressure screening** — Worst ITG
- **Fixed 256** — 321.33 ms
- **FIFO** — 295.80 ms
- **Tail-aware** — 181.67 ms
- **Reserve** — 206.91 ms

## 9.5.9 Mixed forward

Can one model call serve two kinds of work? Pack a prompt and a decode while keeping their attention boundaries separate.

- **64-token pair** — Median time
- **Sequential** — 117.84 ms
- **Packed** — 74.87 ms
- **Scope** — One pair, no trace score

## 9.5.10 Speculation

Can predictions reduce target calls? Measure accepted proposals and total time, including verification and rollback.

- **A · Prefix reuse** — 3 hits
- **B · Preemption** — 4 slices · exact token
- **C · Prompt lookup** — 17/36 accepted · 1,199 ms
- **D · 0.5B draft** — 29/53 accepted · 2,667 ms
- **E · Adaptive lookup** — 16/22 accepted · 1,239 ms
- **Scope** — One prompt · uncached draft

## 9.5.11 Kaggle control

Did integration actually help? Compare against the same-host baseline. Keep failures visible even when tokens match.

- **Serial decode** — Baseline → candidate
- **Burst TTFT** — 7,528.23 → 7,999.90 ms
- **Pressure worst ITG** — 299.49 → 312.79 ms
- **Exact public requests** — 72/72 · both metrics slower

## Reading and rationale

- [GQA](https://arxiv.org/abs/2305.13245) — Qwen shares two KV heads across 12 query heads. This explains why cache capacity and attention traffic differ from ordinary multi-head attention.
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) — A long prompt can delay streaming tokens. Chunking creates opportunities to decode between slices, at the cost of more launches.
- [FastServe](https://arxiv.org/abs/2305.05920) — A long request can block shorter ones. Priority changes and preemption motivate the wait-cap experiments. Only the queueing idea transfers to our single GPU.
- [Deadline-aware adaptive prefill](https://arxiv.org/abs/2609.07883) — Choosing prompt chunks from the time left until the next token lets us test whether a deadline rule beats fixed slices.
- [Vosti](https://arxiv.org/abs/2609.38981) — Changing a batch neighbor should not change the answer. Replaying the same prefix with different neighbors tests that assumption.
- [LLM-42](https://arxiv.org/abs/2601.17768) — Numerical agreement matters at the winning token. Recheck a sensitive prefix against a trusted reference before accepting an optimization.
- [PagedAttention](https://arxiv.org/abs/2309.06180) — Unequal contexts waste padded memory. Fixed-size blocks let us study reuse, fragmentation and the extra work of mapping each token.
- [FlashInfer](https://arxiv.org/abs/2501.01005) — Attention and cache updates repeat at every layer. This paper motivates testing memory layouts and graph-friendly kernels on the actual batch shapes.
- [Hybrid JIT-CUDA Graphs](https://arxiv.org/abs/2604.23467) — Repeated launches are a cost even for small batches. Capture stable shapes and check the end-to-end gain.
- [Lightweight scheduling](https://arxiv.org/abs/2610.15899) — The queue policy must be cheap enough to run on every step. Compare simple rules on the same hardware.
- [VelServe](https://arxiv.org/abs/2611.18392) — The worst pause is sensitive to jitter. Measure tail cost before allowing extra prompt work.
- [Reservoir](https://arxiv.org/abs/2612.10091) — Reserving slack may protect a stream, but our worst-gap metric cannot credit shorter gaps against an earlier long one.
- [SGLang · RadixAttention](https://arxiv.org/abs/2312.07104) — Matching prefixes can share previously computed KV state. Near matches test whether reuse stops at the correct boundary. Our prototype uses a dictionary of exact tiles.
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — A target pass can verify several proposals. We measure the longest verification pause because good average throughput can still hide a bad gap.
- [FlowPrefill](https://arxiv.org/abs/2602.16603) — Shorter interruption points could free the GPU sooner without paying for uniformly tiny chunks.

[Next · Graph replay](Stage10.md)
