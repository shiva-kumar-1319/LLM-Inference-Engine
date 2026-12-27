# 12. T4 experiments

[Project overview](../README.md)

The candidate passed the public checks but missed the latency goals. Investigate queue delay before changing kernels.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
12 · Candidate | 1,102.40 | 25.75 | Colab · exact public

![Final Stage 18 comparison for context](../results/latency.svg)

## 12.1 Calibrate the actual T4

The advertised hardware peaks cannot tell us where a replay spends time. Measure sustainable rates on the assigned T4 before interpreting the hardware limits.

- **Measured result** — A verified the T4, pinned weights and fresh references. B measured 233.31 GB/s device copy and up to 25.15 FP16 TFLOP/s for the tested matrix shapes. C measured 20.91 ms host and 20.85 ms CUDA stream time for the isolated four-stream step.
- **GPU / memory busy** — 24.4% / 20.9% · 317 samples
- **Device peak / mean power** — 4785.0 MiB / 32.7 W
- **Per-cell GPU busy** — A 22.6% · B 91.0% · C 82.8%

## 12.2 Bound admission and prefill waits

The 24-request tail spent approximately 5.8 seconds waiting before prompt processing began. Separate queue and prefill waits so a slower policy cannot hide behind a fast kernel.

- **Measured result** — A repeated 8, 9, 16 and 24 requests. B tested 0, 1, 2, 4, 8 and 64 deferrals. Zero won the 9- and 24-request sweep. C compared deferrals for groups of longer-running streams with age-based ordering. The selected guard still allows 64 rounds in its protected case.
- **GPU / memory busy** — 86.9% / 71.4% · 415 samples
- **Device peak / mean power** — 4801.0 MiB / 66.4 W
- **Per-cell GPU busy** — A 85.7% · B 87.3% · C 87.5%

## 12.3 Shorten decode

Even an isolated 20 ms step can overrun an 18 ms gap. Test faster execution shapes and check whether rounding changes the winning token.

- **Measured result** — A measured graph shapes for 1, 2, 4 and 8 streams. B tested stacked KV writes and fused RMSNorm. C rejected the 18.31 ms fused path because request 4 changed at token 21 under both row orders. Compact graphs later changed request 1 at token 18.
- **GPU / memory busy** — 77.6% / 64.8% · 116 samples
- **Device peak / mean power** — 4823.0 MiB / 62.6 W
- **Per-cell GPU busy** — A 85.2% · B 30.8% · C 93.7%

## 12.4 Make room for first tokens

Twelve arrivals compete for eight slots. Four requests must finish before all twelve can start. Measure how quickly grouped work releases slots while protecting existing streams.

- **Measured result** — A screened grouping, reuse and admission choices. B retried after adding a missing rotary import. All four packed pairs matched, but 16–128 token mixed steps took 23.12–37.99 ms at P95. C tested two more synchronized-stream policies. The earliest first completion in screening took 1,085.09 ms, already later than the 740 ms final Burst deadline.
- **GPU / memory busy** — 91.2% / 69.8% · 175 samples
- **Device peak / mean power** — 5349.0 MiB / 65.7 W
- **Per-cell GPU busy** — A 98.1% · B 51.2% · C 96.1%

## 12.5 Gate speculative work on gap cost

Several simultaneous commits cannot undo a long silence before verification. Time rollback and verification before allocating a second model.

- **Measured result** — A measured one- and two-proposal verification including a cache snapshot and rollback. Medians were 43.75 and 43.14 ms. B evaluated lookup opportunities offline. C disabled the optional 0.5B draft because even verification alone exceeded 18 ms in this implementation.
- **GPU / memory busy** — 24.4% / 18.7% · 10 samples
- **Device peak / mean power** — 5349.0 MiB / 45.6 W
- **Per-cell GPU busy** — A 39.7% · B 3.0% · C 0.0%

## 12.6 Test generalization

A winning optimization may rely on repeated prompts, a particular neighbor or a fixed output length. Freeze the winning exact policy before creating fresh prompts. Compare policies in alternating order.

- **Measured result** — A screened four finalists and froze the only exact one. B generated 12- and 17-request traces after freezing. C alternated Stage 10 and Stage 12 for three repetitions on five traces. Stage 12 matched 234/234 requests. Stage 10 matched 233/234.
- **GPU / memory busy** — 74.9% / 61.0% · 755 samples
- **Device peak / mean power** — 5365.0 MiB / 63.6 W
- **Per-cell GPU busy** — A 85.7% · B 56.5% · C 73.7%

## 12.7 Decide on one engine

Results from different policies cannot be combined into one score. Compare one fixed engine against both controls and independently check every host commit.

- **Measured result** — A timed 18 public replays with a fresh engine after warmup. B recomputed metrics from host arrivals and commits. C applied the promotion decision. All 5,472 public comparisons across the three variants matched. The stress regression gate failed.
- **GPU / memory busy** — 62.9% / 53.1% · 427 samples
- **Device peak / mean power** — 5435.0 MiB / 66.4 W
- **Per-cell GPU busy** — A 63.3% · B 27.0% · C 0.0%

## Reading and rationale

- [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/) — Use the rated bandwidth, memory and FP16 throughput as reference points. Measure the sustained limits on the assigned GPU.
- [FlashInfer](https://arxiv.org/abs/2501.01005) — Attention and cache updates repeat at every layer. This paper motivates testing memory layouts and graph-friendly kernels on the actual batch shapes.
- [Batch-one decode utilization](https://arxiv.org/abs/2605.30571) — A memory-heavy kernel may still leave bandwidth idle. Compare real transfer rates with a local copy benchmark.
- [FastServe](https://arxiv.org/abs/2305.05920) — A long request can block shorter ones. Priority changes and preemption motivate the wait-cap experiments. Only the queueing idea transfers to our single GPU.
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) — A long prompt can delay streaming tokens. Chunking creates opportunities to decode between slices, at the cost of more launches.
- [Deadline-aware adaptive prefill](https://arxiv.org/abs/2609.07883) — Choosing prompt chunks from the time left until the next token lets us test whether a deadline rule beats fixed slices.
- [Decode-latency feedback prefill](https://arxiv.org/abs/2609.38386) — Feedback could adapt chunk size to changing load. Test on new traces because a controller can overfit.
- [GQA](https://arxiv.org/abs/2305.13245) — Qwen shares two KV heads across 12 query heads. This explains why cache capacity and attention traffic differ from ordinary multi-head attention.
- [CoRun](https://arxiv.org/abs/2608.14376) — Fixed shapes trade extra padding for more regular execution. The batch-eight mismatch makes determinism worth measuring.
- [Hybrid JIT-CUDA Graphs](https://arxiv.org/abs/2604.23467) — Repeated launches are a cost even for small batches. Capture stable shapes and check the end-to-end gain.
- [SGLang · RadixAttention](https://arxiv.org/abs/2312.07104) — Matching prefixes can share previously computed KV state. Near matches test whether reuse stops at the correct boundary. Our prototype uses a dictionary of exact tiles.
- [VelServe](https://arxiv.org/abs/2611.18392) — The worst pause is sensitive to jitter. Measure tail cost before allowing extra prompt work.
- [BlockLock](https://arxiv.org/abs/2611.06977) — Fixed geometry may help a grouped prefill preserve the greedy answer. Test neighbor and slot changes directly.
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — A target pass can verify several proposals. We measure the longest verification pause because good average throughput can still hide a bad gap.
- [SpecRouter](https://arxiv.org/abs/2612.00644) — Drafting saves time only when acceptance offsets its cost. Use the gap budget as a veto before looking at average gains.
- [PagedAttention](https://arxiv.org/abs/2309.06180) — Unequal contexts waste padded memory. Fixed-size blocks let us study reuse, fragmentation and the extra work of mapping each token.
- [Vosti](https://arxiv.org/abs/2609.38981) — Changing a batch neighbor should not change the answer. Replaying the same prefix with different neighbors tests that assumption.
- [LLM-42](https://arxiv.org/abs/2601.17768) — Numerical agreement matters at the winning token. Recheck a sensitive prefix against a trusted reference before accepting an optimization.

[Next · Queue regression](Stage13.md)
