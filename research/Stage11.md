# 11. Cross-host validation

[Project overview](../README.md)

Both hosts passed token checks. Keep their timings separate because replay costs differ.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
11 · Development | 1,207.99 | 31.69 | Kaggle
11 · Validated | 1,124.42 | 29.90 | Colab · exact

![Final Stage 18 comparison for context](../results/latency.svg)

## 11.1 Rebuild the control

A faster host can look like a faster engine. A checked pinned software and a single visible T4. B replayed Stage 10. C separated time to admit, prefill and commit so we could locate waiting.

- **Evidence** — The initial Kaggle control measured 1,502.41 / 60.73 ms. Use the paired final controls above for comparison.

## 11.2 Find the safe GPU path

A small floating-point change can flip an almost tied greedy prediction. A profiled buffers. B compared attention paths. C checked mixed lengths and sensitive tokens before accepting speed gains.

- **Evidence** — The fast path failed s0 at token 16. The selected math path used FP32 reductions with FP16 weights. Its isolated medians were 20.24 and 21.01 ms.

## 11.3 Share work across requests

Separate prompt passes can hold up all four streaming requests. A grouped equal-length prompts. B measured mixed decode and prefill graphs. C screened policies in replay.

- **Evidence** — Groups of two and four matched. Mixed steps at 16, 32, 64 and 128 prompt tokens took 23.44, 24.06, 28.79 and 44.07 ms by median. Even the smallest exceeded 18 ms.

## 11.4 Protect the gap between tokens

A prompt that starts just before a decode deadline can stall the stream. A measured timing variation. B tried budgets of 14, 16 and 17.5 ms. C compared arrival order, aging and predicted slot release.

- **Evidence** — No measured mixed shape fit. The chosen policy can defer prompt work for up to 64 rounds in a long-prompt case. That protects streams but risks excessive first-token waits. The 16 ms setting is a scheduling parameter.

## 11.5 Reuse prefixes and test speculation

Repeated computation wastes time. A long verification pass can also create a single losing gap. A counted reusable 128-token prefixes. B tested prompt lookup. C forced acceptance lengths 0–4 to verify rollback.

- **Evidence** — Potential overlap was 1,024 Burst and 512 Pressure tokens. All five rollback checks passed. Maximum verification times exceeded 38 ms in each setting. The selected engine uses exact prefix reuse and skips speculation. Stage 9 already tested an uncached 0.5B draft.

## 11.6 Integrate and challenge the winner

A public gain can hide a regression when the queue grows. A combined graph replay, grouping, aging and per-replay KV reuse. B checked mixed and irregular traces. C compared the selected engine against Stage 10. Four repeated or nearly identical prompts tested cache isolation.

- **Evidence** — 61/61 additional requests matched for both variants. Some cases informed selection. The 24-request trace more than doubled P95 TTFT. Stress accuracy alone was insufficient.

## 11.7 Audit both hosts

Mean decode time and worst streaming gap answer different questions. A replayed three variants on two workloads three times each. B recomputed metrics from raw timestamps. C evaluated both thresholds together. A separate hosted Colab worker repeated the final comparison.

- **Evidence** — Per host, 5,472 token comparisons across variants passed including 1,824 optimized. The two hosts agreed on baseline tokens. Both public guard checks passed. Hidden behavior remains unknown.

## Reading and rationale

- [Batch-one decode utilization](https://arxiv.org/abs/2605.30571) — A memory-heavy kernel may still leave bandwidth idle. Compare real transfer rates with a local copy benchmark.
- [FlashInfer](https://arxiv.org/abs/2501.01005) — Attention and cache updates repeat at every layer. This paper motivates testing memory layouts and graph-friendly kernels on the actual batch shapes.
- [CoRun](https://arxiv.org/abs/2608.14376) — Fixed shapes trade extra padding for more regular execution. The batch-eight mismatch makes determinism worth measuring.
- [Hybrid JIT-CUDA Graphs](https://arxiv.org/abs/2604.23467) — Repeated launches are a cost even for small batches. Capture stable shapes and check the end-to-end gain.
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) — A long prompt can delay streaming tokens. Chunking creates opportunities to decode between slices, at the cost of more launches.
- [BlockLock](https://arxiv.org/abs/2611.06977) — Fixed geometry may help a grouped prefill preserve the greedy answer. Test neighbor and slot changes directly.
- [FastServe](https://arxiv.org/abs/2305.05920) — A long request can block shorter ones. Priority changes and preemption motivate the wait-cap experiments. Only the queueing idea transfers to our single GPU.
- [VelServe](https://arxiv.org/abs/2611.18392) — The worst pause is sensitive to jitter. Measure tail cost before allowing extra prompt work.
- [Deadline-aware adaptive prefill](https://arxiv.org/abs/2609.07883) — Choosing prompt chunks from the time left until the next token lets us test whether a deadline rule beats fixed slices.
- [Decode-latency feedback prefill](https://arxiv.org/abs/2609.38386) — Feedback could adapt chunk size to changing load. Test on new traces because a controller can overfit.
- [SGLang · RadixAttention](https://arxiv.org/abs/2312.07104) — Matching prefixes can share previously computed KV state. Near matches test whether reuse stops at the correct boundary. Our prototype uses a dictionary of exact tiles.
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — A target pass can verify several proposals. We measure the longest verification pause because good average throughput can still hide a bad gap.
- [SpecRouter](https://arxiv.org/abs/2612.00644) — Drafting saves time only when acceptance offsets its cost. Use the gap budget as a veto before looking at average gains.
- [LLM-42](https://arxiv.org/abs/2601.17768) — Numerical agreement matters at the winning token. Recheck a sensitive prefix against a trusted reference before accepting an optimization.
- [PagedAttention](https://arxiv.org/abs/2309.06180) — Unequal contexts waste padded memory. Fixed-size blocks let us study reuse, fragmentation and the extra work of mapping each token.
- [Vosti](https://arxiv.org/abs/2609.38981) — Changing a batch neighbor should not change the answer. Replaying the same prefix with different neighbors tests that assumption.

[Next · T4 experiments](Stage12.md)
