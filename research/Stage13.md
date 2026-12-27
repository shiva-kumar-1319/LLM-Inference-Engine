# 13. Queue regression

[Project overview](../README.md)

The queue regression blocked promotion. Compare waiting time with GPU service time.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
13 · Candidate | 1,045.57 | 25.66 | Hold · queue regression

![Final Stage 18 comparison for context](../results/latency.svg)

## 13.1 Rebuild the control

Where does the slowest request wait? Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.

- **A · B · C** — A checked the pinned T4. B found 1,013.72 ms waiting in a 1,038.09 ms Stage 12 replay. C found the first gap largest.
- **GPU / memory busy** — 29.76% / 25.95% · 494 samples
- **Device peak · power · clock · peak temperature** — 4529.0 MiB · 37.43 W · 932.04 MHz · 65.0 °C
- **GPU busy by cell** — A 28.82% · B 37.5% · C 84.5%

## 13.2 Measure real costs

Can a prompt tile fit between tokens? Use a chunk budget to test whether a new prompt can coexist with decoding. Our measured tile already costs more than the gap target.

- **A · B · C** — A profiled eager layers. B measured 19.93 ms decode versus 27.98–30.72 ms for one tile. C estimated component savings.
- **GPU / memory busy** — 82.69% / 69.52% · 29 samples
- **Device peak · power · clock · peak temperature** — 4529.0 MiB · 63.51 W · 1349.49 MHz · 67.0 °C
- **GPU busy by cell** — A 40.0% · B 93.58% · C 16.0%

## 13.3 Transfer the cache

Can we speed the first gap? Use fixed decode shapes and isolated prefill as controls for batch-dependent rounding. Repeatability still needs comparison with the pinned greedy oracle.

- **A · B · C** — A measured layer copies. B tried direct writes. C found stacking best at 24.91 ms median worst gap over ten starts.
- **GPU / memory busy** — 94.96% / 77.03% · 124 samples
- **Device peak · power · clock · peak temperature** — 4529.0 MiB · 66.58 W · 1256.13 MHz · 75.0 °C
- **GPU busy by cell** — A 24.0% · B 85.53% · C 97.61%

## 13.4 Reduce decode work

Can isolated improvements survive exactness checks? Changing a batched operation can change reduction order. Exact IDs take priority over small logit error.

- **A · B · C** — A measured 19.67 ms combined decode. B tested combined rotary and storage. C kept four initially exact variants.
- **GPU / memory busy** — 91.57% / 72.68% · 234 samples
- **Device peak · power · clock · peak temperature** — 9275.0 MiB · 65.56 W · 1120.9 MHz · 81.0 °C
- **GPU busy by cell** — A 85.68% · B 0.5% · C 93.27%

## 13.5 Release slots

Which policy serves late arrivals? Use only visible arrivals to compare admission and prefix retention together. The paper does not predict our T4 runtimes.

- **A · B · C** — A compared eight settings. B varied deferral caps. C froze packed projections, FP32 KV, stacked handoff and cache-hit priority.
- **GPU / memory busy** — 90.41% / 71.03% · 489 samples
- **Device peak · power · clock · peak temperature** — 9343.0 MiB · 65.49 W · 1115.22 MHz · 78.0 °C
- **GPU busy by cell** — A 98.54% · B 85.12% · C 88.12%

## 13.6 Reject expensive verification

Does verification fit a 22 ms gap? Reserve time for the measured tail of prediction errors. Our worst stream gap is stricter than an average token deadline.

- **A · B · C** — A measured at least 61.94 ms worst verification. B disabled drafts. C found exact outputs across 18 candidate stress replays, with two TTFT regressions.
- **GPU / memory busy** — 73.62% / 59.55% · 593 samples
- **Device peak · power · clock · peak temperature** — 9345.0 MiB · 63.04 W · 1229.21 MHz · 78.0 °C
- **GPU busy by cell** — A 43.5% · B 85.17% · C 73.58%

## 13.7 Decide on promotion

Did one candidate meet every target? Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.

- **A · B · C** — A ran 30 timed replays with sampling off. B checked medians. C held promotion. Stage 12 paired control was 1,120.09 / 26.64 ms. Raw ZIP unavailable.
- **GPU / memory busy** — 82.13% / 62.35% · 23 samples
- **Device peak · power · clock · peak temperature** — 9415.0 MiB · 62.84 W · 1102.83 MHz · 78.0 °C
- **GPU busy by cell** — A 94.21% · B 49.5% · C 0.0%

## Reading and rationale

- [NVIDIA utilization definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) — Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.
- [Sarathi-Serve · OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) — Use a chunk budget to test whether a new prompt can coexist with decoding. Our measured tile already costs more than the gap target.
- [CoRun · August 2026](https://arxiv.org/abs/2608.14376) — Use fixed decode shapes and isolated prefill as controls for batch-dependent rounding. Repeatability still needs comparison with the pinned greedy oracle.
- [PyTorch numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html) — Changing a batched operation can change reduction order. Exact IDs take priority over small logit error.
- [HAServe · May 2026](https://arxiv.org/abs/2605.08581) — Use only visible arrivals to compare admission and prefix retention together. The paper does not predict our T4 runtimes.
- [LLM Query Scheduling with Prefix Reuse and Latency Constraints](https://arxiv.org/abs/2502.04677) — FIFO and longest-prefix policies can both miss deadlines. Include age and completion cost when valuing a hit.
- [VelServe · November 2026](https://arxiv.org/abs/2611.18392) — Reserve time for the measured tail of prediction errors. Our worst stream gap is stricter than an average token deadline.

[Next · Stress testing](Stage14.md)
