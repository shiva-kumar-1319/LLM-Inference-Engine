# 15. Correctness repair

[Project overview](../README.md)

The revised run improved first-token time while the worst gap barely changed. Profile the decode path separately.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
15 · Original | 1,154.40 | 28.00 | Exact · slower
15 · Revision | 1,044.76 | 27.98 | Separate rerun

![Final Stage 18 comparison for context](../results/latency.svg)

## 15.1 Reproduce the mismatch

Why did an exact public run miss one stress token? PyTorch’s numerical accuracy notes explain why changing tensor shape can affect a close greedy decision.

- **Observed** — Changing the width transition changed request 7 from token 22291 to 34502.
- **GPU / memory busy** — 30.49% / 26.74% · 311 samples
- **Peak device · mean power · clock · peak temperature** — 5517.0 MiB · 39.28 W · 930 MHz · 66.0 °C
- **15.1A** — Regenerate the reference tokens
- **15.1B** — Replay the same prefix under different widths
- **15.1C** — Compare layer outputs

## 15.2 Check attention widths

Can all active rows share one numerical path? Use the identical-prefix test to separate numerical drift from KV corruption.

- **Observed** — Fixed, grouped and multi-width alternatives each failed a regression before the 15.5A fix.
- **GPU / memory busy** — 92.33% / 73.17% · 231 samples
- **Peak device · mean power · clock · peak temperature** — 8615.0 MiB · 65.95 W · 1141 MHz · 80.0 °C
- **15.2A** — Test the original and fixed widths
- **15.2B** — Split by row width and check KV isolation
- **15.2C** — Compare multiple widths inside one graph

## 15.3 Reduce prefill work

Why is the first token late even on cache hits? Prefix reuse research motivates retaining KV segments and skipping output projections on intermediate chunks.

- **Observed** — 22 prompt tiles. The frozen path used 12 vocabulary calls versus 22. The grouped control still took 1,920.86 ms.
- **GPU / memory busy** — 79.58% / 62.56% · 183 samples
- **Peak device · mean power · clock · peak temperature** — 8845.0 MiB · 63.06 W · 1147 MHz · 81.0 °C
- **15.3A** — Count prompt tiles
- **15.3B** — Defer vocabulary projections
- **15.3C** — Retain only new KV segments

## 15.4 Measure admission delay

Does returning immediately at a slot release always help? Compare queue and service time separately to see what a scheduling change can affect.

- **Observed** — On the final run b9 waited about 1,152 ms to enter. Its first token took under 3 ms after admission.
- **GPU / memory busy** — 86.91% / 70.10% · 284 samples
- **Peak device · mean power · clock · peak temperature** — 8845.0 MiB · 65.51 W · 1134 MHz · 78.0 °C
- **15.4A** — Trace released slots
- **15.4B** — Test admission order
- **15.4C** — Sweep arrival boundaries

## 15.5 Protect the first gap

Why is a 20 ms graph replay insufficient? Fixed decode measurements isolate the gap between kernel time and committed tokens.

- **Observed** — The isolated four-row 128-token median was 19.97 ms. All three public maxima came from the first gap.
- **GPU / memory busy** — 78.24% / 62.09% · 507 samples
- **Peak device · mean power · clock · peak temperature** — 8319.0 MiB · 59.41 W · 1066 MHz · 81.0 °C
- **15.5A** — Resume with isolated irregular prompts
- **15.5B** — Compare repeated starts and pinned transfers
- **15.5C** — Profile graph widths

## 15.6 Freeze the candidate

Can the repair preserve exactness without a long queue? The same arrival sequence reveals how serial work affects the tail.

- **Revision selection** — Single-width attention with segmented KV and isolated irregular prompts passed 1,371/1,371 stress token checks.
- **Revision hardware** — 50.82% GPU busy · 42.92% memory busy · 8437.0 MiB peak · 55.82 W · 800 samples
- **Observed** — 8,782/8,782 IDs matched. One stress median increased from 2,735 to 8,034 ms versus the Stage 10 control.
- **GPU / memory busy** — 68.54% / 56.28% · 2562 samples
- **Peak device · mean power · clock · peak temperature** — 9091.0 MiB · 64.51 W · 1301 MHz · 79.0 °C
- **15.6A** — Screen policies
- **15.6B** — Check regressions and repeat
- **15.6C** — Freeze and compare stress cases

## 15.7 Paired T4 decision

Did the correctness fix also improve both latencies? Use the same GPU session for both controls. NVIDIA busy samples measure activity over time, not peak FLOPS.

- **Targeted rerun** — 1,044.76 / 27.98 ms · 1824/1824 public tokens. See the separate rerun controls below.
- **Rerun control 15** — 1,170.93 / 26.48 ms
- **Rerun control 14** — 1,084.47 / 26.18 ms
- **Rerun diagnosis** — b9 waited 1,042.07 ms for a slot. First decode gap 27.98 ms, later maximum 23.06 ms. Neither target met.
- **Revision hardware** — 59.75% GPU busy · 50.02% memory busy · 9061.0 MiB peak · 64.23 W · 379 samples
- **Observed** — Stage 14 control 1,070.45 / 26.68 ms. Stage 15 1,154.40 / 28.00 ms. All 1,824 public IDs matched. Hold.
- **GPU / memory busy** — 61.20% / 50.92% · 405 samples
- **Peak device · mean power · clock · peak temperature** — 9255.0 MiB · 64.77 W · 1365 MHz · 78.0 °C
- **15.7A** — Check held-out and reversed requests
- **15.7B** — Rotate five variants across three trials
- **15.7C** — Verify token IDs and tail metrics

## Reading and rationale

- [PyTorch numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html) — Changing a batched operation can change reduction order. Exact IDs take priority over small logit error.
- [CoRun · August 2026](https://arxiv.org/abs/2608.14376) — Use fixed decode shapes and isolated prefill as controls for batch-dependent rounding. Repeatability still needs comparison with the pinned greedy oracle.
- [LLM Query Scheduling with Prefix Reuse and Latency Constraints](https://arxiv.org/abs/2502.04677) — FIFO and longest-prefix policies can both miss deadlines. Include age and completion cost when valuing a hit.
- [Sarathi-Serve · OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) — Use a chunk budget to test whether a new prompt can coexist with decoding. Our measured tile already costs more than the gap target.
- [VelServe · November 2026](https://arxiv.org/abs/2611.18392) — Reserve time for the measured tail of prediction errors. Our worst stream gap is stricter than an average token deadline.
- [NVIDIA utilization definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) — Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.

[Next · Critical path](Stage16.md)
