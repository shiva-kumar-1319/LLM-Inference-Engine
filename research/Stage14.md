# 14. Stress testing

[Project overview](../README.md)

A stress mismatch invalidated the faster candidate. Restore exact decisions before chasing speed.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
14 · Candidate | 1,040.90 | 27.24 | Stress mismatch

![Final Stage 18 comparison for context](../results/latency.svg)

## 14.1 Restore the evidence

The raw archive expired and the executed comparison arm is uncertain. Changing a batched operation can change reduction order. Exact IDs take priority over small logit error.

- **Observed** — All five initial controls matched. Stage 13 opened at 987.52 / 23.34 ms. The final paired control is the appropriate comparison.
- **GPU / memory busy** — 39.33% / 33.79% · 454 samples
- **Peak device · mean power · mean SM · peak temperature** — 6719.0 MiB · 45.11 W · 1086 MHz · 69.0 °C
- **Plan 14.1A** — Freeze Stage 10, 11, 12 and 13 code and policy hashes. Run the pinned oracle and sensitive prefixes on one T4.
- **Plan 14.1B** — Replay matched warmups, arrival orders and fresh caches. Log admission, tile spans, accepted prefix length, first commit, last commit and slot release.
- **Plan 14.1C** — Save checksummed artifacts after each level. Independently recompute every ID, guard and percentile before tuning.

## 14.2 Find why the ninth request waited

Nine-request median TTFT rose from 339.19 to 498.52 ms. The specific cause remains open. Use only visible arrivals to compare admission and prefix retention together. The paper does not predict our T4 runtimes.

- **Observed** — The nine-request case varied with ordering. The Stage 13 boundary sweep gave 350 ms, while one fair-order test reached 483 ms.
- **GPU / memory busy** — 84.92% / 68.98% · 217 samples
- **Peak device · mean power · mean SM · peak temperature** — 6723.0 MiB · 64.33 W · 1231 MHz · 79.0 °C
- **Plan 14.2A** — Replay 7–12 requests around the eight-slot boundary. Vary offsets, output budgets and reuse independently. Log the rank-setting request and time of the first slot release.
- **Plan 14.2B** — Cross cache-hit priority on/off with row/stack copies in a 2×2 test, keeping precision, slots, age and graph shapes identical.
- **Plan 14.2C** — Compare FIFO, oldest-first and minimum predicted maximum wait using only arrived work. Penalize age and bound bypasses. Reject improvements that move the delay to other requests.

## 14.3 Replace the fixed budget

A 16 ms budget cannot exceed a cost that already includes 20 ms plus decode. Reserve time for the measured tail of prediction errors. Our worst stream gap is stricter than an average token deadline.

- **Observed** — Two adaptive variants produced 18 instead of 19 at token 21. Public accuracy alone missed this failure.
- **GPU / memory busy** — 91.12% / 71.37% · 174 samples
- **Peak device · mean power · mean SM · peak temperature** — 6723.0 MiB · 65.31 W · 1110 MHz · 80.0 °C
- **Plan 14.3A** — Estimate conditional upper costs for first decode, later decode, exact hit and prefill by active count and cache depth. Use held-out positive residuals to set a reserve.
- **Plan 14.3B** — For each live stream compute remaining time until its next target. Admit a tile only if the predicted joint step plus reserve fits the smallest remaining time. Use conservative fallback for sparse data.
- **Plan 14.3C** — Compare immediate service, bounded deferral and completion-first when slack is negative. Enforce progress and measure Pressure TTFT and both makespans.

## 14.4 Shorten the first gap

The 19.67 ms isolated median left 2.33 ms for all other work, without tail margin. Use fixed decode shapes and isolated prefill as controls for batch-dependent rounding. Repeatability still needs comparison with the pinned greedy oracle.

- **Observed** — 30 starts each. Stacked and reusable-buffer median worst gaps were 24.88 and 24.74 ms. The latter peaked at 33.90 ms.
- **GPU / memory busy** — 97.61% / 78.64% · 297 samples
- **Peak device · mean power · mean SM · peak temperature** — 6723.0 MiB · 66.03 W · 1135 MHz · 78.0 °C
- **Plan 14.4A** — Trace the production graph with separate host and CUDA timestamps for first commit, KV ready, transfer, graph replay and next commit.
- **Plan 14.4B** — Compare reusable stacked buffers with direct per-slot writes. Test partially occupied and recycled slots. Emit ready tokens immediately.
- **Plan 14.4C** — Run at least 30 warmed starts per finalist. Compare first and later maxima separately and reject any token drift or delayed first emission.

## 14.5 Reduce prompt and decode cost

A 128-token tile already exceeds 22 ms by itself. Use a chunk budget to test whether a new prompt can coexist with decoding. Our measured tile already costs more than the gap target.

- **Observed** — The 128-token tile took 29.50 ms. Chunk 64 failed a sensitive test. Direct KV writes with cache-hit priority won development selection.
- **GPU / memory busy** — 80.27% / 65.08% · 411 samples
- **Peak device · mean power · mean SM · peak temperature** — 9279.0 MiB · 65.45 W · 1237 MHz · 78.0 °C
- **Plan 14.5A** — Profile captured execution at fixed geometry. Compare the output head, packed projections and persistent KV independently. Measure active memory with only the selected engine resident.
- **Plan 14.5B** — Test 32 and 64 token tiles solely as candidates against the 128-token oracle. Reject any mismatch including previously sensitive near-ties. Test useful prefix retention on partial matches.
- **Plan 14.5C** — Try mixed execution only if measured joint time fits the reserve. Otherwise test finishing existing streams earlier to release slots. No extra draft model while verification exceeds budget.

## 14.6 Disprove the candidate

A public win can hide losses under irregular arrivals. Changing a batched operation can change reduction order. Exact IDs take priority over small logit error.

- **Observed** — Candidate stress results were 523/524 requests and 5,939/5,940 tokens. The original nine-request case regressed by 2.75% versus Stage 10.
- **GPU / memory busy** — 70.86% / 57.98% · 1226 samples
- **Peak device · mean power · mean SM · peak temperature** — 9281.0 MiB · 62.43 W · 1269 MHz · 79.0 °C
- **Plan 14.6A** — Freeze one policy and its single-change ablation before drawing fresh traces. Repeat six prior cases and add held-out 9- and 17-request bursts with offsets near release boundaries.
- **Plan 14.6B** — Check prompt lengths 1–768, outputs 1–64, 768+64, EOS continuation, ties, mixed steady streams, different neighbors, nearly identical prompts, and cache reset.
- **Plan 14.6C** — Alternate candidate and controls over at least ten diagnostic pairs for unstable cases. Report paired deltas and ranges. Any mismatch disqualifies the path. Keep inconclusive results open.

## 14.7 Validate on the competition clocks

The same engine must win on both traces. Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.

- **Observed** — 36 public replays. All 1,824 optimized IDs matched. The paired Stage 13 control won at 1,037.63 / 25.66 ms. No promotion. Hardware sampling was off for final trials.
- **Stage 15 paired control** — 1,070.45 / 26.68 ms. The original session is shown above.
- **GPU / memory busy** — 88.09% / 68.00% · 21 samples
- **Peak device · mean power · mean SM · peak temperature** — 9351.0 MiB · 61.54 W · 1107 MHz · 78.0 °C
- **Plan 14.7A** — Monitor a separate pass per level at 250 ms. Record GPU and memory busy, clocks, power, temperature, sample count, allocated and reserved MiB. Stop sampling before official-style timing.
- **Plan 14.7B** — Run FIFO, frozen candidate, single-change ablation and paired controls three times on both traces. Apply nearest-rank P95 per trial then median. Repeat on another T4 session if available.
- **Plan 14.7C** — Require exact IDs, official guards, lower paired public medians and no stress median regression against the designated control on all six cases. Archive raw results before releasing the GPU.

## Reading and rationale

- [PyTorch numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html) — Changing a batched operation can change reduction order. Exact IDs take priority over small logit error.
- [NVIDIA utilization definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) — Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.
- [HAServe · May 2026](https://arxiv.org/abs/2605.08581) — Use only visible arrivals to compare admission and prefix retention together. The paper does not predict our T4 runtimes.
- [LLM Query Scheduling with Prefix Reuse and Latency Constraints](https://arxiv.org/abs/2502.04677) — FIFO and longest-prefix policies can both miss deadlines. Include age and completion cost when valuing a hit.
- [VelServe · November 2026](https://arxiv.org/abs/2611.18392) — Reserve time for the measured tail of prediction errors. Our worst stream gap is stricter than an average token deadline.
- [Stable Token-level Scheduling · October 2026](https://arxiv.org/abs/2610.17689) — Adapt the decision to recent step times. Discard serverless and multi-device assumptions.
- [CoRun · August 2026](https://arxiv.org/abs/2608.14376) — Use fixed decode shapes and isolated prefill as controls for batch-dependent rounding. Repeatability still needs comparison with the pinned greedy oracle.
- [Sarathi-Serve · OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) — Use a chunk budget to test whether a new prompt can coexist with decoding. Our measured tile already costs more than the gap target.

[Next · Correctness repair](Stage15.md)
