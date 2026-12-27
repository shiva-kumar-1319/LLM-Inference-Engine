# 16. Critical path

[Project overview](../README.md)

Public token checks passed. A later mixed workload comparison exposed the limits of public-only testing.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
16 · Candidate | 998.36 | 26.23 | 1,824/1,824 public IDs

![Final Stage 18 comparison for context](../results/latency.svg)

## 16.1 Hardware calibration

What can this T4 sustain? Use the same Qwen revision, public inputs and exact greedy IDs before comparing runs.

- **Observed** — 233.24 GB/s device copy. First four slots released near 965, 986, 1117 and 1141 ms in one diagnostic.
- **GPU / memory busy** — 33.56% / 28.66% · 280 samples
- **Peak device · mean power · clock · peak temperature** — 7329.0 MiB · 38.78 W · 956 MHz · 64.0 °C
- **16.1A** — Validate controls
- **16.1B** — Benchmark DRAM and projections
- **16.1C** — Trace first releases

## 16.2 First decode

Can graph readiness fix the first gap? Separate repeated starts from the full Pressure replay.

- **Observed** — 150/150 short starts exact. Direct 23.14 ms, primed 23.33 ms.
- **GPU / memory busy** — 95.03% / 72.70% · 124 samples
- **Peak device · mean power · clock · peak temperature** — 7329.0 MiB · 66.92 W · 1073 MHz · 72.0 °C
- **16.2A** — Compare direct and stacked KV
- **16.2B** — Prime graphs
- **16.2C** — Keep compatible IDs on GPU

## 16.3 Memory and fusion

Can fewer launches and bytes improve decode? Validate reductions using close greedy decisions.

- **Observed** — 944.09 / 21.22 ms in a screen. Fusion failed token 19 in a regression test. Rejected.
- **GPU / memory busy** — 67.97% / 55.03% · 64 samples
- **Peak device · mean power · clock · peak temperature** — 7693.0 MiB · 57.67 W · 1144 MHz · 74.0 °C
- **16.3A** — Profile attention and projections
- **16.3B** — Compare FP16 KV
- **16.3C** — Fuse RMS normalization

## 16.4 Prefill tiles

Can we share projection work? Check first IDs before considering paired requests.

- **Observed** — 87.36 ms separate versus 46.92 ms paired. First IDs only. Different execution paths.
- **GPU / memory busy** — 89.75% / 68.89% · 36 samples
- **Peak device · mean power · clock · peak temperature** — 8139.0 MiB · 65.09 W · 1168 MHz · 76.0 °C
- **16.4A** — Time 128-token tiles
- **16.4B** — Pack QKV and MLP
- **16.4C** — Pair two independent prompts

## 16.5 Slot release

Does reordering alone meet 900 ms? Account for time blocked by the eight active slots.

- **Observed** — Best fixed-release estimate 915.03 ms. Immediate refill screen 1075.37 ms.
- **GPU / memory busy** — 95.58% / 73.11% · 72 samples
- **Peak device · mean power · clock · peak temperature** — 8139.0 MiB · 65.30 W · 1080 MHz · 79.0 °C
- **16.5A** — Enumerate fixed-release orders
- **16.5B** — Compare online estimates
- **16.5C** — Return at a release boundary

## 16.6 Selection

Which policy survives token checks? Compare normalized worst latency and confirm candidates with stress tests.

- **Observed** — Kept age ordering and GPU handoff. The fused path produced a wrong ID.
- **GPU / memory busy** — 67.72% / 57.49% · 352 samples
- **Peak device · mean power · clock · peak temperature** — 8185.0 MiB · 65.29 W · 1337 MHz · 81.0 °C
- **16.6A** — Combine choices
- **16.6B** — Budget decode slack
- **16.6C** — Freeze the winner

## 16.7 Final audit

Did one candidate meet both goals? Recompute actual commit times and token counts on the same T4.

- **Observed** — 998.36 / 26.23 ms. Paired revision 996.36 / 25.75 ms. Public 1,824/1,824, stress 8,782/8,782. Missed combined goal.
- **GPU / memory busy** — 60.17% / 51.82% · 1633 samples
- **Peak device · mean power · clock · peak temperature** — 8223.0 MiB · 64.76 W · 1393 MHz · 79.0 °C
- **16.7A** — 45 stress runs and held-out checks
- **16.7B** — 24 timed public replays
- **16.7C** — Independent verification

## Reading and rationale

- [NVIDIA utilization definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) — Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.
- [CoRun · August 2026](https://arxiv.org/abs/2608.14376) — Use fixed decode shapes and isolated prefill as controls for batch-dependent rounding. Repeatability still needs comparison with the pinned greedy oracle.
- [PyTorch numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html) — Changing a batched operation can change reduction order. Exact IDs take priority over small logit error.
- [Sarathi-Serve · OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) — Use a chunk budget to test whether a new prompt can coexist with decoding. Our measured tile already costs more than the gap target.
- [HAServe · May 2026](https://arxiv.org/abs/2605.08581) — Use only visible arrivals to compare admission and prefix retention together. The paper does not predict our T4 runtimes.
- [VelServe · November 2026](https://arxiv.org/abs/2611.18392) — Reserve time for the measured tail of prediction errors. Our worst stream gap is stricter than an average token deadline.

[Next · Mixed workloads](Stage17.md)
