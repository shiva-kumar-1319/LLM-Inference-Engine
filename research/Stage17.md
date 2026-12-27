# 17. Mixed workloads

[Project overview](../README.md)

The corrected proxy suite passed, but the later eight-trace comparison matched only 2,775 of 2,817 tokens.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
Stage 17 | 1008.60 | 26.82 | Later paired control

![Final Stage 18 comparison for context](../results/latency.svg)

## 17.1 Control replay

How big is the gap on identical hardware? Replaying the prior engine separates code changes from GPU variation.

- **17.1A** — Verify target and inputs
- **17.1B** — Time kernels
- **17.1C** — Replay Stage 16
- **Telemetry** — GPU busy 25.7% · memory busy 22.2% · 278 samples · peak allocation 5599 MiB

## 17.2 Streaming stalls

When does a long prefill block the stream? The worst gap decides the Pressure metric.

- **17.2A** — Replay case 5
- **17.2B** — Locate stalled gaps
- **17.2C** — Screen policies
- **Telemetry** — GPU busy 58.9% · memory busy 50.2% · 170 samples · peak allocation 5076 MiB

## 17.3 Numerical checks

Can a faster kernel change the winning token? Use identical prefixes so that prior differences cannot hide the cause.

- **17.3A** — Inspect KV changes
- **17.3B** — Verify forced prefixes
- **17.3C** — Reject mismatches
- **Telemetry** — GPU busy 59.7% · memory busy 51.4% · 466 samples · peak allocation 5490 MiB

## 17.4 Graph execution

How much does the first decode cost? Separate batch width and launch effects from queueing.

- **17.4A** — Rank eligible paths
- **17.4B** — Try smaller graphs
- **17.4C** — Measure spans
- **Telemetry** — GPU busy 88.7% · memory busy 68.9% · 97 samples · peak allocation 5569 MiB

## 17.5 Alternative paths

Can we overlap more work? Compare cache layout, draft opportunities and when to defer.

- **17.5A** — Compare layouts
- **17.5B** — Measure prompt lookup
- **17.5C** — Test bounded deferral
- **Telemetry** — GPU busy 85.1% · memory busy 63.1% · 55 samples · peak allocation 5569 MiB

## 17.6 Policy selection

How well does one rule generalize? Freeze the policy before measuring new workloads.

- **17.6A** — Generate fixtures
- **17.6B** — Compare admission order
- **17.6C** — Freeze the engine
- **Telemetry** — GPU busy 64.3% · memory busy 53.3% · 112 samples · peak allocation 5461 MiB

## 17.7 Stage 17 audit

Did the engine generalize? Correct the delayed arrival offsets and rerun affected traces.

- **17.7A** — Stress and permutations
- **17.7B** — Timed comparisons
- **17.7C** — 1,824/1,824 public and 3,777/3,777 corrected proxy tokens
- **Telemetry** — GPU busy 66.2% · memory busy 54.5% · 1178 samples · peak allocation 5510 MiB · polling excluded clean timed trials

## Reading and rationale

- [NVIDIA utilization definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) — Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.

[Next · Corrected engine](Stage18.md)
