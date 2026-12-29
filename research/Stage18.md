# 18. Corrected engine

[Project overview](../README.md)

The first selection failed B1 and B4 token checks. Rebuilding risky prefixes fixed the observed cases. Those traces informed the fix, so they cannot establish independent generalization.

Public practice results in milliseconds. Different hosts and runs are listed separately.

Checkpoint | Burst P95 TTFT | Pressure P95 worst gap | Context
---|---:|---:|---
Final Colab | 837.51 | 23.42 | Paired public replay
Earlier Colab | 962.45 | 25.74 | Historical replay

![Final Stage 18 comparison for context](../results/latency.svg)

## Experimental plan

Run seven groups of three experiments. Establish controls, test each change, then check mixed workloads before accepting a candidate. The entries below preserve the initial failures and the corrected replay.

[Replay timings and token IDs](../results/replay.json) · [Validation script](../benchmarks/validate.py)

## 18.1 Same-session controls

How much do prior results shift on this T4? Compare the same traces and model under rotating trial order.

- **18.1A** — Verify T4 and FP16 model
- **18.1B** — 99 trials on 11 traces
- **18.1C** — Seal eight new traces
- **Telemetry** — GPU busy 54.6% · memory busy 46.0% · 1997 samples · peak allocation 7206 MiB

## 18.2 Last streaming request

Why can one remaining stream stall? Protect its next decode before starting an expensive prefill.

- **18.2A** — Reconstruct the worst commit gaps
- **18.2B** — One to three tokens left
- **18.2C** — Change arrival offsets and idle periods
- **Telemetry** — GPU busy 36.1% · memory busy 28.3% · 241 samples · peak allocation 5505 MiB

## 18.3 Compact CUDA Graphs

Does a smaller graph lower the first gap? Copy only the returned rows when switching from four to eight slots.

- **18.3A** — Measure the first handoff
- **18.3B** — 224/224 normalization checks
- **18.3C** — Compare decode batches of 1, 2, 4 and 8
- **Telemetry** — GPU busy 92.6% · memory busy 73.4% · 83 samples · peak allocation 5851 MiB

## 18.4 Refill and admission

How can new requests get their first token sooner? Refill available slots and compare longer graph prefills with tiled work.

- **18.4A** — Immediate refill
- **18.4B** — Urgency and cache hits
- **18.4C** — Grouped and long prefills
- **Telemetry** — GPU busy 94.6% · memory busy 71.3% · 232 samples · peak allocation 5988 MiB

## 18.5 Mixed execution

What happens when new prompts compete with decode? Compare strict protection and interruption with mixed forward passes.

- **18.5A** — Last-stream controls
- **18.5B** — Packed steps and interruptions
- **18.5C** — Fixed and cohort guards
- **Telemetry** — GPU busy 90.2% · memory busy 68.9% · 201 samples · peak allocation 5924 MiB

## 18.6 Correctness gate

Which variants survive boundary tests? Close FP16 logits can change greedy output. Recheck sensitive decisions with the target.

- **18.6A** — Historical failures
- **18.6B** — Boundary matrix and development trials
- **18.6C** — Freeze by mixed-trace score
- **Telemetry** — GPU busy 78.4% · memory busy 61.0% · 882 samples · peak allocation 5937 MiB

## 18.7 Final validation

Does the public result survive mixed traces? Preserve the failed holdout and separate subsequent repairs.

- **18.7A** — 150 paired replays
- **18.7B** — Frozen engine missed B1 and B4 tokens and the P4 timing guard
- **18.7C** — Frozen engine 926.03 / 25.45 ms failed token checks on B1 and B4. Corrected replay 962.45 / 25.74 ms. All 10,019 checked tokens matched, including repeated trials. Both targets missed. Mixed Pressure reached 328.17 ms.
- **Telemetry** — GPU busy 49.4% · memory busy 42.7% · 185 samples · peak allocation 6315 MiB · polling excluded clean timed trials

## Reading and rationale

- [NVIDIA utilization definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) — Activity percentages measure busy time. Bandwidth and arithmetic efficiency require separate measurements.
