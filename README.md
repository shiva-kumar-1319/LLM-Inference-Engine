# LLM Inference Engine

**837.51 ms Burst P95 TTFT · 23.42 ms Pressure P95 worst ITG**

Stage 18 achieved **9.18×** and **17.95×** speedups over FIFO, respectively, with Qwen2.5-1.5B in FP16 on one Google Colab Tesla T4.

Across three public replays per workload, the engine matched **1,824/1,824 reference tokens**. [View benchmark results](#final-colab-results) · [Run the Colab demo](https://colab.research.google.com/github/shiva-kumar-1319/LLM-Inference-Engine/blob/main/notebooks/demo.ipynb)

![Colab T4 comparison of FIFO, Stage 18 and ablation](results/latency.svg)

## Final Colab results

| Variant | Burst P95 TTFT | Pressure P95 worst ITG | Exact requests |
|---|---:|---:|---:|
| FIFO | 7,686.055 ms | 420.457 ms | 72/72 |
| **Stage 18** | **837.509 ms** | **23.418 ms** | **72/72** |
| Ablation | 828.567 ms | 24.185 ms | 72/72 |

Each variant ran three times on each public workload, with the order rotated between trials. Stage 18 matched all **1,824/1,824** greedy token comparisons, including repeated trials. Speedup divides the FIFO median by the Stage 18 median on the same workload.

Removing cache-hit priority reduced Burst TTFT by 8.94 ms but increased the worst Pressure gap by 0.77 ms. The headline uses the same optimized variant for both metrics.

[Full Colab measurement summary](results/colab-summary.json) · [Stage 18 research notes](research/Stage18.md)

## Reproduce the comparison

[Open in Colab](https://colab.research.google.com/github/shiva-kumar-1319/LLM-Inference-Engine/blob/main/notebooks/demo.ipynb) · [Notebook source](notebooks/demo.ipynb)

Choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. The notebook installs the pinned packages in an isolated environment, generates single-request references and downloads the new run’s `practice.json`.

From the repository root in a T4 environment with [requirements.txt](requirements.txt) installed, run the same comparison with one command.

```bash
python replay.py
```

Run `python audit9.py results/practice.json` to check the newly generated raw file. The final Colab summary records the observed medians and original file checksum. The earlier [callback archive](results/replay.json) and [CPU validator](benchmarks/validate.py) cover a separate historical run.

Burst measures scheduled arrival to first token. Pressure takes each steady stream’s largest consecutive token gap. Both use nearest-rank P95 per run, then the median of three runs. These public measurements use in-process callbacks. Private judge scores remain unknown.

## How it works

```mermaid
flowchart LR
 P[Chunked prefill] -->|KV state| G[T4 graph replay]
 G --> D[Greedy decode]
 D -->|Selected near ties| R[Rebuild prefix]
 R --> E[Commit token]
 D -->|Fast path| E
 E -->|More tokens| G
```

Start with the small [replay driver](replay.py). The [measured engine](src/engine.py) stays byte-identical to the T4 experiment, including its historical policy switches. Read these sections in order.

| Component | Design decision |
|---|---|
| [Factory](src/engine.py#L882) | Select the corrected policy or disable cache-hit priority for comparison. |
| [Scheduler](src/engine.py#L450) | Consider arrival groups and remaining work before letting a new prefill delay a stream. |
| [Decode](src/engine.py#L112) | Capture several shapes so repeated steps reuse GPU buffers and kernel launches. |
| [Verification](src/engine.py#L762) | For selected decisions with a top-two logit gap at most 0.03125, replay the prefix in 128-token chunks before emitting. This threshold is empirical. |

## Limits

The first Stage 18 candidate failed token checks on two mixed traces. Those traces informed the correction. A separate mixed Pressure trace reached 328.17 ms, so the public pair does not establish a worst-case guarantee.

## Research log

Earlier entries include simulations and design plans. Only checkpoints with recovered measurements carry timing claims. The chart in later notes shows the final comparison for context.

[1. Transformer basics](research/Stage01.md) · [2. Prefill and decode](research/Stage02.md) · [3. Two latency clocks](research/Stage03.md)

[4. FIFO reference](research/Stage04.md) · [5. Batching](research/Stage05.md) · [6. Chunked prefill](research/Stage06.md)

[7. GPU profiling](research/Stage07.md) · [8. Scheduling](research/Stage08.md) · [9. Engine and KV cache](research/Stage09.md)

[10. Graph replay](research/Stage10.md) · [11. Cross-host validation](research/Stage11.md) · [12. T4 experiments](research/Stage12.md)

[13. Queue regression](research/Stage13.md) · [14. Stress testing](research/Stage14.md) · [15. Correctness repair](research/Stage15.md)

[16. Critical path](research/Stage16.md) · [17. Mixed workloads](research/Stage17.md) · [18. Corrected engine](research/Stage18.md)
