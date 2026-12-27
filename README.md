# LLM Inference Engine

**8.50× faster first-token response on Burst · 12.00× shorter worst gaps on Pressure**  
Qwen2.5-1.5B in FP16 on one NVIDIA Tesla T4, compared with a local FIFO baseline.

![Burst and Pressure performance](results/latency.svg)

The corrected engine matched FIFO on **1,824 of 1,824 output tokens** across three public practice replays. These are local measurements. They do not predict private scores or guarantee identical outputs on new prompts.

## Check the numbers

From the repository root, run the CPU check with Python 3.10 or later. No packages or model download required.

```bash
python benchmarks/validate.py
```

The [validator](benchmarks/validate.py) verifies the frozen engine checksum, compares token sequences and reconstructs each metric from [saved callback times](results/replay.json). Burst measures arrival to first token. Pressure takes the largest consecutive gap for each of four steady streams. Both use nearest-rank P95 per run, then the median of three runs.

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

Start with the small [replay driver](src/replay.py). The [measured engine](src/engine.py) stays byte-identical to the T4 experiment, including its historical policy switches. Read these sections in order.

| Component | Design decision |
|---|---|
| [Factory](src/engine.py#L882) | Select the corrected policy or disable cache-hit priority for comparison. |
| [Scheduler](src/engine.py#L450) | Consider arrival groups and remaining work before letting a new prefill delay a stream. |
| [Decode](src/engine.py#L112) | Capture several shapes so repeated steps reuse GPU buffers and kernel launches. |
| [Verification](src/engine.py#L762) | For selected decisions with a top-two logit gap at most 0.03125, replay the prefix in 128-token chunks before emitting. This threshold is empirical. |

## Try inference

[Open in Colab](https://colab.research.google.com/github/shiva-kumar-1319/LLM-Inference-Engine/blob/main/notebooks/demo.ipynb) · [View source](notebooks/demo.ipynb)

**Kaggle** — Create a notebook, choose **File → Import Notebook**, import the [demo](notebooks/demo.ipynb), enable **Internet** and **GPU T4 x2**, then **Run All**. The demo exposes only GPU 0. The verified run used PyTorch 2.12.0+cu126, TorchVision 0.27.0+cu126, Transformers 5.15.1 and Triton 3.7.0. 

**Colab** — Choose **Runtime → Change runtime type → T4 GPU**, then **Run all** in a fresh session. Setup installs the pinned CUDA stack in an isolated environment so Colab's preinstalled TorchAudio stays separate. The first run downloads several GB.

The notebook generates fresh single-request greedy references and times three optimized runs of each public workload. It saves references, outputs, timestamps and peak allocation to `live-results.json` in Kaggle Working or Colab /content. Download it before ending the session.

### Live Kaggle results

Metric | Trial 1 | Trial 2 | Trial 3 | Median
---|---:|---:|---:|---:
Burst P95 TTFT (ms) | 822.56 | 827.11 | 828.09 | **827.11**
Pressure P95 worst ITG (ms) | 21.84 | 22.14 | 20.39 | **21.84**

All 1,824 token comparisons matched across the repeated trials (608 output positions per pair). These are local in-process callback timings on one Tesla T4. The FIFO comparisons above come from a separate historical run. No FIFO speedup is inferred from this Kaggle run.

## What failed

The first Stage 18 candidate missed tokens on two mixed traces. The correction used those failures during development. The corrected run still missed the 950 ms and 25 ms targets, and disabling cache-hit priority was slightly faster in this replay. A separate mixed Pressure trace reached 328.17 ms. See the [experiment record](research/Stage18.md) for the trade-offs.

## Research log

Earlier entries include simulations and design plans. Only checkpoints with recovered measurements carry timing claims. The chart in later notes shows the final comparison for context.

[1. Transformer basics](research/Stage01.md) · [2. Prefill and decode](research/Stage02.md) · [3. Two latency clocks](research/Stage03.md)

[4. FIFO reference](research/Stage04.md) · [5. Batching](research/Stage05.md) · [6. Chunked prefill](research/Stage06.md)

[7. GPU profiling](research/Stage07.md) · [8. Scheduling](research/Stage08.md) · [9. Engine and KV cache](research/Stage09.md)

[10. Graph replay](research/Stage10.md) · [11. Cross-host validation](research/Stage11.md) · [12. T4 experiments](research/Stage12.md)

[13. Queue regression](research/Stage13.md) · [14. Stress testing](research/Stage14.md) · [15. Correctness repair](research/Stage15.md)

[16. Critical path](research/Stage16.md) · [17. Mixed workloads](research/Stage17.md) · [18. Corrected engine](research/Stage18.md)
