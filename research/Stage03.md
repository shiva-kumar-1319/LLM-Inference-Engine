# 3. Two latency clocks

[Project overview](../README.md)

Track first-token delay separately. A fast first response can still stall during streaming.

```mermaid
flowchart LR
  P[Prefill] -->|KV cache| G[GPU] --> D[Decode]
  D -->|next token| G
```

## 3.1 Two latency clocks

How do new requests compete with streaming requests? Measure when the user receives tokens. A long prefill can interrupt a running stream.

- **TTFT** — First commit − scheduled arrival
- **ITG** — Current commit − previous commit for the same request
- **Burst** — Nearest-rank P95 of all request TTFTs.
- **Pressure** — Take the worst gap per designated stream, then P95 across those maxima.

## 3.2 Throughput, queues and percentiles

Can throughput improve while a user waits longer? Batching can raise aggregate tokens per second while extra queue time increases individual latency.

- **Throughput** — Total output tokens ÷ elapsed seconds
- **Makespan** — Last commit − earliest scheduled arrival
- **Little’s law** — L = λW for a stable system. Mean population equals arrival rate times mean time in the system.
- **Nearest rank** — Sort n values and select rank ⌈0.95n⌉, counting from 1.

[Next · FIFO reference](Stage04.md)
