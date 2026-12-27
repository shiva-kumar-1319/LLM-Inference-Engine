# 5. Batching

[Project overview](../README.md)

Batching shares weight reads. Unequal prompt lengths introduce padding, and the early speedup logs are incomplete.

```mermaid
flowchart LR
  P[Prefill] -->|KV cache| G[GPU] --> D[Decode]
  D -->|next token| G
```

## 5.1 Batching and iteration-level scheduling

Why should a new request wait for the longest member of a batch? Reconsider the active batch after each iteration so that a finished request can give its slot to queued work.

- **Static** — Keep the same group until it finishes.
- **Dynamic** — Form batches from currently available requests.
- **Continuous** — Release finished slots and admit waiting requests between iterations.
- **Trade-off** — Parallel work can increase throughput. Padding and batch formation consume memory or add delay.
- **5.2–5.5** — Detailed numerical logs were absent from the recovered notes. No performance claim.

## Reading and rationale

- [Orca · OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu) — Iteration-level scheduling lets a waiting request join when a slot becomes available. Selective batching groups compatible operations.

[Next · Chunked prefill](Stage06.md)
