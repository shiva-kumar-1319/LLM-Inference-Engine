# 4. FIFO reference

[Project overview](../README.md)

The smoke tests checked lifecycle behavior. They did not establish numerical equivalence.

```mermaid
flowchart LR
  P[Prefill] -->|KV cache| G[GPU] --> D[Decode]
  D -->|next token| G
```

## 4.1 FIFO engine and request lifecycle

How do we retain the correct state between calls? Keep each prompt position, KV cache and remaining output count separate. Continue when arrivals are empty.

- **Lifecycle** — Queue → FIFO admission → chunked prefill → decode → completion
- **Interface** — step(arrivals, emit) sends committed integer IDs.
- **Completion** — Stop at the requested token budget, even after EOS.

## 4.2 Three baseline smoke tests

What did the first working engine establish? Vary prompt length and check whether each request completes and emits four tokens.

- **TEST-1** — 32 prompt tokens → 4 outputs · Passed
- **TEST-2** — 140 prompt tokens → 4 outputs · Passed
- **TEST-3** — 260 prompt tokens → 4 outputs · Passed
- **Recorded text** — “intelligence helps people.”
- **Limit** — No independent oracle comparison or latency measurement was recorded for these tests.

[Next · Batching](Stage05.md)
