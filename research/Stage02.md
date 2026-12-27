# 2. Prefill and decode

[Project overview](../README.md)

Cache keys and values so each new token does not require a full forward pass over the prompt.

```mermaid
flowchart LR
  P[Prefill] -->|KV cache| G[GPU] --> D[Decode]
  D -->|next token| G
```

## 2.1 Prompt processing

Where does the first token come from? Process the prompt, store each layer’s keys and values, and select token one from the final prompt position.

- **Prefill** — Many input positions can be processed together.
- **Effect** — Waiting for a slot and processing the prompt both contribute to TTFT.

## 2.2 Autoregressive decode and KV reuse

Why keep a cache for each request? Feed the newest generated token into the model and reuse earlier keys and values. Each committed token advances the sequence.

- **Later Colab validation** — DynamicCache · prefill logits (1, 7, 151936) · decode logits (1, 1, 151936)
- **Evidence** — The shapes came from later validation. Stage 2 has no separate timing record.

[Next · Two latency clocks](Stage03.md)
