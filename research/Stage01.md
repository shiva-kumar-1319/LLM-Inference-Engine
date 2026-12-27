# 1. Transformer basics

[Project overview](../README.md)

Use greedy argmax as the contract. Sampling would hide numerical changes.

```mermaid
flowchart LR
  P[Prefill] -->|KV cache| G[GPU] --> D[Decode]
  D -->|next token| G
```

## 1.1 Token IDs and embeddings

How does a prompt become a tensor? Token IDs index a learned embedding table. Position information then helps distinguish order.

- **Input** — Text → token IDs → embedding rows E[X]
- **RoPE** — Rotate queries and keys according to token position.
- **Practice** — Inspect a forward pass, tensor dimensions and generated IDs.

## 1.2 Causal attention and GQA

Which earlier tokens can inform this position? Queries score keys. The weights select a mixture of values. A causal mask excludes future positions.

- **Projections** — Q = XWq, K = XWk, V = XWv
- **Attention** — softmax(QKᵀ / √dₖ + causal mask)V
- **Grouped queries** — 12 query heads share 2 KV heads in the target model.

## 1.3 From hidden states to output IDs

How does the model choose the next token? Residual connections retain information while normalization and the feed-forward network transform each position.

- **Output head** — Map the last hidden state to one logit per vocabulary ID.
- **Greedy rule** — Choose the smallest ID with the maximum logit. Softmax preserves the ranking.

## Reading and rationale

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — The original attention equation explains how queries select information from keys and values. RoPE and GQA are later design choices in Qwen.

[Next · Prefill and decode](Stage02.md)
