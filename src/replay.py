"""Stream tokenized requests through the frozen adapter. Use one engine at a time."""
from time import perf_counter
from types import SimpleNamespace


def load_context():
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-1.5B", revision="8faed761d45a263340a0528343f099c05c9a4323",
        dtype=torch.float16, attn_implementation="sdpa",
    ).to("cuda").eval()
    return SimpleNamespace(target=model, device="cuda", max_active=8, eos_id=151643)


def replay(engine, requests, steady=(), timeout=120):
    """Return token IDs and commit times. Pressure offsets start at the first fourth token."""
    waiting = list(requests)
    tokens = {r['request_id']: [] for r in waiting}
    counts = {r['request_id']: r['output_tokens'] for r in waiting}
    if len(tokens) != len(waiting) or not set(steady) <= tokens.keys():
        raise ValueError("Check duplicate or missing request IDs")
    commits = {key: [] for key in tokens}
    arrivals = {}
    trigger = None
    start = perf_counter()

    def elapsed():
        return (perf_counter() - start) * 1000

    def emit(key, token):
        nonlocal trigger
        now = elapsed()
        if key not in arrivals or len(tokens[key]) >= counts[key]:
            raise ValueError("Unexpected emission")
        tokens[key].append(int(token))
        commits[key].append(now)
        if key in steady and len(tokens[key]) == 4 and trigger is None:
            trigger = now

    while waiting or any(len(tokens[k]) < counts[k] for k in tokens):
        now = elapsed()
        if now > timeout * 1000:
            raise TimeoutError("Replay stalled")
        ready = []
        for row in waiting[:]:
            key = row['request_id']
            offset = trigger if steady and key not in steady else 0
            if offset is None or offset + row['arrival_ms'] > now:
                continue
            arrivals[key] = offset + row['arrival_ms']
            ready.append(dict(row, arrival_ms=arrivals[key]))
            waiting.remove(row)
        engine.step(ready, emit)
    return dict(token_ids=tokens, commit_ms=commits, scheduled_arrival_ms=arrivals)
