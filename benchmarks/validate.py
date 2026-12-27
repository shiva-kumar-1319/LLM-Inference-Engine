"""Recompute public medians from the archived T4 callback timestamps on any CPU."""
import json
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def p95(values):
    ordered = sorted(values)
    return ordered[ceil(.95 * len(ordered)) - 1]


def latency(run, steady=()):
    times = run['commit_ms']
    if steady:
        # Take a maximum per stream before computing the percentile.
        return p95(max(b - a for a, b in zip(times[k], times[k][1:])) for k in steady)
    return p95(t[0] - run['scheduled_arrival_ms'][k] for k, t in times.items())


def main():
    digest = sha256((ROOT / 'src/engine.py').read_bytes()).hexdigest()
    if digest != 'a816ec4cafb9df047b1098026ca1e3eaf5280b013667058068952a0f607b9383':
        raise ValueError('Engine differs from the measured snapshot')
    archive = json.loads((ROOT / 'results/replay.json').read_text())
    for family, steady in [('burst', ()), ('pressure', ('s0', 's1', 's2', 's3'))]:
        runs = archive[family]
        reference = runs['baseline'][0]['token_ids']
        scores = {}
        for variant in ('baseline', 'optimized', 'ablation'):
            trials = runs[variant]
            if len(trials) != 3 or len(reference) != 12:
                raise ValueError('Incomplete trace')
            for trial in trials:
                if trial['token_ids'] != reference:
                    raise ValueError(f'Token mismatch in {variant}')
                for key, ids in reference.items():
                    times = trial['commit_ms'][key]
                    if len(times) != len(ids) or times != sorted(times):
                        raise ValueError(f'Invalid commits for {key}')
            scores[variant] = median(latency(t, steady) for t in trials)
            ms = scores[variant]
            print(f'{family:9} {variant:10} {ms:8.2f} ms  {scores["baseline"]/ms:.2f}x')


if __name__ == '__main__':
    main()
