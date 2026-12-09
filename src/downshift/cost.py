"""Measured inference cost: per-query latency on CPU and a rough FLOP count."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch


def latency_ms(
    predict_one: Callable[[list[str]], object],
    texts: list[str],
    n: int = 300,
    warmup: int = 20,
    threads: int = 1,
) -> dict[str, float]:
    """Batch-size-1 wall-clock latency in milliseconds over `n` queries, on `threads` CPU threads.

    One thread approximates one request on one core of a shared server; it is a fair comparison
    between models, not a production latency.
    """
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        for t in texts[:warmup]:
            predict_one([t])
        times = []
        for t in texts[:n]:
            t0 = time.perf_counter()
            predict_one([t])
            times.append((time.perf_counter() - t0) * 1e3)
    finally:
        torch.set_num_threads(prev)
    a = np.array(times)
    return {"p50_ms": float(np.median(a)), "p95_ms": float(np.quantile(a, 0.95)), "threads": threads, "n": len(a)}


def transformer_flops(model, tok, texts: list[str]) -> float:
    """Approximate forward FLOPs per query: 2 x non-embedding parameters x mean token count.

    Ignores attention's quadratic term, which is small for ~15-token queries.
    """
    emb = sum(p.numel() for n, p in model.named_parameters() if "embeddings" in n or "embed_tokens" in n)
    total = sum(p.numel() for p in model.parameters())
    mean_tokens = float(np.mean([len(tok(t)["input_ids"]) for t in texts]))
    return 2.0 * (total - emb) * mean_tokens
