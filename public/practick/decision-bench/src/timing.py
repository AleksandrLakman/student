# src/timing.py
from __future__ import annotations
import time, gc
import numpy as np
import torch

def _sync(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

@torch.no_grad()
def measure_latency(fn, inputs, device: str, warmup: int = 20, measure: int = 200):
    """fn(input) -> output. Замеряет p50/p95/p99 на batch=1."""
    for x in inputs[:warmup]:
        fn(x)
    _sync(device)
    times = []
    for x in inputs[warmup:warmup + measure]:
        gc.collect(); _sync(device)
        t0 = time.perf_counter()
        fn(x)
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)  # ms
    a = np.array(times)
    return {"p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)),
            "mean_ms": float(a.mean()), "n": len(a)}

@torch.no_grad()
def measure_throughput(fn_batch, batch_inputs: dict[int, list], device: str,
                       repeats: int = 5) -> dict:
    """batch_inputs: {batch_size: список батчей}. Возвращает items/sec по batch_size."""
    out = {}
    for bs, batches in batch_inputs.items():
        # warmup
        fn_batch(batches[0])
        _sync(device)
        n_items, t_total = 0, 0.0
        for _ in range(repeats):
            t0 = time.perf_counter()
            for b in batches:
                n_items_b = len(b)
                fn_batch(b)
                n_items += n_items_b
            _sync(device)
            t_total += time.perf_counter() - t0
        out[bs] = n_items / t_total
    return out

def peak_vram_mb() -> float | None:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**2
    return None