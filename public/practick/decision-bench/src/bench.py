# src/bench.py
from __future__ import annotations
import json, time, gc
from pathlib import Path
from typing import Sequence
import numpy as np
import torch
from src.models.base import DecisionModel
from src.timing import measure_latency, measure_throughput, peak_vram_mb, _sync

def collect_proba(model: DecisionModel, states: Sequence[str], batch_size: int = 32) -> np.ndarray:
    """Батчевый инференс для экономии времени; порядок строк сохраняется."""
    out = []
    for i in range(0, len(states), batch_size):
        out.append(model.predict_proba(list(states[i:i + batch_size])))
    return np.vstack(out)

def benchmark_model(model: DecisionModel, states: Sequence[str], cfg: dict,
                    out_dir: str = "reports/02") -> dict:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tcfg = cfg["timing"]
    device = getattr(model, "device", "cpu")

    # 0) сброс пиковой памяти до старта
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 1) вероятности на всём test
    t0 = time.perf_counter()
    proba = collect_proba(model, states)
    total_time = time.perf_counter() - t0

    # 2) latency p50/p95/p99 на batch=1
    single = [[s] for s in states[:tcfg["warmup_iters"] + tcfg["measure_iters"]]]
    def _fn_one(batch):
        model.predict_proba(batch)
    lat = measure_latency(
        fn=_fn_one, inputs=single, device=device,
        warmup=tcfg["warmup_iters"], measure=tcfg["measure_iters"],
    )

    # 3) throughput sweep
    batch_inputs = {}
    for bs in tcfg["batch_sizes_throughput"]:
        n_batches = max(1, min(20, len(states) // bs))
        batch_inputs[bs] = [list(states[i * bs:(i + 1) * bs]) for i in range(n_batches)]
    thr = measure_throughput(
        fn_batch=lambda b: model.predict_proba(b),
        batch_inputs=batch_inputs, device=device, repeats=tcfg["repeats"],
    )

    # 4) peak VRAM
    vram = peak_vram_mb()

    # 5) сохраняем артефакты
    safe = model.name.replace("/", "_").replace(":", "_")
    np.save(f"{out_dir}/{safe}_proba.npy", proba)
    summary = {
        "name": model.name, "labels": model.labels,
        "n_test": len(states),
        "latency_p50_ms": lat["p50_ms"], "latency_p95_ms": lat["p95_ms"],
        "latency_p99_ms": lat["p99_ms"], "latency_mean_ms": lat["mean_ms"],
        "throughput_rps_by_batch": thr,
        "throughput_best_rps": max(thr.values()) if thr else None,
        "peak_vram_mb": vram,
        "total_inference_s": total_time,
        "items_per_s_full_test": len(states) / total_time if total_time > 0 else None,
    }
    with open(f"{out_dir}/{safe}.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    # gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary

    