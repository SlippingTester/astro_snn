"""Этап 7 / B9 — CPU-бенчмарк overhead батчирования.

Прогоняет ACMSNNNetwork на трёх batch-размерах (B=1, B=4, B=16) и
фиксирует wall time, us/шаг и пиковую RSS. Цель — диагностический
результат для §5 REPORT_etap_7.md и сравнения с GPU после Этапа 8.

Ожидания при текущей CPU-стратегии:
    B=1   — overhead +5 % к pre-этап-7 baseline (legacy путь через
            auto-promote, дополнительная развилка по dim()).
    B=4   — wall time ≤ 2x B=1, real speedup ~1.5–2x per element.
    B=16  — wall time ≤ 4x B=1, real speedup ~1.5–2.5x per element.

Линейного ускорения на CPU не ожидается: bottleneck — однопоточный
matmul + scatter_add + scalar STDP-trace update. Существенное ускорение
batched API даст только GPU.

Запуск:
    python scripts/etap_7_batch_benchmark.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

# Корень репо в sys.path, чтобы скрипт работал из любого CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from network.acm_snn import ACMSNNNetwork  # noqa: E402
from utils.config import load_config  # noqa: E402


# 200 мс симуляции — компромисс между точностью замера и временем CPU.
# При baseline ~2.6 мс/шаг (см. regression test_full_regression) ожидаемое
# время прогона на B=16: ~150 с при коэффициенте overhead ~3x.
N_STEPS = 2000
N_RUNS = 3
BATCH_SIZES = (1, 4, 16)

# Опциональный psutil — для замера RSS. Если не установлен, не блокируем.
try:
    import psutil  # type: ignore
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


def _peak_rss_mb() -> float | None:
    if not _PSUTIL_AVAILABLE:
        return None
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def _measure_one(batch_size: int) -> dict:
    """Замерить wall time и пиковую RSS для одного значения B.

    Загружает baseline.yaml, формирует Poisson-50 Hz вход, повторённый по
    batch (B=1 — без batch-измерения, B>1 — с batched API). Делает
    1 warmup-прогон + N_RUNS замеренных.
    """
    config = load_config(
        Path(__file__).resolve().parent.parent / "configs" / "baseline.yaml")
    # Отключаем мониторинг — иначе мерим overhead монитора, не батчирования.
    config.setdefault("monitoring", {})
    config["monitoring"]["enabled"] = False

    n_input = int(config["architecture"]["n_input"])
    torch.manual_seed(42)
    inp_1d = (torch.rand(N_STEPS, n_input) < 0.005).float()
    if batch_size == 1:
        # Чистый legacy путь — 1D-вход в step(). Подтверждает overhead
        # auto-promote-развилки относительно pre-этап-7 baseline.
        feed = inp_1d
    else:
        feed = inp_1d.unsqueeze(1).expand(
            -1, batch_size, -1).contiguous()

    def _run_once() -> float:
        torch.manual_seed(42)
        net = ACMSNNNetwork(config)
        if batch_size > 1:
            net.set_batch_size(batch_size)
        net.reset()
        t0 = time.perf_counter()
        for t in range(N_STEPS):
            net.step(feed[t], learn=True)
        return time.perf_counter() - t0

    # 1 warmup, чтобы исключить cold cache и lazy init.
    _run_once()

    times: list[float] = []
    rss_before = _peak_rss_mb()
    for _ in range(N_RUNS):
        times.append(_run_once())
    rss_after = _peak_rss_mb()

    mean = sum(times) / len(times)
    us_per_step = (mean / N_STEPS) * 1e6
    us_per_step_per_b = us_per_step / batch_size

    return {
        "batch_size": batch_size,
        "n_steps": N_STEPS,
        "n_runs": N_RUNS,
        "wall_time_seconds_mean": mean,
        "wall_time_seconds_min": min(times),
        "wall_time_seconds_max": max(times),
        "us_per_step": us_per_step,
        "us_per_step_per_batch_element": us_per_step_per_b,
        "rss_mb_before": rss_before,
        "rss_mb_after": rss_after,
        "rss_mb_delta": (
            (rss_after - rss_before) if rss_before and rss_after else None),
    }


def main() -> int:
    print(
        f"etap-7 batch benchmark | {N_RUNS} runs x {N_STEPS} steps x "
        f"B in {list(BATCH_SIZES)}"
    )
    print(f"psutil available: {_PSUTIL_AVAILABLE}")
    print()

    results = {}
    for B in BATCH_SIZES:
        print(f"  B={B} …", flush=True)
        results[f"B={B}"] = _measure_one(B)
        r = results[f"B={B}"]
        print(
            f"    wall = {r['wall_time_seconds_mean']:.3f} s "
            f"(min {r['wall_time_seconds_min']:.3f}, "
            f"max {r['wall_time_seconds_max']:.3f}) "
            f"| {r['us_per_step']:.1f} us/step "
            f"| per-B {r['us_per_step_per_batch_element']:.1f} us/step/B"
        )

    # Speedup относительно B=1.
    base_us = results["B=1"]["us_per_step"]
    for B in BATCH_SIZES:
        r = results[f"B={B}"]
        r["overhead_vs_B1"] = r["us_per_step"] / base_us
        r["effective_speedup_per_element"] = (
            base_us / r["us_per_step_per_batch_element"])

    print()
    print("Sumamry:")
    print(f"{'B':>3} | {'wall (s)':>9} | {'us/step':>9} | "
          f"{'overhead vs B=1':>16} | {'speedup/B':>10}")
    for B in BATCH_SIZES:
        r = results[f"B={B}"]
        print(
            f"{B:>3} | {r['wall_time_seconds_mean']:>9.3f} | "
            f"{r['us_per_step']:>9.1f} | "
            f"{r['overhead_vs_B1']:>16.2f}x | "
            f"{r['effective_speedup_per_element']:>10.2f}x"
        )

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "etap_7_batch_benchmark.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
