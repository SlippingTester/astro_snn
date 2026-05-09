"""Замер overhead мониторинга при ``monitoring.enabled=true``.

Запускает прогон ``ACMSNNNetwork.run()`` на 1000 шагов с
``monitoring.enabled`` поочерёдно ``False`` и ``True``. Сравнивает время.
Цель — overhead < 10 % (см. `TASK_etap_1_5_monitoring_wave1_v2.md` шаг B6.5).

Запуск:
    python scripts/measure_monitoring_overhead.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

# Корень репо в sys.path, чтобы скрипт работал из любого CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from network.acm_snn import ACMSNNNetwork  # noqa: E402
from utils.config import load_config  # noqa: E402


N_STEPS = 1000
N_RUNS = 3


def measure(enabled: bool, n_runs: int = N_RUNS) -> float:
    config = load_config(Path(__file__).resolve().parent.parent / "configs" / "baseline.yaml")
    config.setdefault("monitoring", {})
    config["monitoring"]["enabled"] = enabled

    n_input = config["architecture"]["n_input"]
    inp = torch.zeros(N_STEPS, n_input)
    inp[::10, 0] = 1.0

    times: list[float] = []
    for _ in range(n_runs):
        torch.manual_seed(42)
        net = ACMSNNNetwork(config)
        t0 = time.time()
        net.run(inp, learn=True)
        times.append(time.time() - t0)
    return sum(times) / len(times)


def main() -> int:
    print(f"Measuring monitoring overhead: {N_RUNS} runs x {N_STEPS} steps each")
    t_off = measure(enabled=False)
    t_on = measure(enabled=True)
    overhead_pct = (t_on - t_off) / t_off * 100
    print(f"Off: {t_off:.3f}s  On: {t_on:.3f}s  Overhead: {overhead_pct:+.1f}%")

    if overhead_pct < 10:
        print("PASS: overhead within 10% target")
        return 0
    print("WARN: overhead exceeds 10% target — investigate")
    return 1


if __name__ == "__main__":
    sys.exit(main())
