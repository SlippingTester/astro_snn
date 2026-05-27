"""Анализ результатов sweep (Top-10 по каждой метрике).

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_sweep_analyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "results" / "etap_cl" / "sweep_results.json"

# Target values for distance metrics
TARGETS = {
    "exc_rate": 20.0,      # Hz
    "inh_rate": 30.0,      # Hz
    "ca_mean": 0.3,        # mid-active
    "a_astro_mean": "max", # больше — лучше
    "v_exc_min": -70.0,    # rest level, penalty за уход ниже
}

TOP_N = 10


def distance_to_target(result: dict, metric: str) -> float:
    """Расстояние до target. Чем меньше — тем лучше."""
    if metric not in result:
        return float("inf")
    v = result[metric]
    if v is None:
        return float("inf")
    target = TARGETS[metric]
    if target == "max":
        return -v  # больше — лучше, сортируем по убыванию = по -v возрастанию
    if metric == "v_exc_min":
        # penalty только если ниже target
        return max(0.0, target - v)
    return abs(v - target)


def main():
    if not RESULTS_PATH.exists():
        print(f"[ERROR] Not found: {RESULTS_PATH}")
        print("Run cl_sweep first.")
        sys.exit(1)

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]
    # Отфильтровать точки с has_nan_inf=True или error
    valid = [
        r for r in results
        if not r.get("has_nan_inf", False) and "error" not in r
    ]
    n_invalid = len(results) - len(valid)
    print(f"[INFO] Total: {len(results)}, valid: {len(valid)}, "
          f"invalid: {n_invalid}")

    # Top-10 по каждой метрике
    metric_top10 = {}
    for metric in TARGETS:
        sorted_results = sorted(
            valid, key=lambda r: distance_to_target(r, metric))
        metric_top10[metric] = sorted_results[:TOP_N]

        print(f"\n=== Top-{TOP_N} by {metric} (target = {TARGETS[metric]}) ===")
        print(
            f"{'rank':<5}{'w_in':>6}{'w_ie':>6}{'w_ee':>6}{'cp':>6}{'rmax':>6}"
            f"{'exc':>8}{'inh':>8}{'ca':>8}{'a_ast':>8}{'v_min':>10}"
        )
        for rank, r in enumerate(metric_top10[metric], 1):
            print(
                f"{rank:<5}"
                f"{r['w_input']:>6.2f}{r['w_inh_exc']:>6.2f}{r['w_exc_exc']:>6.2f}"
                f"{r['input_cp']:>6.2f}{r['rate_max']:>6.0f}"
                f"{r['exc_rate']:>8.2f}{r['inh_rate']:>8.2f}"
                f"{r['ca_mean']:>8.4f}{r['a_astro_mean']:>8.4f}"
                f"{r['v_exc_min']:>10.2f}"
            )

    # Мульти-финалисты: точки, попавшие в Top-10 хотя бы по 3 метрикам
    counter = Counter()
    for metric, top in metric_top10.items():
        for r in top:
            counter[r["_key"]] += 1

    multi_finalists = [(key, cnt) for key, cnt in counter.items() if cnt >= 3]
    multi_finalists.sort(key=lambda x: -x[1])

    print(f"\n=== Multi-finalists (Top-10 в >=3 метриках): "
          f"{len(multi_finalists)} ===")
    if multi_finalists:
        print(f"{'key':<70}{'count':>6}")
        results_by_key = {r["_key"]: r for r in valid}
        for key, cnt in multi_finalists[:20]:
            print(f"{key:<70}{cnt:>6}")
        print("\nFull metrics for top multi-finalist:")
        top_key = multi_finalists[0][0]
        r = results_by_key[top_key]
        for k, v in r.items():
            print(f"  {k}: {v}")
    else:
        print("Нет точек с Top-10 в >=3 метриках. "
              "Sweet zone узкая или отсутствует.")


if __name__ == "__main__":
    main()
