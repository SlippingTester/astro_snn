"""Анализ sweep_v2: ранжирование по K + физиологическим критериям.

Цели:
- найти точки с K in [0.15, 0.35]
- inh <= 100 Hz (target снижения)
- exc in [10, 50] Hz
- v_exc_min > -100 mV

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_sweep_v2_analyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "results" / "etap_cl" / "sweep_v2_results.json"


# Критерии sweet zone
K_RANGE = (0.15, 0.35)
INH_MAX = 100.0
EXC_RANGE = (10.0, 50.0)
V_MIN_FLOOR = -100.0


def score_point(r: dict) -> float:
    """Композитный score, чем меньше тем лучше."""
    if r.get("has_nan_inf") or "error" in r:
        return float("inf")
    score = 0.0
    K = r["K_actual"]
    if K < K_RANGE[0]:
        score += (K_RANGE[0] - K) * 100
    elif K > K_RANGE[1]:
        score += (K - K_RANGE[1]) * 100
    score += max(0, r["inh_rate_mean"] - INH_MAX) * 0.5
    if r["exc_rate_mean"] < EXC_RANGE[0]:
        score += (EXC_RANGE[0] - r["exc_rate_mean"]) * 2
    elif r["exc_rate_mean"] > EXC_RANGE[1]:
        score += (r["exc_rate_mean"] - EXC_RANGE[1]) * 2
    score += max(0, V_MIN_FLOOR - r["v_exc_min"]) * 0.5
    return score


def main():
    if not RESULTS_PATH.exists():
        print(f"[ERROR] Not found: {RESULTS_PATH}")
        sys.exit(1)

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data["results"]
    valid = [r for r in results if not r.get("has_nan_inf") and "error" not in r]
    print(f"[INFO] Total: {len(results)}, valid: {len(valid)}")

    # Топ-20 по score
    scored = [(score_point(r), r) for r in valid]
    scored.sort(key=lambda x: x[0])

    print("\n=== Top-20 by composite score ===")
    print(f"{'rk':<4}{'score':>8}{'K':>6}{'exc':>7}{'inh':>7}"
          f"{'a_max':>8}{'v_min':>8}  | params")
    for rank, (s, r) in enumerate(scored[:20], 1):
        scale = r["weight_scale"]
        print(f"{rank:<4}{s:>8.2f}{r['K_actual']:>6.2f}"
              f"{r['exc_rate_mean']:>7.1f}{r['inh_rate_mean']:>7.1f}"
              f"{r['a_astro_max']:>8.4f}{r['v_exc_min']:>8.1f}  | "
              f"scale={scale}, w_in={r['w_input']}, "
              f"w_ee={r['w_exc_exc']}, cp={r['input_cp']}, "
              f"rmax={r['rate_max']}")

    # Sweet zone candidates (strict): all criteria satisfied
    sweet = [r for r in valid
             if K_RANGE[0] <= r["K_actual"] <= K_RANGE[1]
             and r["inh_rate_mean"] <= INH_MAX
             and EXC_RANGE[0] <= r["exc_rate_mean"] <= EXC_RANGE[1]
             and r["v_exc_min"] >= V_MIN_FLOOR]
    print(f"\n=== Strict sweet zone (all criteria met): {len(sweet)} points ===")
    for r in sweet[:10]:
        scale = r["weight_scale"]
        print(f"  K={r['K_actual']:.2f}, exc={r['exc_rate_mean']:.1f}, "
              f"inh={r['inh_rate_mean']:.1f}, v_min={r['v_exc_min']:.1f} | "
              f"scale={scale}, w_in={r['w_input']}, "
              f"w_ee={r['w_exc_exc']}, cp={r['input_cp']}, "
              f"rmax={r['rate_max']}")

    # Дистрибуция inh в новой сетке
    import numpy as np
    inh_arr = np.array([r["inh_rate_mean"] for r in valid])
    print(f"\n=== inh_rate distribution (new grid) ===")
    print(f"  min: {inh_arr.min():.1f}, max: {inh_arr.max():.1f}, "
          f"median: {np.median(inh_arr):.1f}")
    for thresh in [50, 100, 150, 200]:
        n = (inh_arr <= thresh).sum()
        print(f"  inh <= {thresh}: {n} ({100*n/len(valid):.1f}%)")


if __name__ == "__main__":
    main()
