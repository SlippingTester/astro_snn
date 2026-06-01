"""Sweep γ x α для поиска физиологического режима без Ca2+-лавины.

Запускает cl_minisanity для каждой пары (gamma, alpha) и строит
сводную таблицу. Цель: найти режим K in [30, 150] / 196, exc in [5, 50] Hz.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_gamma_alpha_sweep --device cuda
    .venv\\Scripts\\python.exe -m experiments.cl_gamma_alpha_sweep --device cuda ^
        --n-samples 20
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Сетка поиска
GAMMA_VALUES = [0.5, 1.0, 1.5, 2.0]
ALPHA_VALUES = [3.0, 5.0, 7.0, 10.0]

# Целевые диапазоны (sweet zone)
K_MIN, K_MAX       = 20, 160      # active domains / 196
RATE_MIN, RATE_MAX = 5.0, 50.0    # Hz


def score(row: dict) -> float:
    """Чем выше — тем ближе к sweet zone. Штрафуем за лавину и за мёртвую сеть."""
    if row["has_nan"] or not row["ok"]:
        return -1.0
    # Нормируем K в [0,1] относительно целевого диапазона
    k_frac = row["K"] / row["n_astro"]
    k_center = (K_MIN + K_MAX) / 2 / row["n_astro"]   # ~0.46
    k_score = 1.0 - abs(k_frac - k_center) / k_center
    # exc_rate тоже в нужном диапазоне
    r = row["exc_rate"]
    r_score = 1.0 if RATE_MIN <= r <= RATE_MAX else max(0.0, 1.0 - abs(r - 25) / 25)
    return k_score * r_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="configs/cl_mnist_28_sweet.yaml")
    parser.add_argument("--n-samples", type=int, default=20,
                        help="Samples per config (more = more accurate Ca2+ estimate)")
    parser.add_argument("--t-per-sample", type=float, default=100.0)
    parser.add_argument("--gamma-values", nargs="+", type=float, default=GAMMA_VALUES)
    parser.add_argument("--alpha-values", nargs="+", type=float, default=ALPHA_VALUES)
    args = parser.parse_args()

    python = str(REPO_ROOT / ".venv" / "Scripts" / "python.exe")
    results = []

    total = len(args.gamma_values) * len(args.alpha_values)
    idx = 0
    for gamma in args.gamma_values:
        for alpha in args.alpha_values:
            idx += 1
            print(f"\n[{idx:2d}/{total}] gamma={gamma:.1f}  alpha={alpha:.1f} ...", flush=True)
            cmd = [
                python, "-u", "-m", "experiments.cl_minisanity",
                "--device", args.device,
                "--config", args.config,
                "--gamma", str(gamma),
                "--alpha", str(alpha),
                "--n-samples", str(args.n_samples),
                "--t-per-sample", str(args.t_per_sample),
            ]
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                cwd=str(REPO_ROOT),
                env={**__import__("os").environ,
                     "PYTHONIOENCODING": "utf-8",
                     "PYTHONUNBUFFERED": "1"},
            )
            # Парсим METRICS_JSON из stdout
            row = None
            for line in proc.stdout.splitlines():
                if line.startswith("METRICS_JSON:"):
                    try:
                        row = json.loads(line[len("METRICS_JSON:"):].strip())
                    except json.JSONDecodeError:
                        pass
                print(" ", line)
            if row is None:
                print("  [WARN] no METRICS_JSON in output, stderr:")
                print(proc.stderr[:400])
                row = {"gamma": gamma, "alpha": alpha, "exc_rate": -1,
                       "ca_mean": -1, "K": -1, "n_astro": 196,
                       "a_max": -1, "has_nan": True, "ok": False,
                       "layout": "linear", "v_exc": 0, "wb_mean": 0,
                       "wb_std": 0, "ca_max": -1}
            results.append(row)

    # --- Сводная таблица ---
    print("\n" + "=" * 82)
    print(f"{'gamma':>6} {'alpha':>6} | {'exc_rate':>9} {'ca_mean':>8} {'ca_max':>8} "
          f"{'K/196':>7} {'a_max':>6} {'wb_std':>7} | score")
    print("-" * 82)

    results.sort(key=score, reverse=True)
    for r in results:
        k_str = f"{r['K']}/{r['n_astro']}" if r['K'] >= 0 else "—"
        sc = score(r)
        flag = " <-- BEST" if r is results[0] else ""
        in_zone = RATE_MIN <= r["exc_rate"] <= RATE_MAX and K_MIN <= r["K"] <= K_MAX
        zone_mark = " *" if in_zone else ""
        print(f"  {r['gamma']:5.1f} {r['alpha']:6.1f} | "
              f"{r['exc_rate']:9.2f} {r['ca_mean']:8.3f} {r['ca_max']:8.3f} "
              f"{k_str:>7} {r['a_max']:6.3f} {r['wb_std']:7.5f} | "
              f"{sc:.3f}{zone_mark}{flag}")
    print("=" * 82)
    print("* = in sweet zone (exc [5,50] Hz AND K [20,160]/196)")

    # Победитель
    best = results[0]
    print(f"\nRECOMMENDED: gamma={best['gamma']}  alpha={best['alpha']}")
    print(f"  exc_rate={best['exc_rate']} Hz  ca_mean={best['ca_mean']}  "
          f"K={best['K']}/{best['n_astro']}  score={score(best):.3f}")


if __name__ == "__main__":
    main()
