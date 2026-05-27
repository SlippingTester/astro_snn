"""Analysis of PATCH-CL-03 results: compare γ=0 vs γ=1.

Читает оба `cl_full_g00` и `cl_full_g10` директорий, считает:
- Average accuracy для обоих конфигов
- Backward Transfer
- Forward Transfer (если доступно)
- Accuracy matrix heatmaps (текстом)
- Эволюция w_base_std во времени (по task)

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_full_analyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"

CONFIGS = {
    "g00": {"dir": "cl_full_g00", "gamma": 0.0, "label": "SNN baseline (γ=0)"},
    "g10": {"dir": "cl_full_g10", "gamma": 1.0, "label": "ACM-SNN (γ=1)"},
}


def load_config_results(config_dir: str) -> dict | None:
    p = RESULTS_DIR / config_dir
    if not p.exists():
        return None

    final_path = p / "final_results.json"
    acc_path = p / "accuracy_matrix.json"
    if not final_path.exists():
        return None

    with open(final_path, encoding="utf-8") as f:
        final = json.load(f)
    with open(acc_path, encoding="utf-8") as f:
        acc = json.load(f)

    return {
        "summary": final["summary"],
        "accuracy_matrix": np.array(acc["data"]["matrix"]),
    }


def print_matrix(mat: np.ndarray, label: str):
    print(f"\n  {label}:")
    print(f"  {'':>12}", end="")
    for k in range(mat.shape[1]):
        print(f"{'test_t' + str(k):>10}", end="")
    print()
    for i, row in enumerate(mat):
        print(f"  trained_t{i:<5}", end="")
        for v in row:
            if v < 0:
                print(f"{'  -':>10}", end="")
            else:
                print(f"{v:>10.4f}", end="")
        print()


def main():
    g00 = load_config_results(CONFIGS["g00"]["dir"])
    g10 = load_config_results(CONFIGS["g10"]["dir"])

    if g00 is None and g10 is None:
        print("[ERROR] Ни один результат не найден. "
              "Запусти cl_full_run.py сначала.")
        sys.exit(1)

    print("=" * 80)
    print("PATCH-CL-03 ANALYSIS: γ=0 (baseline) vs γ=1 (ACM)")
    print("=" * 80)

    for key, cfg_info in CONFIGS.items():
        res = g00 if key == "g00" else g10
        if res is None:
            print(f"\n[{cfg_info['label']}] NOT FOUND — пропускаем")
            continue
        s = res["summary"]
        print(f"\n[{cfg_info['label']}]")
        print(f"  Avg accuracy (final row): {s['average_accuracy']:.4f}")
        print(f"  Backward Transfer (BWT):  {s['backward_transfer']:+.4f}")
        print(f"  Diagonal acc[k,k]:        {[round(v, 4) for v in s['diagonal_accuracy']]}")
        print(f"  Final row:                {[round(v, 4) for v in s['final_row_accuracy']]}")
        print_matrix(res["accuracy_matrix"], f"{cfg_info['label']} accuracy matrix")

    # --- Compare ---
    if g00 is not None and g10 is not None:
        print("\n" + "=" * 80)
        print("COMPARISON  (ACM − baseline)")
        print("=" * 80)
        d_avg = g10["summary"]["average_accuracy"] - g00["summary"]["average_accuracy"]
        d_bwt = g10["summary"]["backward_transfer"] - g00["summary"]["backward_transfer"]
        print(f"  Δ Avg accuracy:     {d_avg:+.4f}")
        print(f"  Δ BWT:              {d_bwt:+.4f}")
        print()
        if d_avg > 0.05:
            print("  → ACM показывает существенно ЛУЧШЕЕ среднее accuracy (+5% порог)")
        elif d_avg < -0.05:
            print("  → ACM показывает существенно ХУДШЕЕ среднее accuracy (−5% порог)")
        else:
            print("  → ACM и baseline дают эквивалентное avg accuracy (разрыв < 5%)")

        if d_bwt > 0.05:
            print("  → ACM защищает от forgetting (BWT менее отрицательный)")
        elif d_bwt < -0.05:
            print("  → ACM усугубляет forgetting (BWT более отрицательный)")
        else:
            print("  → ACM и baseline дают эквивалентный BWT")

    # --- Evolution: w_base_std per task ---
    print("\n" + "=" * 80)
    print("EVOLUTION: w_base_std at end of each task")
    print("=" * 80)
    print(f"  {'task':>6}", end="")
    for cfg_info in CONFIGS.values():
        print(f"{cfg_info['label'][:20]:>22}", end="")
    print()
    for task_id in range(5):
        print(f"  {task_id:>6}", end="")
        for cfg_info in CONFIGS.values():
            p = RESULTS_DIR / cfg_info["dir"] / f"task_{task_id}_summary.json"
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    blob = json.load(f)
                wb = blob["summary"]["final_state"]["w_base_std"]
                print(f"{wb:>22.4f}", end="")
            else:
                print(f"{'  -':>22}", end="")
        print()

    # --- Evolution: n_active_domains per task ---
    print("\n" + "=" * 80)
    print("EVOLUTION: n_active_domains at end of each task")
    print("=" * 80)
    print(f"  {'task':>6}", end="")
    for cfg_info in CONFIGS.values():
        print(f"{cfg_info['label'][:20]:>22}", end="")
    print()
    for task_id in range(5):
        print(f"  {task_id:>6}", end="")
        for cfg_info in CONFIGS.values():
            p = RESULTS_DIR / cfg_info["dir"] / f"task_{task_id}_summary.json"
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    blob = json.load(f)
                nd = blob["summary"]["final_state"]["n_active_domains"]
                print(f"{nd:>22}", end="")
            else:
                print(f"{'  -':>22}", end="")
        print()


if __name__ == "__main__":
    main()
