"""Скрипт разведки Этапа 8 (часть A).

Запускает суб-эксперименты A1–A5 и сохраняет результаты в
``results/etap_8_recon.json`` + plots в ``results/etap_8_recon/``.

A1 — анализ паттернов (density, overlap, Hamming, plot).
A2–A5 добавляются в последующих коммитах.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

# repo root is parent of "scripts/"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.snan.patterns import (  # noqa: E402
    PATTERNS,
    hamming_distance,
    pairwise_overlap,
    pattern_density,
)


RESULTS_DIR = REPO_ROOT / "results" / "etap_8_recon"
RESULTS_JSON = REPO_ROOT / "results" / "etap_8_recon.json"

OVERLAP_THRESHOLD = 0.50
MIN_HAMMING_DISTANCE = 12


def _load_results() -> dict[str, Any]:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    return {}


def _save_results(data: dict[str, Any]) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_a1() -> dict[str, Any]:
    """A1 — анализ паттернов как битовых карт.

    Returns
    -------
    dict
        Сводка с density, max_pairwise_overlap, min_hamming_distance,
        worst_pair, all_pass.
    """
    names = list(PATTERNS.keys())
    density = {name: pattern_density(PATTERNS[name]) for name in names}

    overlaps: dict[tuple[str, str], float] = {}
    hammings: dict[tuple[str, str], int] = {}
    for a, b in itertools.combinations(names, 2):
        overlaps[(a, b)] = pairwise_overlap(PATTERNS[a], PATTERNS[b])
        hammings[(a, b)] = hamming_distance(PATTERNS[a], PATTERNS[b])

    max_pair = max(overlaps.items(), key=lambda kv: kv[1])
    min_pair = min(hammings.items(), key=lambda kv: kv[1])

    all_pass = (
        max_pair[1] < OVERLAP_THRESHOLD
        and min_pair[1] >= MIN_HAMMING_DISTANCE
    )

    summary = {
        "density": {n: round(density[n], 4) for n in names},
        "max_pairwise_overlap": round(max_pair[1], 4),
        "max_overlap_pair": list(max_pair[0]),
        "min_hamming_distance": int(min_pair[1]),
        "min_hamming_pair": list(min_pair[0]),
        "worst_pair": list(max_pair[0]),  # legacy name (TASK §3.2)
        "mean_pairwise_overlap": round(
            float(np.mean(list(overlaps.values()))), 4
        ),
        "mean_hamming_distance": round(
            float(np.mean(list(hammings.values()))), 4
        ),
        "all_pass": bool(all_pass),
        "overlap_threshold": OVERLAP_THRESHOLD,
        "min_hamming_threshold": MIN_HAMMING_DISTANCE,
    }

    # Plot — 10 субплотов 8x8.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for ax, name in zip(axes.flat, names):
        ax.imshow(PATTERNS[name], cmap="Greys", vmin=0, vmax=1)
        ax.set_title(f"{name}  d={density[name]:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"A1: 10 hand-coded 8x8 patterns  "
        f"(max overlap={max_pair[1]:.2f} on {max_pair[0]}, "
        f"min Hamming={min_pair[1]} on {min_pair[0]})"
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A1_patterns.png", dpi=120)
    plt.close(fig)

    # Дополнительный plot — heatmaps overlap и Hamming для отчёта.
    n = len(names)
    ov_mat = np.zeros((n, n))
    ha_mat = np.zeros((n, n), dtype=int)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                ov_mat[i, j] = 1.0
                ha_mat[i, j] = 0
            elif i < j:
                ov_mat[i, j] = overlaps[(a, b)]
                ov_mat[j, i] = overlaps[(a, b)]
                ha_mat[i, j] = hammings[(a, b)]
                ha_mat[j, i] = hammings[(a, b)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    im1 = ax1.imshow(ov_mat, cmap="Reds", vmin=0, vmax=1)
    ax1.set_title("pairwise overlap (IoU)")
    ax1.set_xticks(range(n)); ax1.set_xticklabels(names)
    ax1.set_yticks(range(n)); ax1.set_yticklabels(names)
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    for i in range(n):
        for j in range(n):
            ax1.text(j, i, f"{ov_mat[i, j]:.2f}", ha="center", va="center",
                     fontsize=8, color="black")

    im2 = ax2.imshow(ha_mat, cmap="Greens", vmin=0, vmax=64)
    ax2.set_title("pairwise Hamming distance")
    ax2.set_xticks(range(n)); ax2.set_xticklabels(names)
    ax2.set_yticks(range(n)); ax2.set_yticklabels(names)
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    for i in range(n):
        for j in range(n):
            ax2.text(j, i, f"{ha_mat[i, j]}", ha="center", va="center",
                     fontsize=8, color="black")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A1_overlap_hamming.png", dpi=120)
    plt.close(fig)

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subexp",
        choices=["A1", "A2", "A3", "A4", "A5", "all"],
        default="A1",
        help="Какой суб-эксперимент запустить.",
    )
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = _load_results()
    results.setdefault("_meta", {"sub_experiments_done": []})

    done = set(results["_meta"]["sub_experiments_done"])

    targets = ["A1"] if args.subexp == "all" else [args.subexp]
    for tag in targets:
        if tag == "A1":
            print("[A1] running pattern analysis...", file=sys.stderr)
            summary = run_a1()
            results["A1_patterns"] = summary
            done.add("A1")
            print(
                f"[A1] max overlap={summary['max_pairwise_overlap']:.3f}, "
                f"min Hamming={summary['min_hamming_distance']}, "
                f"all_pass={summary['all_pass']}",
                file=sys.stderr,
            )
        else:
            print(f"[{tag}] not yet implemented", file=sys.stderr)

    results["_meta"]["sub_experiments_done"] = sorted(done)
    _save_results(results)
    print(f"[done] results: {RESULTS_JSON}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
