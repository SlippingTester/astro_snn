"""CLI для эксперимента Этап 8 part B (TASK §4.3).

Запускает 5 фаз:
  pretrain  — B.2 pretrain на 7 паттернах (~2 ч).
  sustained — B.3 sustained testing ACM + SNN (~3 ч).
  cued      — B.4 cued testing negative control (~1 ч).
  analyze   — B.5 сравнительный анализ + verdict + plots (~10 мин).
  all       — pretrain → sustained → cued → analyze.

CLI:
  python -m experiments.snan.run_part_b --phase pretrain
  python -m experiments.snan.run_part_b --phase sustained
  python -m experiments.snan.run_part_b --phase cued
  python -m experiments.snan.run_part_b --phase analyze
  python -m experiments.snan.run_part_b --phase all

Главный JSON: results/etap_8_impl/etap_8_impl.json
Артефакты:    results/etap_8_impl/*.{png,pt}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.snan.protocol import (  # noqa: E402
    PretrainConfig, TestingConfig,
    run_pretrain, run_sustained_testing, run_cued_testing,
)
from experiments.snan.metrics import (  # noqa: E402
    aggregate_separability, robustness_curve, confusion_matrix,
    verdict, compare_protocols,
)


RESULTS_DIR = REPO_ROOT / "results" / "etap_8_impl"
RESULTS_JSON = RESULTS_DIR / "etap_8_impl.json"
W_BASE_PATH = RESULTS_DIR / "B2_w_base_after_pretrain.pt"
IMPRINTS_PATH = RESULTS_DIR / "B2_imprints.pt"


# Default selected patterns если B.1 не запускался отдельно.
# Финальный список фиксируется в JSON.B1_pattern_selection после B.1.
DEFAULT_SELECTED_PATTERNS = ["X", "U", "E", "A", "0", "1", "2"]


def _load_json() -> dict[str, Any]:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    return {}


def _save_json(data: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _make_baseline_net():
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = load_config(REPO_ROOT / "configs" / "baseline.yaml")
    torch.manual_seed(42)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def _selected_patterns(json_data: dict[str, Any]) -> list[str]:
    sel = json_data.get("B1_pattern_selection", {}).get("selected_patterns")
    return sel if sel else DEFAULT_SELECTED_PATTERNS


# =========================================================================
# Phase: pretrain
# =========================================================================


def phase_pretrain(json_data: dict[str, Any]) -> dict[str, Any]:
    print("[B.2] pretrain on 7 patterns (~2 hours)...", file=sys.stderr)
    selected = _selected_patterns(json_data)
    print(f"[B.2] selected_patterns = {selected}", file=sys.stderr)

    net, cfg = _make_baseline_net()
    dt = float(cfg["simulation"]["dt"])

    config = PretrainConfig(pattern_names=selected)
    res = run_pretrain(net, config, dt=dt)

    # Сохранить .pt артефакты.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(res["w_base_after"].cpu(), W_BASE_PATH)
    torch.save(
        {k: v.cpu() for k, v in res["imprints"].items()},
        IMPRINTS_PATH,
    )

    summary = res["pretrain_summary"]
    summary["selected_patterns"] = selected
    summary["w_base_path"] = str(W_BASE_PATH.relative_to(REPO_ROOT))
    summary["imprints_path"] = str(IMPRINTS_PATH.relative_to(REPO_ROOT))

    print(
        f"[B.2] done. wall={summary['wall_time_sec']:.1f}s, "
        f"Δw_mean={summary['delta_w_mean']:+.6f}, "
        f"mean_exc_during_pretrain="
        f"{summary['mean_exc_rate_during_pretrain_hz']:.2f} Hz",
        file=sys.stderr,
    )

    return summary


# =========================================================================
# Phase: sustained
# =========================================================================


def _load_imprints() -> dict[str, torch.Tensor]:
    if not IMPRINTS_PATH.exists():
        raise FileNotFoundError(
            f"Imprints missing: {IMPRINTS_PATH}. Запустите --phase pretrain."
        )
    return torch.load(IMPRINTS_PATH)


def _load_w_base() -> torch.Tensor:
    if not W_BASE_PATH.exists():
        raise FileNotFoundError(
            f"w_base missing: {W_BASE_PATH}. Запустите --phase pretrain."
        )
    return torch.load(W_BASE_PATH)


def _make_net_with_pretrained(json_data: dict[str, Any]):
    """Создать сеть и подставить pretrained w_base."""
    net, cfg = _make_baseline_net()
    w_pre = _load_w_base()
    assert w_pre.shape == net.syn_exc_exc.w_base.shape, (
        f"w_base shape mismatch: {w_pre.shape} vs {net.syn_exc_exc.w_base.shape}"
    )
    net.syn_exc_exc.w_base.copy_(w_pre)
    net.syn_exc_exc.w_eff.copy_(w_pre)
    return net, cfg


_V2_OVERRIDES = dict(
    warmup_duration_ms=2000,
    cue_duration_ms=10000,
    pause_after_cue_ms=1000,
    measurement_window_ms=(6000, 10000),
)


def _testing_config(selected, gamma, variant: str = "v1"):
    """Construct TestingConfig для sustained scenario.

    variant='v1' — оригинальный TASK (cue=2 сек, warm=6 сек, окно [700, 2000]).
    variant='v2' — после quick pilot (cue=10 сек, warm=2 сек, окно [6000, 10000]).
    """
    kwargs = dict(pattern_names=selected, gamma=gamma, stdp_enabled=False)
    if variant == "v2":
        kwargs.update(_V2_OVERRIDES)
    return TestingConfig(**kwargs)


def phase_sustained(
    json_data: dict[str, Any], variant: str = "v1",
) -> dict[str, Any]:
    suffix = " v2" if variant == "v2" else ""
    print(f"[B.3{suffix}] sustained testing ACM + SNN...", file=sys.stderr)
    selected = _selected_patterns(json_data)
    imprints = _load_imprints()

    # ACM-SNN (γ=2)
    print(f"[B.3{suffix}] scenario A: ACM-SNN (γ=2)...", file=sys.stderr)
    net_acm, cfg_acm = _make_net_with_pretrained(json_data)
    dt = float(cfg_acm["simulation"]["dt"])
    config_acm = _testing_config(selected, gamma=2.0, variant=variant)
    t0 = time.perf_counter()
    res_acm = run_sustained_testing(net_acm, config_acm, imprints, dt=dt)
    wall_acm = time.perf_counter() - t0
    print(f"[B.3{suffix}] ACM-SNN done in {wall_acm:.1f}s", file=sys.stderr)

    # SNN baseline (γ=0)
    print(f"[B.3{suffix}] scenario B: SNN baseline (γ=0)...", file=sys.stderr)
    net_snn, cfg_snn = _make_net_with_pretrained(json_data)
    config_snn = _testing_config(selected, gamma=0.0, variant=variant)
    t0 = time.perf_counter()
    res_snn = run_sustained_testing(net_snn, config_snn, imprints, dt=dt)
    wall_snn = time.perf_counter() - t0
    print(f"[B.3{suffix}] SNN baseline done in {wall_snn:.1f}s",
          file=sys.stderr)

    aggregated = aggregate_separability(res_acm, res_snn)
    rob = robustness_curve(res_acm, res_snn)

    block = {
        "acm_snn": res_acm,
        "snn_baseline": res_snn,
        "aggregated": aggregated,
        "robustness": rob,
        "wall_time_sec_total": round(wall_acm + wall_snn, 2),
    }

    # Печать резюме.
    sep_n0 = aggregated["by_noise"]["noise_0.00"]
    print(
        f"[B.3] sep_acm@n0={sep_n0['acm']['separability']:.4f}, "
        f"sep_snn@n0={sep_n0['snn']['separability']:.4f}, "
        f"Δsep={sep_n0['delta_separability']:+.4f}",
        file=sys.stderr,
    )
    return block


# =========================================================================
# Phase: cued (negative control)
# =========================================================================


def phase_cued(json_data: dict[str, Any]) -> dict[str, Any]:
    print("[B.4] cued testing negative control (~1 hour)...",
          file=sys.stderr)
    selected = _selected_patterns(json_data)
    imprints = _load_imprints()

    # ACM-SNN (γ=2)
    print("[B.4] scenario A: cued ACM-SNN (γ=2)...", file=sys.stderr)
    net_acm, cfg_acm = _make_net_with_pretrained(json_data)
    dt = float(cfg_acm["simulation"]["dt"])
    config_acm = TestingConfig(
        pattern_names=selected, gamma=2.0, stdp_enabled=False,
        cue_duration_ms=200, measurement_window_ms=(50, 200),
    )
    t0 = time.perf_counter()
    res_acm = run_cued_testing(net_acm, config_acm, imprints, dt=dt)
    wall_acm = time.perf_counter() - t0
    print(f"[B.4] cued ACM-SNN done in {wall_acm:.1f}s", file=sys.stderr)

    # SNN baseline (γ=0)
    print("[B.4] scenario B: cued SNN baseline (γ=0)...", file=sys.stderr)
    net_snn, cfg_snn = _make_net_with_pretrained(json_data)
    config_snn = TestingConfig(
        pattern_names=selected, gamma=0.0, stdp_enabled=False,
        cue_duration_ms=200, measurement_window_ms=(50, 200),
    )
    t0 = time.perf_counter()
    res_snn = run_cued_testing(net_snn, config_snn, imprints, dt=dt)
    wall_snn = time.perf_counter() - t0
    print(f"[B.4] cued SNN baseline done in {wall_snn:.1f}s", file=sys.stderr)

    aggregated = aggregate_separability(res_acm, res_snn)
    rob = robustness_curve(res_acm, res_snn)

    block = {
        "acm_snn": res_acm,
        "snn_baseline": res_snn,
        "aggregated": aggregated,
        "robustness": rob,
        "wall_time_sec_total": round(wall_acm + wall_snn, 2),
    }

    sep_n0 = aggregated["by_noise"]["noise_0.00"]
    print(
        f"[B.4] sep_acm@n0={sep_n0['acm']['separability']:.4f}, "
        f"sep_snn@n0={sep_n0['snn']['separability']:.4f}, "
        f"Δsep={sep_n0['delta_separability']:+.4f}",
        file=sys.stderr,
    )
    return block


# =========================================================================
# Phase: analyze (B.5)
# =========================================================================


def phase_analyze(json_data: dict[str, Any]) -> dict[str, Any]:
    """B.5 — сравнение sustained vs cued, verdict, plots."""
    print("[B.5] comparison + verdict + plots...", file=sys.stderr)

    sustained = json_data.get("B3_sustained")
    cued = json_data.get("B4_cued")
    if sustained is None or cued is None:
        raise RuntimeError(
            "B3_sustained or B4_cued missing in JSON — run those phases first"
        )

    # Verdict.
    v = verdict(
        sustained_acm=sustained["acm_snn"],
        sustained_snn=sustained["snn_baseline"],
        cued_acm=cued["acm_snn"],
        cued_snn=cued["snn_baseline"],
    )

    # Comparison.
    cmp_block = compare_protocols(
        sustained_acm=sustained["acm_snn"],
        sustained_snn=sustained["snn_baseline"],
        cued_acm=cued["acm_snn"],
        cued_snn=cued["snn_baseline"],
    )

    # === PLOTS ===
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sustained_agg = sustained["aggregated"]
    cued_agg = cued["aggregated"]
    sustained_rob = sustained["robustness"]
    cued_rob = cued["robustness"]

    # B3 plots.
    _plot_separability_curve(
        sustained_agg, RESULTS_DIR / "B3_sustained_separability_curve.png",
        title="B.3 sustained — separability vs noise level",
    )
    _plot_robustness_curve(
        sustained_rob, RESULTS_DIR / "B3_sustained_robustness_curve.png",
        title="B.3 sustained — robustness curve (corr_with_target vs noise)",
    )
    _plot_confusion(
        confusion_matrix(sustained["acm_snn"], 0.0),
        RESULTS_DIR / "B3_sustained_confusion_acm.png",
        title="B.3 sustained ACM-SNN — confusion matrix @ noise=0",
    )
    _plot_confusion(
        confusion_matrix(sustained["snn_baseline"], 0.0),
        RESULTS_DIR / "B3_sustained_confusion_snn.png",
        title="B.3 sustained SNN baseline — confusion matrix @ noise=0",
    )

    # B4 plots.
    _plot_separability_curve(
        cued_agg, RESULTS_DIR / "B4_cued_separability_curve.png",
        title="B.4 cued — separability vs noise level",
    )
    _plot_robustness_curve(
        cued_rob, RESULTS_DIR / "B4_cued_robustness_curve.png",
        title="B.4 cued — robustness curve",
    )
    _plot_confusion(
        confusion_matrix(cued["acm_snn"], 0.0),
        RESULTS_DIR / "B4_cued_confusion_acm.png",
        title="B.4 cued ACM-SNN — confusion matrix @ noise=0",
    )
    _plot_confusion(
        confusion_matrix(cued["snn_baseline"], 0.0),
        RESULTS_DIR / "B4_cued_confusion_snn.png",
        title="B.4 cued SNN baseline — confusion matrix @ noise=0",
    )

    # Главный plot для главы 3 ВКР.
    _plot_protocol_comparison(
        sustained, cued, sustained_agg, cued_agg,
        sustained_rob, cued_rob,
        cmp_block, v,
        RESULTS_DIR / "B5_protocol_comparison.png",
    )

    print(
        f"[B.5] verdict: H1={v['H1_sustained_at_noise_0']}, "
        f"H2={v['H2_robustness_at_noise_0_3']}, "
        f"H3={v['H3_cued_negligible']}, summary={v['summary']}",
        file=sys.stderr,
    )

    return {
        "verdict": v,
        "comparison": cmp_block,
    }


# =========================================================================
# Plot helpers
# =========================================================================


def _plot_separability_curve(agg: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    nl = agg["noise_levels"]
    ax.plot(nl, agg["separability_acm"], "o-", label="ACM-SNN (γ=2)",
            color="indianred", lw=2, ms=8)
    ax.plot(nl, agg["separability_snn"], "s-", label="SNN baseline (γ=0)",
            color="steelblue", lw=2, ms=8)
    ax.plot(nl, agg["delta_separability"], "v--",
            label="Δseparability (ACM - SNN)",
            color="darkgreen", lw=2, ms=8)
    ax.axhline(0.05, color="gray", linestyle=":", alpha=0.6,
               label="threshold H1 = 0.05")
    ax.set_xlabel("noise level"); ax.set_ylabel("separability")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def _plot_robustness_curve(rob: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    nl = rob["noise_levels"]
    ax.errorbar(nl, rob["corr_acm_mean"], yerr=rob["corr_acm_std"],
                marker="o", label="ACM-SNN (γ=2)", color="indianred",
                lw=2, ms=8, capsize=4)
    ax.errorbar(nl, rob["corr_snn_mean"], yerr=rob["corr_snn_std"],
                marker="s", label="SNN baseline (γ=0)", color="steelblue",
                lw=2, ms=8, capsize=4)
    ax.set_xlabel("noise level"); ax.set_ylabel("corr_with_target")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def _plot_confusion(cm_block: dict, path: Path, title: str) -> None:
    pn = cm_block["pattern_names"]
    cm = np.array(cm_block["matrix"])
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(pn))); ax.set_xticklabels([f"imp {p}" for p in pn])
    ax.set_yticks(range(len(pn))); ax.set_yticklabels([f"rec {p}" for p in pn])
    for i in range(len(pn)):
        for j in range(len(pn)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    fontsize=9,
                    color="white" if abs(cm[i, j]) > 0.5 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def _plot_protocol_comparison(
    sustained, cued, sus_agg, cued_agg, sus_rob, cued_rob,
    cmp_block, verdict_block, path: Path,
) -> None:
    """B5_protocol_comparison.png — главный plot главы 3 ВКР."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # (a) Δsep vs noise (4 кривые)
    nl = sus_agg["noise_levels"]
    ax_a.plot(nl, sus_agg["separability_acm"], "o-",
              label="sustained ACM (γ=2)", color="indianred", lw=2)
    ax_a.plot(nl, sus_agg["separability_snn"], "o--",
              label="sustained SNN (γ=0)", color="indianred",
              alpha=0.5, lw=2)
    ax_a.plot(nl, cued_agg["separability_acm"], "s-",
              label="cued ACM (γ=2)", color="steelblue", lw=2)
    ax_a.plot(nl, cued_agg["separability_snn"], "s--",
              label="cued SNN (γ=0)", color="steelblue",
              alpha=0.5, lw=2)
    ax_a.set_xlabel("noise level"); ax_a.set_ylabel("separability")
    ax_a.set_title("(a) separability vs noise: sustained vs cued × ACM vs SNN")
    ax_a.legend(loc="best", fontsize=8); ax_a.grid(alpha=0.3)

    # (b) corr_with_target vs noise
    ax_b.errorbar(nl, sus_rob["corr_acm_mean"], yerr=sus_rob["corr_acm_std"],
                  marker="o", label="sustained ACM", color="indianred",
                  lw=2, capsize=3)
    ax_b.errorbar(nl, sus_rob["corr_snn_mean"], yerr=sus_rob["corr_snn_std"],
                  marker="o", label="sustained SNN", color="indianred",
                  alpha=0.5, lw=2, ls="--", capsize=3)
    ax_b.errorbar(nl, cued_rob["corr_acm_mean"], yerr=cued_rob["corr_acm_std"],
                  marker="s", label="cued ACM", color="steelblue",
                  lw=2, capsize=3)
    ax_b.errorbar(nl, cued_rob["corr_snn_mean"], yerr=cued_rob["corr_snn_std"],
                  marker="s", label="cued SNN", color="steelblue",
                  alpha=0.5, lw=2, ls="--", capsize=3)
    ax_b.set_xlabel("noise level"); ax_b.set_ylabel("corr_with_target")
    ax_b.set_title("(b) robustness curves")
    ax_b.legend(loc="best", fontsize=8); ax_b.grid(alpha=0.3)

    # (c) a_astro_mean by group
    groups = ["sus ACM", "sus SNN", "cued ACM", "cued SNN"]

    def _a_astro(results, gamma):
        vals = []
        for pname, by_n in results["per_pattern"].items():
            for nlk, reps in by_n.items():
                for rb in reps:
                    vals.append(rb["a_astro_mean_during_window"])
        return float(np.mean(vals)) if vals else 0.0

    a_vals = [
        _a_astro(sustained["acm_snn"], 2.0),
        _a_astro(sustained["snn_baseline"], 0.0),
        _a_astro(cued["acm_snn"], 2.0),
        _a_astro(cued["snn_baseline"], 0.0),
    ]
    colors = ["indianred", "lightcoral", "steelblue", "lightblue"]
    bars = ax_c.bar(groups, a_vals, color=colors, edgecolor="black")
    for bar, v in zip(bars, a_vals):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + max(a_vals) * 0.02,
                  f"{v:.3f}", ha="center", fontsize=9)
    ax_c.set_ylabel("mean a_astro during window")
    ax_c.set_title("(c) astrocyte activation by protocol × γ")
    ax_c.grid(axis="y", alpha=0.3)

    # (d) verdict text
    ax_d.axis("off")
    txt_lines = [
        f"VERDICT: {verdict_block['summary']}",
        "",
        f"H1 (sustained Δsep@n=0 ≥ 0.05): "
        f"{'✓ PASS' if verdict_block['H1_sustained_at_noise_0'] else '✗ FAIL'} "
        f"(Δ={verdict_block['delta_sep_sustained_at_noise_0']:+.3f})",
        f"H2 (sustained Δcorr@n=0.3 ≥ 0.10): "
        f"{'✓ PASS' if verdict_block['H2_robustness_at_noise_0_3'] else '✗ FAIL'} "
        f"(Δ={verdict_block['delta_corr_sustained_at_noise_0_3']:+.3f})",
        f"H3 (cued Δsep < 0.05 везде): "
        f"{'✓ PASS' if verdict_block['H3_cued_negligible'] else '✗ FAIL'} "
        f"(max Δ={verdict_block['max_delta_sep_cued']:+.3f})",
        "",
        f"Reformulated consequence 1: "
        f"{'CONFIRMED' if verdict_block['consequence_1_confirmed_in_reformulated_form'] else 'NOT CONFIRMED'}",
        f"Methodological contribution: "
        f"{'YES' if verdict_block['methodological_contribution'] else 'NO'}",
        "",
        f"Comparison interpretation:",
        f"  {cmp_block['interpretation']}",
        f"  a_astro_sustained / a_astro_cued = "
        f"{cmp_block['a_astro_ratio_sustained_to_cued']}",
    ]
    ax_d.text(
        0.02, 0.98, "\n".join(txt_lines),
        transform=ax_d.transAxes, va="top", ha="left",
        fontsize=10, family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.95),
    )

    fig.suptitle(
        "B.5 — protocol comparison (sustained vs cued, ACM vs SNN)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# =========================================================================
# B.1 — pattern selection (5 минут аналитики)
# =========================================================================


def phase_b1_pattern_selection() -> dict[str, Any]:
    """B.1 — выбор 7 паттернов из 10 по min Hamming + min density variance."""
    import itertools
    from experiments.snan.patterns import (
        PATTERNS, hamming_distance, pattern_density,
    )

    print("[B.1] running pattern selection...", file=sys.stderr)
    all_names = list(PATTERNS.keys())
    candidates: list[dict[str, Any]] = []

    for combo in itertools.combinations(all_names, 7):
        hamming_pairs = [
            hamming_distance(PATTERNS[a], PATTERNS[b])
            for a, b in itertools.combinations(combo, 2)
        ]
        min_h = min(hamming_pairs)
        densities = [pattern_density(PATTERNS[n]) for n in combo]
        density_var = float(np.var(densities))
        density_mean = float(np.mean(densities))
        candidates.append({
            "patterns": list(combo),
            "min_hamming": int(min_h),
            "mean_hamming": round(float(np.mean(hamming_pairs)), 2),
            "density_variance": round(density_var, 6),
            "mean_density": round(density_mean, 4),
        })

    # Топ-3 по min_hamming.
    candidates.sort(key=lambda c: (-c["min_hamming"], c["density_variance"]))
    top3 = candidates[:3]
    selected = top3[0]

    # Также сохраняем альтернативы.
    alternatives = [
        {k: v for k, v in c.items() if k != "patterns"}
        | {"patterns": c["patterns"]}
        for c in top3[1:]
    ]

    summary = {
        "selected_patterns": selected["patterns"],
        "min_pairwise_hamming": selected["min_hamming"],
        "mean_pairwise_hamming": selected["mean_hamming"],
        "mean_density": selected["mean_density"],
        "density_variance": selected["density_variance"],
        "alternatives": alternatives,
        "n_combinations_evaluated": len(candidates),
    }

    # Plot: pairwise Hamming heatmap для выбранных.
    sel = selected["patterns"]
    n = len(sel)
    h_mat = np.zeros((n, n))
    for i, a in enumerate(sel):
        for j, b in enumerate(sel):
            if i == j:
                h_mat[i, j] = 0
            else:
                h_mat[i, j] = hamming_distance(PATTERNS[a], PATTERNS[b])
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    im = ax.imshow(h_mat, cmap="Greens", vmin=0, vmax=64)
    ax.set_xticks(range(n)); ax.set_xticklabels(sel)
    ax.set_yticks(range(n)); ax.set_yticklabels(sel)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{int(h_mat[i, j])}", ha="center", va="center",
                    fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(
        f"B.1 — pairwise Hamming for selected 7 patterns "
        f"({sel}); min={selected['min_hamming']}"
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "B1_pattern_pairwise.png", dpi=120)
    plt.close(fig)

    print(
        f"[B.1] selected: {sel}, min_hamming={selected['min_hamming']}, "
        f"density_var={selected['density_variance']:.6f}",
        file=sys.stderr,
    )
    return summary


# =========================================================================
# Main
# =========================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["b1", "pretrain", "sustained", "cued", "analyze", "all"],
        required=True,
    )
    parser.add_argument(
        "--variant",
        choices=["v1", "v2"],
        default="v1",
        help=("v1 — оригинальный TASK (cue=2 сек, warm=6 сек). "
              "v2 — после pilot (cue=10 сек, warm=2 сек, окно [6000, 10000])."),
    )
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_data = _load_json()

    if args.phase in ("b1", "all"):
        b1 = phase_b1_pattern_selection()
        json_data["B1_pattern_selection"] = b1
        _save_json(json_data)
        if args.phase == "b1":
            return 0

    if args.phase in ("pretrain", "all"):
        b2 = phase_pretrain(json_data)
        json_data["B2_pretrain"] = b2
        _save_json(json_data)
        if args.phase == "pretrain":
            return 0

    if args.phase in ("sustained", "all"):
        b3 = phase_sustained(json_data, variant=args.variant)
        key = "B3_sustained_v2" if args.variant == "v2" else "B3_sustained"
        json_data[key] = b3
        _save_json(json_data)
        if args.phase == "sustained":
            return 0

    if args.phase in ("cued", "all"):
        b4 = phase_cued(json_data)
        json_data["B4_cued"] = b4
        _save_json(json_data)
        if args.phase == "cued":
            return 0

    if args.phase in ("analyze", "all"):
        b5 = phase_analyze(json_data)
        json_data["B5_comparison"] = b5["comparison"]
        json_data["B_final_verdict"] = b5["verdict"]
        _save_json(json_data)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
