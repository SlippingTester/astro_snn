"""A2.6 — астроцитарная модуляция на naive vs pretrained сети.

Финальный эксперимент разведки Этапа 8 части A (PATCH A2.6 от 13.05.2026).

4 сценария на сети n_exc=576:
  T0a — initial random w_base, γ=0  (baseline naive)
  T0b — initial random w_base, γ=2  (астроциты на naive)
  T0c — после S2 на 576,        γ=0  (sanity vs P.3)
  T0d — после S2 на 576,        γ=2  (астроциты на pretrained)

Metric: separability = diag − off на паттернах K/A (как в P.3).
Verdict-пороги:
  astrocytes_help_naive       : T0b − T0a ≥ 0.05
  astrocytes_help_pretrained  : T0d − T0c ≥ 0.05
  stdp_helps_in_astrocyte_mode: T0d − T0b ≥ 0.05
  p3_replicated               : |T0c − T0a − 0.004| ≤ 0.01

Запуск:
  python -m experiments.snan.run_a26 --mode sweep   # выполнить 4 сценария
  python -m experiments.snan.run_a26 --mode plots   # сгенерировать plots
  python -m experiments.snan.run_a26 --mode all     # оба этапа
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

from experiments.snan.patterns import PATTERNS, to_input_vector  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "etap_8_recon"
RESULTS_JSON = REPO_ROOT / "results" / "etap_8_recon.json"
W_BASE_PRETRAINED = RESULTS_DIR / "A25_w_base_after_S2_576.pt"
CONFIG_PATH = REPO_ROOT / "configs" / "snan_recon_576.yaml"


# =========================================================================
# Конфигурация эксперимента (по PATCH A2.6)
# =========================================================================

ACTIVE_RATE_HZ = 80.0
INACTIVE_RATE_HZ = 10.0
WARM_UP_MS = 3000.0
WARM_UP_RATE_HZ = 10.0
PRESENTATION_MS = 200.0
PAUSE_MS = 1000.0
WINDOW_MS = (50.0, 200.0)
PATTERN_NAMES = ("K", "A")
SEED = 42
SCENARIOS = ("T0a", "T0b", "T0c", "T0d")

# Verdict thresholds.
THR_HELPS = 0.05
THR_P3_SEP_DIFF = 0.004  # sep_2(576) − sep_0(576) из P.3
THR_P3_REPLICATION_TOL = 0.01


# =========================================================================
# Низкоуровневые утилиты (повторяют scripts/etap_8_recon.py)
# =========================================================================


def _set_gamma(net, value: float) -> None:
    gamma_attr = net.astrocytes.gamma
    if isinstance(gamma_attr, torch.Tensor):
        net.astrocytes.gamma.fill_(value)
    else:
        net.astrocytes.gamma = float(value)
    assert float(net.astrocytes.gamma) == float(value)


def _correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).item()
    if denom < 1e-12:
        return 0.0
    return float((a * b).sum().item() / denom)


def _poisson_dual(
    input_vec: torch.Tensor, active: float, inactive: float,
    dt_ms: float, rng: torch.Generator,
) -> torch.Tensor:
    rate = input_vec * active + (1.0 - input_vec) * inactive
    prob = rate * (dt_ms * 1e-3)
    return (torch.rand(input_vec.shape[0], generator=rng) < prob).float()


def _measure_imprint_recall(
    net,
    dt: float,
    pattern_names: tuple[str, ...],
    base_seed: int,
) -> dict[str, dict[str, Any]]:
    """4 предъявления (imprint_K, imprint_A, recall_K, recall_A) с
    3-секундным warm-up перед каждым (R.0 PATCH A2.6).
    """
    presentation_steps = int(round(PRESENTATION_MS / dt))
    warm_up_steps = int(round(WARM_UP_MS / dt))
    pause_steps = int(round(PAUSE_MS / dt))
    w0 = int(round(WINDOW_MS[0] / dt))
    w1 = int(round(WINDOW_MS[1] / dt))
    window_s = (WINDOW_MS[1] - WINDOW_MS[0]) / 1000.0
    warm_prob = WARM_UP_RATE_HZ * dt * 1e-3
    zero_in = torch.zeros(net.n_input)

    # 4 фазы по порядку: imp_K, imp_A, rec_K, rec_A.
    phases = [
        (pattern_names[0], "imprint", 0),
        (pattern_names[1], "imprint", 1),
        (pattern_names[0], "recall", 2),
        (pattern_names[1], "recall", 3),
    ]

    out: dict[str, dict[str, Any]] = {p: {} for p in pattern_names}

    # Чтобы измерять a_astro и w_eff в среднем за все 4 imprint/recall окна,
    # будем накапливать ВО ВРЕМЯ окна замера.
    a_astro_acc = []
    w_eff_acc = []

    for pname, kind, idx in phases:
        input_vec = to_input_vector(PATTERNS[pname])

        # warm-up
        warm_rng = torch.Generator()
        warm_rng.manual_seed(base_seed + 1000 * idx)
        for _ in range(warm_up_steps):
            spk = (torch.rand(net.n_input, generator=warm_rng) < warm_prob).float()
            net.step(spk, learn=True)

        # презентация
        pres_rng = torch.Generator()
        pres_rng.manual_seed(base_seed + 1000 * idx + 1)
        accum = torch.zeros(net.n_exc)
        total_input = total_exc = 0
        for s in range(presentation_steps):
            spk = _poisson_dual(input_vec, ACTIVE_RATE_HZ, INACTIVE_RATE_HZ,
                                dt, pres_rng)
            res = net.step(spk, learn=True)
            total_input += int(spk.sum().item())
            total_exc += int(res["exc_spikes"].sum().item())
            if w0 <= s < w1:
                accum += res["exc_spikes"]
                a_astro_acc.append(
                    float(net.astrocytes.a_astro.mean().item()))
                w_eff_acc.append(float(res["w_eff_mean"].item()))
        rate_vec = accum / window_s  # Hz

        # pause
        for _ in range(pause_steps):
            net.step(zero_in, learn=True)

        out[pname][kind] = rate_vec
        out[pname][f"{kind}_total_input"] = total_input
        out[pname][f"{kind}_total_exc"] = total_exc

    a_astro_mean = float(np.mean(a_astro_acc)) if a_astro_acc else 0.0
    a_astro_max = float(np.max(a_astro_acc)) if a_astro_acc else 0.0
    w_eff_mean = float(np.mean(w_eff_acc)) if w_eff_acc else 0.0
    w_eff_max = float(np.max(w_eff_acc)) if w_eff_acc else 0.0

    return {
        "patterns": out,
        "a_astro_mean": a_astro_mean,
        "a_astro_max": a_astro_max,
        "w_eff_mean_during_measurement": w_eff_mean,
        "w_eff_max_during_measurement": w_eff_max,
    }


def _compute_separability(
    measurements: dict[str, dict[str, Any]],
    pattern_names: tuple[str, ...],
) -> dict[str, float]:
    a, b = pattern_names
    imp_a = measurements["patterns"][a]["imprint"]
    imp_b = measurements["patterns"][b]["imprint"]
    rec_a = measurements["patterns"][a]["recall"]
    rec_b = measurements["patterns"][b]["recall"]
    corr_aa = _correlation(rec_a, imp_a)
    corr_bb = _correlation(rec_b, imp_b)
    corr_ab = _correlation(rec_a, imp_b)
    corr_ba = _correlation(rec_b, imp_a)
    diag = (corr_aa + corr_bb) / 2
    off = (corr_ab + corr_ba) / 2
    return {
        f"corr_{a}{a}": round(corr_aa, 4),
        f"corr_{b}{b}": round(corr_bb, 4),
        f"corr_{a}{b}": round(corr_ab, 4),
        f"corr_{b}{a}": round(corr_ba, 4),
        "diag": round(diag, 4),
        "off": round(off, 4),
        "separability": round(diag - off, 4),
    }


# =========================================================================
# Сценарии T0a–T0d
# =========================================================================


def _make_net(use_pretrained_w_base: bool):
    """Создать сеть из snan_recon_576.yaml. Сразу после init:
    γ=0 (общий старт), STDP frozen (никакого обучения в A2.6),
    опционально подмена w_base на pretrained тензор.
    """
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    cfg = load_config(CONFIG_PATH)
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)

    if use_pretrained_w_base:
        if not W_BASE_PRETRAINED.exists():
            raise FileNotFoundError(
                f"Pretrained w_base file missing: {W_BASE_PRETRAINED}. "
                "Перезапустите P.3 step [6] (A25_576) для регенерации."
            )
        w = torch.load(W_BASE_PRETRAINED)
        if w.shape != net.syn_exc_exc.w_base.shape:
            raise ValueError(
                f"Pretrained w_base shape {tuple(w.shape)} != network "
                f"{tuple(net.syn_exc_exc.w_base.shape)}. "
                "Конфиг рассогласован — нужно регенерировать .pt."
            )
        net.syn_exc_exc.w_base.copy_(w)
        # w_eff пересчитается при первом forward; пока соглашаем с w_base
        net.syn_exc_exc.w_eff.copy_(w)

    _set_gamma(net, 0.0)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()  # сбросить состояние мембран, Ca²⁺, трасс
    return net


def _run_scenario(
    label: str,
    use_pretrained_w_base: bool,
    gamma: float,
    base_seed: int,
) -> dict[str, Any]:
    """Один сценарий: создать сеть → set γ → 4 измерения → собрать сводку."""
    t0 = time.perf_counter()
    net = _make_net(use_pretrained_w_base=use_pretrained_w_base)
    _set_gamma(net, gamma)
    dt = float(net.exc_neurons.dt)

    # Snapshot w_base для текущего сценария (для отчёта).
    mask = net.syn_exc_exc.mask
    w_active = net.syn_exc_exc.w_base[mask > 0]
    w_base_summary = {
        "mean": round(float(w_active.mean().item()), 6),
        "std": round(float(w_active.std().item()), 6),
        "min": round(float(w_active.min().item()), 6),
        "max": round(float(w_active.max().item()), 6),
    }

    measurements = _measure_imprint_recall(
        net, dt, PATTERN_NAMES, base_seed=base_seed
    )
    sep_block = _compute_separability(measurements, PATTERN_NAMES)
    a, b = PATTERN_NAMES
    pat = measurements["patterns"]

    wall = time.perf_counter() - t0

    return {
        "label": label,
        "w_base_source": "pretrained_after_S2_576" if use_pretrained_w_base else "initial_random_seed42",
        "gamma": gamma,
        "stdp_enabled": False,
        "size_n_exc": net.n_exc,
        "size_n_inh": net.n_inh,
        "size_n_astrocytes": net.astrocytes.n_astrocytes,
        **sep_block,
        f"imprint_{a}_mean_hz": round(
            float(pat[a]["imprint"].mean().item()), 4),
        f"imprint_{b}_mean_hz": round(
            float(pat[b]["imprint"].mean().item()), 4),
        f"imprint_{a}_sparsity_above_1Hz": round(
            float((pat[a]["imprint"] > 1.0).float().mean().item()), 4),
        f"imprint_{b}_sparsity_above_1Hz": round(
            float((pat[b]["imprint"] > 1.0).float().mean().item()), 4),
        f"recall_{a}_mean_hz": round(
            float(pat[a]["recall"].mean().item()), 4),
        f"recall_{b}_mean_hz": round(
            float(pat[b]["recall"].mean().item()), 4),
        f"imprint_{a}_total_exc": pat[a]["imprint_total_exc"],
        f"imprint_{b}_total_exc": pat[b]["imprint_total_exc"],
        f"recall_{a}_total_exc": pat[a]["recall_total_exc"],
        f"recall_{b}_total_exc": pat[b]["recall_total_exc"],
        "a_astro_mean": round(measurements["a_astro_mean"], 6),
        "a_astro_max": round(measurements["a_astro_max"], 6),
        "w_eff_mean": round(measurements["w_eff_mean_during_measurement"], 6),
        "w_eff_max": round(measurements["w_eff_max_during_measurement"], 6),
        "w_base_summary": w_base_summary,
        "wall_time_sec": round(wall, 2),
    }


def run_sweep() -> dict[str, Any]:
    """Прогнать T0a/T0b/T0c/T0d. Между сценариями net создаётся заново —
    нет cross-talk Ca²⁺ или мембранных потенциалов.
    """
    results: dict[str, Any] = {}

    scenarios = [
        ("T0a_initial_gamma0", False, 0.0),
        ("T0b_initial_gamma2", False, 2.0),
        ("T0c_pretrained_gamma0", True, 0.0),
        ("T0d_pretrained_gamma2", True, 2.0),
    ]

    # КРИТИЧНО: один base_seed на все 4 сценария → одни и те же
    # Poisson-реализации для warm-up + presentation. Это изолирует
    # эффект γ × w_base от случайности входов. Бывшая версия
    # использовала `SEED + 50_000 + i * 10_000` — разные seeds на
    # каждый сценарий, что вносило различия от Poisson в separability
    # помимо γ. Исправлено перед коммитом результатов sweep.
    measurement_seed = SEED + 50_000
    for i, (label, pretrained, gamma) in enumerate(scenarios):
        print(f"[A26/{label}] start...", file=sys.stderr)
        block = _run_scenario(
            label=label,
            use_pretrained_w_base=pretrained,
            gamma=gamma,
            base_seed=measurement_seed,
        )
        results[label] = block
        print(
            f"[A26/{label}] done in {block['wall_time_sec']:.1f}s — "
            f"sep={block['separability']:.4f}, "
            f"a_astro_mean={block['a_astro_mean']:.4f}, "
            f"w_eff_mean={block['w_eff_mean']:.4f}",
            file=sys.stderr,
        )

    # Deltas.
    deltas = {
        "T0b_minus_T0a": round(
            results["T0b_initial_gamma2"]["separability"]
            - results["T0a_initial_gamma0"]["separability"], 4),
        "T0d_minus_T0c": round(
            results["T0d_pretrained_gamma2"]["separability"]
            - results["T0c_pretrained_gamma0"]["separability"], 4),
        "T0d_minus_T0b": round(
            results["T0d_pretrained_gamma2"]["separability"]
            - results["T0b_initial_gamma2"]["separability"], 4),
        "T0c_minus_T0a": round(
            results["T0c_pretrained_gamma0"]["separability"]
            - results["T0a_initial_gamma0"]["separability"], 4),
    }
    results["deltas"] = deltas

    # Verdict.
    astro_naive = deltas["T0b_minus_T0a"] >= THR_HELPS
    astro_pre = deltas["T0d_minus_T0c"] >= THR_HELPS
    stdp_in_astro = deltas["T0d_minus_T0b"] >= THR_HELPS
    p3_replicated = abs(deltas["T0c_minus_T0a"] - THR_P3_SEP_DIFF) <= THR_P3_REPLICATION_TOL

    if not p3_replicated:
        summary = "sanity_failed"
    elif astro_naive and astro_pre:
        summary = "astrocytes_robustly_help"
    elif astro_naive and not astro_pre:
        summary = "astrocytes_help_only_naive"
    elif not astro_naive and astro_pre:
        summary = "astrocytes_help_only_pretrained"
    elif not astro_naive and not astro_pre:
        summary = "astrocytes_negligible"
    else:
        summary = "other"

    results["verdict"] = {
        "astrocytes_help_naive": bool(astro_naive),
        "astrocytes_help_pretrained": bool(astro_pre),
        "stdp_helps_in_astrocyte_mode": bool(stdp_in_astro),
        "p3_replicated": bool(p3_replicated),
        "summary": summary,
        "thresholds": {
            "astrocytes_help": THR_HELPS,
            "p3_sep_diff_expected": THR_P3_SEP_DIFF,
            "p3_replication_tol": THR_P3_REPLICATION_TOL,
        },
    }

    return results


# =========================================================================
# Plots
# =========================================================================


def _make_main_plot(results: dict[str, Any]) -> None:
    a, b = PATTERN_NAMES
    labels = ["T0a", "T0b", "T0c", "T0d"]
    keys = [
        "T0a_initial_gamma0",
        "T0b_initial_gamma2",
        "T0c_pretrained_gamma0",
        "T0d_pretrained_gamma2",
    ]
    seps = [results[k]["separability"] for k in keys]
    a_astros = [results[k]["a_astro_mean"] for k in keys]
    w_effs = [results[k]["w_eff_mean"] for k in keys]
    colors = ["lightgray", "steelblue", "gray", "indianred"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_sep, ax_cm, ax_a, ax_w = axes.flat

    # (a) separability bars.
    bars = ax_sep.bar(labels, seps, color=colors, edgecolor="black")
    ax_sep.set_ylabel("separability = diag - off")
    ax_sep.set_title("(a) separability across 4 scenarios")
    ax_sep.set_ylim(0, max(0.7, max(seps) * 1.2))
    ax_sep.grid(axis="y", alpha=0.3)
    for bar, s in zip(bars, seps):
        ax_sep.text(bar.get_x() + bar.get_width() / 2, s + 0.01,
                    f"{s:.3f}", ha="center", fontsize=10)
    deltas = results["deltas"]
    ax_sep.text(0.5, max(seps) * 1.15,
                f"T0b-T0a={deltas['T0b_minus_T0a']:+.3f}\n"
                f"T0d-T0c={deltas['T0d_minus_T0c']:+.3f}\n"
                f"T0c-T0a={deltas['T0c_minus_T0a']:+.3f} (p3_rep)\n"
                f"T0d-T0b={deltas['T0d_minus_T0b']:+.3f}",
                ha="center", va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))

    # (b) confusion matrices 2x2 grid of 4 матриц.
    ax_cm.axis("off")
    cm_axes_pos = [
        [0.05, 0.55, 0.40, 0.40],
        [0.55, 0.55, 0.40, 0.40],
        [0.05, 0.05, 0.40, 0.40],
        [0.55, 0.05, 0.40, 0.40],
    ]
    sub_fig = ax_cm.get_figure()
    bbox = ax_cm.get_position()
    for idx, k in enumerate(keys):
        s = results[k]
        cm = np.array([
            [s[f"corr_{a}{a}"], s[f"corr_{a}{b}"]],
            [s[f"corr_{b}{a}"], s[f"corr_{b}{b}"]],
        ])
        inset = sub_fig.add_axes([
            bbox.x0 + cm_axes_pos[idx][0] * bbox.width,
            bbox.y0 + cm_axes_pos[idx][1] * bbox.height,
            cm_axes_pos[idx][2] * bbox.width,
            cm_axes_pos[idx][3] * bbox.height,
        ])
        inset.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
        inset.set_xticks([0, 1]); inset.set_xticklabels([f"imp{a}", f"imp{b}"], fontsize=8)
        inset.set_yticks([0, 1]); inset.set_yticklabels([f"rec{a}", f"rec{b}"], fontsize=8)
        inset.set_title(f"{labels[idx]} sep={s['separability']:.3f}", fontsize=9)
        for i in range(2):
            for j in range(2):
                inset.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                           fontsize=8,
                           color="white" if abs(cm[i, j]) > 0.5 else "black")
    ax_cm.set_title("(b) confusion matrices (recall x imprint, K and A)")

    # (c) a_astro_mean.
    ax_a.bar(labels, a_astros, color=colors, edgecolor="black")
    ax_a.set_ylabel("mean a_astro during measurement")
    ax_a.set_title("(c) astrocyte activation a_astro_mean")
    ax_a.grid(axis="y", alpha=0.3)
    for i, v in enumerate(a_astros):
        ax_a.text(i, v + 1e-4 if v < 0.01 else v + 0.01, f"{v:.4f}",
                  ha="center", fontsize=9)

    # (d) w_eff_mean.
    ax_w.bar(labels, w_effs, color=colors, edgecolor="black")
    ax_w.set_ylabel("mean w_eff during measurement")
    ax_w.set_title("(d) effective weights w_eff_mean")
    ax_w.grid(axis="y", alpha=0.3)
    for i, v in enumerate(w_effs):
        ax_w.text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=9)

    fig.suptitle(
        f"A2.6 astrocyte modulation on n_exc=576  "
        f"[summary: {results['verdict']['summary']}]",
        fontsize=13,
    )
    fig.savefig(RESULTS_DIR / "A26_main_results.png", dpi=120,
                bbox_inches="tight")
    plt.close(fig)


def _make_verdict_summary_plot(results: dict[str, Any]) -> None:
    labels = ["T0a\ninit γ=0", "T0b\ninit γ=2",
              "T0c\npretrain γ=0", "T0d\npretrain γ=2"]
    keys = [
        "T0a_initial_gamma0",
        "T0b_initial_gamma2",
        "T0c_pretrained_gamma0",
        "T0d_pretrained_gamma2",
    ]
    seps = [results[k]["separability"] for k in keys]
    colors = ["lightgray", "steelblue", "gray", "indianred"]

    fig, ax = plt.subplots(1, 1, figsize=(11, 6))
    bars = ax.bar(labels, seps, color=colors, edgecolor="black", width=0.6)
    for bar, s in zip(bars, seps):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 0.01,
                f"{s:.3f}", ha="center", fontsize=11, fontweight="bold")

    # Annotations for the two key deltas.
    deltas = results["deltas"]

    def _annotate_delta(x0, x1, y, delta_val, label, threshold):
        passed = delta_val >= threshold
        color = "green" if passed else "darkred"
        ax.annotate(
            "",
            xy=(x1, y), xytext=(x0, y),
            arrowprops=dict(arrowstyle="<->", color=color, lw=2),
        )
        ax.text((x0 + x1) / 2, y + 0.015,
                f"{label}\nΔ={delta_val:+.3f}  "
                f"({'PASS' if passed else 'FAIL'} @ {threshold:+.2f})",
                ha="center", color=color, fontsize=10, fontweight="bold")

    y_arr = max(seps) + 0.07
    _annotate_delta(0, 1, y_arr, deltas["T0b_minus_T0a"],
                    "γ effect on naive (T0b-T0a)", THR_HELPS)
    _annotate_delta(2, 3, y_arr, deltas["T0d_minus_T0c"],
                    "γ effect on pretrained (T0d-T0c)", THR_HELPS)

    ax.set_ylim(0, y_arr + 0.12)
    ax.set_ylabel("separability = diag - off", fontsize=11)
    ax.set_title(
        f"A2.6 verdict summary — γ effect on naive vs pretrained\n"
        f"verdict: {results['verdict']['summary']}",
        fontsize=12,
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A26_verdict_summary.png", dpi=120)
    plt.close(fig)


def make_plots(results: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _make_main_plot(results)
    _make_verdict_summary_plot(results)


# =========================================================================
# JSON I/O
# =========================================================================


def _load_json() -> dict[str, Any]:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    return {}


def _save_json(data: dict[str, Any]) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# =========================================================================
# Main
# =========================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["sweep", "plots", "all"],
        default="all",
    )
    args = parser.parse_args(argv)

    json_data = _load_json()
    block = json_data.get("A26_astrocyte_modulation")

    if args.mode in ("sweep", "all"):
        # Проверить наличие .pt перед sweep.
        if not W_BASE_PRETRAINED.exists():
            print(
                f"[A26][ERROR] Pretrained w_base file missing: "
                f"{W_BASE_PRETRAINED}",
                file=sys.stderr,
            )
            return 1
        print(f"[A26] running sweep T0a/T0b/T0c/T0d...", file=sys.stderr)
        block = run_sweep()
        json_data["A26_astrocyte_modulation"] = block
        _save_json(json_data)
        print(f"[A26] sweep done. verdict={block['verdict']['summary']}",
              file=sys.stderr)

    if args.mode in ("plots", "all"):
        if block is None:
            print(
                "[A26][ERROR] No A26 data in JSON — run --mode sweep first",
                file=sys.stderr,
            )
            return 1
        print(f"[A26] generating plots...", file=sys.stderr)
        make_plots(block)
        print(f"[A26] plots saved to {RESULTS_DIR}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
