"""A2.7 — диагностика активации астроцитов + полный A2.6 redux на n_exc=256.

PATCH A2.7 от 13.05.2026: исследование, при какой Poisson-нагрузке
астроциты действительно выходят на стационар выше ca_threshold=0.3.
Аналитический расчёт показал, что минимальный mean_exc для активации —
15.6 Гц, что несовместимо с A2.6 на 576 (mean_exc≈8 Гц) и пограничный
случай для P.3 на 256 (mean_exc≈13.5 Гц).

Фаза 1 (R.1): диагностический Ca²⁺ sweep 80/10 Hz vs 95/10 Hz на 256.
Фаза 2 (R.2): полный A2.6-style sweep T0a/T0b/T0c/T0d в выбранном
режиме с собственным S2 pretrain на 256.

Запуск:
  python -m experiments.snan.run_a27 --mode a27_phase1
  python -m experiments.snan.run_a27 --mode a27_phase2_pretrain
  python -m experiments.snan.run_a27 --mode a27_phase2_sweep
  python -m experiments.snan.run_a27 --mode a27_phase2_plots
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
from experiments.snan.run_a26 import (  # noqa: E402
    _set_gamma,
    _correlation,
    _poisson_dual,
    _load_json,
    _save_json,
)

RESULTS_DIR = REPO_ROOT / "results" / "etap_8_recon"
RESULTS_JSON = REPO_ROOT / "results" / "etap_8_recon.json"
CONFIG_256 = REPO_ROOT / "configs" / "baseline.yaml"

# Общие параметры. После A2.7 phase 1 v1 (both_fail) — все временные
# масштабы x2 по решению студента: warm-up 3→6 сек, stim 5→10 сек,
# stationary 2→4 сек. Цель — дать Ca²⁺ (τ=3000 мс) больше времени для
# накопления к стационару выше ca_threshold=0.3.
SEED = 42
WARM_UP_RATE_HZ = 10.0
WARM_UP_MS = 6000.0
PRESENTATION_MS = 200.0
PAUSE_MS = 1000.0
WINDOW_MS = (50.0, 200.0)
PATTERN_NAMES = ("K", "A")

# Verdict thresholds (R.2)
THR_HELPS = 0.05
PRETRAIN_EFFECT_RANGE = (-0.05, 0.07)  # T0c - T0a should be in this range


# =========================================================================
# Фаза 1 — диагностический Ca²⁺ sweep
# =========================================================================


def _run_diagnostic_regime(
    active_rate_hz: float,
    inactive_rate_hz: float,
    pattern_name: str = "K",
    stim_duration_ms: float = 10000.0,
    bin_ms: float = 100.0,
) -> dict[str, Any]:
    """Один режим (active/inactive): warm-up 3 сек → стимуляция 5 сек.

    Собираем time series в окнах bin_ms. Стационарные значения —
    среднее за последние 2 секунды стимуляции [3000, 5000] мс.
    """
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    cfg = load_config(CONFIG_256)
    dt = cfg["simulation"]["dt"]

    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    _set_gamma(net, 2.0)  # γ=2 — астроциты включены
    net.stdp_ee.set_learning_enabled(False)
    net.reset()

    assert net.n_exc == 256
    assert net.astrocytes.n_astrocytes == 16

    warm_steps = int(round(WARM_UP_MS / dt))
    stim_steps = int(round(stim_duration_ms / dt))
    bin_steps = int(round(bin_ms / dt))

    input_vec = to_input_vector(PATTERNS[pattern_name])
    zero_vec = torch.zeros(net.n_input)

    # warm-up
    warm_rng = torch.Generator(); warm_rng.manual_seed(SEED)
    warm_prob = WARM_UP_RATE_HZ * dt * 1e-3
    for _ in range(warm_steps):
        spk = (torch.rand(net.n_input, generator=warm_rng) < warm_prob).float()
        net.step(spk, learn=True)

    # стимуляция
    stim_rng = torch.Generator(); stim_rng.manual_seed(SEED + 1)
    n_bins = stim_steps // bin_steps
    ts = {
        "t_ms": [],
        "mean_exc_rate_hz": [],
        "mean_inh_rate_hz": [],
        "ca_mean": [],
        "ca_max": [],
        "fraction_astro_above_threshold": [],
        "a_astro_mean": [],
        "a_astro_max": [],
        "w_eff_mean": [],
    }

    ca_threshold = float(net.astrocytes.ca_threshold)

    for b in range(n_bins):
        n_exc_total = 0
        n_inh_total = 0
        ca_acc = []
        ca_max_acc = []
        frac_above_acc = []
        a_mean_acc = []
        a_max_acc = []
        w_eff_acc = []
        for _ in range(bin_steps):
            spk = _poisson_dual(input_vec, active_rate_hz, inactive_rate_hz,
                                dt, stim_rng)
            res = net.step(spk, learn=True)
            n_exc_total += int(res["exc_spikes"].sum().item())
            n_inh_total += int(res["inh_spikes"].sum().item())
            ca_t = net.astrocytes.ca
            ca_acc.append(float(ca_t.mean().item()))
            ca_max_acc.append(float(ca_t.max().item()))
            frac_above_acc.append(
                float((ca_t > ca_threshold).float().mean().item()))
            a_t = net.astrocytes.a_astro
            a_mean_acc.append(float(a_t.mean().item()))
            a_max_acc.append(float(a_t.max().item()))
            w_eff_acc.append(float(res["w_eff_mean"].item()))

        bin_duration_s = bin_ms / 1000.0
        ts["t_ms"].append((b + 0.5) * bin_ms)
        ts["mean_exc_rate_hz"].append(n_exc_total / (net.n_exc * bin_duration_s))
        ts["mean_inh_rate_hz"].append(n_inh_total / (net.n_inh * bin_duration_s))
        ts["ca_mean"].append(float(np.mean(ca_acc)))
        ts["ca_max"].append(float(np.mean(ca_max_acc)))
        ts["fraction_astro_above_threshold"].append(float(np.mean(frac_above_acc)))
        ts["a_astro_mean"].append(float(np.mean(a_mean_acc)))
        ts["a_astro_max"].append(float(np.mean(a_max_acc)))
        ts["w_eff_mean"].append(float(np.mean(w_eff_acc)))

    # Стационарное окно — последние 4 секунды (по решению студента,
    # x2 от исходных 2 секунд).
    stationary_t0 = 6000.0
    stationary_t1 = stim_duration_ms
    idx_stat = [i for i, t in enumerate(ts["t_ms"])
                if stationary_t0 <= t <= stationary_t1]

    def _stat(key: str) -> float:
        return float(np.mean([ts[key][i] for i in idx_stat]))

    summary = {
        "active_rate_hz": active_rate_hz,
        "inactive_rate_hz": inactive_rate_hz,
        "stationary_window_ms": [stationary_t0, stationary_t1],
        "mean_exc_rate_hz": round(_stat("mean_exc_rate_hz"), 4),
        "mean_inh_rate_hz": round(_stat("mean_inh_rate_hz"), 4),
        "ca_mean_stationary": round(_stat("ca_mean"), 4),
        "ca_max_stationary": round(_stat("ca_max"), 4),
        "fraction_astro_above_threshold": round(
            _stat("fraction_astro_above_threshold"), 4),
        "a_astro_mean_stationary": round(_stat("a_astro_mean"), 4),
        "a_astro_max_stationary": round(_stat("a_astro_max"), 4),
        "w_eff_mean_stationary": round(_stat("w_eff_mean"), 4),
        "astrocytes_active": bool(_stat("a_astro_mean") > 0.01),
        "_timeseries": ts,
    }
    return summary


def run_a27_phase1() -> dict[str, Any]:
    """Фаза 1: два режима 80/10 и 95/10."""
    print(f"[A27/phase1] running diagnostic 80/10...", file=sys.stderr)
    t0 = time.perf_counter()
    res_80 = _run_diagnostic_regime(active_rate_hz=80.0, inactive_rate_hz=10.0)
    print(
        f"[A27/phase1] 80/10 done in {time.perf_counter()-t0:.1f}s: "
        f"mean_exc={res_80['mean_exc_rate_hz']:.2f}Hz, "
        f"ca_mean_stat={res_80['ca_mean_stationary']:.3f}, "
        f"a_astro_mean_stat={res_80['a_astro_mean_stationary']:.4f}, "
        f"active={res_80['astrocytes_active']}",
        file=sys.stderr,
    )

    print(f"[A27/phase1] running diagnostic 95/10...", file=sys.stderr)
    t0 = time.perf_counter()
    res_95 = _run_diagnostic_regime(active_rate_hz=95.0, inactive_rate_hz=10.0)
    print(
        f"[A27/phase1] 95/10 done in {time.perf_counter()-t0:.1f}s: "
        f"mean_exc={res_95['mean_exc_rate_hz']:.2f}Hz, "
        f"ca_mean_stat={res_95['ca_mean_stationary']:.3f}, "
        f"a_astro_mean_stat={res_95['a_astro_mean_stationary']:.4f}, "
        f"active={res_95['astrocytes_active']}",
        file=sys.stderr,
    )

    works_80 = bool(
        res_80["a_astro_mean_stationary"] > 0.01
        and res_80["fraction_astro_above_threshold"] > 0.5
    )
    works_95 = bool(
        res_95["a_astro_mean_stationary"] > 0.01
        and res_95["fraction_astro_above_threshold"] > 0.5
    )

    if works_80 and works_95:
        recommendation = "use_95_10"  # более чистый, ближе к canonical
    elif works_95:
        recommendation = "use_95_10"
    elif works_80:
        recommendation = "use_80_10"
    else:
        recommendation = "both_fail"

    return {
        "regime_80_10": res_80,
        "regime_95_10": res_95,
        "verdict": {
            "regime_80_10_works": works_80,
            "regime_95_10_works": works_95,
            "recommendation": recommendation,
            "criteria": {
                "a_astro_mean_min": 0.01,
                "fraction_astro_above_threshold_min": 0.5,
            },
        },
    }


def make_phase1_plot(res: dict[str, Any]) -> None:
    """Plot A27_ca_dynamics.png — 4×2 grid (Ca²⁺ diagnostic для двух режимов)."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 14))
    ca_threshold = 0.3  # из baseline.yaml

    for col, (regime_key, regime_label) in enumerate(
        [("regime_80_10", "80 / 10 Hz"), ("regime_95_10", "95 / 10 Hz")]
    ):
        ts = res[regime_key]["_timeseries"]
        t = np.array(ts["t_ms"]) / 1000.0  # to seconds

        stationary_t0_sec = 6.0  # x2 of original 3.0 sec

        # (a) firing rates
        ax = axes[0, col]
        ax.plot(t, ts["mean_exc_rate_hz"], label="exc", color="indianred", lw=1.5)
        ax.plot(t, ts["mean_inh_rate_hz"], label="inh", color="steelblue", lw=1.5)
        ax.axvline(stationary_t0_sec, color="gray", linestyle=":", alpha=0.5,
                   label="stationary window")
        ax.set_title(f"(a) firing rates  [{regime_label}]")
        ax.set_xlabel("t, sec"); ax.set_ylabel("rate, Hz")
        ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3)

        # (b) Ca dynamics
        ax = axes[1, col]
        ax.plot(t, ts["ca_mean"], label="Ca mean", color="darkblue", lw=1.5)
        ax.plot(t, ts["ca_max"], label="Ca max", color="purple", lw=1.5, alpha=0.7)
        ax.axhline(ca_threshold, color="red", linestyle="--",
                   label=f"ca_threshold={ca_threshold}", lw=1)
        ax.axvline(stationary_t0_sec, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"(b) Ca dynamics  [{regime_label}]")
        ax.set_xlabel("t, sec"); ax.set_ylabel("Ca")
        ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3)

        # (c) a_astro
        ax = axes[2, col]
        ax.plot(t, ts["a_astro_mean"], label="a_astro mean", color="darkgreen", lw=1.5)
        ax.plot(t, ts["a_astro_max"], label="a_astro max", color="olive", lw=1.5, alpha=0.7)
        ax.axvline(stationary_t0_sec, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"(c) astrocyte activation a_astro  [{regime_label}]")
        ax.set_xlabel("t, sec"); ax.set_ylabel("a_astro")
        ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3)

        # (d) w_eff
        ax = axes[3, col]
        ax.plot(t, ts["w_eff_mean"], color="darkorange", lw=1.5,
                label="w_eff mean")
        ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5,
                   label="w_base mean (≈0.5)")
        ax.axvline(stationary_t0_sec, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"(d) effective weights w_eff_mean  [{regime_label}]")
        ax.set_xlabel("t, sec"); ax.set_ylabel("w_eff")
        ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3)

    fig.suptitle(
        f"A2.7 phase 1 — Ca²⁺ diagnostic on n_exc=256, γ=2, STDP off  "
        f"[verdict: {res['verdict']['recommendation']}]",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A27_ca_dynamics.png", dpi=120)
    plt.close(fig)


# =========================================================================
# Фаза 2 — полная реализация
# =========================================================================


def _regime_rates(regime: str) -> tuple[float, float]:
    if regime == "80_10":
        return 80.0, 10.0
    if regime == "95_10":
        return 95.0, 10.0
    raise ValueError(f"Unknown regime: {regime}")


def _pretrain_phase_a27(
    net,
    dt: float,
    pattern_names: tuple[str, ...],
    n_reps_per_pattern: int,
    active_rate_hz: float,
    inactive_rate_hz: float,
    presentation_ms: float = 200.0,
    silence_ms: float = 50.0,
    shuffle_seed: int = 42,
    poisson_seed: int = 43,
) -> dict[str, Any]:
    """Pretrain (γ=0, STDP on). См. P.3 _pretrain_phase. Возвращает
    spike-budget и параметры.
    """
    import random

    presentation_steps = int(round(presentation_ms / dt))
    silence_steps = int(round(silence_ms / dt))
    zero_in = torch.zeros(net.n_input)

    order: list[str] = []
    for name in pattern_names:
        order.extend([name] * n_reps_per_pattern)
    rnd = random.Random(shuffle_seed)
    rnd.shuffle(order)

    rng = torch.Generator(); rng.manual_seed(poisson_seed)

    total_input = total_exc = total_inh = 0
    pretrain_steps_total = 0

    for name in order:
        input_vec = to_input_vector(PATTERNS[name])
        for _ in range(presentation_steps):
            spk = _poisson_dual(
                input_vec, active_rate_hz, inactive_rate_hz, dt, rng
            )
            res = net.step(spk, learn=True)
            total_input += int(spk.sum().item())
            total_exc += int(res["exc_spikes"].sum().item())
            total_inh += int(res["inh_spikes"].sum().item())
            pretrain_steps_total += 1
        for _ in range(silence_steps):
            res = net.step(zero_in, learn=True)
            total_inh += int(res["inh_spikes"].sum().item())
            total_exc += int(res["exc_spikes"].sum().item())
            pretrain_steps_total += 1

    pretrain_duration_s = pretrain_steps_total * dt / 1000.0
    mean_exc_rate_hz = total_exc / (net.n_exc * pretrain_duration_s)
    mean_inh_rate_hz = total_inh / (net.n_inh * pretrain_duration_s)

    return {
        "n_presentations": len(order),
        "pretrain_steps_total": pretrain_steps_total,
        "pretrain_duration_ms": pretrain_steps_total * dt,
        "pretrain_duration_s": pretrain_duration_s,
        "total_input_spikes": total_input,
        "total_exc_spikes": total_exc,
        "total_inh_spikes": total_inh,
        "mean_exc_rate_during_pretrain_hz": mean_exc_rate_hz,
        "mean_inh_rate_during_pretrain_hz": mean_inh_rate_hz,
    }


def run_a27_phase2_pretrain(regime: str) -> dict[str, Any]:
    """Фаза 2.1: новый S2 pretrain на 256 в выбранном режиме.

    Сеть 256 baseline, γ=0, STDP on, 150 reps × 200 мс × 2 паттерна (K, A),
    случайный порядок (seed=42). active/inactive по regime.
    Сохраняет w_base в файл A27_w_base_after_S2_256_<regime>.pt.
    """
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    active, inactive = _regime_rates(regime)

    cfg = load_config(CONFIG_256)
    dt = cfg["simulation"]["dt"]

    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    _set_gamma(net, 0.0)
    net.stdp_ee.set_learning_enabled(True)
    net.reset()

    assert net.n_exc == 256

    w_before = net.syn_exc_exc.w_base.detach().clone()

    t0 = time.perf_counter()
    pretrain_summary = _pretrain_phase_a27(
        net, dt, PATTERN_NAMES, n_reps_per_pattern=150,
        active_rate_hz=active, inactive_rate_hz=inactive,
        presentation_ms=200.0, silence_ms=50.0,
        shuffle_seed=SEED, poisson_seed=SEED + 1,
    )
    wall = time.perf_counter() - t0

    w_after = net.syn_exc_exc.w_base.detach().clone()

    # Сохранить в файл.
    out_path = RESULTS_DIR / f"A27_w_base_after_S2_256_{regime}.pt"
    torch.save(w_after.cpu(), out_path)

    mask = net.syn_exc_exc.mask
    w_active_before = w_before[mask > 0]
    w_active_after = w_after[mask > 0]
    delta = w_active_after - w_active_before

    return {
        "regime": regime,
        "active_rate_hz": active,
        "inactive_rate_hz": inactive,
        "n_reps_per_pattern": 150,
        "patterns": list(PATTERN_NAMES),
        "pretrain_summary": {
            **pretrain_summary,
            "wall_time_sec": round(wall, 2),
        },
        "w_base_before": {
            "mean": round(float(w_active_before.mean().item()), 6),
            "std": round(float(w_active_before.std().item()), 6),
        },
        "w_base_after": {
            "mean": round(float(w_active_after.mean().item()), 6),
            "std": round(float(w_active_after.std().item()), 6),
            "min": round(float(w_active_after.min().item()), 6),
            "max": round(float(w_active_after.max().item()), 6),
        },
        "delta_w_mean": round(float(delta.mean().item()), 8),
        "delta_w_std": round(float(delta.std().item()), 8),
        "saved_path": str(out_path.relative_to(REPO_ROOT)),
    }


def _measure_imprint_recall_a27(
    net,
    dt: float,
    active_rate_hz: float,
    inactive_rate_hz: float,
    base_seed: int,
) -> dict[str, Any]:
    """Измерение 4 фаз: imprint_K, imprint_A, recall_K, recall_A.
    Каждая фаза: warm-up 6 сек @ 10 Гц на всех → 200 мс паттерн (active/
    inactive) → 1 сек pause. Окно измерения [50, 200] мс презентации.

    Дополнительно (по запросу студента): a_astro_at_<phase>_start /
    a_astro_at_<phase>_end — значения a_astro_mean в w0-м и (w1-1)-м
    шагах окна. По ним видно — установилась ли модуляция в окне.
    """
    presentation_steps = int(round(PRESENTATION_MS / dt))
    warm_up_steps = int(round(WARM_UP_MS / dt))
    pause_steps = int(round(PAUSE_MS / dt))
    w0 = int(round(WINDOW_MS[0] / dt))
    w1 = int(round(WINDOW_MS[1] / dt))
    window_s = (WINDOW_MS[1] - WINDOW_MS[0]) / 1000.0
    warm_prob = WARM_UP_RATE_HZ * dt * 1e-3
    zero_in = torch.zeros(net.n_input)

    a, b = PATTERN_NAMES
    phases = [
        ("imprint_K", a, "imprint"),
        ("imprint_A", b, "imprint"),
        ("recall_K", a, "recall"),
        ("recall_A", b, "recall"),
    ]

    out: dict[str, Any] = {}
    a_astro_acc_global = []
    w_eff_acc_global = []
    ca_acc_global = []

    for idx, (phase_label, pname, kind) in enumerate(phases):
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
        a_astro_window_mean: list[float] = []
        w_eff_window_mean: list[float] = []
        ca_window_mean: list[float] = []
        a_astro_at_start: float | None = None
        a_astro_at_end: float | None = None

        for s in range(presentation_steps):
            spk = _poisson_dual(input_vec, active_rate_hz, inactive_rate_hz,
                                dt, pres_rng)
            res = net.step(spk, learn=True)
            total_input += int(spk.sum().item())
            total_exc += int(res["exc_spikes"].sum().item())
            if w0 <= s < w1:
                accum += res["exc_spikes"]
                a_v = float(net.astrocytes.a_astro.mean().item())
                w_v = float(res["w_eff_mean"].item())
                c_v = float(net.astrocytes.ca.mean().item())
                a_astro_window_mean.append(a_v)
                w_eff_window_mean.append(w_v)
                ca_window_mean.append(c_v)
                a_astro_acc_global.append(a_v)
                w_eff_acc_global.append(w_v)
                ca_acc_global.append(c_v)
                if s == w0:
                    a_astro_at_start = a_v
                if s == w1 - 1:
                    a_astro_at_end = a_v
        rate_vec = accum / window_s

        # pause
        for _ in range(pause_steps):
            net.step(zero_in, learn=True)

        out[phase_label] = {
            "pattern": pname,
            "kind": kind,
            "rate_vec": rate_vec,
            "total_input": total_input,
            "total_exc": total_exc,
            "a_astro_at_start": round(a_astro_at_start, 6)
                if a_astro_at_start is not None else 0.0,
            "a_astro_at_end": round(a_astro_at_end, 6)
                if a_astro_at_end is not None else 0.0,
            "a_astro_mean_in_window": round(
                float(np.mean(a_astro_window_mean)), 6),
            "w_eff_mean_in_window": round(
                float(np.mean(w_eff_window_mean)), 6),
            "ca_mean_in_window": round(
                float(np.mean(ca_window_mean)), 6),
        }

    a_astro_global_mean = float(np.mean(a_astro_acc_global)) if a_astro_acc_global else 0.0
    a_astro_global_max = float(np.max(a_astro_acc_global)) if a_astro_acc_global else 0.0
    w_eff_global_mean = float(np.mean(w_eff_acc_global)) if w_eff_acc_global else 0.0
    w_eff_global_max = float(np.max(w_eff_acc_global)) if w_eff_acc_global else 0.0
    ca_global_mean = float(np.mean(ca_acc_global)) if ca_acc_global else 0.0
    ca_global_max = float(np.max(ca_acc_global)) if ca_acc_global else 0.0

    return {
        "phases": out,
        "a_astro_mean": round(a_astro_global_mean, 6),
        "a_astro_max": round(a_astro_global_max, 6),
        "w_eff_mean": round(w_eff_global_mean, 6),
        "w_eff_max": round(w_eff_global_max, 6),
        "ca_mean": round(ca_global_mean, 6),
        "ca_max": round(ca_global_max, 6),
    }


def _scenario_block_a27(
    measurements: dict[str, Any], label: str, gamma: float,
    use_pretrained: bool, regime: str, wall_time_sec: float,
    n_exc: int, n_inh: int, n_astro: int,
) -> dict[str, Any]:
    a, b = PATTERN_NAMES
    p = measurements["phases"]
    imp_K = p["imprint_K"]["rate_vec"]
    imp_A = p["imprint_A"]["rate_vec"]
    rec_K = p["recall_K"]["rate_vec"]
    rec_A = p["recall_A"]["rate_vec"]
    corr_KK = _correlation(rec_K, imp_K)
    corr_AA = _correlation(rec_A, imp_A)
    corr_KA = _correlation(rec_K, imp_A)
    corr_AK = _correlation(rec_A, imp_K)
    diag = (corr_KK + corr_AA) / 2
    off = (corr_KA + corr_AK) / 2

    return {
        "label": label,
        "w_base_source": f"pretrained_after_S2_256_{regime}" if use_pretrained else "initial_random_seed42",
        "regime": regime,
        "gamma": gamma,
        "stdp_enabled": False,
        "size_n_exc": n_exc, "size_n_inh": n_inh, "size_n_astrocytes": n_astro,
        "corr_KK": round(corr_KK, 4), "corr_AA": round(corr_AA, 4),
        "corr_KA": round(corr_KA, 4), "corr_AK": round(corr_AK, 4),
        "diag": round(diag, 4), "off": round(off, 4),
        "separability": round(diag - off, 4),
        "imprint_K_mean_hz": round(float(imp_K.mean().item()), 4),
        "imprint_A_mean_hz": round(float(imp_A.mean().item()), 4),
        "recall_K_mean_hz": round(float(rec_K.mean().item()), 4),
        "recall_A_mean_hz": round(float(rec_A.mean().item()), 4),
        "a_astro_mean": measurements["a_astro_mean"],
        "a_astro_max": measurements["a_astro_max"],
        "w_eff_mean": measurements["w_eff_mean"],
        "w_eff_max": measurements["w_eff_max"],
        "ca_mean": measurements["ca_mean"],
        "ca_max": measurements["ca_max"],
        # Дополнительная диагностика по запросу студента:
        # a_astro в начале и конце окна [50, 200] для каждой из 4 фаз.
        "a_astro_at_imprint_K_start": p["imprint_K"]["a_astro_at_start"],
        "a_astro_at_imprint_K_end":   p["imprint_K"]["a_astro_at_end"],
        "a_astro_at_imprint_A_start": p["imprint_A"]["a_astro_at_start"],
        "a_astro_at_imprint_A_end":   p["imprint_A"]["a_astro_at_end"],
        "a_astro_at_recall_K_start":  p["recall_K"]["a_astro_at_start"],
        "a_astro_at_recall_K_end":    p["recall_K"]["a_astro_at_end"],
        "a_astro_at_recall_A_start":  p["recall_A"]["a_astro_at_start"],
        "a_astro_at_recall_A_end":    p["recall_A"]["a_astro_at_end"],
        # Per-phase window means for debugging.
        "imprint_K_a_astro_window_mean": p["imprint_K"]["a_astro_mean_in_window"],
        "imprint_A_a_astro_window_mean": p["imprint_A"]["a_astro_mean_in_window"],
        "recall_K_a_astro_window_mean":  p["recall_K"]["a_astro_mean_in_window"],
        "recall_A_a_astro_window_mean":  p["recall_A"]["a_astro_mean_in_window"],
        "wall_time_sec": round(wall_time_sec, 2),
    }


def run_a27_phase2_sweep(regime: str) -> dict[str, Any]:
    """Фаза 2.2: 4 сценария T0a/T0b/T0c/T0d на 256 в режиме `regime`."""
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    active, inactive = _regime_rates(regime)
    w_base_path = RESULTS_DIR / f"A27_w_base_after_S2_256_{regime}.pt"
    if not w_base_path.exists():
        raise FileNotFoundError(
            f"Pretrained w_base missing: {w_base_path}. Запустите "
            f"--mode a27_phase2_pretrain --regime {regime} сначала."
        )
    w_pretrained = torch.load(w_base_path)

    cfg = load_config(CONFIG_256)
    dt = cfg["simulation"]["dt"]

    def _make(use_pretrained: bool, gamma: float):
        torch.manual_seed(SEED)
        net = ACMSNNNetwork(config=cfg)
        if use_pretrained:
            assert w_pretrained.shape == net.syn_exc_exc.w_base.shape
            net.syn_exc_exc.w_base.copy_(w_pretrained)
            net.syn_exc_exc.w_eff.copy_(w_pretrained)
        _set_gamma(net, gamma)
        net.stdp_ee.set_learning_enabled(False)
        net.reset()
        return net

    # КРИТИЧНО: один measurement_seed на все 4 сценария (фиксено
    # после bug в A2.6 v1). Изолирует γ × w_base.
    measurement_seed = SEED + 70_000

    scenarios = [
        ("T0a_initial_gamma0", False, 0.0),
        ("T0b_initial_gamma2", False, 2.0),
        ("T0c_pretrained_gamma0", True, 0.0),
        ("T0d_pretrained_gamma2", True, 2.0),
    ]

    results: dict[str, Any] = {"regime_used": regime}

    for label, pretrained, gamma in scenarios:
        print(f"[A27/phase2/{label}] start...", file=sys.stderr)
        t0 = time.perf_counter()
        net = _make(pretrained, gamma)
        meas = _measure_imprint_recall_a27(
            net, dt,
            active_rate_hz=active, inactive_rate_hz=inactive,
            base_seed=measurement_seed,
        )
        wall = time.perf_counter() - t0
        block = _scenario_block_a27(
            meas, label=label, gamma=gamma,
            use_pretrained=pretrained, regime=regime, wall_time_sec=wall,
            n_exc=net.n_exc, n_inh=net.n_inh,
            n_astro=net.astrocytes.n_astrocytes,
        )
        results[label] = block
        print(
            f"[A27/phase2/{label}] done in {block['wall_time_sec']:.1f}s — "
            f"sep={block['separability']:.4f}, "
            f"a_astro_mean={block['a_astro_mean']:.4f}, "
            f"a_astro_at_recall_K_start={block['a_astro_at_recall_K_start']:.4f}, "
            f"a_astro_at_recall_K_end={block['a_astro_at_recall_K_end']:.4f}, "
            f"w_eff_mean={block['w_eff_mean']:.4f}",
            file=sys.stderr,
        )

    # Deltas + verdict.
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

    astro_naive = deltas["T0b_minus_T0a"] >= THR_HELPS
    astro_pre = deltas["T0d_minus_T0c"] >= THR_HELPS
    stdp_in_astro = deltas["T0d_minus_T0b"] >= THR_HELPS
    pretrain_effect_ok = (
        PRETRAIN_EFFECT_RANGE[0] <= deltas["T0c_minus_T0a"] <= PRETRAIN_EFFECT_RANGE[1]
    )

    if not pretrain_effect_ok:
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
        "pretrain_effect_in_p3_range": bool(pretrain_effect_ok),
        "summary": summary,
        "thresholds": {
            "astrocytes_help": THR_HELPS,
            "pretrain_effect_range": list(PRETRAIN_EFFECT_RANGE),
        },
    }

    return results


def make_phase2_plots(res: dict[str, Any]) -> None:
    """Plot A27_phase2_main_results.png (2×2) + A27_phase2_verdict.png."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    labels = ["T0a", "T0b", "T0c", "T0d"]
    keys = [
        "T0a_initial_gamma0",
        "T0b_initial_gamma2",
        "T0c_pretrained_gamma0",
        "T0d_pretrained_gamma2",
    ]
    colors = ["lightgray", "steelblue", "gray", "indianred"]
    a, b = PATTERN_NAMES

    seps = [res[k]["separability"] for k in keys]
    a_astros = [res[k]["a_astro_mean"] for k in keys]
    ca_means = [res[k]["ca_mean"] for k in keys]
    w_effs = [res[k]["w_eff_mean"] for k in keys]
    deltas = res["deltas"]

    # ===== A27_phase2_main_results.png =====
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_sep, ax_cm, ax_aca, ax_w = axes.flat

    # (a) separability bars
    bars = ax_sep.bar(labels, seps, color=colors, edgecolor="black")
    for bar, s in zip(bars, seps):
        ax_sep.text(bar.get_x() + bar.get_width() / 2, s + 0.01,
                    f"{s:.3f}", ha="center", fontsize=10)
    ax_sep.set_ylabel("separability = diag - off")
    ax_sep.set_title("(a) separability across 4 scenarios")
    y_max = max(0.5, max(seps) * 1.3)
    ax_sep.set_ylim(0, y_max)
    ax_sep.text(0.5, y_max * 0.97,
                f"T0b-T0a={deltas['T0b_minus_T0a']:+.3f}\n"
                f"T0d-T0c={deltas['T0d_minus_T0c']:+.3f}\n"
                f"T0c-T0a={deltas['T0c_minus_T0a']:+.3f} (sanity)\n"
                f"T0d-T0b={deltas['T0d_minus_T0b']:+.3f}",
                ha="center", va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
    ax_sep.grid(axis="y", alpha=0.3)

    # (b) confusion matrices inset for each scenario
    ax_cm.axis("off")
    sub_fig = ax_cm.get_figure()
    bbox = ax_cm.get_position()
    cm_positions = [
        [0.05, 0.55, 0.40, 0.40],
        [0.55, 0.55, 0.40, 0.40],
        [0.05, 0.05, 0.40, 0.40],
        [0.55, 0.05, 0.40, 0.40],
    ]
    for idx, k in enumerate(keys):
        s = res[k]
        cm = np.array([
            [s["corr_KK"], s["corr_KA"]],
            [s["corr_AK"], s["corr_AA"]],
        ])
        inset = sub_fig.add_axes([
            bbox.x0 + cm_positions[idx][0] * bbox.width,
            bbox.y0 + cm_positions[idx][1] * bbox.height,
            cm_positions[idx][2] * bbox.width,
            cm_positions[idx][3] * bbox.height,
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
    ax_cm.set_title("(b) confusion matrices (rec × imp, K and A)")

    # (c) a_astro_mean + ca_mean (two groups)
    x = np.arange(4)
    width = 0.35
    ax_aca.bar(x - width / 2, a_astros, width, label="a_astro_mean",
               color="darkgreen", edgecolor="black")
    ax_aca.bar(x + width / 2, ca_means, width, label="ca_mean",
               color="darkblue", edgecolor="black")
    ax_aca.axhline(0.3, color="red", linestyle="--", lw=1, label="ca_threshold")
    ax_aca.set_xticks(x); ax_aca.set_xticklabels(labels)
    ax_aca.set_title("(c) astrocyte activation: a_astro_mean & ca_mean")
    ax_aca.legend(loc="upper left", fontsize=9)
    ax_aca.grid(axis="y", alpha=0.3)
    for i, v in enumerate(a_astros):
        ax_aca.text(i - width / 2, v + 0.01, f"{v:.3f}",
                    ha="center", fontsize=8)
    for i, v in enumerate(ca_means):
        ax_aca.text(i + width / 2, v + 0.01, f"{v:.3f}",
                    ha="center", fontsize=8)

    # (d) w_eff_mean
    bars = ax_w.bar(labels, w_effs, color=colors, edgecolor="black")
    for bar, v in zip(bars, w_effs):
        ax_w.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                  f"{v:.3f}", ha="center", fontsize=10)
    ax_w.axhline(0.5, color="gray", linestyle="--", alpha=0.5,
                 label="w_base mean (≈0.5)")
    ax_w.set_ylabel("w_eff_mean during measurement")
    ax_w.set_title("(d) effective weights w_eff_mean")
    ax_w.legend(loc="upper left", fontsize=9)
    ax_w.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"A2.7 phase 2 — astrocyte modulation on n_exc=256, "
        f"regime={res['regime_used']}  "
        f"[verdict: {res['verdict']['summary']}]",
        fontsize=13,
    )
    fig.savefig(RESULTS_DIR / "A27_phase2_main_results.png", dpi=120,
                bbox_inches="tight")
    plt.close(fig)

    # ===== A27_phase2_verdict.png =====
    fig, ax = plt.subplots(1, 1, figsize=(11, 6))
    pretty_labels = [
        "T0a\ninit γ=0", "T0b\ninit γ=2",
        "T0c\npretrain γ=0", "T0d\npretrain γ=2",
    ]
    bars = ax.bar(pretty_labels, seps, color=colors, edgecolor="black",
                  width=0.6)
    for bar, s in zip(bars, seps):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 0.01,
                f"{s:.3f}", ha="center", fontsize=11, fontweight="bold")

    def _annotate(x0, x1, y, dv, lab, thr):
        passed = dv >= thr
        color = "green" if passed else "darkred"
        ax.annotate("",
                    xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="<->", color=color, lw=2))
        ax.text((x0 + x1) / 2, y + 0.015,
                f"{lab}\nΔ={dv:+.3f}  ({'PASS' if passed else 'FAIL'} @ {thr:+.2f})",
                ha="center", color=color, fontsize=10, fontweight="bold")

    y_arr = max(seps) + 0.08
    _annotate(0, 1, y_arr, deltas["T0b_minus_T0a"],
              "γ effect on naive", THR_HELPS)
    _annotate(2, 3, y_arr, deltas["T0d_minus_T0c"],
              "γ effect on pretrained", THR_HELPS)

    ax.set_ylim(0, y_arr + 0.15)
    ax.set_ylabel("separability = diag - off", fontsize=11)
    ax.set_title(
        f"A2.7 phase 2 verdict — γ effect on naive vs pretrained "
        f"(regime={res['regime_used']})\n"
        f"verdict: {res['verdict']['summary']}",
        fontsize=12,
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A27_phase2_verdict.png", dpi=120)
    plt.close(fig)


# =========================================================================
# Main
# =========================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["a27_phase1", "a27_phase2_pretrain",
                 "a27_phase2_sweep", "a27_phase2_plots"],
        required=True,
    )
    parser.add_argument(
        "--regime", choices=["80_10", "95_10"],
        help="Режим для фазы 2 (выбирается по итогам фазы 1).",
    )
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_data = _load_json()

    if args.mode == "a27_phase1":
        print(f"[A27/phase1] running diagnostic...", file=sys.stderr)
        res = run_a27_phase1()
        json_data["A27_diagnostic"] = {
            k: ({sk: sv for sk, sv in v.items() if sk != "_timeseries"}
                if isinstance(v, dict) and "_timeseries" in v else v)
            for k, v in res.items()
        }
        _save_json(json_data)
        make_phase1_plot(res)
        print(
            f"[A27/phase1] verdict: "
            f"80/10 works={res['verdict']['regime_80_10_works']}, "
            f"95/10 works={res['verdict']['regime_95_10_works']}, "
            f"recommendation={res['verdict']['recommendation']}",
            file=sys.stderr,
        )
        return 0

    if args.mode == "a27_phase2_pretrain":
        if not args.regime:
            print("[A27] --regime required for phase2", file=sys.stderr)
            return 1
        print(f"[A27/phase2] S2 pretrain on 256, regime={args.regime}...",
              file=sys.stderr)
        res = run_a27_phase2_pretrain(args.regime)
        json_data.setdefault("A27_phase2", {})
        json_data["A27_phase2"]["pretrain"] = res
        _save_json(json_data)
        print(
            f"[A27/phase2/pretrain] wall={res['pretrain_summary']['wall_time_sec']:.1f}s, "
            f"saved={res['saved_path']}, "
            f"Δw_mean={res['delta_w_mean']:+.6f}, "
            f"mean_exc_during_pretrain="
            f"{res['pretrain_summary']['mean_exc_rate_during_pretrain_hz']:.2f} Hz",
            file=sys.stderr,
        )
        return 0

    if args.mode == "a27_phase2_sweep":
        if not args.regime:
            print("[A27] --regime required for phase2", file=sys.stderr)
            return 1
        print(f"[A27/phase2] sweep T0a/T0b/T0c/T0d, regime={args.regime}...",
              file=sys.stderr)
        res = run_a27_phase2_sweep(args.regime)
        json_data.setdefault("A27_phase2", {})
        # Сохраняем все ключи кроме внутренних _.
        for k, v in res.items():
            json_data["A27_phase2"][k] = v
        _save_json(json_data)
        print(
            f"[A27/phase2/sweep] verdict: {res['verdict']['summary']}, "
            f"T0b-T0a={res['deltas']['T0b_minus_T0a']:+.3f}, "
            f"T0d-T0c={res['deltas']['T0d_minus_T0c']:+.3f}, "
            f"T0c-T0a={res['deltas']['T0c_minus_T0a']:+.3f}",
            file=sys.stderr,
        )
        return 0

    if args.mode == "a27_phase2_plots":
        block = json_data.get("A27_phase2", {})
        if "verdict" not in block:
            print("[A27/phase2/plots] sweep block missing — run sweep first",
                  file=sys.stderr)
            return 1
        make_phase2_plots(block)
        print(f"[A27/phase2/plots] saved to {RESULTS_DIR}", file=sys.stderr)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
