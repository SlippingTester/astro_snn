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
# Фаза 2 — заглушки (реализуется ПОСЛЕ зелёного света на фазе 1)
# =========================================================================


def run_a27_phase2_pretrain(regime: str) -> dict[str, Any]:
    """Фаза 2.1: новый S2 pretrain на 256 в выбранном режиме.

    regime: "80_10" или "95_10".
    """
    raise NotImplementedError("Реализуется после зелёного света на фазе 1")


def run_a27_phase2_sweep(regime: str) -> dict[str, Any]:
    """Фаза 2.2: T0a/T0b/T0c/T0d sweep."""
    raise NotImplementedError("Реализуется после зелёного света на фазе 1")


def make_phase2_plots(res: dict[str, Any]) -> None:
    """Plot A27_phase2_main_results.png + A27_phase2_verdict.png."""
    raise NotImplementedError("Реализуется после зелёного света на фазе 1")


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
        run_a27_phase2_pretrain(args.regime)
        return 0

    if args.mode == "a27_phase2_sweep":
        if not args.regime:
            print("[A27] --regime required for phase2", file=sys.stderr)
            return 1
        run_a27_phase2_sweep(args.regime)
        return 0

    if args.mode == "a27_phase2_plots":
        make_phase2_plots(json_data.get("A27_phase2", {}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
