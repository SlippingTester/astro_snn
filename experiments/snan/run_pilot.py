"""Quick Pilot: Ca²⁺ Dynamics (PATCH от 14 мая 2026).

Цель — найти минимальное cue duration, при котором астроциты
активируются (a_astro_mean > 0.05).

Протокол: 1 паттерн (U), 2×2×2 факториал (warmup × cue × γ) = 8 прогонов.
Без reps, без noise — pilot.

Запуск:
  python -m experiments.snan.run_pilot
"""
from __future__ import annotations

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
from experiments.snan.protocol import _set_gamma, _poisson_dual  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "etap_8_impl"
W_BASE_PATH = RESULTS_DIR / "B2_w_base_after_pretrain.pt"
PILOT_JSON = RESULTS_DIR / "pilot_ca_dynamics.json"
PILOT_PNG = RESULTS_DIR / "pilot_ca_dynamics.png"

PATTERN_NAME = "U"
ACTIVE_RATE_HZ = 95.0
INACTIVE_RATE_HZ = 10.0
WARMUP_RATE_HZ = 10.0
CA_THRESHOLD = 0.3
ASTRO_ACTIVE_THRESHOLD = 0.05
BIN_MS = 100.0
SEED = 42


def _make_net_with_pretrained():
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = load_config(REPO_ROOT / "configs" / "baseline.yaml")
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    if not W_BASE_PATH.exists():
        raise FileNotFoundError(f"w_base missing: {W_BASE_PATH}")
    w = torch.load(W_BASE_PATH)
    assert w.shape == net.syn_exc_exc.w_base.shape
    net.syn_exc_exc.w_base.copy_(w)
    net.syn_exc_exc.w_eff.copy_(w)
    return net, cfg


def _run_one(
    warmup_ms: int, cue_ms: int, gamma: float, run_id: str,
) -> dict[str, Any]:
    """Один прогон: warmup → cue с записью time series."""
    net, cfg = _make_net_with_pretrained()
    dt = float(cfg["simulation"]["dt"])

    _set_gamma(net, gamma)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()

    warm_steps = int(round(warmup_ms / dt))
    cue_steps = int(round(cue_ms / dt))
    bin_steps = int(round(BIN_MS / dt))

    input_vec = to_input_vector(PATTERNS[PATTERN_NAME])

    # Warm-up на нейтральном Poisson 10 Гц на всех 64 входах.
    warm_rng = torch.Generator(); warm_rng.manual_seed(SEED)
    warm_prob = WARMUP_RATE_HZ * dt * 1e-3
    for _ in range(warm_steps):
        spk = (torch.rand(net.n_input, generator=warm_rng) < warm_prob).float()
        net.step(spk, learn=True)

    # Cue с записью time series.
    cue_rng = torch.Generator(); cue_rng.manual_seed(SEED + 1)

    ts = {
        "t_ms": [],
        "ca_mean": [], "ca_max": [],
        "frac_above_0_3": [],
        "a_astro_mean": [], "a_astro_max": [],
        "w_eff_mean": [],
        "mean_exc_rate": [], "mean_inh_rate": [],
    }

    bin_count = 0
    bin_exc = bin_inh = 0
    bin_ca_acc: list[float] = []
    bin_ca_max_acc: list[float] = []
    bin_frac_acc: list[float] = []
    bin_a_acc: list[float] = []
    bin_a_max_acc: list[float] = []
    bin_w_acc: list[float] = []

    time_to_first_threshold_ms: int | None = None
    time_to_astrocyte_active_ms: int | None = None

    t0 = time.perf_counter()
    for s in range(cue_steps):
        spk = _poisson_dual(input_vec, ACTIVE_RATE_HZ, INACTIVE_RATE_HZ,
                            dt, cue_rng)
        res = net.step(spk, learn=True)
        ca_t = net.astrocytes.ca
        a_t = net.astrocytes.a_astro
        bin_exc += int(res["exc_spikes"].sum())
        bin_inh += int(res["inh_spikes"].sum())
        bin_ca_acc.append(float(ca_t.mean()))
        bin_ca_max_acc.append(float(ca_t.max()))
        bin_frac_acc.append(float((ca_t > CA_THRESHOLD).float().mean()))
        bin_a_acc.append(float(a_t.mean()))
        bin_a_max_acc.append(float(a_t.max()))
        bin_w_acc.append(float(res["w_eff_mean"]))

        # event timing
        if time_to_first_threshold_ms is None and float(ca_t.max()) > CA_THRESHOLD:
            time_to_first_threshold_ms = int((s + 1) * dt)
        if time_to_astrocyte_active_ms is None and float(a_t.mean()) > ASTRO_ACTIVE_THRESHOLD:
            time_to_astrocyte_active_ms = int((s + 1) * dt)

        bin_count += 1
        if bin_count == bin_steps:
            t_center = (s - bin_steps / 2 + 0.5) * dt + 1
            bin_dur_s = BIN_MS / 1000.0
            ts["t_ms"].append(int(round(t_center)))
            ts["ca_mean"].append(round(float(np.mean(bin_ca_acc)), 6))
            ts["ca_max"].append(round(float(np.mean(bin_ca_max_acc)), 6))
            ts["frac_above_0_3"].append(round(float(np.mean(bin_frac_acc)), 6))
            ts["a_astro_mean"].append(round(float(np.mean(bin_a_acc)), 6))
            ts["a_astro_max"].append(round(float(np.mean(bin_a_max_acc)), 6))
            ts["w_eff_mean"].append(round(float(np.mean(bin_w_acc)), 6))
            ts["mean_exc_rate"].append(round(bin_exc / (net.n_exc * bin_dur_s), 4))
            ts["mean_inh_rate"].append(round(bin_inh / (net.n_inh * bin_dur_s), 4))
            bin_count = 0
            bin_exc = bin_inh = 0
            bin_ca_acc.clear(); bin_ca_max_acc.clear()
            bin_frac_acc.clear()
            bin_a_acc.clear(); bin_a_max_acc.clear()
            bin_w_acc.clear()

    wall = time.perf_counter() - t0

    return {
        "run_id": run_id,
        "warmup_ms": warmup_ms,
        "cue_ms": cue_ms,
        "gamma": gamma,
        "wall_time_sec": round(wall, 2),
        "ca_mean_at_cue_end": ts["ca_mean"][-1] if ts["ca_mean"] else 0.0,
        "ca_max_at_cue_end": ts["ca_max"][-1] if ts["ca_max"] else 0.0,
        "frac_astro_above_0_3_at_cue_end": ts["frac_above_0_3"][-1]
            if ts["frac_above_0_3"] else 0.0,
        "a_astro_mean_at_cue_end": ts["a_astro_mean"][-1]
            if ts["a_astro_mean"] else 0.0,
        "a_astro_max_at_cue_end": ts["a_astro_max"][-1]
            if ts["a_astro_max"] else 0.0,
        "w_eff_mean_at_cue_end": ts["w_eff_mean"][-1]
            if ts["w_eff_mean"] else 0.0,
        "mean_exc_rate_at_cue_end": ts["mean_exc_rate"][-1]
            if ts["mean_exc_rate"] else 0.0,
        "time_to_first_threshold_crossing_ms": time_to_first_threshold_ms,
        "time_to_astrocyte_active_ms": time_to_astrocyte_active_ms,
        "time_series": ts,
    }


def make_pilot_plot(results: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_ca, ax_frac, ax_a, ax_exc = axes.flat

    runs = results["runs"]
    for run_id, r in runs.items():
        warm = r["warmup_ms"]; cue = r["cue_ms"]; g = r["gamma"]
        ts = r["time_series"]
        t = np.array(ts["t_ms"]) / 1000.0

        if g == 0.0:
            base_color = "steelblue" if warm == 2000 else "darkblue"
        else:
            base_color = "indianred" if warm == 2000 else "darkred"
        ls = "--" if warm == 2000 else "-"
        marker = "o" if cue == 6000 else "D"
        ms = 4

        label = f"W={warm//1000}s C={cue//1000}s g={int(g)}"

        ax_ca.plot(t, ts["ca_max"], ls=ls, marker=marker, ms=ms,
                   color=base_color, label=label, lw=1.5, alpha=0.8)
        ax_frac.plot(t, ts["frac_above_0_3"], ls=ls, marker=marker, ms=ms,
                     color=base_color, label=label, lw=1.5, alpha=0.8)
        ax_a.plot(t, ts["a_astro_mean"], ls=ls, marker=marker, ms=ms,
                  color=base_color, label=label, lw=1.5, alpha=0.8)
        ax_exc.plot(t, ts["mean_exc_rate"], ls=ls, marker=marker, ms=ms,
                    color=base_color, label=label, lw=1.5, alpha=0.8)

    ax_ca.axhline(CA_THRESHOLD, color="red", linestyle=":",
                  label=f"ca_threshold={CA_THRESHOLD}")
    ax_ca.set_title("(a) Ca max during cue")
    ax_ca.set_xlabel("t in cue, sec"); ax_ca.set_ylabel("Ca max")
    ax_ca.legend(loc="best", fontsize=8); ax_ca.grid(alpha=0.3)

    ax_frac.set_title("(b) Fraction astrocytes with Ca > 0.3")
    ax_frac.set_xlabel("t in cue, sec"); ax_frac.set_ylabel("fraction")
    ax_frac.legend(loc="best", fontsize=8); ax_frac.grid(alpha=0.3)

    ax_a.axhline(ASTRO_ACTIVE_THRESHOLD, color="red", linestyle=":",
                 label=f"active threshold={ASTRO_ACTIVE_THRESHOLD}")
    ax_a.set_title("(c) a_astro mean during cue")
    ax_a.set_xlabel("t in cue, sec"); ax_a.set_ylabel("a_astro mean")
    ax_a.legend(loc="best", fontsize=8); ax_a.grid(alpha=0.3)

    ax_exc.set_title("(d) mean exc firing rate during cue")
    ax_exc.set_xlabel("t in cue, sec"); ax_exc.set_ylabel("rate, Hz")
    ax_exc.legend(loc="best", fontsize=8); ax_exc.grid(alpha=0.3)

    fig.suptitle(
        f"Quick pilot Ca dynamics (pattern={results['pattern_used']}, "
        f"imprint_mean={results['imprint_mean_hz']:.2f} Hz)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(PILOT_PNG, dpi=120)
    plt.close(fig)


def main() -> int:
    print("[pilot] starting Quick Pilot Ca dynamics...", file=sys.stderr)

    runs_to_do = [
        ("P-2W-10C-G0", 2000, 10000, 0.0),
        ("P-2W-10C-G2", 2000, 10000, 2.0),
        ("P-2W-6C-G0",  2000,  6000, 0.0),
        ("P-2W-6C-G2",  2000,  6000, 2.0),
        ("P-6W-10C-G0", 6000, 10000, 0.0),
        ("P-6W-10C-G2", 6000, 10000, 2.0),
        ("P-6W-6C-G0",  6000,  6000, 0.0),
        ("P-6W-6C-G2",  6000,  6000, 2.0),
    ]

    runs_results: dict[str, Any] = {}
    for run_id, warm, cue, g in runs_to_do:
        print(f"[pilot] running {run_id}: warmup={warm} cue={cue} g={g}...",
              file=sys.stderr)
        r = _run_one(warm, cue, g, run_id)
        runs_results[run_id] = r
        print(
            f"[pilot] {run_id} done in {r['wall_time_sec']:.1f}s — "
            f"a_astro_mean_end={r['a_astro_mean_at_cue_end']:.4f}, "
            f"ca_max_end={r['ca_max_at_cue_end']:.4f}, "
            f"t_to_active={r['time_to_astrocyte_active_ms']}",
            file=sys.stderr,
        )

    g2_runs = [r for r in runs_results.values() if r["gamma"] == 2.0]
    activated = [r for r in g2_runs
                 if r["a_astro_mean_at_cue_end"] > ASTRO_ACTIVE_THRESHOLD]
    any_active = bool(activated)
    min_cue = min(r["cue_ms"] for r in activated) if activated else None

    warmup_matters = False
    for cue_val in (6000, 10000):
        g2_2w = [r for r in g2_runs if r["warmup_ms"] == 2000 and r["cue_ms"] == cue_val]
        g2_6w = [r for r in g2_runs if r["warmup_ms"] == 6000 and r["cue_ms"] == cue_val]
        if g2_2w and g2_6w:
            a_2w = g2_2w[0]["a_astro_mean_at_cue_end"]
            a_6w = g2_6w[0]["a_astro_mean_at_cue_end"]
            if a_6w > ASTRO_ACTIVE_THRESHOLD and a_2w <= ASTRO_ACTIVE_THRESHOLD:
                warmup_matters = True
                break

    if not any_active:
        recommendation = "no_config_works"
    else:
        best = max(activated, key=lambda r: (
            r["a_astro_mean_at_cue_end"], -r["cue_ms"]))
        recommendation = (f"use_{best['warmup_ms']//1000}W_"
                          f"{best['cue_ms']//1000}C")

    impl_json_path = RESULTS_DIR / "etap_8_impl.json"
    imprint_mean = 22.81
    if impl_json_path.exists():
        impl = json.loads(impl_json_path.read_text(encoding="utf-8"))
        b2 = impl.get("B2_pretrain", {}).get("imprint_summary", {})
        if PATTERN_NAME in b2:
            imprint_mean = b2[PATTERN_NAME]["mean_hz"]

    out = {
        "pilot_ca_dynamics": {
            "pattern_used": PATTERN_NAME,
            "imprint_mean_hz": imprint_mean,
            "runs": runs_results,
            "verdict": {
                "any_run_activates_astrocytes": any_active,
                "min_cue_for_activation": min_cue,
                "warmup_matters": warmup_matters,
                "recommendation_for_b3_v2": recommendation,
                "criteria": {
                    "ca_threshold": CA_THRESHOLD,
                    "astro_active_threshold": ASTRO_ACTIVE_THRESHOLD,
                },
            },
        },
    }

    PILOT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    make_pilot_plot(out["pilot_ca_dynamics"])

    print(
        f"[pilot] verdict: any_active={any_active}, "
        f"min_cue={min_cue}, warmup_matters={warmup_matters}, "
        f"recommendation={recommendation}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
