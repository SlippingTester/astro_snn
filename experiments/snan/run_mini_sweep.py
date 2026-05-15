"""Mini-sweep cp at aggressive params (PATCH 15 мая 2026).

После Pilot Revive R5 insight (1 активный домен из 16 при cp=0.20,
active=150, w_mean=4.0). Поиск sweet spot с 3-7 активными доменами.

4 cp ∈ {0.20, 0.30, 0.40, 0.50}, active=150, w_mean=4.0, γ=2,
1 rep, паттерн X, cue=10с. Полная per-domain telemetry.

CLI:
  python -m experiments.snan.run_mini_sweep
"""
from __future__ import annotations

import argparse
import copy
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
JSON_PATH = RESULTS_DIR / "etap_8_impl.json"

CP_VALUES = [0.20, 0.30, 0.40, 0.50]
# Дефолты = R5-база (Pilot Revive aggressive_combo). Переопределяются
# через CLI для поиска граничных значений (PATCH 15.05.2026:
# 2 повтора — w_mean=3/active=150 и w_mean=4/active=95).
ACTIVE_RATE = 150.0
INPUT_W_MEAN = 4.0
INACTIVE_RATE = 10.0
WARMUP_RATE = 10.0
PATTERN = "X"
SEED = 42
CA_THRESHOLD = 0.3


def _make_net(cp: float):
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "baseline.yaml"))
    cfg["_override_input_conn_prob"] = float(cp)
    cfg["_override_input_w_mean"] = float(INPUT_W_MEAN)
    cfg["_override_input_inh_w_mean"] = float(INPUT_W_MEAN)
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def _run_one(cp: float) -> dict[str, Any]:
    net, cfg = _make_net(cp)
    dt = float(cfg["simulation"]["dt"])
    _set_gamma(net, 2.0)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()

    domain_map = net.astrocytes.domain_map
    n_astro = net.astrocytes.n_astrocytes
    npd = net.n_exc / n_astro

    warm_steps = int(round(2000 / dt))
    cue_steps = int(round(10000 / dt))
    pause_steps = int(round(1000 / dt))
    w0 = int(round(6000 / dt))
    w1 = int(round(10000 / dt))
    window_s = (10000 - 6000) / 1000.0
    bin_steps = int(round(100 / dt))
    warm_prob = WARMUP_RATE * dt * 1e-3
    zero_in = torch.zeros(net.n_input)
    iv = to_input_vector(PATTERNS[PATTERN])

    warm_rng = torch.Generator(); warm_rng.manual_seed(SEED)
    for _ in range(warm_steps):
        spk = (torch.rand(net.n_input, generator=warm_rng) < warm_prob).float()
        net.step(spk, learn=True)

    cue_rng = torch.Generator(); cue_rng.manual_seed(SEED + 1)

    # Per-domain accumulators (по окну [w0, w1]).
    a_sum = torch.zeros(n_astro)
    a_max = torch.zeros(n_astro)
    a_min = torch.full((n_astro,), 1e9)
    ca_sum = torch.zeros(n_astro)
    ca_max = torch.zeros(n_astro)
    ca_min = torch.full((n_astro,), 1e9)
    exc_dom = torch.zeros(n_astro)
    above_thr_count = torch.zeros(n_astro)
    n_w = 0
    n_exc_w = n_inh_w = 0

    # Time-series (бинирование 100 мс) за весь cue.
    ts_t, ts_n_above, ts_ca_max, ts_a_mean, ts_exc = [], [], [], [], []
    b_cnt = 0
    b_exc = 0
    b_ca_max_acc: list[float] = []
    b_a_mean_acc: list[float] = []
    b_n_above_acc: list[float] = []

    t0 = time.perf_counter()
    for s in range(cue_steps):
        spk = _poisson_dual(iv, ACTIVE_RATE, INACTIVE_RATE, dt, cue_rng)
        res = net.step(spk, learn=True)
        ca_t = net.astrocytes.ca.detach()
        a_t = net.astrocytes.a_astro.detach()

        # time-series аккумуляторы (весь cue).
        b_exc += int(res["exc_spikes"].sum())
        b_ca_max_acc.append(float(ca_t.max()))
        b_a_mean_acc.append(float(a_t.mean()))
        b_n_above_acc.append(float((ca_t > CA_THRESHOLD).sum()))
        b_cnt += 1
        if b_cnt == bin_steps:
            ts_t.append(int((s + 1) * dt))
            ts_exc.append(round(b_exc / (net.n_exc * (bin_steps * dt / 1000.0)), 3))
            ts_ca_max.append(round(float(np.mean(b_ca_max_acc)), 5))
            ts_a_mean.append(round(float(np.mean(b_a_mean_acc)), 5))
            ts_n_above.append(round(float(np.mean(b_n_above_acc)), 3))
            b_cnt = 0; b_exc = 0
            b_ca_max_acc.clear(); b_a_mean_acc.clear(); b_n_above_acc.clear()

        # per-domain аккумуляторы только в окне [w0, w1].
        if w0 <= s < w1:
            a_sum += a_t
            a_max = torch.maximum(a_max, a_t)
            a_min = torch.minimum(a_min, a_t)
            ca_sum += ca_t
            ca_max = torch.maximum(ca_max, ca_t)
            ca_min = torch.minimum(ca_min, ca_t)
            exc_dom.scatter_add_(0, domain_map, res["exc_spikes"].detach())
            above_thr_count += (ca_t > CA_THRESHOLD).float()
            n_exc_w += int(res["exc_spikes"].sum())
            n_inh_w += int(res["inh_spikes"].sum())
            n_w += 1

    for _ in range(pause_steps):
        net.step(zero_in, learn=True)
    wall = time.perf_counter() - t0

    a_mean_pd = (a_sum / n_w).numpy()
    ca_mean_pd = (ca_sum / n_w).numpy()
    exc_rate_pd = (exc_dom.numpy() / (npd * window_s))
    frac_above_pd = (above_thr_count / n_w).numpy()
    a_min_pd = np.where(a_min.numpy() > 1e8, 0.0, a_min.numpy())
    ca_min_pd = np.where(ca_min.numpy() > 1e8, 0.0, ca_min.numpy())

    mean_exc = n_exc_w / (net.n_exc * window_s)
    mean_inh = n_inh_w / (net.n_inh * window_s)

    n_active_005 = int((a_mean_pd > 0.05).sum())
    n_active_02 = int((a_mean_pd > 0.2).sum())
    n_active_05 = int((a_mean_pd > 0.5).sum())
    active_mask = a_mean_pd > 0.05
    a_mean_active = float(a_mean_pd[active_mask].mean()) if active_mask.any() else 0.0
    a_std_active = float(a_mean_pd[active_mask].std()) if active_mask.any() else 0.0

    ad = a_mean_pd - a_mean_pd.mean()
    ed = exc_rate_pd - exc_rate_pd.mean()
    d = float(ad.std() * ed.std())
    corr_ae = float((ad * ed).mean() / d) if d > 1e-9 else 0.0

    sweet = (10 <= mean_exc <= 25
             and 3 <= n_active_005 <= 7
             and corr_ae > 0.3)

    print(
        f"[mini] cp={cp:.2f} done in {wall:.0f}s — "
        f"exc={mean_exc:.1f}Hz, n_active(>0.05)={n_active_005}, "
        f"corr_ae={corr_ae:.3f}, sweet={sweet}",
        file=sys.stderr,
    )

    return {
        "cp": cp,
        "active_rate": ACTIVE_RATE,
        "input_w_mean": INPUT_W_MEAN,
        "mean_exc_rate_hz": round(mean_exc, 4),
        "mean_inh_rate_hz": round(mean_inh, 4),
        "per_domain": {
            "domain_idx": list(range(n_astro)),
            "a_astro_mean_per_domain": [round(float(x), 6) for x in a_mean_pd],
            "a_astro_max_per_domain": [round(float(x), 6) for x in a_max.numpy()],
            "a_astro_min_per_domain": [round(float(x), 6) for x in a_min_pd],
            "ca_mean_per_domain": [round(float(x), 6) for x in ca_mean_pd],
            "ca_max_per_domain": [round(float(x), 6) for x in ca_max.numpy()],
            "ca_min_per_domain": [round(float(x), 6) for x in ca_min_pd],
            "exc_rate_per_domain": [round(float(x), 4) for x in exc_rate_pd],
            "fraction_time_above_threshold_per_domain": [
                round(float(x), 4) for x in frac_above_pd],
        },
        "aggregate": {
            "n_active_domains_above_0_05": n_active_005,
            "n_active_domains_above_0_2": n_active_02,
            "n_active_domains_above_0_5": n_active_05,
            "a_astro_mean_across_active": round(a_mean_active, 6),
            "a_astro_std_across_active": round(a_std_active, 6),
            "ca_max_global": round(float(ca_max.max()), 6),
            "corr_astro_exc_per_domain": round(corr_ae, 4),
            "is_sweet_spot": bool(sweet),
        },
        "time_series_aggregated": {
            "t_ms": ts_t,
            "n_domains_above_threshold_t": ts_n_above,
            "ca_max_global_t": ts_ca_max,
            "a_astro_global_mean_t": ts_a_mean,
            "mean_exc_rate_t": ts_exc,
        },
        "wall_time_sec": round(wall, 2),
    }


def main() -> int:
    global ACTIVE_RATE, INPUT_W_MEAN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-rate", type=float, default=ACTIVE_RATE)
    parser.add_argument("--input-w-mean", type=float, default=INPUT_W_MEAN)
    args = parser.parse_args()
    ACTIVE_RATE = args.active_rate
    INPUT_W_MEAN = args.input_w_mean
    tag = f"w{INPUT_W_MEAN:g}_a{ACTIVE_RATE:g}"

    print(f"[mini] starting mini-sweep cp (4 points, {tag})...",
          file=sys.stderr)
    runs: dict[str, Any] = {}
    for cp in CP_VALUES:
        print(f"[mini] cp={cp:.2f}...", file=sys.stderr)
        runs[f"cp_{cp:.2f}"] = _run_one(cp)

    n_active_per_cp = {
        f"{cp:.2f}": runs[f"cp_{cp:.2f}"]["aggregate"][
            "n_active_domains_above_0_05"]
        for cp in CP_VALUES
    }
    het_per_cp = {
        f"{cp:.2f}": runs[f"cp_{cp:.2f}"]["aggregate"][
            "corr_astro_exc_per_domain"]
        for cp in CP_VALUES
    }
    sweet = [cp for cp in CP_VALUES
             if runs[f"cp_{cp:.2f}"]["aggregate"]["is_sweet_spot"]]
    if sweet:
        sweet_cp = sweet[0]
        rec = f"proceed_to_b3_v3_at_{sweet_cp:.2f}"
    else:
        sweet_cp = None
        rec = "no_sweet_spot_found"

    json_key = "mini_sweep_cp" if tag == "w4_a150" else f"mini_sweep_cp_{tag}"
    data = json.loads(JSON_PATH.read_text(encoding="utf-8")) \
        if JSON_PATH.exists() else {}
    data[json_key] = {
        "config": {
            "cp_values": CP_VALUES, "active_rate": ACTIVE_RATE,
            "input_w_mean": INPUT_W_MEAN, "pattern": PATTERN,
            "cue_ms": 10000, "warmup_ms": 2000,
            "measurement_window_ms": [6000, 10000], "gamma": 2.0,
        },
        "runs": runs,
        "summary": {
            "sweet_spot_cp": sweet_cp,
            "n_active_per_cp": n_active_per_cp,
            "spatial_heterogeneity_per_cp": het_per_cp,
            "recommendation": rec,
        },
    }
    JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    _make_plots(runs, tag)

    print(f"[mini] summary [{tag}]: n_active={n_active_per_cp}, "
          f"sweet_cp={sweet_cp}, rec={rec}", file=sys.stderr)
    return 0


def _make_plots(runs: dict[str, Any], tag: str = "w4_a150") -> None:
    cps = CP_VALUES
    n_astro = 16
    sfx = "" if tag == "w4_a150" else f"_{tag}"

    # plot_1: per-domain bar charts (4×3 grid).
    fig, axes = plt.subplots(4, 3, figsize=(16, 14))
    metrics = [
        ("a_astro_mean_per_domain", "a_astro_mean", 0.05),
        ("ca_max_per_domain", "ca_max", CA_THRESHOLD),
        ("exc_rate_per_domain", "exc_rate", None),
    ]
    for ri, cp in enumerate(cps):
        r = runs[f"cp_{cp:.2f}"]
        for ci, (key, name, thr) in enumerate(metrics):
            ax = axes[ri][ci]
            vals = r["per_domain"][key]
            ax.bar(range(n_astro), vals, color="steelblue",
                   edgecolor="black")
            if thr is not None:
                ax.axhline(thr, color="red", ls=":", lw=1)
            na = r["aggregate"]["n_active_domains_above_0_05"]
            ax.set_title(f"cp={cp:.2f} {name} (n_active={na})",
                         fontsize=9)
            ax.set_xlabel("domain"); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Mini-sweep — per-domain bars (rows=cp, cols=metric)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"plot_1_per_domain_heatmaps{sfx}.png", dpi=120)
    plt.close(fig)

    # plot_2: cp summary.
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax_n, ax_c, ax_e, ax_ca = axes.flat
    n05 = [runs[f"cp_{c:.2f}"]["aggregate"]["n_active_domains_above_0_05"]
           for c in cps]
    n02 = [runs[f"cp_{c:.2f}"]["aggregate"]["n_active_domains_above_0_2"]
           for c in cps]
    n05_5 = [runs[f"cp_{c:.2f}"]["aggregate"]["n_active_domains_above_0_5"]
             for c in cps]
    ax_n.plot(cps, n05, "o-", label=">0.05", color="steelblue")
    ax_n.plot(cps, n02, "s-", label=">0.2", color="darkgreen")
    ax_n.plot(cps, n05_5, "^-", label=">0.5", color="indianred")
    ax_n.axhspan(3, 7, color="gold", alpha=0.2, label="sweet [3,7]")
    ax_n.set_title("(a) n_active_domains vs cp")
    ax_n.set_xlabel("cp"); ax_n.set_ylabel("count")
    ax_n.legend(fontsize=8); ax_n.grid(alpha=0.3)

    cae = [runs[f"cp_{c:.2f}"]["aggregate"]["corr_astro_exc_per_domain"]
           for c in cps]
    ax_c.plot(cps, cae, "o-", color="purple")
    ax_c.axhline(0.3, color="red", ls=":", label="0.3 threshold")
    ax_c.set_title("(b) corr_astro_exc_per_domain vs cp")
    ax_c.set_xlabel("cp"); ax_c.legend(fontsize=8); ax_c.grid(alpha=0.3)

    me = [runs[f"cp_{c:.2f}"]["mean_exc_rate_hz"] for c in cps]
    ax_e.plot(cps, me, "o-", color="indianred")
    ax_e.axhspan(10, 25, color="gold", alpha=0.2, label="sweet [10,25]")
    ax_e.set_title("(c) mean_exc_rate vs cp")
    ax_e.set_xlabel("cp"); ax_e.set_ylabel("Hz")
    ax_e.legend(fontsize=8); ax_e.grid(alpha=0.3)

    cag = [runs[f"cp_{c:.2f}"]["aggregate"]["ca_max_global"] for c in cps]
    ax_ca.plot(cps, cag, "o-", color="darkblue")
    ax_ca.axhline(0.3, color="red", ls=":", label="ca_threshold")
    ax_ca.set_title("(d) ca_max_global vs cp")
    ax_ca.set_xlabel("cp"); ax_ca.legend(fontsize=8); ax_ca.grid(alpha=0.3)

    fig.suptitle("Mini-sweep — cp summary", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"plot_2_cp_summary{sfx}.png", dpi=120)
    plt.close(fig)

    # plot_3: time series.
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax_nd, ax_cm, ax_am, ax_ex = axes.flat
    colors = ["steelblue", "darkgreen", "orange", "indianred"]
    for idx, cp in enumerate(cps):
        ts = runs[f"cp_{cp:.2f}"]["time_series_aggregated"]
        t = np.array(ts["t_ms"]) / 1000.0
        lab = f"cp={cp:.2f}"
        ax_nd.plot(t, ts["n_domains_above_threshold_t"],
                   color=colors[idx], label=lab)
        ax_cm.plot(t, ts["ca_max_global_t"], color=colors[idx], label=lab)
        ax_am.plot(t, ts["a_astro_global_mean_t"], color=colors[idx], label=lab)
        ax_ex.plot(t, ts["mean_exc_rate_t"], color=colors[idx], label=lab)
    ax_nd.set_title("(a) n_domains_above_threshold(t)")
    ax_nd.set_xlabel("t, sec"); ax_nd.legend(fontsize=8); ax_nd.grid(alpha=0.3)
    ax_cm.axhline(0.3, color="red", ls=":")
    ax_cm.set_title("(b) ca_max_global(t)")
    ax_cm.set_xlabel("t, sec"); ax_cm.legend(fontsize=8); ax_cm.grid(alpha=0.3)
    ax_am.set_title("(c) a_astro_global_mean(t)")
    ax_am.set_xlabel("t, sec"); ax_am.legend(fontsize=8); ax_am.grid(alpha=0.3)
    ax_ex.set_title("(d) mean_exc_rate(t)")
    ax_ex.set_xlabel("t, sec"); ax_ex.legend(fontsize=8); ax_ex.grid(alpha=0.3)
    fig.suptitle("Mini-sweep — time series (4 cp)", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"plot_3_time_series{sfx}.png", dpi=120)
    plt.close(fig)

    # plot_4: spatial layout 4×4 grid for each cp.
    grid = int(n_astro ** 0.5)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    all_vals = np.concatenate([
        runs[f"cp_{c:.2f}"]["per_domain"]["a_astro_mean_per_domain"]
        for c in cps])
    vmax = max(0.05, float(all_vals.max()))
    for idx, cp in enumerate(cps):
        ax = axes[idx]
        vals = np.array(
            runs[f"cp_{cp:.2f}"]["per_domain"]["a_astro_mean_per_domain"])
        mat = vals.reshape(grid, grid)
        im = ax.imshow(mat, cmap="hot", vmin=0, vmax=vmax)
        na = runs[f"cp_{cp:.2f}"]["aggregate"]["n_active_domains_above_0_05"]
        ax.set_title(f"cp={cp:.2f} (n_active={na})", fontsize=10)
        for i in range(grid):
            for j in range(grid):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center",
                        va="center", fontsize=8,
                        color="white" if mat[i, j] < vmax / 2 else "black")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Mini-sweep — a_astro spatial layout (4×4 domain grid)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"plot_4_domain_spatial_layout{sfx}.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
