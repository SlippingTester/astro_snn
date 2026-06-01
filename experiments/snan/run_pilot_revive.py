"""Pilot Revive — оживление low-cp зоны (PATCH 15 мая 2026).

Проверяет, достижим ли рабочий режим (mean_exc >= 5 Hz, астроциты
активны) при cp=0.20 комбинациями active_rate и input_w_mean.

5 runs, cue=10с, без pretrain, γ=2, STDP off. ~25 мин wall.

CLI:
  python -m experiments.snan.run_pilot_revive
"""
from __future__ import annotations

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

CP = 0.20
PATTERN = "X"
INACTIVE_RATE = 10.0
WARMUP_RATE = 10.0
SEED = 42

# (run_id, cp, active_rate, input_w_mean, label)
RUNS = [
    ("R1", 0.20, 95.0, 2.0, "baseline_dead"),
    ("R2", 0.20, 150.0, 2.0, "freq_only"),
    ("R3", 0.20, 95.0, 4.0, "weights_only"),
    ("R4", 0.20, 130.0, 3.0, "moderate_combo"),
    ("R5", 0.20, 150.0, 4.0, "aggressive_combo"),
]


def _make_net(cp: float, input_w_mean: float):
    """baseline.yaml + override input_conn_prob и input_w_mean
    (для обоих input->exc и input->inh — иначе E/I баланс перекосит).
    configs/baseline.yaml НЕ изменяется."""
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "baseline.yaml"))
    cfg["_override_input_conn_prob"] = float(cp)
    cfg["_override_input_w_mean"] = float(input_w_mean)
    cfg["_override_input_inh_w_mean"] = float(input_w_mean)
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def _interpret(mean_exc, a_astro, homogeneity):
    if mean_exc < 5.0:
        return "dead_silent"
    if mean_exc > 50.0:
        return "overdriven"
    if a_astro < 0.05:
        return "dead_no_astro"
    if homogeneity > 0.8:
        return "alive_homogeneous"
    return "alive_heterogeneous"


def _run_one(run_id, cp, active_rate, input_w_mean, label):
    net, cfg = _make_net(cp, input_w_mean)
    dt = float(cfg["simulation"]["dt"])
    _set_gamma(net, 2.0)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()

    domain_map = net.astrocytes.domain_map
    n_astro = net.astrocytes.n_astrocytes
    warm_steps = int(round(2000 / dt))
    cue_steps = int(round(10000 / dt))
    pause_steps = int(round(1000 / dt))
    w0 = int(round(6000 / dt))
    w1 = int(round(10000 / dt))
    window_s = (10000 - 6000) / 1000.0
    warm_prob = WARMUP_RATE * dt * 1e-3
    zero_in = torch.zeros(net.n_input)
    iv = to_input_vector(PATTERNS[PATTERN])

    warm_rng = torch.Generator(); warm_rng.manual_seed(SEED)
    for _ in range(warm_steps):
        spk = (torch.rand(net.n_input, generator=warm_rng) < warm_prob).float()
        net.step(spk, learn=True)

    cue_rng = torch.Generator(); cue_rng.manual_seed(SEED + 1)
    n_exc_w = n_inh_w = 0
    a_dom_acc = torch.zeros(n_astro)
    exc_dom_acc = torch.zeros(n_astro)
    ca_acc: list[float] = []
    ca_max_acc: list[float] = []
    frac_acc: list[float] = []
    w_eff_acc: list[float] = []
    n_w = 0
    t0 = time.perf_counter()
    for s in range(cue_steps):
        spk = _poisson_dual(iv, active_rate, INACTIVE_RATE, dt, cue_rng)
        res = net.step(spk, learn=True)
        if w0 <= s < w1:
            n_exc_w += int(res["exc_spikes"].sum())
            n_inh_w += int(res["inh_spikes"].sum())
            a_dom_acc += net.astrocytes.a_astro.detach()
            exc_dom_acc.scatter_add_(0, domain_map,
                                     res["exc_spikes"].detach())
            ca_t = net.astrocytes.ca
            ca_acc.append(float(ca_t.mean()))
            ca_max_acc.append(float(ca_t.max()))
            frac_acc.append(float((ca_t > 0.3).float().mean()))
            w_eff_acc.append(float(res["w_eff_mean"]))
            n_w += 1
    for _ in range(pause_steps):
        net.step(zero_in, learn=True)
    wall = time.perf_counter() - t0

    mean_exc = n_exc_w / (net.n_exc * window_s)
    mean_inh = n_inh_w / (net.n_inh * window_s)
    a_per_dom = (a_dom_acc / n_w).numpy()
    npd = net.n_exc / n_astro
    exc_per_dom = exc_dom_acc.numpy() / (npd * window_s)
    a_mean = float(a_per_dom.mean())
    a_std = float(a_per_dom.std())
    homogeneity = (1.0 - a_std / a_mean) if a_mean > 1e-6 else 0.0
    ad = a_per_dom - a_per_dom.mean()
    ed = exc_per_dom - exc_per_dom.mean()
    d = float(ad.std() * ed.std())
    corr_ae = float((ad * ed).mean() / d) if d > 1e-9 else 0.0

    interp = _interpret(mean_exc, a_mean, homogeneity)

    print(
        f"[revive] {run_id} ({label}) done in {wall:.0f}s — "
        f"exc={mean_exc:.1f}Hz, a_astro={a_mean:.4f}, "
        f"homog={homogeneity:.3f}, interp={interp}",
        file=sys.stderr,
    )

    return {
        "cp": cp, "active_rate": active_rate, "input_w_mean": input_w_mean,
        "label": label,
        "mean_exc_rate_hz": round(mean_exc, 4),
        "mean_inh_rate_hz": round(mean_inh, 4),
        "a_astro_mean": round(a_mean, 6),
        "a_astro_per_domain": [round(float(x), 6) for x in a_per_dom],
        "a_astro_per_domain_std": round(a_std, 6),
        "a_astro_homogeneity_index": round(homogeneity, 4),
        "ca_max": round(float(np.max(ca_max_acc)) if ca_max_acc else 0.0, 6),
        "ca_mean": round(float(np.mean(ca_acc)) if ca_acc else 0.0, 6),
        "fraction_astrocytes_above_threshold": round(
            float(np.mean(frac_acc)) if frac_acc else 0.0, 4),
        "w_eff_mean": round(
            float(np.mean(w_eff_acc)) if w_eff_acc else 0.0, 6),
        "exc_rate_per_domain": [round(float(x), 4) for x in exc_per_dom],
        "corr_astro_exc_per_domain": round(corr_ae, 4),
        "viable": bool(interp in ("alive_homogeneous",
                                  "alive_heterogeneous")),
        "interpretation": interp,
        "wall_time_sec": round(wall, 2),
    }


def main() -> int:
    print("[revive] starting Pilot Revive (5 runs at cp=0.20)...",
          file=sys.stderr)
    runs: dict[str, Any] = {}
    for run_id, cp, ar, iwm, label in RUNS:
        print(f"[revive] {run_id}: cp={cp} active={ar} w_mean={iwm}...",
              file=sys.stderr)
        runs[run_id] = _run_one(run_id, cp, ar, iwm, label)

    alive_het = [rid for rid, r in runs.items()
                 if r["interpretation"] == "alive_heterogeneous"]
    alive_any = [rid for rid, r in runs.items() if r["viable"]]

    if alive_het:
        best = min(alive_het,
                   key=lambda rid: runs[rid]["a_astro_homogeneity_index"])
        rec = f"proceed_to_full_sweep_with_{runs[best]['label']}"
    elif alive_any:
        best = min(alive_any,
                   key=lambda rid: runs[rid]["a_astro_homogeneity_index"])
        rec = "low_cp_reachable_but_homogeneous"
    else:
        best = None
        rec = "low_cp_unreachable"

    summary = {
        "any_run_alive_heterogeneous": bool(alive_het),
        "best_run_id": best,
        "best_homogeneity_index": (
            runs[best]["a_astro_homogeneity_index"] if best else None),
        "recommendation": rec,
    }

    data = json.loads(JSON_PATH.read_text(encoding="utf-8")) \
        if JSON_PATH.exists() else {}
    data["pilot_revive"] = {
        "config": {
            "cp_tested": CP, "pattern": PATTERN, "cue_ms": 10000,
            "warmup_ms": 2000, "measurement_window_ms": [6000, 10000],
            "gamma": 2.0,
        },
        "runs": runs,
        "summary": summary,
    }
    JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    # === Plot ===
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_e, ax_a, ax_h, ax_d = axes.flat
    ids = list(runs.keys())
    labels = [f"{i}\n{runs[i]['label']}" for i in ids]
    colors = ["gray", "steelblue", "darkgreen", "orange", "indianred"]

    exc = [runs[i]["mean_exc_rate_hz"] for i in ids]
    ax_e.bar(labels, exc, color=colors, edgecolor="black")
    ax_e.axhline(5, color="red", ls=":", label="min 5 Hz")
    ax_e.axhline(50, color="darkred", ls=":", label="max 50 Hz")
    ax_e.set_title("(a) mean_exc_rate per run"); ax_e.set_ylabel("Hz")
    ax_e.legend(fontsize=8); ax_e.grid(axis="y", alpha=0.3)
    for i, v in enumerate(exc):
        ax_e.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=9)

    a_m = [runs[i]["a_astro_mean"] for i in ids]
    ax_a.bar(labels, a_m, color=colors, edgecolor="black")
    ax_a.axhline(0.05, color="red", ls=":", label="min 0.05")
    ax_a.set_title("(b) a_astro_mean per run"); ax_a.set_ylabel("a_astro")
    ax_a.legend(fontsize=8); ax_a.grid(axis="y", alpha=0.3)
    for i, v in enumerate(a_m):
        ax_a.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    hi = [runs[i]["a_astro_homogeneity_index"] for i in ids]
    ax_h.bar(labels, hi, color=colors, edgecolor="black")
    ax_h.axhline(0.8, color="red", ls=":",
                 label="0.8 (below = heterogeneous, good)")
    ax_h.set_title("(c) homogeneity_index per run")
    ax_h.set_ylabel("1 - std/mean"); ax_h.legend(fontsize=8)
    ax_h.grid(axis="y", alpha=0.3)
    for i, v in enumerate(hi):
        ax_h.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)

    for idx, i in enumerate(ids):
        if runs[i]["viable"]:
            ax_d.plot(range(16), runs[i]["a_astro_per_domain"],
                      "o-", color=colors[idx], label=f"{i} {runs[i]['label']}")
    ax_d.set_title("(d) a_astro per domain (viable runs only)")
    ax_d.set_xlabel("domain idx"); ax_d.set_ylabel("a_astro")
    ax_d.legend(fontsize=8); ax_d.grid(alpha=0.3)

    fig.suptitle(
        f"Pilot Revive cp=0.20 — rec: {rec}",
        fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pilot_revive_summary.png", dpi=120)
    plt.close(fig)

    print(f"[revive] summary: alive_het={alive_het}, "
          f"best={best}, rec={rec}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
