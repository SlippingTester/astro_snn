"""Pilot Sweet Spot Validation (PSV) — PATCH 15 мая 2026.

Sweet spot из mini-sweep: cp=0.30, w_mean=3.0, active=150
(5/16 активных доменов, exc=15.7Hz, corr_astro_exc=0.854).

V1 — pattern-specificity (3 паттерна → разные домены?)
V2 — робастность к cp ∈ {0.28, 0.30, 0.32}
V3 — Δsep test: pretrain + γ=0 vs γ=2

~40 мин wall. Один STOP после.

CLI: python -m experiments.snan.run_psv
"""
from __future__ import annotations

import copy
import json
import random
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
from experiments.snan.protocol import _set_gamma, _poisson_dual, _correlation  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "etap_8_impl"
JSON_PATH = RESULTS_DIR / "etap_8_impl.json"

CP = 0.30
INPUT_W_MEAN = 3.0
ACTIVE_RATE = 150.0
INACTIVE_RATE = 10.0
WARMUP_RATE = 10.0
PATTERNS_V = ["X", "A", "0"]
SEED = 42
CA_THR = 0.3
A_ACTIVE = 0.05


def _make_net(cp: float, w_mean: float = INPUT_W_MEAN):
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "baseline.yaml"))
    cfg["_override_input_conn_prob"] = float(cp)
    cfg["_override_input_w_mean"] = float(w_mean)
    cfg["_override_input_inh_w_mean"] = float(w_mean)
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def _cue_run(net, dt, pattern, gamma, measure_domains=True):
    """Один cue-прогон: warm 2с + cue 10с, замер в [6000,10000].
    Возвращает recall_vec (n_exc,), a_astro_per_domain (16,),
    exc_rate_per_domain (16,), mean_exc, n_active."""
    _set_gamma(net, gamma)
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
    warm_prob = WARMUP_RATE * dt * 1e-3
    iv = to_input_vector(PATTERNS[pattern])
    zero_in = torch.zeros(net.n_input)

    wr = torch.Generator(); wr.manual_seed(SEED)
    for _ in range(warm_steps):
        spk = (torch.rand(net.n_input, generator=wr) < warm_prob).float()
        net.step(spk, learn=True)

    cr = torch.Generator(); cr.manual_seed(SEED + 1)
    accum = torch.zeros(net.n_exc)
    a_dom = torch.zeros(n_astro)
    exc_dom = torch.zeros(n_astro)
    n_w = 0
    n_exc_w = 0
    for s in range(cue_steps):
        spk = _poisson_dual(iv, ACTIVE_RATE, INACTIVE_RATE, dt, cr)
        res = net.step(spk, learn=True)
        if w0 <= s < w1:
            accum += res["exc_spikes"]
            a_dom += net.astrocytes.a_astro.detach()
            exc_dom.scatter_add_(0, domain_map, res["exc_spikes"].detach())
            n_exc_w += int(res["exc_spikes"].sum())
            n_w += 1
    for _ in range(pause_steps):
        net.step(zero_in, learn=True)

    recall = accum / window_s
    a_pd = (a_dom / n_w).numpy()
    exc_pd = exc_dom.numpy() / (npd * window_s)
    mean_exc = n_exc_w / (net.n_exc * window_s)
    n_active = int((a_pd > A_ACTIVE).sum())
    ad = a_pd - a_pd.mean(); ed = exc_pd - exc_pd.mean()
    d = float(ad.std() * ed.std())
    corr_ae = float((ad * ed).mean() / d) if d > 1e-9 else 0.0
    return {
        "recall": recall,
        "a_astro_per_domain": a_pd,
        "exc_rate_per_domain": exc_pd,
        "mean_exc": mean_exc,
        "n_active": n_active,
        "corr_astro_exc": corr_ae,
    }


# ---- V1 ----
def run_v1(dt_cache: dict) -> dict[str, Any]:
    out = {}
    for p in PATTERNS_V:
        net, cfg = _make_net(CP)
        dt = float(cfg["simulation"]["dt"])
        dt_cache["dt"] = dt
        r = _cue_run(net, dt, p, gamma=2.0)
        active_set = sorted(int(i) for i, v in
                            enumerate(r["a_astro_per_domain"]) if v > A_ACTIVE)
        out[p] = {
            "a_astro_per_domain": [round(float(x), 6)
                                   for x in r["a_astro_per_domain"]],
            "exc_rate_per_domain": [round(float(x), 4)
                                    for x in r["exc_rate_per_domain"]],
            "active_domains_set": active_set,
            "n_active": r["n_active"],
        }
        print(f"[PSV/V1] {p}: n_active={r['n_active']}, "
              f"active={active_set}", file=sys.stderr)

    def _jac(a, b):
        sa, sb = set(a), set(b)
        return len(sa & sb) / max(len(sa | sb), 1)

    def _pear(a, b):
        a = np.array(a); b = np.array(b)
        a = a - a.mean(); b = b - b.mean()
        d = float(a.std() * b.std())
        return float((a * b).mean() / d) if d > 1e-9 else 0.0

    jxa = _jac(out["X"]["active_domains_set"], out["A"]["active_domains_set"])
    jx0 = _jac(out["X"]["active_domains_set"], out["0"]["active_domains_set"])
    ja0 = _jac(out["A"]["active_domains_set"], out["0"]["active_domains_set"])
    pxa = _pear(out["X"]["a_astro_per_domain"], out["A"]["a_astro_per_domain"])
    px0 = _pear(out["X"]["a_astro_per_domain"], out["0"]["a_astro_per_domain"])
    pa0 = _pear(out["A"]["a_astro_per_domain"], out["0"]["a_astro_per_domain"])
    jm = float(np.mean([jxa, jx0, ja0]))
    pm = float(np.mean([pxa, px0, pa0]))
    metrics = {
        "jaccard_XA": round(jxa, 4), "jaccard_X0": round(jx0, 4),
        "jaccard_A0": round(ja0, 4), "jaccard_mean": round(jm, 4),
        "pearson_XA": round(pxa, 4), "pearson_X0": round(px0, 4),
        "pearson_A0": round(pa0, 4), "pearson_mean": round(pm, 4),
    }
    status = "pass" if (jm < 0.6 and pm < 0.7) else "fail"
    return {"runs": out, "metrics": metrics, "status": status}


# ---- V2 ----
def run_v2() -> dict[str, Any]:
    out = {}
    for cp in [0.28, 0.30, 0.32]:
        net, cfg = _make_net(cp)
        dt = float(cfg["simulation"]["dt"])
        r = _cue_run(net, dt, "X", gamma=2.0)
        out[f"cp_{cp:.2f}"] = {
            "a_astro_per_domain": [round(float(x), 6)
                                   for x in r["a_astro_per_domain"]],
            "n_active": r["n_active"],
            "mean_exc_rate": round(r["mean_exc"], 4),
            "corr_astro_exc": round(r["corr_astro_exc"], 4),
        }
        print(f"[PSV/V2] cp={cp:.2f}: n_active={r['n_active']}, "
              f"exc={r['mean_exc']:.1f}, corr={r['corr_astro_exc']:.3f}",
              file=sys.stderr)
    ok = all(
        3 <= v["n_active"] <= 7
        and 10 <= v["mean_exc_rate"] <= 25
        and v["corr_astro_exc"] > 0.5
        for v in out.values()
    )
    return {"runs": out, "status": "pass" if ok else "fail"}


# ---- V3 ----
def run_v3() -> dict[str, Any]:
    from experiments.snan.protocol import PretrainConfig, run_pretrain

    net, cfg = _make_net(CP)
    dt = float(cfg["simulation"]["dt"])
    pre_cfg = PretrainConfig(
        pattern_names=PATTERNS_V,
        presentations_per_pattern=150,
        presentation_duration_ms=200,
        inter_pattern_pause_ms=50,
        active_rate_hz=ACTIVE_RATE,
        inactive_rate_hz=INACTIVE_RATE,
        gamma=0.0, stdp_enabled=True, seed=SEED,
        imprint_window_ms=(50, 200),
    )
    t0 = time.perf_counter()
    pre = run_pretrain(net, pre_cfg, dt=dt)
    pre_wall = time.perf_counter() - t0
    imprints = pre["imprints"]
    w_after = pre["w_base_after"]
    ps = pre["pretrain_summary"]
    print(f"[PSV/V3] pretrain done {pre_wall:.0f}s, "
          f"Δw={ps['delta_w_mean']:+.5f}", file=sys.stderr)

    def _testing(gamma):
        res = {}
        for p in PATTERNS_V:
            net2, cfg2 = _make_net(CP)
            net2.syn_exc_exc.w_base.copy_(w_after)
            net2.syn_exc_exc.w_eff.copy_(w_after)
            r = _cue_run(net2, dt, p, gamma=gamma)
            ct = _correlation(r["recall"], imprints[p])
            co = {o: _correlation(r["recall"], imprints[o])
                  for o in PATTERNS_V if o != p}
            res[p] = {
                "corr_target": round(ct, 4),
                "corr_other": {k: round(v, 4) for k, v in co.items()},
                "n_active": r["n_active"],
            }
            print(f"[PSV/V3] g={gamma} {p}: corr_t={ct:.3f}, "
                  f"n_active={r['n_active']}", file=sys.stderr)
        return res

    t_acm = _testing(2.0)
    t_snn = _testing(0.0)

    def _sep(t):
        diag = [t[p]["corr_target"] for p in PATTERNS_V]
        off = [v for p in PATTERNS_V for v in t[p]["corr_other"].values()]
        return float(np.mean(diag)) - float(np.mean(off))

    sep_acm = _sep(t_acm)
    sep_snn = _sep(t_snn)
    dsep = sep_acm - sep_snn
    if dsep >= 0.05:
        status = "pass"
    elif dsep >= 0.0:
        status = "borderline"
    else:
        status = "fail"

    return {
        "pretrain_stats": {
            "delta_w_mean": ps["delta_w_mean"],
            "fraction_high_after": ps["fraction_high_after"],
            "wall_time_sec": round(pre_wall, 2),
        },
        "testing_acm": t_acm,
        "testing_snn": t_snn,
        "aggregate": {
            "sep_acm": round(sep_acm, 4),
            "sep_snn": round(sep_snn, 4),
            "delta_sep": round(dsep, 4),
            "n_active_acm_mean": round(float(np.mean(
                [t_acm[p]["n_active"] for p in PATTERNS_V])), 2),
            "n_active_snn_mean": round(float(np.mean(
                [t_snn[p]["n_active"] for p in PATTERNS_V])), 2),
        },
        "status": status,
    }


def _plots(v1, v2, v3):
    grid = 4
    # V1
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    allv = np.concatenate([np.array(v1["runs"][p]["a_astro_per_domain"])
                           for p in PATTERNS_V])
    vmax = max(0.05, float(allv.max()))
    for ax, p in zip(axes, PATTERNS_V):
        m = np.array(v1["runs"][p]["a_astro_per_domain"]).reshape(grid, grid)
        im = ax.imshow(m, cmap="hot", vmin=0, vmax=vmax)
        ax.set_title(f"pattern {p} (n_active={v1['runs'][p]['n_active']})")
        for i in range(grid):
            for j in range(grid):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if m[i, j] < vmax / 2 else "black")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(
        f"V1 pattern-specificity [{v1['status']}] "
        f"jaccard_mean={v1['metrics']['jaccard_mean']:.3f}, "
        f"pearson_mean={v1['metrics']['pearson_mean']:.3f}", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "V1_pattern_specificity.png", dpi=120)
    plt.close(fig)

    # V2
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cps = ["cp_0.28", "cp_0.30", "cp_0.32"]
    allv = np.concatenate([np.array(v2["runs"][c]["a_astro_per_domain"])
                           for c in cps])
    vmax = max(0.05, float(allv.max()))
    for ax, c in zip(axes, cps):
        r = v2["runs"][c]
        m = np.array(r["a_astro_per_domain"]).reshape(grid, grid)
        im = ax.imshow(m, cmap="hot", vmin=0, vmax=vmax)
        ax.set_title(f"{c} n_act={r['n_active']} "
                     f"exc={r['mean_exc_rate']:.1f}")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"V2 robustness [{v2['status']}]", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "V2_robustness.png", dpi=120)
    plt.close(fig)

    # V3
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    a = v3["aggregate"]
    bars = ax.bar(["SNN (γ=0)", "ACM (γ=2)"],
                  [a["sep_snn"], a["sep_acm"]],
                  color=["steelblue", "indianred"], edgecolor="black")
    for b, v in zip(bars, [a["sep_snn"], a["sep_acm"]]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005,
                f"{v:.4f}", ha="center", fontsize=11)
    ax.set_title(
        f"V3 Δsep test [{v3['status']}] — "
        f"Δsep={a['delta_sep']:+.4f}")
    ax.set_ylabel("separability = diag - off")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "V3_delta_sep_pilot.png", dpi=120)
    plt.close(fig)


def main() -> int:
    dt_cache: dict = {}
    print("[PSV] V1 pattern-specificity...", file=sys.stderr)
    v1 = run_v1(dt_cache)
    print("[PSV] V2 robustness...", file=sys.stderr)
    v2 = run_v2()
    print("[PSV] V3 delta-sep...", file=sys.stderr)
    v3 = run_v3()

    if v1["status"] == "fail":
        summary = "fail"
    elif v3["status"] == "fail":
        summary = "fail"
    elif v1["status"] == "pass" and v2["status"] == "pass" and v3["status"] == "pass":
        summary = "ready_for_b3_v3"
    else:
        summary = "needs_discussion"

    verdict = {
        "V1_pattern_specificity": v1["status"],
        "V2_robustness": v2["status"],
        "V3_delta_sep": v3["status"],
        "summary": summary,
        "recommended_b3_v3_config": {
            "cp": CP, "input_w_mean": INPUT_W_MEAN,
            "active_rate": ACTIVE_RATE, "patterns": 7,
            "noise_levels": [0.0, 0.1, 0.2, 0.3], "reps": 3,
        },
    }

    data = json.loads(JSON_PATH.read_text(encoding="utf-8")) \
        if JSON_PATH.exists() else {}
    data["PSV"] = {"V1": v1, "V2": v2, "V3": v3, "verdict": verdict}
    JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    _plots(v1, v2, v3)

    print(f"[PSV] verdict: V1={v1['status']}, V2={v2['status']}, "
          f"V3={v3['status']}, summary={summary}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
