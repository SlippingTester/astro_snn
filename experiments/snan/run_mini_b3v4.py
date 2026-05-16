"""Mini-B.3 v4 — финальная проверка лучшей sweet-точки (PATCH 16.05.2026).

Лучшая точка bistability sweep по corr_astro_exc:
  w=3.8, cp=0.25, active_rate=110 (n_active=7, exc=18.0, corr=0.899).

PSV V3 тестировал ХУДШУЮ точку (w=3.0/cp=0.30/r=150) → Δsep=−0.038
(инверсия, n_active 5→12 после pretrain). Проверяем: даёт ли ЛУЧШАЯ
точка положительный Δsep после полноценного pretrain+testing.

4 фазы: pre-pretrain → pretrain → post-pretrain drift → Δsep test.
~1.5-2ч wall. Закрывает Этап 8 независимо от знака результата.

CLI: python -m experiments.snan.run_mini_b3v4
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
from experiments.snan.protocol import (  # noqa: E402
    _set_gamma, _poisson_dual, _correlation,
    PretrainConfig, run_pretrain,
)

RESULTS_DIR = REPO_ROOT / "results" / "etap_8_impl"
JSON_PATH = RESULTS_DIR / "etap_8_impl.json"
W_BASE_PT = RESULTS_DIR / "B5_files" / "v4_w_base.pt"
IMPRINTS_PT = RESULTS_DIR / "B5_files" / "v4_imprints.pt"

W_MEAN = 3.8
CP = 0.25
ACTIVE_RATE = 110.0
INACTIVE_RATE = 10.0
WARMUP_RATE = 10.0
PATTERNS_V = ["X", "A", "0"]
SEED = 42
A_ACTIVE = 0.05
SWEET_LO, SWEET_HI = 3, 7


def _make_net():
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "baseline.yaml"))
    cfg["_override_input_conn_prob"] = CP
    cfg["_override_input_w_mean"] = W_MEAN
    cfg["_override_input_inh_w_mean"] = W_MEAN
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def _cue(net, dt, pattern, gamma, seed_off=1):
    """warm 2с + cue 10с, замер [6000,10000]. Возвращает recall,
    a_astro_per_domain, n_active, mean_exc, corr_astro_exc."""
    _set_gamma(net, gamma)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()
    dm = net.astrocytes.domain_map
    na = net.astrocytes.n_astrocytes
    npd = net.n_exc / na
    ws = int(round(2000 / dt))
    cs = int(round(10000 / dt))
    pst = int(round(1000 / dt))
    w0 = int(round(6000 / dt)); w1 = int(round(10000 / dt))
    win_s = 4.0
    wp = WARMUP_RATE * dt * 1e-3
    iv = to_input_vector(PATTERNS[pattern])
    zero = torch.zeros(net.n_input)

    wr = torch.Generator(); wr.manual_seed(SEED)
    for _ in range(ws):
        net.step((torch.rand(net.n_input, generator=wr) < wp).float(), learn=True)
    cr = torch.Generator(); cr.manual_seed(SEED + seed_off)
    acc = torch.zeros(net.n_exc)
    adom = torch.zeros(na); edom = torch.zeros(na)
    nw = 0; nexc = 0
    for s in range(cs):
        spk = _poisson_dual(iv, ACTIVE_RATE, INACTIVE_RATE, dt, cr)
        r = net.step(spk, learn=True)
        if w0 <= s < w1:
            acc += r["exc_spikes"]
            adom += net.astrocytes.a_astro.detach()
            edom.scatter_add_(0, dm, r["exc_spikes"].detach())
            nexc += int(r["exc_spikes"].sum()); nw += 1
    for _ in range(pst):
        net.step(zero, learn=True)
    recall = acc / win_s
    a_pd = (adom / nw).numpy()
    e_pd = edom.numpy() / (npd * win_s)
    n_active = int((a_pd > A_ACTIVE).sum())
    mean_exc = nexc / (net.n_exc * win_s)
    ad = a_pd - a_pd.mean(); ed = e_pd - e_pd.mean()
    d = float(ad.std() * ed.std())
    cae = float((ad * ed).mean() / d) if d > 1e-9 else 0.0
    return {"recall": recall, "a_pd": a_pd, "n_active": n_active,
            "mean_exc": mean_exc, "corr_astro_exc": cae}


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "B5_files").mkdir(parents=True, exist_ok=True)
    data = json.loads(JSON_PATH.read_text(encoding="utf-8")) \
        if JSON_PATH.exists() else {}

    # ---- Фаза 1: pre-pretrain ----
    print("[v4] Phase 1: pre-pretrain diagnostic...", file=sys.stderr)
    pre = {}
    for p in PATTERNS_V:
        net, cfg = _make_net()
        dt = float(cfg["simulation"]["dt"])
        r = _cue(net, dt, p, gamma=2.0)
        pre[p] = {
            "n_active": r["n_active"],
            "mean_exc": round(r["mean_exc"], 3),
            "corr_astro_exc": round(r["corr_astro_exc"], 4),
            "a_astro_per_domain": [round(float(x), 5) for x in r["a_pd"]],
        }
        print(f"[v4/pre] {p}: n_active={r['n_active']}, "
              f"exc={r['mean_exc']:.1f}, corr={r['corr_astro_exc']:.3f}",
              file=sys.stderr)

    # ---- Фаза 2: pretrain ----
    print("[v4] Phase 2: pretrain on sweet point...", file=sys.stderr)
    net, cfg = _make_net()
    dt = float(cfg["simulation"]["dt"])
    pc = PretrainConfig(
        pattern_names=PATTERNS_V, presentations_per_pattern=150,
        presentation_duration_ms=200, inter_pattern_pause_ms=50,
        active_rate_hz=ACTIVE_RATE, inactive_rate_hz=INACTIVE_RATE,
        gamma=0.0, stdp_enabled=True, seed=SEED,
        imprint_window_ms=(50, 200),
    )
    t0 = time.perf_counter()
    pr = run_pretrain(net, pc, dt=dt)
    pre_wall = time.perf_counter() - t0
    torch.save(pr["w_base_after"], W_BASE_PT)
    torch.save({k: v for k, v in pr["imprints"].items()}, IMPRINTS_PT)
    ps = pr["pretrain_summary"]
    pretrain_block = {
        "delta_w_mean": ps["delta_w_mean"],
        "delta_w_std": ps["delta_w_std"],
        "w_base_mean_before": ps["w_base_mean_before"],
        "w_base_mean_after": ps["w_base_mean_after"],
        "fraction_high_after": ps["fraction_high_after"],
        "mean_exc_during_pretrain": ps["mean_exc_rate_during_pretrain_hz"],
        "wall_time_sec": round(pre_wall, 1),
        "imprint_stats": ps["imprint_summary"],
    }
    print(f"[v4/pretrain] Δw={ps['delta_w_mean']:+.5f}, "
          f"exc={ps['mean_exc_rate_during_pretrain_hz']:.1f}, "
          f"{pre_wall:.0f}s", file=sys.stderr)

    w_after = pr["w_base_after"]
    imprints = pr["imprints"]

    # ---- Фаза 3: post-pretrain ----
    print("[v4] Phase 3: post-pretrain diagnostic...", file=sys.stderr)
    post = {}
    for p in PATTERNS_V:
        net2, cfg2 = _make_net()
        net2.syn_exc_exc.w_base.copy_(w_after)
        net2.syn_exc_exc.w_eff.copy_(w_after)
        r = _cue(net2, dt, p, gamma=2.0)
        post[p] = {
            "n_active": r["n_active"],
            "mean_exc": round(r["mean_exc"], 3),
            "corr_astro_exc": round(r["corr_astro_exc"], 4),
        }
        print(f"[v4/post] {p}: n_active={r['n_active']} "
              f"(pre={pre[p]['n_active']}), exc={r['mean_exc']:.1f}",
              file=sys.stderr)
    stayed = all(SWEET_LO <= post[p]["n_active"] <= SWEET_HI
                 for p in PATTERNS_V)
    post["drift_analysis"] = {
        **{f"{p}_n_active_pre": pre[p]["n_active"] for p in PATTERNS_V},
        **{f"{p}_n_active_post": post[p]["n_active"] for p in PATTERNS_V},
        "point_stayed_in_sweet": bool(stayed),
    }

    # ---- Фаза 4: Δsep test ----
    print("[v4] Phase 4: delta_sep test...", file=sys.stderr)
    dst = {"acm_snn": {}, "snn_baseline": {}}
    for gamma, key in ((2.0, "acm_snn"), (0.0, "snn_baseline")):
        for p in PATTERNS_V:
            dst[key][p] = []
            for rep in range(2):
                netr, cfgr = _make_net()
                netr.syn_exc_exc.w_base.copy_(w_after)
                netr.syn_exc_exc.w_eff.copy_(w_after)
                r = _cue(netr, dt, p, gamma=gamma, seed_off=1 + rep)
                ct = _correlation(r["recall"], imprints[p])
                co = {o: _correlation(r["recall"], imprints[o])
                      for o in PATTERNS_V if o != p}
                dst[key][p].append({
                    "rep": rep,
                    "corr_target": round(ct, 4),
                    "corr_others": {k: round(v, 4) for k, v in co.items()},
                    "n_active": r["n_active"],
                    "a_astro_mean": round(float(r["a_pd"].mean()), 5),
                })
                print(f"[v4/dsep] g={gamma} {p} r{rep}: "
                      f"ct={ct:.3f} n_act={r['n_active']}", file=sys.stderr)

    def _sep(blk):
        diag = [x["corr_target"] for p in PATTERNS_V for x in blk[p]]
        off = [v for p in PATTERNS_V for x in blk[p]
               for v in x["corr_others"].values()]
        return float(np.mean(diag)) - float(np.mean(off))

    def _sep_pat(blk, p):
        diag = [x["corr_target"] for x in blk[p]]
        off = [v for x in blk[p] for v in x["corr_others"].values()]
        return float(np.mean(diag)) - float(np.mean(off))

    sep_acm = _sep(dst["acm_snn"])
    sep_snn = _sep(dst["snn_baseline"])
    dsep = sep_acm - sep_snn
    dsep_pat = {p: round(_sep_pat(dst["acm_snn"], p)
                         - _sep_pat(dst["snn_baseline"], p), 4)
                for p in PATTERNS_V}
    dst["aggregate"] = {
        "sep_acm": round(sep_acm, 4),
        "sep_snn": round(sep_snn, 4),
        "delta_sep": round(dsep, 4),
        "sep_acm_per_pattern": {p: round(_sep_pat(dst["acm_snn"], p), 4)
                                for p in PATTERNS_V},
        "sep_snn_per_pattern": {p: round(_sep_pat(dst["snn_baseline"], p), 4)
                                for p in PATTERNS_V},
        "delta_sep_per_pattern": dsep_pat,
    }

    if dsep >= 0.05:
        result, summary = "positive", "consequence_1_confirmed_at_optimal_point"
    elif dsep <= -0.02:
        result, summary = "inverted", "consequence_1_inverted_even_at_optimum"
    else:
        result, summary = "neutral", "neutral_no_effect"

    verdict = {
        "best_point": {"w": W_MEAN, "cp": CP, "rate": ACTIVE_RATE},
        "point_stayed_in_sweet_after_pretrain": bool(stayed),
        "delta_sep": round(dsep, 4),
        "delta_sep_per_pattern": dsep_pat,
        "result": result,
        "summary": summary,
    }

    data["mini_b3v4"] = {
        "config": {"w": W_MEAN, "cp": CP, "rate": ACTIVE_RATE,
                   "patterns": PATTERNS_V, "reps": 2},
        "pre_pretrain": pre,
        "pretrain": pretrain_block,
        "post_pretrain": post,
        "delta_sep_test": dst,
        "verdict": verdict,
    }
    JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    # ---- Plots ----
    # 1. drift
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    x = np.arange(len(PATTERNS_V)); wd = 0.35
    pre_n = [pre[p]["n_active"] for p in PATTERNS_V]
    post_n = [post[p]["n_active"] for p in PATTERNS_V]
    ax.bar(x - wd / 2, pre_n, wd, label="pre-pretrain",
           color="steelblue", edgecolor="black")
    ax.bar(x + wd / 2, post_n, wd, label="post-pretrain",
           color="indianred", edgecolor="black")
    ax.axhspan(SWEET_LO, SWEET_HI, color="gold", alpha=0.2,
               label="sweet [3,7]")
    ax.set_xticks(x); ax.set_xticklabels(PATTERNS_V)
    ax.set_ylabel("n_active domains")
    ax.set_title(f"v4 drift — stayed_in_sweet={stayed}")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mini_b3v4_drift.png", dpi=120)
    plt.close(fig)

    # 2. delta_sep
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    cats = PATTERNS_V + ["AGG"]
    sa = [dst["aggregate"]["sep_acm_per_pattern"][p] for p in PATTERNS_V] + [sep_acm]
    ss = [dst["aggregate"]["sep_snn_per_pattern"][p] for p in PATTERNS_V] + [sep_snn]
    x = np.arange(len(cats)); wd = 0.35
    ax.bar(x - wd / 2, ss, wd, label="SNN (γ=0)", color="steelblue",
           edgecolor="black")
    ax.bar(x + wd / 2, sa, wd, label="ACM (γ=2)", color="indianred",
           edgecolor="black")
    for i, (a, b) in enumerate(zip(ss, sa)):
        ax.text(i, max(a, b) + 0.01, f"Δ={b-a:+.3f}", ha="center",
                fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("separability"); ax.legend()
    ax.set_title(f"v4 Δsep test — result={result}, "
                 f"Δsep_agg={dsep:+.4f}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mini_b3v4_delta_sep.png", dpi=120)
    plt.close(fig)

    # 3. a_astro layout (post-pretrain ACM, из delta_sep rep0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, p in zip(axes, PATTERNS_V):
        netl, cfgl = _make_net()
        netl.syn_exc_exc.w_base.copy_(w_after)
        netl.syn_exc_exc.w_eff.copy_(w_after)
        rl = _cue(netl, dt, p, gamma=2.0)
        m = rl["a_pd"].reshape(4, 4)
        im = ax.imshow(m, cmap="hot", vmin=0, vmax=max(0.05, m.max()))
        ax.set_title(f"{p} n_act={rl['n_active']}")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{m[i,j]:.2f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if m[i, j] < m.max()/2 else "black")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("v4 a_astro spatial (post-pretrain, γ=2)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mini_b3v4_a_astro_layout.png", dpi=120)
    plt.close(fig)

    print(f"[v4] DONE — stayed_in_sweet={stayed}, Δsep={dsep:+.4f}, "
          f"per_pattern={dsep_pat}, result={result}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
