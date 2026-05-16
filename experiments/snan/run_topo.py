"""Topographic input experiment (PATCH 16.05.2026) — финальный
архитектурный тест Этапа 8.

Топографический вход (exc 1:4 + inh 1:1) через флаг _input_topology.
Гипотеза: геометрическая локализация восстановит spatial selectivity
a_astro → положительный Δsep (чего не было ни в одном из 5 предыдущих
подтверждений с random input mask).

3 фазы со stop-чекпоинтами:
  phase0 — sanity (1 паттерн X): работает ли сеть, держится ли
           локализация при случайном рекурренте
  phase1 — spatial specificity (X/A/0): разные паттерны → разные домены
  phase2 — Δsep mini-test (pretrain + γ=0 vs γ=2)

Геометрия (ВАЖНО): domain_map в astrocyte.py линейный (arange//16),
НЕ 4×4 блок решётки 16×16 как в R.0 PATCH. expected_active_domains
считается по ФАКТИЧЕСКОМУ domain_map.

CLI: python -m experiments.snan.run_topo --phase {phase0,phase1,phase2}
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
from experiments.snan.protocol import (  # noqa: E402
    _set_gamma, _poisson_dual, _correlation,
    PretrainConfig, run_pretrain,
)

RESULTS_DIR = REPO_ROOT / "results" / "etap_8_impl"
JSON_PATH = RESULTS_DIR / "etap_8_impl.json"
W_BASE_PT = RESULTS_DIR / "B5_files" / "topo_w_base.pt"
IMPRINTS_PT = RESULTS_DIR / "B5_files" / "topo_imprints.pt"

W_MEAN = 3.0
ACTIVE_RATE = 110.0
INACTIVE_RATE = 10.0
WARMUP_RATE = 10.0
PATTERNS_V = ["X", "A", "0"]
SEED = 42
A_ACTIVE = 0.05
GEOMETRY_NOTE = (
    "domain_map в astrocyte.py линейный (arange//16): домен d покрывает "
    "exc-индексы [16d,16d+16). При topographic exc_idx=(2pi+a)*16+(2pj+b) "
    "это означает, что домен d ≈ пара строк решётки 16×16 (ei∈{2d.. }), "
    "т.е. горизонтальная полоса пикселей, НЕ 2×2 блок как в R.0 PATCH. "
    "expected_active_domains вычислен по ФАКТИЧЕСКОМУ domain_map."
)


def _make_net():
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "baseline.yaml"))
    cfg["_input_topology"] = "topographic"
    cfg["_override_input_w_mean"] = W_MEAN
    cfg["_override_input_inh_w_mean"] = W_MEAN
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def _expected_domains(net, pattern: str) -> set[int]:
    """Геометрически ожидаемые активные домены: активные пиксели X →
    связанные exc через topographic mask → домены через domain_map."""
    iv = to_input_vector(PATTERNS[pattern])  # (64,)
    active_inputs = torch.nonzero(iv > 0).flatten()
    mask = net.syn_input_exc.mask  # (64, 256)
    dm = net.astrocytes.domain_map  # (256,)
    doms = set()
    for inp in active_inputs.tolist():
        exc_idx = torch.nonzero(mask[inp] > 0).flatten()
        for e in exc_idx.tolist():
            doms.add(int(dm[e]))
    return doms


def _cue(net, dt, pattern, gamma, seed_off=1):
    """warm 2с@10 + cue 10с@active/inactive, замер [6000,10000]."""
    _set_gamma(net, gamma)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()
    dm = net.astrocytes.domain_map
    na = net.astrocytes.n_astrocytes
    npd = net.n_exc / na
    ws = int(round(2000 / dt)); cs = int(round(10000 / dt))
    pst = int(round(1000 / dt))
    w0 = int(round(6000 / dt)); w1 = int(round(10000 / dt))
    win_s = 4.0
    wp = WARMUP_RATE * dt * 1e-3
    iv = to_input_vector(PATTERNS[pattern])
    zero = torch.zeros(net.n_input)

    wr = torch.Generator(); wr.manual_seed(SEED)
    for _ in range(ws):
        net.step((torch.rand(net.n_input, generator=wr) < wp).float(),
                 learn=True)
    cr = torch.Generator(); cr.manual_seed(SEED + seed_off)
    acc = torch.zeros(net.n_exc)
    adom = torch.zeros(na); edom = torch.zeros(na)
    nw = 0; nexc = 0; ninh = 0
    ca_max = 0.0
    for s in range(cs):
        spk = _poisson_dual(iv, ACTIVE_RATE, INACTIVE_RATE, dt, cr)
        r = net.step(spk, learn=True)
        if w0 <= s < w1:
            acc += r["exc_spikes"]
            adom += net.astrocytes.a_astro.detach()
            edom.scatter_add_(0, dm, r["exc_spikes"].detach())
            nexc += int(r["exc_spikes"].sum())
            ninh += int(r["inh_spikes"].sum())
            ca_max = max(ca_max, float(net.astrocytes.ca.max()))
            nw += 1
    for _ in range(pst):
        net.step(zero, learn=True)
    recall = acc / win_s
    a_pd = (adom / nw).numpy()
    e_pd = edom.numpy() / (npd * win_s)
    n_active = int((a_pd > A_ACTIVE).sum())
    observed = set(int(i) for i in np.nonzero(a_pd > A_ACTIVE)[0])
    mean_exc = nexc / (net.n_exc * win_s)
    mean_inh = ninh / (net.n_inh * win_s)
    ad = a_pd - a_pd.mean(); ed = e_pd - e_pd.mean()
    d = float(ad.std() * ed.std())
    cae = float((ad * ed).mean() / d) if d > 1e-9 else 0.0
    return {
        "recall": recall, "a_pd": a_pd, "n_active": n_active,
        "observed_domains": sorted(observed),
        "mean_exc": mean_exc, "mean_inh": mean_inh,
        "ca_max": ca_max, "corr_astro_exc": cae,
    }


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def _load_json() -> dict:
    return json.loads(JSON_PATH.read_text(encoding="utf-8")) \
        if JSON_PATH.exists() else {}


def _save_json(d: dict) -> None:
    JSON_PATH.write_text(json.dumps(d, ensure_ascii=False, indent=2),
                         encoding="utf-8")


# ---- Phase 0: sanity ----
def phase0() -> int:
    net, cfg = _make_net()
    dt = float(cfg["simulation"]["dt"])
    exp = _expected_domains(net, "X")
    r = _cue(net, dt, "X", gamma=2.0)
    obs = set(r["observed_domains"])
    jac = _jaccard(obs, exp)
    if r["mean_exc"] < 10:
        status = "fail_too_silent"
    elif r["mean_exc"] > 25 or r["n_active"] > 10:
        status = "fail_avalanche"
    elif jac <= 0.5:
        status = "fail_no_spatial_match"
    elif 2 <= r["n_active"] <= 10:
        status = "pass"
    else:
        status = "fail_other"
    block = {
        "pattern": "X",
        "mean_exc": round(r["mean_exc"], 3),
        "mean_inh": round(r["mean_inh"], 3),
        "n_active": r["n_active"],
        "a_astro_per_domain": [round(float(x), 5) for x in r["a_pd"]],
        "ca_max": round(r["ca_max"], 5),
        "corr_astro_exc": round(r["corr_astro_exc"], 4),
        "expected_active_domains": sorted(exp),
        "observed_active_domains": sorted(obs),
        "jaccard_obs_exp": round(jac, 4),
        "geometry_note": GEOMETRY_NOTE,
        "status": status,
    }
    d = _load_json()
    d.setdefault("topo", {})["phase0_sanity"] = block
    _save_json(d)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    grid = 4
    m = r["a_pd"].reshape(grid, grid)
    im = axes[0].imshow(m, cmap="hot", vmin=0, vmax=max(0.05, m.max()))
    axes[0].set_title(f"a_astro 4x4 (n_act={r['n_active']})")
    for i in range(grid):
        for j in range(grid):
            axes[0].text(j, i, f"{m[i,j]:.2f}", ha="center", va="center",
                         fontsize=8,
                         color="white" if m[i,j] < m.max()/2 else "black")
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    exp_grid = np.zeros(16)
    for dd in exp:
        exp_grid[dd] = 1.0
    axes[1].imshow(exp_grid.reshape(grid, grid), cmap="Greens",
                   vmin=0, vmax=1)
    axes[1].set_title(f"expected domains (jac={jac:.2f})")
    axes[2].imshow(PATTERNS["X"], cmap="Greys", vmin=0, vmax=1)
    axes[2].set_title("X pattern 8x8")
    fig.suptitle(f"topo phase0 sanity — status={status}", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "topo_phase0.png", dpi=120)
    plt.close(fig)
    print(f"[topo/p0] mean_exc={r['mean_exc']:.1f} n_act={r['n_active']} "
          f"jac={jac:.3f} status={status}", file=sys.stderr)
    return 0


# ---- Phase 1: spatial specificity ----
def phase1() -> int:
    net0, cfg = _make_net()
    dt = float(cfg["simulation"]["dt"])
    per = {}
    a_vecs = {}
    obs_sets = {}
    for p in PATTERNS_V:
        net, _ = _make_net()
        exp = _expected_domains(net, p)
        r = _cue(net, dt, p, gamma=2.0)
        obs = set(r["observed_domains"])
        per[p] = {
            "n_active": r["n_active"],
            "mean_exc": round(r["mean_exc"], 3),
            "a_astro_per_domain": [round(float(x), 5) for x in r["a_pd"]],
            "expected_active_domains": sorted(exp),
            "observed_active_domains": sorted(obs),
            "jaccard_obs_exp": round(_jaccard(obs, exp), 4),
        }
        a_vecs[p] = r["a_pd"]
        obs_sets[p] = obs
        print(f"[topo/p1] {p}: n_act={r['n_active']} "
              f"jac_exp={per[p]['jaccard_obs_exp']:.3f}", file=sys.stderr)

    def _pear(a, b):
        a = a - a.mean(); b = b - b.mean()
        d = float(a.std() * b.std())
        return float((a * b).mean() / d) if d > 1e-9 else 0.0

    jXA = _jaccard(obs_sets["X"], obs_sets["A"])
    jX0 = _jaccard(obs_sets["X"], obs_sets["0"])
    jA0 = _jaccard(obs_sets["A"], obs_sets["0"])
    pXA = _pear(a_vecs["X"], a_vecs["A"])
    pX0 = _pear(a_vecs["X"], a_vecs["0"])
    pA0 = _pear(a_vecs["A"], a_vecs["0"])
    agg = {
        "jaccard_XA": round(jXA, 4), "jaccard_X0": round(jX0, 4),
        "jaccard_A0": round(jA0, 4),
        "jaccard_mean": round(float(np.mean([jXA, jX0, jA0])), 4),
        "pearson_XA": round(pXA, 4), "pearson_X0": round(pX0, 4),
        "pearson_A0": round(pA0, 4),
        "pearson_mean": round(float(np.mean([pXA, pX0, pA0])), 4),
    }
    all_geom = all(per[p]["jaccard_obs_exp"] > 0.5 for p in PATTERNS_V)
    all_alive = all(2 <= per[p]["n_active"] <= 12 for p in PATTERNS_V)
    distinct = agg["jaccard_mean"] < 0.7
    status = ("pass" if (all_geom and all_alive and distinct)
              else "fail")
    block = {"per_pattern": per, "aggregate": agg,
             "all_geometry_predicts": all_geom,
             "all_patterns_alive": all_alive,
             "patterns_distinct": distinct,
             "geometry_note": GEOMETRY_NOTE, "status": status}
    d = _load_json()
    d.setdefault("topo", {})["phase1_spatial"] = block
    _save_json(d)

    fig, axes = plt.subplots(3, 2, figsize=(11, 13))
    grid = 4
    for ri, p in enumerate(PATTERNS_V):
        m = np.array(per[p]["a_astro_per_domain"]).reshape(grid, grid)
        im = axes[ri][0].imshow(m, cmap="hot", vmin=0,
                                vmax=max(0.05, m.max()))
        axes[ri][0].set_title(f"{p} a_astro (n_act={per[p]['n_active']})")
        plt.colorbar(im, ax=axes[ri][0], fraction=0.046)
        eg = np.zeros(16)
        for dd in per[p]["expected_active_domains"]:
            eg[dd] = 1.0
        axes[ri][1].imshow(eg.reshape(grid, grid), cmap="Greens",
                           vmin=0, vmax=1)
        axes[ri][1].set_title(
            f"{p} expected (jac={per[p]['jaccard_obs_exp']:.2f})")
    fig.suptitle(f"topo phase1 spatial — status={status}, "
                 f"jac_mean={agg['jaccard_mean']:.3f}", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "topo_phase1.png", dpi=120)
    plt.close(fig)
    print(f"[topo/p1] status={status} jac_mean={agg['jaccard_mean']:.3f} "
          f"pear_mean={agg['pearson_mean']:.3f}", file=sys.stderr)
    return 0


# ---- Phase 2: Δsep ----
def phase2() -> int:
    net, cfg = _make_net()
    dt = float(cfg["simulation"]["dt"])
    pre = {}
    for p in PATTERNS_V:
        n2, _ = _make_net()
        r = _cue(n2, dt, p, gamma=2.0)
        pre[p] = {"n_active": r["n_active"]}
        print(f"[topo/p2 pre] {p}: n_act={r['n_active']}", file=sys.stderr)

    pc = PretrainConfig(
        pattern_names=PATTERNS_V, presentations_per_pattern=150,
        presentation_duration_ms=200, inter_pattern_pause_ms=50,
        active_rate_hz=ACTIVE_RATE, inactive_rate_hz=INACTIVE_RATE,
        gamma=0.0, stdp_enabled=True, seed=SEED,
        imprint_window_ms=(50, 200),
    )
    t0 = time.perf_counter()
    pr = run_pretrain(net, pc, dt=dt)
    pwall = time.perf_counter() - t0
    (RESULTS_DIR / "B5_files").mkdir(parents=True, exist_ok=True)
    torch.save(pr["w_base_after"], W_BASE_PT)
    torch.save(pr["imprints"], IMPRINTS_PT)
    w_after = pr["w_base_after"]; imprints = pr["imprints"]
    ps = pr["pretrain_summary"]
    print(f"[topo/p2] pretrain Δw={ps['delta_w_mean']:+.5f} {pwall:.0f}s",
          file=sys.stderr)

    post = {}
    for p in PATTERNS_V:
        n3, _ = _make_net()
        n3.syn_exc_exc.w_base.copy_(w_after)
        n3.syn_exc_exc.w_eff.copy_(w_after)
        r = _cue(n3, dt, p, gamma=2.0)
        post[p] = {"n_active": r["n_active"]}
        print(f"[topo/p2 post] {p}: n_act={r['n_active']} "
              f"(pre={pre[p]['n_active']})", file=sys.stderr)

    dst = {"acm_snn": {}, "snn_baseline": {}}
    for gamma, key in ((2.0, "acm_snn"), (0.0, "snn_baseline")):
        for p in PATTERNS_V:
            dst[key][p] = []
            for rep in range(2):
                nr, _ = _make_net()
                nr.syn_exc_exc.w_base.copy_(w_after)
                nr.syn_exc_exc.w_eff.copy_(w_after)
                r = _cue(nr, dt, p, gamma=gamma, seed_off=1 + rep)
                ct = _correlation(r["recall"], imprints[p])
                co = {o: _correlation(r["recall"], imprints[o])
                      for o in PATTERNS_V if o != p}
                dst[key][p].append({
                    "rep": rep, "corr_target": round(ct, 4),
                    "corr_others": {k: round(v, 4) for k, v in co.items()},
                    "n_active": r["n_active"],
                })
                print(f"[topo/p2 dsep] g={gamma} {p} r{rep}: ct={ct:.3f}",
                      file=sys.stderr)

    def _sep(blk):
        diag = [x["corr_target"] for p in PATTERNS_V for x in blk[p]]
        off = [v for p in PATTERNS_V for x in blk[p]
               for v in x["corr_others"].values()]
        return float(np.mean(diag)) - float(np.mean(off))

    def _sepp(blk, p):
        diag = [x["corr_target"] for x in blk[p]]
        off = [v for x in blk[p] for v in x["corr_others"].values()]
        return float(np.mean(diag)) - float(np.mean(off))

    sa = _sep(dst["acm_snn"]); ss = _sep(dst["snn_baseline"])
    dsep = sa - ss
    dpp = {p: round(_sepp(dst["acm_snn"], p) - _sepp(dst["snn_baseline"], p), 4)
           for p in PATTERNS_V}
    if dsep >= 0.05:
        result, summ = "positive", "topographic_rescues_consequence_1"
    elif dsep <= -0.02:
        result, summ = "inverted", "topographic_inverted_too"
    else:
        result, summ = "neutral", "topographic_neutral"

    block = {
        "pretrain": {
            "delta_w_mean": ps["delta_w_mean"],
            "mean_exc_during_pretrain": ps["mean_exc_rate_during_pretrain_hz"],
            "wall_time_sec": round(pwall, 1),
        },
        "post_pretrain_drift": {
            **{f"{p}_pre": pre[p]["n_active"] for p in PATTERNS_V},
            **{f"{p}_post": post[p]["n_active"] for p in PATTERNS_V},
        },
        "delta_sep_test": {
            "sep_acm": round(sa, 4), "sep_snn": round(ss, 4),
            "delta_sep": round(dsep, 4),
            "delta_sep_per_pattern": dpp,
            "raw": dst,
        },
        "verdict": {
            "result": result, "delta_sep_agg": round(dsep, 4),
            "delta_sep_per_pattern": dpp,
            "summary": summ,
        },
    }
    d = _load_json()
    d.setdefault("topo", {})["phase2"] = block
    _save_json(d)

    # plots
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    x = np.arange(len(PATTERNS_V)); wd = 0.35
    ax.bar(x - wd/2, [pre[p]["n_active"] for p in PATTERNS_V], wd,
           label="pre", color="steelblue", edgecolor="black")
    ax.bar(x + wd/2, [post[p]["n_active"] for p in PATTERNS_V], wd,
           label="post", color="indianred", edgecolor="black")
    ax.axhspan(3, 7, color="gold", alpha=0.2, label="sweet[3,7]")
    ax.set_xticks(x); ax.set_xticklabels(PATTERNS_V)
    ax.set_ylabel("n_active"); ax.legend()
    ax.set_title("topo phase2 drift pre/post pretrain")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "topo_phase2_drift.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    cats = PATTERNS_V + ["AGG"]
    sav = [_sepp(dst["acm_snn"], p) for p in PATTERNS_V] + [sa]
    ssv = [_sepp(dst["snn_baseline"], p) for p in PATTERNS_V] + [ss]
    x = np.arange(len(cats))
    ax.bar(x - wd/2, ssv, wd, label="SNN γ=0", color="steelblue",
           edgecolor="black")
    ax.bar(x + wd/2, sav, wd, label="ACM γ=2", color="indianred",
           edgecolor="black")
    for i, (a, b) in enumerate(zip(ssv, sav)):
        ax.text(i, max(a, b)+0.01, f"Δ={b-a:+.3f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("separability"); ax.legend()
    ax.set_title(f"topo phase2 Δsep — {result} (agg={dsep:+.4f})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "topo_phase2_delta_sep.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, p in zip(axes, PATTERNS_V):
        nl, _ = _make_net()
        nl.syn_exc_exc.w_base.copy_(w_after)
        nl.syn_exc_exc.w_eff.copy_(w_after)
        rl = _cue(nl, dt, p, gamma=2.0)
        m = rl["a_pd"].reshape(4, 4)
        im = ax.imshow(m, cmap="hot", vmin=0, vmax=max(0.05, m.max()))
        ax.set_title(f"{p} n_act={rl['n_active']}")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("topo phase2 a_astro layout (post-pretrain γ=2)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "topo_phase2_layout.png", dpi=120)
    plt.close(fig)

    print(f"[topo/p2] DONE result={result} Δsep={dsep:+.4f} "
          f"per={dpp}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["phase0", "phase1", "phase2"],
                   required=True)
    a = p.parse_args(argv)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if a.phase == "phase0":
        return phase0()
    if a.phase == "phase1":
        return phase1()
    return phase2()


if __name__ == "__main__":
    raise SystemExit(main())
