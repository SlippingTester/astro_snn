"""Direct Poisson injection experiment (PATCH_direct_poisson.md).

УСЛОВНЫЙ финальный архитектурный тест Этапа 8 — запущен, т.к.
sweet-ranking не нашёл точку для 5-7 паттернов (best=4/10).

Вход подаётся ПРЯМО в мембрану (direct_poisson flag), input-синапсы
не используются. Topographic 1:4 exc + 1:1 inh. Цель — убрать
«1 синапс структурно недостаточен» (topographic phase0 fail).

Фазы:
  phase0a — калибровка amp a ∈ {4,6,8,10,12} (mean_exc→17.5)
  phase0b — sanity+локализация на a* (jaccard obs/exp)
  phase1  — spatial specificity X/A/0
  phase2  — Δsep mini-test (pretrain + γ=0 vs γ=2) + verdict

Геометрия: domain_map линейный (arange//16), expected по факт.
domain_map. amp передаётся через --amp (для 0b/1/2 = a* из 0a).

CLI:
  python -m experiments.snan.run_directpoi --phase phase0a
  python -m experiments.snan.run_directpoi --phase phase0b --amp <a*>
  python -m experiments.snan.run_directpoi --phase phase1  --amp <a*>
  python -m experiments.snan.run_directpoi --phase phase2  --amp <a*>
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
W_BASE_PT = RESULTS_DIR / "B5_files" / "directpoi_w_base.pt"
IMPRINTS_PT = RESULTS_DIR / "B5_files" / "directpoi_imprints.pt"

RATE = 110.0
INACTIVE_RATE = 10.0
WARMUP_RATE = 10.0
PATTERNS_V = ["X", "A", "0"]
SEED = 42
A_ACTIVE = 0.05
SWEET_LO, SWEET_HI = 3, 7
GEOMETRY_NOTE = ("domain_map линейный arange//16 (НЕ 4×4 блок R.0); "
                 "expected_active_domains по фактическому domain_map.")


# PATCH block2d: domain_layout прокидывается через модульную глобаль
# (устанавливается в main из --domain-layout). default linear =
# прежнее поведение direct injection.
DOMAIN_LAYOUT = "linear"


def _make_net(amp: float):
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "baseline.yaml"))
    cfg["_input_mode"] = "direct_poisson"
    cfg["_direct_poisson_amp"] = float(amp)
    cfg["_domain_layout"] = DOMAIN_LAYOUT
    torch.manual_seed(SEED)
    return ACMSNNNetwork(config=cfg)


def _expected_domains(net, pattern: str) -> set[int]:
    iv = to_input_vector(PATTERNS[pattern])
    active_inputs = torch.nonzero(iv > 0).flatten()
    mask = net._dp_mask_exc  # (64,256) 1:4
    dm = net.astrocytes.domain_map
    doms = set()
    for inp in active_inputs.tolist():
        for e in torch.nonzero(mask[inp] > 0).flatten().tolist():
            doms.add(int(dm[e]))
    return doms


def _cue(net, pattern, gamma, amp, seed_off=1):
    """warm 2с@10 + cue 10с@RATE/10 (direct injection), замер
    [6000,10000]. Вход = Poisson-события на пиксели (как обычно),
    но сеть в direct_poisson режиме инъектирует их в мембрану."""
    dt = 0.1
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
    iv = to_input_vector(PATTERNS[pattern])
    zero = torch.zeros(net.n_input)

    wr = torch.Generator(); wr.manual_seed(SEED)
    full = torch.ones(net.n_input)
    for _ in range(ws):
        # warm-up: все пиксели Poisson 10 Гц (нейтральный фон)
        net.step(_poisson_dual(full, WARMUP_RATE, WARMUP_RATE, dt, wr),
                 learn=True)
    cr = torch.Generator(); cr.manual_seed(SEED + seed_off)
    acc = torch.zeros(net.n_exc)
    adom = torch.zeros(na); edom = torch.zeros(na)
    nw = 0; nexc = 0; ninh = 0
    ca_max = 0.0
    for s in range(cs):
        spk = _poisson_dual(iv, RATE, INACTIVE_RATE, dt, cr)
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
    obs = set(int(i) for i in np.nonzero(a_pd > A_ACTIVE)[0])
    mean_exc = nexc / (net.n_exc * win_s)
    mean_inh = ninh / (net.n_inh * win_s)
    ad = a_pd - a_pd.mean(); ed = e_pd - e_pd.mean()
    d = float(ad.std() * ed.std())
    cae = float((ad * ed).mean() / d) if d > 1e-9 else 0.0
    return {"recall": recall, "a_pd": a_pd, "n_active": n_active,
            "observed": sorted(obs), "mean_exc": mean_exc,
            "mean_inh": mean_inh, "ca_max": ca_max, "corr_astro_exc": cae}


def _jac(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def _load() -> dict:
    return json.loads(JSON_PATH.read_text(encoding="utf-8")) \
        if JSON_PATH.exists() else {}


def _save(d: dict) -> None:
    JSON_PATH.write_text(json.dumps(d, ensure_ascii=False, indent=2),
                         encoding="utf-8")


def phase0a() -> int:
    amps = [4, 6, 8, 10, 12]
    res = {}
    for a in amps:
        net = _make_net(a)
        r = _cue(net, "X", gamma=2.0, amp=a)
        res[f"a_{a}"] = {
            "amp": a, "mean_exc": round(r["mean_exc"], 3),
            "mean_inh": round(r["mean_inh"], 3),
            "n_active": r["n_active"], "ca_max": round(r["ca_max"], 5),
            "a_astro_mean": round(float(r["a_pd"].mean()), 5),
        }
        print(f"[dp/0a] a={a}: exc={r['mean_exc']:.1f} n_act={r['n_active']} "
              f"ca_max={r['ca_max']:.3f}", file=sys.stderr)
    # выбор a*: mean_exc ближе к 17.5, при mean_exc ∈ [12,25]
    cand = [(abs(v["mean_exc"] - 17.5), v["amp"]) for v in res.values()
            if 12 <= v["mean_exc"] <= 25]
    a_star = min(cand)[1] if cand else None
    block = {"sweep": res, "chosen_amp": a_star,
             "in_range_found": a_star is not None,
             "geometry_note": GEOMETRY_NOTE}
    d = _load(); d.setdefault("directpoi", {})["phase0a_calib"] = block
    _save(d)
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    A = [v["amp"] for v in res.values()]
    ax.plot(A, [v["mean_exc"] for v in res.values()], "o-",
            label="mean_exc", color="indianred")
    ax.plot(A, [v["n_active"] for v in res.values()], "s-",
            label="n_active", color="steelblue")
    ax.axhspan(12, 25, color="gold", alpha=0.2, label="exc target [12,25]")
    ax.axhline(17.5, color="green", ls=":", label="target 17.5")
    ax.set_xlabel("amp a, мВ"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title(f"dp phase0a calibration — a*={a_star}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "directpoi_phase0a.png", dpi=120)
    plt.close(fig)
    print(f"[dp/0a] chosen a*={a_star}", file=sys.stderr)
    return 0


def phase0b(amp: float) -> int:
    net = _make_net(amp)
    exp = _expected_domains(net, "X")
    r = _cue(net, "X", gamma=2.0, amp=amp)
    obs = set(r["observed"])
    jac = _jac(obs, exp)
    if r["mean_exc"] < 12:
        st = "fail_too_silent"
    elif r["mean_exc"] > 25 or r["n_active"] > 10:
        st = "fail_avalanche"
    elif jac <= 0.5:
        st = "fail_no_spatial_match"
    elif 2 <= r["n_active"] <= 10:
        st = "pass"
    else:
        st = "fail_other"
    block = {
        "amp": amp, "mean_exc": round(r["mean_exc"], 3),
        "mean_inh": round(r["mean_inh"], 3), "n_active": r["n_active"],
        "a_astro_per_domain": [round(float(x), 5) for x in r["a_pd"]],
        "ca_max": round(r["ca_max"], 5),
        "corr_astro_exc": round(r["corr_astro_exc"], 4),
        "expected_active_domains": sorted(exp),
        "observed_active_domains": sorted(obs),
        "jaccard_obs_exp": round(jac, 4),
        "geometry_note": GEOMETRY_NOTE, "status": st,
    }
    k = "phase0b_sanity" + ("_block2d" if DOMAIN_LAYOUT=="block2d" else "")
    d = _load(); d.setdefault("directpoi", {})[k] = block
    _save(d)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    m = r["a_pd"].reshape(4, 4)
    im = axes[0].imshow(m, cmap="hot", vmin=0, vmax=max(0.05, m.max()))
    axes[0].set_title(f"a_astro (n_act={r['n_active']})")
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    eg = np.zeros(16)
    for dd in exp:
        eg[dd] = 1
    axes[1].imshow(eg.reshape(4, 4), cmap="Greens", vmin=0, vmax=1)
    axes[1].set_title(f"expected (jac={jac:.2f})")
    axes[2].imshow(PATTERNS["X"], cmap="Greys", vmin=0, vmax=1)
    axes[2].set_title("X 8x8")
    fig.suptitle(f"dp phase0b — status={st}", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "directpoi_phase0b.png", dpi=120)
    plt.close(fig)
    print(f"[dp/0b] exc={r['mean_exc']:.1f} n_act={r['n_active']} "
          f"jac={jac:.3f} status={st}", file=sys.stderr)
    return 0


def phase1(amp: float) -> int:
    per = {}
    a_vecs = {}
    obs_sets = {}
    for p in PATTERNS_V:
        net = _make_net(amp)
        exp = _expected_domains(net, p)
        r = _cue(net, p, gamma=2.0, amp=amp)
        obs = set(r["observed"])
        per[p] = {
            "n_active": r["n_active"],
            "a_astro_per_domain": [round(float(x), 5) for x in r["a_pd"]],
            "expected_active_domains": sorted(exp),
            "observed_active_domains": sorted(obs),
            "jaccard_obs_exp": round(_jac(obs, exp), 4),
        }
        a_vecs[p] = r["a_pd"]; obs_sets[p] = obs
        print(f"[dp/p1] {p}: n_act={r['n_active']} "
              f"jac={per[p]['jaccard_obs_exp']:.3f}", file=sys.stderr)

    def _pear(a, b):
        a = a - a.mean(); b = b - b.mean()
        dd = float(a.std() * b.std())
        return float((a * b).mean() / dd) if dd > 1e-9 else 0.0

    jXA = _jac(obs_sets["X"], obs_sets["A"])
    jX0 = _jac(obs_sets["X"], obs_sets["0"])
    jA0 = _jac(obs_sets["A"], obs_sets["0"])
    agg = {
        "jaccard_XA": round(jXA, 4), "jaccard_X0": round(jX0, 4),
        "jaccard_A0": round(jA0, 4),
        "jaccard_mean": round(float(np.mean([jXA, jX0, jA0])), 4),
        "pearson_XA": round(_pear(a_vecs["X"], a_vecs["A"]), 4),
        "pearson_X0": round(_pear(a_vecs["X"], a_vecs["0"]), 4),
        "pearson_A0": round(_pear(a_vecs["A"], a_vecs["0"]), 4),
    }
    all_geom = all(per[p]["jaccard_obs_exp"] > 0.5 for p in PATTERNS_V)
    all_alive = all(2 <= per[p]["n_active"] <= 12 for p in PATTERNS_V)
    distinct = agg["jaccard_mean"] < 0.7
    st = "pass" if (all_geom and all_alive and distinct) else "fail"
    block = {"per_pattern": per, "aggregate": agg,
             "all_geometry_predicts": all_geom,
             "all_patterns_alive": all_alive,
             "patterns_distinct": distinct,
             "geometry_note": GEOMETRY_NOTE, "status": st}
    k = "phase1_spatial" + ("_block2d" if DOMAIN_LAYOUT=="block2d" else "")
    d = _load(); d.setdefault("directpoi", {})[k] = block
    _save(d)
    fig, axes = plt.subplots(3, 2, figsize=(11, 13))
    for ri, p in enumerate(PATTERNS_V):
        m = np.array(per[p]["a_astro_per_domain"]).reshape(4, 4)
        im = axes[ri][0].imshow(m, cmap="hot", vmin=0,
                                vmax=max(0.05, m.max()))
        axes[ri][0].set_title(f"{p} a_astro (n={per[p]['n_active']})")
        plt.colorbar(im, ax=axes[ri][0], fraction=0.046)
        eg = np.zeros(16)
        for dd in per[p]["expected_active_domains"]:
            eg[dd] = 1
        axes[ri][1].imshow(eg.reshape(4, 4), cmap="Greens", vmin=0, vmax=1)
        axes[ri][1].set_title(f"{p} exp (jac={per[p]['jaccard_obs_exp']:.2f})")
    fig.suptitle(f"dp phase1 — status={st} jac_mean={agg['jaccard_mean']:.3f}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "directpoi_phase1.png", dpi=120)
    plt.close(fig)
    print(f"[dp/p1] status={st} jac_mean={agg['jaccard_mean']:.3f}",
          file=sys.stderr)
    return 0


def phase2(amp: float) -> int:
    net = _make_net(amp)
    dt = 0.1
    pre = {}
    for p in PATTERNS_V:
        n2 = _make_net(amp)
        r = _cue(n2, p, gamma=2.0, amp=amp)
        pre[p] = {"n_active": r["n_active"]}
        print(f"[dp/p2 pre] {p}: n_act={r['n_active']}", file=sys.stderr)
    pc = PretrainConfig(
        pattern_names=PATTERNS_V, presentations_per_pattern=150,
        presentation_duration_ms=200, inter_pattern_pause_ms=50,
        active_rate_hz=RATE, inactive_rate_hz=INACTIVE_RATE,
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
    print(f"[dp/p2] pretrain Δw={ps['delta_w_mean']:+.5f} {pwall:.0f}s",
          file=sys.stderr)
    post = {}
    for p in PATTERNS_V:
        n3 = _make_net(amp)
        n3.syn_exc_exc.w_base.copy_(w_after)
        n3.syn_exc_exc.w_eff.copy_(w_after)
        r = _cue(n3, p, gamma=2.0, amp=amp)
        post[p] = {"n_active": r["n_active"]}
        print(f"[dp/p2 post] {p}: n_act={r['n_active']} "
              f"(pre={pre[p]['n_active']})", file=sys.stderr)
    dst = {"acm_snn": {}, "snn_baseline": {}}
    for gamma, key in ((2.0, "acm_snn"), (0.0, "snn_baseline")):
        for p in PATTERNS_V:
            dst[key][p] = []
            for rep in range(2):
                nr = _make_net(amp)
                nr.syn_exc_exc.w_base.copy_(w_after)
                nr.syn_exc_exc.w_eff.copy_(w_after)
                r = _cue(nr, p, gamma=gamma, amp=amp, seed_off=1 + rep)
                ct = _correlation(r["recall"], imprints[p])
                co = {o: _correlation(r["recall"], imprints[o])
                      for o in PATTERNS_V if o != p}
                dst[key][p].append({
                    "rep": rep, "corr_target": round(ct, 4),
                    "corr_others": {k: round(v, 4) for k, v in co.items()},
                    "n_active": r["n_active"],
                })
                print(f"[dp/p2 dsep] g={gamma} {p} r{rep}: ct={ct:.3f}",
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
    dpp = {p: round(_sepp(dst["acm_snn"], p)
                    - _sepp(dst["snn_baseline"], p), 4) for p in PATTERNS_V}
    if dsep >= 0.05:
        result, summ = "positive", "direct_injection_rescues_consequence_1"
    elif dsep <= -0.02:
        result, summ = "inverted", "direct_injection_inverted_too"
    else:
        result, summ = "neutral", "direct_injection_neutral"
    d1 = _load().get("directpoi", {}).get("phase1_spatial", {})
    block = {
        "chosen_amp": amp,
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
            "delta_sep": round(dsep, 4), "delta_sep_per_pattern": dpp,
            "raw": dst,
        },
        "verdict": {
            "result": result, "delta_sep_agg": round(dsep, 4),
            "delta_sep_per_pattern": dpp,
            "spatial_specificity_confirmed": d1.get("status") == "pass",
            "chosen_amp": amp, "summary": summ,
        },
    }
    k = "phase2" + ("_block2d" if DOMAIN_LAYOUT=="block2d" else "")
    d = _load(); d.setdefault("directpoi", {})[k] = block
    _save(d)
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    x = np.arange(3); wd = 0.35
    ax.bar(x - wd/2, [pre[p]["n_active"] for p in PATTERNS_V], wd,
           label="pre", color="steelblue", edgecolor="black")
    ax.bar(x + wd/2, [post[p]["n_active"] for p in PATTERNS_V], wd,
           label="post", color="indianred", edgecolor="black")
    ax.axhspan(3, 7, color="gold", alpha=0.2)
    ax.set_xticks(x); ax.set_xticklabels(PATTERNS_V)
    ax.set_ylabel("n_active"); ax.legend()
    ax.set_title("dp phase2 drift")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "directpoi_phase2_drift.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    cats = PATTERNS_V + ["AGG"]
    sav = [_sepp(dst["acm_snn"], p) for p in PATTERNS_V] + [sa]
    ssv = [_sepp(dst["snn_baseline"], p) for p in PATTERNS_V] + [ss]
    x = np.arange(4)
    ax.bar(x - wd/2, ssv, wd, label="SNN γ=0", color="steelblue",
           edgecolor="black")
    ax.bar(x + wd/2, sav, wd, label="ACM γ=2", color="indianred",
           edgecolor="black")
    for i, (aa, bb) in enumerate(zip(ssv, sav)):
        ax.text(i, max(aa, bb)+0.01, f"Δ={bb-aa:+.3f}", ha="center",
                fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("separability"); ax.legend()
    ax.set_title(f"dp phase2 Δsep — {result} (agg={dsep:+.4f})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "directpoi_phase2_delta_sep.png", dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, p in zip(axes, PATTERNS_V):
        nl = _make_net(amp)
        nl.syn_exc_exc.w_base.copy_(w_after)
        nl.syn_exc_exc.w_eff.copy_(w_after)
        rl = _cue(nl, p, gamma=2.0, amp=amp)
        m = rl["a_pd"].reshape(4, 4)
        im = ax.imshow(m, cmap="hot", vmin=0, vmax=max(0.05, m.max()))
        ax.set_title(f"{p} n_act={rl['n_active']}")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("dp phase2 a_astro layout (post γ=2)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "directpoi_phase2_layout.png", dpi=120)
    plt.close(fig)
    print(f"[dp/p2] DONE result={result} Δsep={dsep:+.4f} per={dpp}",
          file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    global DOMAIN_LAYOUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", required=True,
                   choices=["phase0a", "phase0b", "phase1", "phase2"])
    p.add_argument("--amp", type=float, default=8.0)
    p.add_argument("--domain-layout", choices=["linear", "block2d"],
                   default="linear")
    a = p.parse_args(argv)
    DOMAIN_LAYOUT = a.domain_layout
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if a.phase == "phase0a":
        return phase0a()
    if a.phase == "phase0b":
        return phase0b(a.amp)
    if a.phase == "phase1":
        return phase1(a.amp)
    return phase2(a.amp)


if __name__ == "__main__":
    raise SystemExit(main())
