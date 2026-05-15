"""B.5 — Input Connectivity Sweep (PATCH от 15 мая 2026).

Гипотеза студента: инверсия H1/H2 в B.3 v2 — следствие высокой
плотности входной связности (cp=0.8). При разреженном входе a_astro
станет неоднородной по доменам → γ вернётся к pattern-specific gating.

Sweep по input_conn_prob ∈ {0.10..0.80} (15 точек), 3 паттерна
(X, A, 0), noise=0, 2 reps.

Фазы:
  sanity   — γ=2, 5с стим, фильтрация viable cp (~30 мин)
  pretrain — 3 паттерна × 150 reps на viable cp (~5.5 ч)
  testing  — cue=10с + per-domain telemetry (~8.3 ч)
  analyze  — plots + verdict (~10 мин)

CLI:
  python -m experiments.snan.run_b5_sweep --phase sanity
  python -m experiments.snan.run_b5_sweep --phase pretrain
  python -m experiments.snan.run_b5_sweep --phase testing
  python -m experiments.snan.run_b5_sweep --phase analyze
"""
from __future__ import annotations

import argparse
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
B5_FILES_DIR = RESULTS_DIR / "B5_files"
JSON_PATH = RESULTS_DIR / "etap_8_impl.json"

CP_VALUES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
             0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
PATTERN_NAMES = ["X", "A", "0"]
ACTIVE_RATE_HZ = 95.0
INACTIVE_RATE_HZ = 10.0
WARMUP_RATE_HZ = 10.0
SEED = 42

# Sanity filter thresholds (R.2).
SANITY_MIN_EXC = 5.0
SANITY_MAX_EXC = 60.0
SANITY_MIN_ASTRO = 0.05


def _cp_key(cp: float) -> str:
    return f"cp_{cp:.2f}"


def _make_net(cp: float):
    """Создать сеть из baseline.yaml с переопределённым input_conn_prob.
    configs/baseline.yaml НЕ изменяется — правим только in-memory cfg dict.
    """
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = load_config(REPO_ROOT / "configs" / "baseline.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["_override_input_conn_prob"] = float(cp)
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def _load_json() -> dict[str, Any]:
    if JSON_PATH.exists():
        return json.loads(JSON_PATH.read_text(encoding="utf-8"))
    return {}


def _save_json(data: dict[str, Any]) -> None:
    JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                         encoding="utf-8")


# =========================================================================
# Phase 0 — sanity check
# =========================================================================


def _sanity_one_cp(cp: float) -> dict[str, Any]:
    net, cfg = _make_net(cp)
    dt = float(cfg["simulation"]["dt"])
    _set_gamma(net, 2.0)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()

    warm_steps = int(round(2000 / dt))
    stim_steps = int(round(5000 / dt))
    w0 = int(round(3000 / dt))
    w1 = stim_steps

    input_vec = to_input_vector(PATTERNS["X"])
    warm_rng = torch.Generator(); warm_rng.manual_seed(SEED)
    warm_prob = WARMUP_RATE_HZ * dt * 1e-3
    for _ in range(warm_steps):
        spk = (torch.rand(net.n_input, generator=warm_rng) < warm_prob).float()
        net.step(spk, learn=True)

    stim_rng = torch.Generator(); stim_rng.manual_seed(SEED + 1)
    n_exc_w = n_inh_w = 0
    a_acc: list[float] = []
    ca_max_acc: list[float] = []
    for s in range(stim_steps):
        spk = _poisson_dual(input_vec, ACTIVE_RATE_HZ, INACTIVE_RATE_HZ,
                            dt, stim_rng)
        res = net.step(spk, learn=True)
        if w0 <= s < w1:
            n_exc_w += int(res["exc_spikes"].sum())
            n_inh_w += int(res["inh_spikes"].sum())
            a_acc.append(float(net.astrocytes.a_astro.mean()))
            ca_max_acc.append(float(net.astrocytes.ca.max()))

    window_s = (w1 - w0) * dt / 1000.0
    mean_exc = n_exc_w / (net.n_exc * window_s)
    mean_inh = n_inh_w / (net.n_inh * window_s)
    a_astro_mean = float(np.mean(a_acc)) if a_acc else 0.0
    ca_max = float(np.mean(ca_max_acc)) if ca_max_acc else 0.0

    if mean_exc < SANITY_MIN_EXC:
        viable, reason = False, "too_silent"
    elif mean_exc > SANITY_MAX_EXC:
        viable, reason = False, "too_excited"
    elif a_astro_mean < SANITY_MIN_ASTRO:
        viable, reason = False, "astrocytes_inactive"
    else:
        viable, reason = True, "viable"

    return {
        "input_conn_prob": cp,
        "mean_exc_rate_hz": round(mean_exc, 4),
        "mean_inh_rate_hz": round(mean_inh, 4),
        "a_astro_mean": round(a_astro_mean, 6),
        "ca_max": round(ca_max, 6),
        "viable": viable,
        "reason": reason,
    }


def phase_sanity() -> dict[str, Any]:
    out: dict[str, Any] = {}
    viable_list: list[float] = []
    for cp in CP_VALUES:
        print(f"[B5/sanity] cp={cp:.2f}...", file=sys.stderr)
        t0 = time.perf_counter()
        r = _sanity_one_cp(cp)
        wall = time.perf_counter() - t0
        out[_cp_key(cp)] = r
        if r["viable"]:
            viable_list.append(cp)
        print(
            f"[B5/sanity] cp={cp:.2f} done in {wall:.0f}s — "
            f"exc={r['mean_exc_rate_hz']:.1f}Hz, "
            f"a_astro={r['a_astro_mean']:.4f}, "
            f"viable={r['viable']} ({r['reason']})",
            file=sys.stderr,
        )
    out["viable_cp_list"] = viable_list
    return out


def make_sanity_plot(sanity: dict[str, Any]) -> None:
    cps = [v["input_conn_prob"] for k, v in sanity.items()
           if k.startswith("cp_")]
    exc = [v["mean_exc_rate_hz"] for k, v in sanity.items()
           if k.startswith("cp_")]
    a_astro = [v["a_astro_mean"] for k, v in sanity.items()
               if k.startswith("cp_")]
    ca = [v["ca_max"] for k, v in sanity.items() if k.startswith("cp_")]
    viable = [1 if v["viable"] else 0 for k, v in sanity.items()
              if k.startswith("cp_")]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax_e, ax_a, ax_c, ax_v = axes.flat

    ax_e.plot(cps, exc, "o-", color="indianred")
    ax_e.axhline(SANITY_MIN_EXC, color="red", ls=":", label="min 5 Hz")
    ax_e.axhline(SANITY_MAX_EXC, color="darkred", ls=":", label="max 60 Hz")
    ax_e.set_title("(a) mean_exc_rate vs input_conn_prob")
    ax_e.set_xlabel("input_conn_prob"); ax_e.set_ylabel("Hz")
    ax_e.legend(fontsize=8); ax_e.grid(alpha=0.3)

    ax_a.plot(cps, a_astro, "o-", color="darkgreen")
    ax_a.axhline(SANITY_MIN_ASTRO, color="red", ls=":", label="min 0.05")
    ax_a.set_title("(b) a_astro_mean vs input_conn_prob")
    ax_a.set_xlabel("input_conn_prob"); ax_a.set_ylabel("a_astro")
    ax_a.legend(fontsize=8); ax_a.grid(alpha=0.3)

    ax_c.plot(cps, ca, "o-", color="darkblue")
    ax_c.axhline(0.3, color="red", ls=":", label="ca_threshold 0.3")
    ax_c.set_title("(c) ca_max vs input_conn_prob")
    ax_c.set_xlabel("input_conn_prob"); ax_c.set_ylabel("ca_max")
    ax_c.legend(fontsize=8); ax_c.grid(alpha=0.3)

    ax_v.bar(cps, viable, width=0.03,
             color=["green" if v else "gray" for v in viable])
    ax_v.set_title("(d) viable (1) / filtered (0) vs cp")
    ax_v.set_xlabel("input_conn_prob"); ax_v.set_ylabel("viable")
    ax_v.set_ylim(0, 1.2); ax_v.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"B.5 sanity check — {len(sanity['viable_cp_list'])}/15 viable",
        fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "B5_sanity_check.png", dpi=120)
    plt.close(fig)


# =========================================================================
# Phase 1 — pretrain
# =========================================================================


def _pretrain_one_cp(cp: float) -> dict[str, Any]:
    net, cfg = _make_net(cp)
    dt = float(cfg["simulation"]["dt"])
    _set_gamma(net, 0.0)
    net.stdp_ee.set_learning_enabled(True)
    net.reset()

    presentation_steps = int(round(200 / dt))
    silence_steps = int(round(50 / dt))
    w0 = int(round(50 / dt))
    w1 = int(round(200 / dt))
    window_s = (200 - 50) / 1000.0
    zero_in = torch.zeros(net.n_input)

    order: list[str] = []
    for name in PATTERN_NAMES:
        order.extend([name] * 150)
    rnd = random.Random(SEED)
    rnd.shuffle(order)
    last_idx = {}
    for i, name in enumerate(order):
        last_idx[name] = i

    imprint_acc = {n: torch.zeros(net.n_exc) for n in PATTERN_NAMES}
    rng = torch.Generator(); rng.manual_seed(SEED + 1)
    w_before = net.syn_exc_exc.w_base.detach().clone()

    total_exc = 0
    steps_total = 0
    t0 = time.perf_counter()
    for i, name in enumerate(order):
        iv = to_input_vector(PATTERNS[name])
        is_last = (i == last_idx[name])
        for s in range(presentation_steps):
            spk = _poisson_dual(iv, ACTIVE_RATE_HZ, INACTIVE_RATE_HZ, dt, rng)
            res = net.step(spk, learn=True)
            total_exc += int(res["exc_spikes"].sum())
            steps_total += 1
            if is_last and w0 <= s < w1:
                imprint_acc[name] += res["exc_spikes"]
        for _ in range(silence_steps):
            res = net.step(zero_in, learn=True)
            total_exc += int(res["exc_spikes"].sum())
            steps_total += 1
    wall = time.perf_counter() - t0

    imprints = {n: (acc / window_s) for n, acc in imprint_acc.items()}
    w_after = net.syn_exc_exc.w_base.detach().clone()
    mask = net.syn_exc_exc.mask
    wb = w_before[mask > 0]
    wa = w_after[mask > 0]
    w_min = float(net.syn_exc_exc.w_min); w_max = float(net.syn_exc_exc.w_max)
    third = (w_max - w_min) / 3
    pretrain_dur_s = steps_total * dt / 1000.0

    # Сохранить артефакты.
    cp_dir = B5_FILES_DIR / _cp_key(cp)
    cp_dir.mkdir(parents=True, exist_ok=True)
    torch.save(w_after.cpu(), cp_dir / "w_base.pt")
    torch.save({n: v.cpu() for n, v in imprints.items()},
               cp_dir / "imprints.pt")

    return {
        "input_conn_prob": cp,
        "wall_time_sec": round(wall, 2),
        "w_base_mean_before": round(float(wb.mean()), 6),
        "w_base_std_before": round(float(wb.std()), 6),
        "w_base_mean_after": round(float(wa.mean()), 6),
        "w_base_std_after": round(float(wa.std()), 6),
        "delta_w_mean": round(float((wa - wb).mean()), 8),
        "fraction_low_after": round(
            float((wa < w_min + third).float().mean()), 4),
        "fraction_high_after": round(
            float((wa >= w_max - third).float().mean()), 4),
        "mean_exc_rate_during_pretrain": round(
            total_exc / (net.n_exc * pretrain_dur_s), 4),
        "imprint_stats_per_pattern": {
            n: {
                "mean_hz": round(float(v.mean()), 4),
                "max_hz": round(float(v.max()), 4),
                "sparsity_above_1hz": round(
                    float((v > 1.0).float().mean()), 4),
            } for n, v in imprints.items()
        },
    }


def phase_pretrain(json_data: dict[str, Any]) -> dict[str, Any]:
    viable = json_data["B5_sanity"]["viable_cp_list"]
    out: dict[str, Any] = {}
    for cp in viable:
        print(f"[B5/pretrain] cp={cp:.2f}...", file=sys.stderr)
        r = _pretrain_one_cp(cp)
        out[_cp_key(cp)] = r
        print(
            f"[B5/pretrain] cp={cp:.2f} done in {r['wall_time_sec']:.0f}s — "
            f"Δw_mean={r['delta_w_mean']:+.6f}, "
            f"mean_exc={r['mean_exc_rate_during_pretrain']:.1f}Hz",
            file=sys.stderr,
        )
    return out


# =========================================================================
# Phase 2 — testing with per-domain telemetry
# =========================================================================


def _testing_one_cp(cp: float, gamma: float) -> dict[str, Any]:
    net, cfg = _make_net(cp)
    dt = float(cfg["simulation"]["dt"])
    cp_dir = B5_FILES_DIR / _cp_key(cp)
    w_pre = torch.load(cp_dir / "w_base.pt")
    imprints = torch.load(cp_dir / "imprints.pt")
    net.syn_exc_exc.w_base.copy_(w_pre)
    net.syn_exc_exc.w_eff.copy_(w_pre)
    _set_gamma(net, gamma)
    net.stdp_ee.set_learning_enabled(False)

    domain_map = net.astrocytes.domain_map  # (n_exc,) → domain idx
    n_astro = net.astrocytes.n_astrocytes

    warm_steps = int(round(2000 / dt))
    cue_steps = int(round(10000 / dt))
    pause_steps = int(round(1000 / dt))
    w0 = int(round(6000 / dt))
    w1 = int(round(10000 / dt))
    window_s = (10000 - 6000) / 1000.0
    warm_prob = WARMUP_RATE_HZ * dt * 1e-3
    zero_in = torch.zeros(net.n_input)

    per_pattern: dict[str, list[dict[str, Any]]] = {}
    for p_idx, pname in enumerate(PATTERN_NAMES):
        per_pattern[pname] = []
        iv = to_input_vector(PATTERNS[pname])
        for rep in range(2):
            rep_seed = SEED + 1000 * (p_idx * 10 + rep)
            net.reset()
            warm_rng = torch.Generator(); warm_rng.manual_seed(rep_seed)
            for _ in range(warm_steps):
                spk = (torch.rand(net.n_input, generator=warm_rng)
                       < warm_prob).float()
                net.step(spk, learn=True)

            cue_rng = torch.Generator(); cue_rng.manual_seed(rep_seed + 1)
            accum = torch.zeros(net.n_exc)
            a_astro_dom_acc = torch.zeros(n_astro)
            exc_dom_acc = torch.zeros(n_astro)
            n_w = 0
            exc_in_w = 0
            t0 = time.perf_counter()
            for s in range(cue_steps):
                spk = _poisson_dual(iv, ACTIVE_RATE_HZ, INACTIVE_RATE_HZ,
                                    dt, cue_rng)
                res = net.step(spk, learn=True)
                if w0 <= s < w1:
                    accum += res["exc_spikes"]
                    exc_in_w += int(res["exc_spikes"].sum())
                    a_astro_dom_acc += net.astrocytes.a_astro.detach()
                    # per-domain exc spikes via scatter
                    es = res["exc_spikes"].detach()
                    exc_dom_acc.scatter_add_(0, domain_map, es)
                    n_w += 1
            for _ in range(pause_steps):
                net.step(zero_in, learn=True)
            wall = time.perf_counter() - t0

            recall = accum / window_s
            a_astro_per_domain = (a_astro_dom_acc / n_w).numpy()
            # exc rate per domain: spikes / (neurons_in_domain × window_s)
            # neurons per domain ≈ n_exc / n_astro = 16
            npd = net.n_exc / n_astro
            exc_rate_per_domain = (
                exc_dom_acc.numpy() / (npd * window_s))

            corr_target = _correlation(recall, imprints[pname])
            corr_others = {
                o: _correlation(recall, imprints[o])
                for o in PATTERN_NAMES if o != pname
            }
            a_mean = float(a_astro_per_domain.mean())
            a_std = float(a_astro_per_domain.std())
            homogeneity = (1.0 - a_std / a_mean) if a_mean > 1e-6 else 0.0
            # corr a_astro_per_domain vs exc_rate_per_domain
            ad = a_astro_per_domain - a_astro_per_domain.mean()
            ed = exc_rate_per_domain - exc_rate_per_domain.mean()
            denom = float(ad.std() * ed.std())
            corr_ae = float((ad * ed).mean() / denom) if denom > 1e-9 else 0.0

            per_pattern[pname].append({
                "rep": rep,
                "corr_with_target": round(corr_target, 4),
                "corr_others": {k: round(v, 4)
                                for k, v in corr_others.items()},
                "a_astro_per_domain": [round(float(x), 6)
                                       for x in a_astro_per_domain],
                "a_astro_per_domain_mean": round(a_mean, 6),
                "a_astro_per_domain_std": round(a_std, 6),
                "a_astro_homogeneity_index": round(homogeneity, 4),
                "exc_rate_per_domain": [round(float(x), 4)
                                        for x in exc_rate_per_domain],
                "corr_astro_with_exc": round(corr_ae, 4),
                "mean_exc_rate_window": round(
                    exc_in_w / (net.n_exc * window_s), 4),
                "wall_time_sec": round(wall, 2),
            })
    return per_pattern


def _aggregate_cp(acm: dict, snn: dict) -> dict[str, Any]:
    def _sep(results):
        diag, off = [], []
        for pname, reps in results.items():
            for rb in reps:
                diag.append(rb["corr_with_target"])
                off.extend(rb["corr_others"].values())
        return float(np.mean(diag)) - float(np.mean(off)), \
               float(np.mean(diag)), float(np.mean(off))

    sep_acm, diag_acm, _ = _sep(acm)
    sep_snn, diag_snn, _ = _sep(snn)

    def _homog(results):
        v = [rb["a_astro_homogeneity_index"]
             for reps in results.values() for rb in reps]
        return float(np.mean(v)) if v else 0.0

    # pattern-pair astro correlation (a_astro_per_domain).
    def _pair_corr(results):
        # mean a_astro_per_domain per pattern.
        pat_vec = {}
        for pname, reps in results.items():
            arrs = np.array([rb["a_astro_per_domain"] for rb in reps])
            pat_vec[pname] = arrs.mean(axis=0)
        pairs = {}
        names = list(pat_vec.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = pat_vec[names[i]] - pat_vec[names[i]].mean()
                b = pat_vec[names[j]] - pat_vec[names[j]].mean()
                d = float(a.std() * b.std())
                c = float((a * b).mean() / d) if d > 1e-9 else 0.0
                pairs[f"{names[i]}_{names[j]}"] = round(c, 4)
        return pairs

    homog_per_pattern = {}
    for pname in PATTERN_NAMES:
        v = [rb["a_astro_homogeneity_index"] for rb in acm[pname]]
        homog_per_pattern[pname] = round(float(np.mean(v)), 4)

    mc_acm = float(np.mean([rb["corr_with_target"]
                            for reps in acm.values() for rb in reps]))
    mc_snn = float(np.mean([rb["corr_with_target"]
                            for reps in snn.values() for rb in reps]))

    return {
        "sep_acm": round(sep_acm, 4),
        "sep_snn": round(sep_snn, 4),
        "delta_sep": round(sep_acm - sep_snn, 4),
        "homogeneity_acm_mean": round(_homog(acm), 4),
        "homogeneity_snn_mean": round(_homog(snn), 4),
        "homogeneity_per_pattern": homog_per_pattern,
        "pattern_pair_astro_corr": _pair_corr(acm),
        "mean_corr_with_target_acm": round(mc_acm, 4),
        "mean_corr_with_target_snn": round(mc_snn, 4),
    }


def phase_testing(json_data: dict[str, Any]) -> dict[str, Any]:
    viable = json_data["B5_sanity"]["viable_cp_list"]
    out: dict[str, Any] = {}
    for cp in viable:
        print(f"[B5/testing] cp={cp:.2f} ACM...", file=sys.stderr)
        acm = _testing_one_cp(cp, gamma=2.0)
        print(f"[B5/testing] cp={cp:.2f} SNN...", file=sys.stderr)
        snn = _testing_one_cp(cp, gamma=0.0)
        agg = _aggregate_cp(acm, snn)
        out[_cp_key(cp)] = {
            "input_conn_prob": cp,
            "acm_snn": acm,
            "snn_baseline": snn,
            "aggregated": agg,
        }
        print(
            f"[B5/testing] cp={cp:.2f} done — "
            f"Δsep={agg['delta_sep']:+.4f}, "
            f"homog_acm={agg['homogeneity_acm_mean']:.3f}",
            file=sys.stderr,
        )
    return out


# =========================================================================
# Phase 3 — analyze
# =========================================================================


def _spearman(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = rx - rx.mean(); ry = ry - ry.mean()
    d = float(rx.std() * ry.std())
    return float((rx * ry).mean() / d) if d > 1e-9 else 0.0


def phase_analyze(json_data: dict[str, Any]) -> dict[str, Any]:
    testing = json_data["B5_testing"]
    cps = sorted(v["input_conn_prob"] for v in testing.values())
    rows = [testing[_cp_key(cp)]["aggregated"] for cp in cps]
    delta_sep = [r["delta_sep"] for r in rows]
    homog_acm = [r["homogeneity_acm_mean"] for r in rows]
    corr_acm = [r["mean_corr_with_target_acm"] for r in rows]
    corr_snn = [r["mean_corr_with_target_snn"] for r in rows]

    best_idx = int(np.argmax(delta_sep))
    best_cp = cps[best_idx]
    max_dsep = delta_sep[best_idx]

    sp_cp_homog = _spearman(cps, homog_acm)
    heterogeneity = [1.0 - h for h in homog_acm]
    sp_het_dsep = _spearman(heterogeneity, delta_sep)

    h1 = max_dsep >= 0.05
    homog_drops = sp_cp_homog > 0.7
    dsep_corr_het = sp_het_dsep > 0.5

    if h1 and best_cp <= 0.30:
        summary = "h1_confirmed_at_low_cp"
    elif h1 and best_cp >= 0.55:
        summary = "h1_confirmed_at_high_cp"
    elif h1:
        summary = "h1_confirmed_at_mid_cp"
    elif dsep_corr_het:
        summary = "homogeneity_hypothesis_confirmed_but_no_h1"
    elif max_dsep < 0.0 and not dsep_corr_het:
        summary = "no_effect_found"
    else:
        summary = "other"

    verdict = {
        "h1_confirmed_at_any_cp": bool(h1),
        "best_cp_value": best_cp,
        "best_delta_sep": round(max_dsep, 4),
        "homogeneity_at_best_cp": homog_acm[best_idx],
        "homogeneity_drops_with_cp": bool(homog_drops),
        "spearman_cp_homogeneity": round(sp_cp_homog, 4),
        "delta_sep_correlates_with_heterogeneity": bool(dsep_corr_het),
        "spearman_heterogeneity_delta_sep": round(sp_het_dsep, 4),
        "summary": summary,
    }

    sweep_summary = {
        "delta_sep_vs_cp": [{"cp": cp, "delta_sep": ds}
                            for cp, ds in zip(cps, delta_sep)],
        "homogeneity_acm_vs_cp": [{"cp": cp, "homog": h}
                                  for cp, h in zip(cps, homog_acm)],
        "best_cp_by_delta_sep": best_cp,
        "max_delta_sep": round(max_dsep, 4),
        "h1_confirmed_at_any_cp": bool(h1),
    }

    # === Plot 1: main sweep ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(cps, delta_sep, "o-", color="darkgreen", lw=2)
    ax1.axhline(0.05, color="red", ls="--", label="H1 threshold 0.05")
    ax1.axhline(0.0, color="gray", ls=":", alpha=0.5)
    ax1.set_xlabel("input_conn_prob"); ax1.set_ylabel("Δseparability (ACM - SNN)")
    ax1.set_title("(a) Δsep vs input connectivity")
    ax1.legend(fontsize=9); ax1.grid(alpha=0.3)
    ax2.plot(cps, homog_acm, "s-", color="purple", lw=2)
    ax2.set_xlabel("input_conn_prob")
    ax2.set_ylabel("a_astro homogeneity index (ACM)")
    ax2.set_title("(b) astrocyte spatial homogeneity vs cp")
    ax2.grid(alpha=0.3)
    fig.suptitle(
        f"B.5 main sweep — best cp={best_cp:.2f}, max Δsep={max_dsep:+.4f}, "
        f"summary={summary}", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "B5_main_sweep.png", dpi=120)
    plt.close(fig)

    # === Plot 4: robustness ===
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    ax.plot(cps, corr_acm, "o-", color="indianred", label="ACM (γ=2)", lw=2)
    ax.plot(cps, corr_snn, "s-", color="steelblue", label="SNN (γ=0)", lw=2)
    ax.set_xlabel("input_conn_prob"); ax.set_ylabel("mean corr_with_target")
    ax.set_title("B.5 — recall corr vs cp (noise=0)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "B5_robustness_at_zero_noise.png", dpi=120)
    plt.close(fig)

    # === Plot 2: a_astro per domain grid ===
    key_cps = cps[:: max(1, len(cps) // 5)][:5]
    fig, axes = plt.subplots(len(key_cps), 3,
                             figsize=(15, 3 * len(key_cps)))
    if len(key_cps) == 1:
        axes = axes.reshape(1, -1)
    for ri, cp in enumerate(key_cps):
        tb = testing[_cp_key(cp)]
        for ci, pname in enumerate(PATTERN_NAMES):
            ax = axes[ri][ci]
            acm_dom = np.array(
                tb["acm_snn"][pname][0]["a_astro_per_domain"])
            snn_dom = np.array(
                tb["snn_baseline"][pname][0]["a_astro_per_domain"])
            x = np.arange(len(acm_dom))
            ax.bar(x - 0.2, acm_dom, 0.4, color="indianred", label="ACM")
            ax.bar(x + 0.2, snn_dom, 0.4, color="steelblue", label="SNN")
            hi = tb["acm_snn"][pname][0]["a_astro_homogeneity_index"]
            ax.set_title(f"cp={cp:.2f} {pname} hom={hi:.2f}", fontsize=9)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=7)
    fig.suptitle("B.5 a_astro per domain (rep 0)", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "B5_a_astro_per_domain_grid.png", dpi=120)
    plt.close(fig)

    # === Plot 3: pattern specificity heatmaps ===
    n = len(cps)
    ncol = min(5, n)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for idx, cp in enumerate(cps):
        ax = axes[idx]
        pairs = testing[_cp_key(cp)]["aggregated"]["pattern_pair_astro_corr"]
        mat = np.eye(3)
        names = PATTERN_NAMES
        keymap = {f"{names[0]}_{names[1]}": (0, 1),
                  f"{names[0]}_{names[2]}": (0, 2),
                  f"{names[1]}_{names[2]}": (1, 2)}
        for k, (i, j) in keymap.items():
            mat[i, j] = mat[j, i] = pairs.get(k, 0.0)
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(names)
        ax.set_yticks(range(3)); ax.set_yticklabels(names)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center",
                        va="center", fontsize=8)
        ax.set_title(f"cp={cp:.2f}", fontsize=9)
    for idx in range(len(cps), len(axes)):
        axes[idx].axis("off")
    fig.suptitle("B.5 pattern-pair a_astro correlation (low off-diag = good)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "B5_pattern_specificity.png", dpi=120)
    plt.close(fig)

    return {"sweep_summary": sweep_summary, "verdict": verdict}


# =========================================================================
# Main
# =========================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["sanity", "pretrain", "testing", "analyze"],
        required=True,
    )
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_data = _load_json()

    if args.phase == "sanity":
        print("[B5] phase 0 — sanity check 15 cp...", file=sys.stderr)
        s = phase_sanity()
        json_data["B5_sanity"] = s
        _save_json(json_data)
        make_sanity_plot(s)
        print(f"[B5/sanity] viable: {s['viable_cp_list']} "
              f"({len(s['viable_cp_list'])}/15)", file=sys.stderr)
        return 0

    if args.phase == "pretrain":
        if "B5_sanity" not in json_data:
            print("[B5] run sanity first", file=sys.stderr)
            return 1
        print("[B5] phase 1 — pretrain on viable cp...", file=sys.stderr)
        p = phase_pretrain(json_data)
        json_data["B5_pretrain"] = p
        _save_json(json_data)
        return 0

    if args.phase == "testing":
        if "B5_pretrain" not in json_data:
            print("[B5] run pretrain first", file=sys.stderr)
            return 1
        print("[B5] phase 2 — testing on viable cp...", file=sys.stderr)
        t = phase_testing(json_data)
        json_data["B5_testing"] = t
        _save_json(json_data)
        return 0

    if args.phase == "analyze":
        if "B5_testing" not in json_data:
            print("[B5] run testing first", file=sys.stderr)
            return 1
        print("[B5] phase 3 — analyze + plots...", file=sys.stderr)
        a = phase_analyze(json_data)
        json_data["B5_sweep_summary"] = a["sweep_summary"]
        json_data["B5_verdict"] = a["verdict"]
        _save_json(json_data)
        print(f"[B5/analyze] verdict: {a['verdict']['summary']}, "
              f"best_cp={a['verdict']['best_cp_value']}, "
              f"max_dsep={a['verdict']['best_delta_sep']:+.4f}",
              file=sys.stderr)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
