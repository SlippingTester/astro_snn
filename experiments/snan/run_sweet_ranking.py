"""Sweet-point ranking (PATCH 17.05.2026) — финальный тест Этапа 8.

Для ВСЕХ 27 sweet-точек (is_sweet=True из bistability_sweep.json)
прогон по ВСЕМ 10 паттернам, cue 10с, γ=2, без pretrain.

Ранг точки = число паттернов, активирующих n_active ∈ [3,7].
Чем больше паттернов в sweet — тем выше точка в иерархии.

270 прогонов (27×10), ~11-12ч wall. Detached + incremental + resume.

CLI:
  python -m experiments.snan.run_sweet_ranking            # run/resume
  python -m experiments.snan.run_sweet_ranking --analyze  # rank+plots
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
BISTAB_JSON = RESULTS_DIR / "bistability_sweep.json"
RANK_JSON = RESULTS_DIR / "sweet_ranking.json"

INACTIVE_RATE = 10.0
WARMUP_RATE = 10.0
SEED = 42
A_ACTIVE = 0.05
SWEET_LO, SWEET_HI = 3, 7
PATTERN_NAMES = list(PATTERNS.keys())  # все 10


def _sweet_points() -> list[tuple[float, float, int]]:
    d = json.loads(BISTAB_JSON.read_text(encoding="utf-8"))
    pts = sorted({(r["w"], r["cp"], r["rate"])
                  for r in d["runs"].values() if r["is_sweet"]})
    return pts


def _pt_key(w: float, cp: float, rate: int) -> str:
    return f"w{w:.1f}_cp{cp:.2f}_r{rate}"


def _make_net(cp: float, w: float):
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "baseline.yaml"))
    cfg["_override_input_conn_prob"] = float(cp)
    cfg["_override_input_w_mean"] = float(w)
    cfg["_override_input_inh_w_mean"] = float(w)
    torch.manual_seed(SEED)
    return ACMSNNNetwork(config=cfg)


def _run(w: float, cp: float, rate: int, pattern: str) -> dict[str, Any]:
    net = _make_net(cp, w)
    dt = 0.1
    _set_gamma(net, 2.0)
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
    cr = torch.Generator(); cr.manual_seed(SEED + 1)
    adom = torch.zeros(na); edom = torch.zeros(na)
    nw = 0; nexc = 0
    for s in range(cs):
        spk = _poisson_dual(iv, float(rate), INACTIVE_RATE, dt, cr)
        r = net.step(spk, learn=True)
        if w0 <= s < w1:
            adom += net.astrocytes.a_astro.detach()
            edom.scatter_add_(0, dm, r["exc_spikes"].detach())
            nexc += int(r["exc_spikes"].sum()); nw += 1
    for _ in range(pst):
        net.step(zero, learn=True)
    a_pd = (adom / nw).numpy()
    e_pd = edom.numpy() / (npd * win_s)
    n_active = int((a_pd > A_ACTIVE).sum())
    mean_exc = nexc / (net.n_exc * win_s)
    ad = a_pd - a_pd.mean(); ed = e_pd - e_pd.mean()
    d = float(ad.std() * ed.std())
    cae = float((ad * ed).mean() / d) if d > 1e-9 else 0.0
    return {
        "w": w, "cp": cp, "rate": rate, "pattern": pattern,
        "n_active": n_active,
        "in_sweet": bool(SWEET_LO <= n_active <= SWEET_HI),
        "mean_exc": round(mean_exc, 3),
        "corr_astro_exc": round(cae, 4),
        "a_astro_per_domain": [round(float(x), 5) for x in a_pd],
    }


def _load() -> dict[str, Any]:
    if RANK_JSON.exists():
        return json.loads(RANK_JSON.read_text(encoding="utf-8"))
    pts = _sweet_points()
    return {"config": {
        "n_sweet_points": len(pts), "patterns": PATTERN_NAMES,
        "cue_ms": 10000, "warmup_ms": 2000, "window_ms": [6000, 10000],
        "gamma": 2.0, "pretrain": False, "sweet_range": [SWEET_LO, SWEET_HI],
        "total_runs": len(pts) * len(PATTERN_NAMES),
    }, "runs": {}}


def _save(d: dict[str, Any]) -> None:
    RANK_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=2),
                         encoding="utf-8")


def run_all() -> int:
    pts = _sweet_points()
    data = _load()
    done = set(data["runs"].keys())
    total = len(pts) * len(PATTERN_NAMES)
    print(f"[rank] total={total} done={len(done)} "
          f"remaining={total - len(done)}", file=sys.stderr)
    t_start = time.perf_counter()
    n_run = 0
    for (w, cp, rate) in pts:
        for pat in PATTERN_NAMES:
            key = f"{_pt_key(w, cp, rate)}__{pat}"
            if key in done:
                continue
            t0 = time.perf_counter()
            r = _run(w, cp, rate, pat)
            r["wall_time_sec"] = round(time.perf_counter() - t0, 1)
            data["runs"][key] = r
            _save(data)  # incremental после каждого прогона
            n_run += 1
            el = time.perf_counter() - t_start
            eta = (el / n_run) * (total - len(done) - n_run)
            print(f"[rank] {key} ({len(done)+n_run}/{total}) "
                  f"n_act={r['n_active']} sweet={r['in_sweet']} "
                  f"({r['wall_time_sec']:.0f}s ETA {eta/3600:.1f}h)",
                  file=sys.stderr)
    print(f"[rank] complete {len(data['runs'])}/{total}", file=sys.stderr)
    return 0


def analyze() -> int:
    data = _load()
    runs = data["runs"]
    if not runs:
        print("[rank] no runs", file=sys.stderr)
        return 1
    pts = _sweet_points()
    table = []
    for (w, cp, rate) in pts:
        pk = _pt_key(w, cp, rate)
        rows = [runs[f"{pk}__{p}"] for p in PATTERN_NAMES
                if f"{pk}__{p}" in runs]
        if not rows:
            continue
        in_sweet_pats = [r["pattern"] for r in rows if r["in_sweet"]]
        table.append({
            "point": {"w": w, "cp": cp, "rate": rate},
            "n_patterns_in_sweet": len(in_sweet_pats),
            "patterns_in_sweet": in_sweet_pats,
            "n_patterns_tested": len(rows),
            "mean_n_active": round(float(np.mean(
                [r["n_active"] for r in rows])), 2),
            "mean_corr_astro_exc": round(float(np.mean(
                [r["corr_astro_exc"] for r in rows])), 4),
            "per_pattern_n_active": {r["pattern"]: r["n_active"]
                                     for r in rows},
        })
    # ранжирование: больше паттернов в sweet → выше; тай-брейк
    # mean_corr_astro_exc.
    table.sort(key=lambda t: (-t["n_patterns_in_sweet"],
                              -t["mean_corr_astro_exc"]))
    for i, t in enumerate(table):
        t["rank"] = i + 1
    data["ranking"] = table
    data["summary"] = {
        "n_points_evaluated": len(table),
        "best_point": table[0]["point"] if table else None,
        "best_n_patterns_in_sweet": table[0]["n_patterns_in_sweet"]
            if table else 0,
        "max_possible": len(PATTERN_NAMES),
        "points_with_majority_sweet": sum(
            1 for t in table if t["n_patterns_in_sweet"] >= 5),
    }
    _save(data)

    # Plot 1: ranking bar.
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    labels = [f"w{t['point']['w']:.1f}/cp{t['point']['cp']:.2f}/"
              f"r{t['point']['rate']}" for t in table]
    vals = [t["n_patterns_in_sweet"] for t in table]
    colors = ["darkgreen" if v >= 5 else "steelblue" if v >= 3
              else "lightgray" for v in vals]
    ax.bar(range(len(table)), vals, color=colors, edgecolor="black")
    ax.set_xticks(range(len(table)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel(f"# patterns in sweet [{SWEET_LO},{SWEET_HI}] / 10")
    ax.axhline(5, color="red", ls=":", label="majority (5/10)")
    ax.set_title("Sweet-point ranking — patterns activating 3-7 domains "
                 "(γ=2, no pretrain, cue 10s)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sweet_ranking_bar.png", dpi=120)
    plt.close(fig)

    # Plot 2: heatmap point × pattern → n_active.
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    mat = np.full((len(table), len(PATTERN_NAMES)), np.nan)
    for ri, t in enumerate(table):
        for ci, p in enumerate(PATTERN_NAMES):
            mat[ri, ci] = t["per_pattern_n_active"].get(p, np.nan)
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=16, aspect="auto")
    ax.set_xticks(range(len(PATTERN_NAMES)))
    ax.set_xticklabels(PATTERN_NAMES)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels([f"#{t['rank']} {labels[i]}"
                        for i, t in enumerate(table)], fontsize=6)
    for ri in range(len(table)):
        for ci in range(len(PATTERN_NAMES)):
            v = mat[ri, ci]
            if not np.isnan(v):
                ax.text(ci, ri, f"{int(v)}", ha="center", va="center",
                        fontsize=6,
                        color="white" if v < 8 else "black")
    plt.colorbar(im, ax=ax, fraction=0.025, label="n_active")
    ax.set_title("n_active per (sweet point × pattern); sweet=3-7")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sweet_ranking_heatmap.png", dpi=120)
    plt.close(fig)

    s = data["summary"]
    print(f"[rank] best={s['best_point']} "
          f"n_in_sweet={s['best_n_patterns_in_sweet']}/10, "
          f"majority_points={s['points_with_majority_sweet']}",
          file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analyze", action="store_true")
    a = p.parse_args(argv)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if a.analyze:
        return analyze()
    rc = run_all()
    if rc == 0:
        analyze()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
