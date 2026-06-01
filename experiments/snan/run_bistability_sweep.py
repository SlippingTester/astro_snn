"""Bistability 3D sweep (PATCH 15 мая 2026).

Цель — карта границ рекуррентной бистабильности по 3 параметрам:
  input_w_mean ∈ {2.0, 2.2, ..., 4.0}        (11 точек)
  input_conn_prob ∈ {0.15, 0.20, ..., 0.35}  (5 точек)
  active_rate ∈ {50, 60, ..., 150}            (11 точек)
= 605 комбинаций.

Паттерн A (density 34%, в PSV V1 сваливался в 16 доменов — проверяем
границы именно на нём). γ=2, без pretrain, STDP off, cue=10с,
формат per-domain как в mini-sweep.

КРИТИЧНО: инкрементальное сохранение после КАЖДОЙ комбинации +
resume (пропуск уже посчитанных). 28-часовой прогон не должен
терять прогресс при прерывании.

CLI:
  python -m experiments.snan.run_bistability_sweep          # full / resume
  python -m experiments.snan.run_bistability_sweep --analyze # только плоты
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
# Отдельный JSON для sweep (большой, не мешаем основному etap_8_impl.json).
SWEEP_JSON = RESULTS_DIR / "bistability_sweep.json"

W_VALUES = [round(2.0 + 0.2 * i, 1) for i in range(11)]       # 2.0..4.0
CP_VALUES = [round(0.15 + 0.05 * i, 2) for i in range(5)]      # 0.15..0.35
RATE_VALUES = list(range(50, 151, 10))                          # 50..150
PATTERN = "A"
INACTIVE_RATE = 10.0
WARMUP_RATE = 10.0
SEED = 42
CA_THR = 0.3
A_ACTIVE = 0.05
SWEET_LO, SWEET_HI = 3, 7  # n_active sweet zone


def _combo_key(w: float, cp: float, rate: int) -> str:
    return f"w{w:.1f}_cp{cp:.2f}_r{rate}"


def _make_net(cp: float, w_mean: float):
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "baseline.yaml"))
    cfg["_override_input_conn_prob"] = float(cp)
    cfg["_override_input_w_mean"] = float(w_mean)
    cfg["_override_input_inh_w_mean"] = float(w_mean)
    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def _run_combo(w: float, cp: float, rate: int) -> dict[str, Any]:
    net, cfg = _make_net(cp, w)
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
    warm_prob = WARMUP_RATE * dt * 1e-3
    iv = to_input_vector(PATTERNS[PATTERN])
    zero_in = torch.zeros(net.n_input)

    wr = torch.Generator(); wr.manual_seed(SEED)
    for _ in range(warm_steps):
        spk = (torch.rand(net.n_input, generator=wr) < warm_prob).float()
        net.step(spk, learn=True)

    cr = torch.Generator(); cr.manual_seed(SEED + 1)
    a_dom = torch.zeros(n_astro)
    ca_dom = torch.zeros(n_astro)
    exc_dom = torch.zeros(n_astro)
    n_w = 0
    n_exc_w = n_inh_w = 0
    for s in range(cue_steps):
        spk = _poisson_dual(iv, float(rate), INACTIVE_RATE, dt, cr)
        res = net.step(spk, learn=True)
        if w0 <= s < w1:
            a_dom += net.astrocytes.a_astro.detach()
            ca_dom += net.astrocytes.ca.detach()
            exc_dom.scatter_add_(0, domain_map, res["exc_spikes"].detach())
            n_exc_w += int(res["exc_spikes"].sum())
            n_inh_w += int(res["inh_spikes"].sum())
            n_w += 1
    for _ in range(pause_steps):
        net.step(zero_in, learn=True)

    a_pd = (a_dom / n_w).numpy()
    ca_pd = (ca_dom / n_w).numpy()
    exc_pd = exc_dom.numpy() / (npd * window_s)
    mean_exc = n_exc_w / (net.n_exc * window_s)
    mean_inh = n_inh_w / (net.n_inh * window_s)
    n_active = int((a_pd > A_ACTIVE).sum())
    ad = a_pd - a_pd.mean(); ed = exc_pd - exc_pd.mean()
    d = float(ad.std() * ed.std())
    corr_ae = float((ad * ed).mean() / d) if d > 1e-9 else 0.0

    if mean_exc < 5.0:
        regime = "dead_silent"
    elif n_active == 0:
        regime = "no_astro"
    elif n_active >= 13:
        regime = "avalanche"
    elif SWEET_LO <= n_active <= SWEET_HI:
        regime = "sweet"
    else:
        regime = "transitional"  # 1-2 or 8-12

    return {
        "w": w, "cp": cp, "rate": rate,
        "mean_exc_rate_hz": round(mean_exc, 3),
        "mean_inh_rate_hz": round(mean_inh, 3),
        "n_active": n_active,
        "a_astro_per_domain": [round(float(x), 5) for x in a_pd],
        "ca_max_per_domain": [round(float(x), 5) for x in ca_pd],
        "exc_rate_per_domain": [round(float(x), 3) for x in exc_pd],
        "corr_astro_exc": round(corr_ae, 4),
        "regime": regime,
        "is_sweet": bool(SWEET_LO <= n_active <= SWEET_HI),
    }


def _load_sweep() -> dict[str, Any]:
    if SWEEP_JSON.exists():
        return json.loads(SWEEP_JSON.read_text(encoding="utf-8"))
    return {"config": {
        "w_values": W_VALUES, "cp_values": CP_VALUES,
        "rate_values": RATE_VALUES, "pattern": PATTERN,
        "cue_ms": 10000, "warmup_ms": 2000,
        "window_ms": [6000, 10000], "gamma": 2.0,
        "total_combos": len(W_VALUES) * len(CP_VALUES) * len(RATE_VALUES),
    }, "runs": {}}


def _save_sweep(data: dict[str, Any]) -> None:
    SWEEP_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                          encoding="utf-8")


def run_sweep() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_sweep()
    done = set(data["runs"].keys())
    total = len(W_VALUES) * len(CP_VALUES) * len(RATE_VALUES)
    print(f"[bistab] total={total}, already_done={len(done)}, "
          f"remaining={total - len(done)}", file=sys.stderr)

    t_start = time.perf_counter()
    n_run = 0
    for w in W_VALUES:
        for cp in CP_VALUES:
            for rate in RATE_VALUES:
                key = _combo_key(w, cp, rate)
                if key in done:
                    continue
                t0 = time.perf_counter()
                r = _run_combo(w, cp, rate)
                wall = time.perf_counter() - t0
                r["wall_time_sec"] = round(wall, 1)
                data["runs"][key] = r
                # Инкрементальное сохранение ПОСЛЕ КАЖДОЙ комбинации.
                _save_sweep(data)
                n_run += 1
                elapsed = time.perf_counter() - t_start
                eta = (elapsed / n_run) * (total - len(done) - n_run)
                print(
                    f"[bistab] {key} ({len(done)+n_run}/{total}) "
                    f"exc={r['mean_exc_rate_hz']:.1f} "
                    f"n_act={r['n_active']} {r['regime']} "
                    f"({wall:.0f}s, ETA {eta/3600:.1f}h)",
                    file=sys.stderr,
                )
    print(f"[bistab] sweep complete: {len(data['runs'])}/{total} combos",
          file=sys.stderr)
    return 0


def analyze() -> int:
    data = _load_sweep()
    runs = data["runs"]
    if not runs:
        print("[bistab] no runs to analyze", file=sys.stderr)
        return 1

    # Сводка по режимам.
    regimes: dict[str, int] = {}
    sweet_combos = []
    for key, r in runs.items():
        regimes[r["regime"]] = regimes.get(r["regime"], 0) + 1
        if r["is_sweet"]:
            sweet_combos.append({
                "w": r["w"], "cp": r["cp"], "rate": r["rate"],
                "n_active": r["n_active"],
                "mean_exc": r["mean_exc_rate_hz"],
                "corr_astro_exc": r["corr_astro_exc"],
            })

    # 3D-сетка n_active: индексируем [w_idx][cp_idx][rate_idx].
    nW, nCP, nR = len(W_VALUES), len(CP_VALUES), len(RATE_VALUES)
    grid = np.full((nW, nCP, nR), -1, dtype=float)
    exc_grid = np.full((nW, nCP, nR), np.nan)
    for key, r in runs.items():
        wi = W_VALUES.index(round(r["w"], 1))
        ci = CP_VALUES.index(round(r["cp"], 2))
        ri = RATE_VALUES.index(int(r["rate"]))
        grid[wi, ci, ri] = r["n_active"]
        exc_grid[wi, ci, ri] = r["mean_exc_rate_hz"]

    summary = {
        "n_combos_done": len(runs),
        "regime_counts": regimes,
        "n_sweet_combos": len(sweet_combos),
        "sweet_combos": sorted(
            sweet_combos,
            key=lambda c: (-c["corr_astro_exc"], c["n_active"]))[:30],
    }
    data["summary"] = summary
    _save_sweep(data)

    # === Plot 1: n_active heatmaps — для каждого cp одна панель (w × rate) ===
    fig, axes = plt.subplots(1, nCP, figsize=(5 * nCP, 5))
    if nCP == 1:
        axes = [axes]
    for ci, cp in enumerate(CP_VALUES):
        ax = axes[ci]
        m = grid[:, ci, :]  # w × rate
        im = ax.imshow(m, cmap="viridis", vmin=0, vmax=16,
                       aspect="auto", origin="lower")
        ax.set_title(f"cp={cp:.2f}  n_active(w × rate)")
        ax.set_xticks(range(0, nR, 2))
        ax.set_xticklabels([RATE_VALUES[i] for i in range(0, nR, 2)])
        ax.set_yticks(range(nW)); ax.set_yticklabels(W_VALUES)
        ax.set_xlabel("active_rate"); ax.set_ylabel("input_w_mean")
        plt.colorbar(im, ax=ax, fraction=0.046, label="n_active")
    fig.suptitle(
        f"Bistability sweep — n_active map (pattern {PATTERN}); "
        f"sweet [3,7] in {len(sweet_combos)}/{len(runs)} combos",
        fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "bistability_n_active_map.png", dpi=120)
    plt.close(fig)

    # === Plot 2: sweet-zone mask ===
    fig, axes = plt.subplots(1, nCP, figsize=(5 * nCP, 5))
    if nCP == 1:
        axes = [axes]
    for ci, cp in enumerate(CP_VALUES):
        ax = axes[ci]
        m = grid[:, ci, :]
        mask = ((m >= SWEET_LO) & (m <= SWEET_HI)).astype(float)
        ax.imshow(mask, cmap="RdYlGn", vmin=0, vmax=1,
                  aspect="auto", origin="lower")
        ax.set_title(f"cp={cp:.2f} sweet zone (green)")
        ax.set_xticks(range(0, nR, 2))
        ax.set_xticklabels([RATE_VALUES[i] for i in range(0, nR, 2)])
        ax.set_yticks(range(nW)); ax.set_yticklabels(W_VALUES)
        ax.set_xlabel("active_rate"); ax.set_ylabel("input_w_mean")
    fig.suptitle(f"Bistability sweep — sweet zone mask (pattern {PATTERN})",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "bistability_sweet_zone.png", dpi=120)
    plt.close(fig)

    # === Plot 3: mean_exc heatmaps ===
    fig, axes = plt.subplots(1, nCP, figsize=(5 * nCP, 5))
    if nCP == 1:
        axes = [axes]
    for ci, cp in enumerate(CP_VALUES):
        ax = axes[ci]
        m = exc_grid[:, ci, :]
        im = ax.imshow(m, cmap="hot", aspect="auto", origin="lower")
        ax.set_title(f"cp={cp:.2f} mean_exc_rate")
        ax.set_xticks(range(0, nR, 2))
        ax.set_xticklabels([RATE_VALUES[i] for i in range(0, nR, 2)])
        ax.set_yticks(range(nW)); ax.set_yticklabels(W_VALUES)
        ax.set_xlabel("active_rate"); ax.set_ylabel("input_w_mean")
        plt.colorbar(im, ax=ax, fraction=0.046, label="Hz")
    fig.suptitle(f"Bistability sweep — mean_exc_rate (pattern {PATTERN})",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "bistability_exc_rate_map.png", dpi=120)
    plt.close(fig)

    print(f"[bistab] analyze: regimes={regimes}, "
          f"sweet={len(sweet_combos)}/{len(runs)}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze", action="store_true",
                        help="Только построить plots по готовому JSON")
    args = parser.parse_args(argv)
    if args.analyze:
        return analyze()
    rc = run_sweep()
    if rc == 0:
        analyze()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
