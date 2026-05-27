"""Top-20 sweep_v2 candidates verification on 1000ms (PATCH-CL-02 §1).

Берёт Top-20 точек из sweep_v2_results.json по композитному score
(см. cl_sweep_v2_analyze.py). Прогоняет каждую 1000мс × 5 samples
с per-domain телеметрией.

Цель: проверить, переходят ли точки с правильным E/I балансом
(exc=10-30, inh=20-95 Hz на 200мс) в:
  (a) silent zone (K=0) - mGluR не зажигается
  (b) per-domain активацию K в [0.1, 0.5] (искомая sweet zone)
  (c) avalanche K=1.0 как кандидаты из cl_candidates_detail на 1000мс

Output:
  results/etap_cl/top20_detail.json - полные per-domain данные
  + summary table со сравнением K_200ms (из sweep_v2) vs K_1000ms

Wall-time: 20 точек × ~107 c/точка (200мс × 5 = 1000мс прогона + setup)
           ~36-40 минут на GPU.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_top20_detail
"""

from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder
from experiments.cl_sanity import load_mnist_samples


# --- Параметры ---
TOP_N = 20
N_SAMPLES = 5
T_PER_SAMPLE_MS = 1000.0
SNAPSHOT_INTERVAL_MS = 100.0
SEED = 42

# Критерии sweet zone (как в cl_sweep_v2_analyze)
K_RANGE = (0.15, 0.35)
INH_MAX = 100.0
EXC_RANGE = (10.0, 50.0)
V_MIN_FLOOR = -100.0

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
SWEEP_V2_PATH = RESULTS_DIR / "sweep_v2_results.json"
OUTPUT_PATH = RESULTS_DIR / "top20_detail.json"


def score_point_v2(r: dict) -> float:
    """Тот же score, что в cl_sweep_v2_analyze. Чем меньше — тем лучше."""
    if r.get("has_nan_inf") or "error" in r:
        return float("inf")
    score = 0.0
    K = r["K_actual"]
    if K < K_RANGE[0]:
        score += (K_RANGE[0] - K) * 100
    elif K > K_RANGE[1]:
        score += (K - K_RANGE[1]) * 100
    score += max(0, r["inh_rate_mean"] - INH_MAX) * 0.5
    if r["exc_rate_mean"] < EXC_RANGE[0]:
        score += (EXC_RANGE[0] - r["exc_rate_mean"]) * 2
    elif r["exc_rate_mean"] > EXC_RANGE[1]:
        score += (r["exc_rate_mean"] - EXC_RANGE[1]) * 2
    score += max(0, V_MIN_FLOOR - r["v_exc_min"]) * 0.5
    return score


def run_candidate_1000ms(point: dict, base_cfg: dict,
                          mnist_images: torch.Tensor, device: str) -> dict:
    """Прогнать одну точку 1000мс × N_SAMPLES с per-domain телеметрией."""
    scale = point["weight_scale"]
    w_exc_inh = scale * 4.0
    w_inh_exc = scale * 5.0

    cfg = copy.deepcopy(base_cfg)
    cfg["_override_input_w_mean"] = point["w_input"]
    cfg["_override_input_inh_w_mean"] = point["w_input"]
    cfg["_override_input_conn_prob"] = point["input_cp"]
    cfg["_override_w_exc_exc"] = point["w_exc_exc"]
    cfg["_override_w_exc_inh"] = w_exc_inh
    cfg["_override_w_inh_exc"] = w_inh_exc

    torch.manual_seed(SEED)
    model = ACMSNNNetwork(cfg).to(device)
    model.eval()
    model.reset()

    encoder = PoissonEncoder(
        rate_min=10.0, rate_max=point["rate_max"],
        dt=cfg["simulation"]["dt"],
    )
    rng_input = torch.Generator(device="cpu").manual_seed(SEED + 1)

    n_steps_per_sample = int(round(T_PER_SAMPLE_MS / cfg["simulation"]["dt"]))
    snapshot_every = int(round(SNAPSHOT_INTERVAL_MS / cfg["simulation"]["dt"]))
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    n_astro = model.astrocytes.n_astrocytes
    domain_size = cfg["architecture"]["astrocyte_domain_size"]
    n_per_domain = domain_size ** 2

    spike_counts_exc = torch.zeros(n_exc, device=device)
    spike_counts_inh = torch.zeros(n_inh, device=device)
    v_exc_min_acc = torch.full((), float("inf"), device=device)

    ca_mean_over_time = []
    ca_max_over_time = []
    a_astro_mean_over_time = []
    a_astro_max_over_time = []
    snapshot_times_ms = []

    with torch.no_grad():
        for sample_i in range(N_SAMPLES):
            spikes_in = encoder.encode(
                mnist_images[sample_i], T_ms=T_PER_SAMPLE_MS,
                generator=rng_input
            ).to(device)
            for t in range(n_steps_per_sample):
                model.step(spikes_in[t], learn=False)
                spike_counts_exc += model.exc_spikes_prev
                spike_counts_inh += model.inh_spikes_prev
                v_exc_min_acc = torch.minimum(
                    v_exc_min_acc, model.exc_neurons.v.min())

                if t % snapshot_every == 0:
                    # On-device statistics, .item() сразу (50 sync/sample
                    # × 5 = 250 — допустимо для time evolution).
                    ca_mean_over_time.append(model.astrocytes.ca.mean().item())
                    ca_max_over_time.append(model.astrocytes.ca.max().item())
                    a_astro_mean_over_time.append(
                        model.astrocytes.a_astro.mean().item())
                    a_astro_max_over_time.append(
                        model.astrocytes.a_astro.max().item())
                    snapshot_times_ms.append(
                        sample_i * T_PER_SAMPLE_MS
                        + t * cfg["simulation"]["dt"]
                    )

    if device == "cuda":
        torch.cuda.synchronize()

    v_exc_min = v_exc_min_acc.item()
    total_time_ms = N_SAMPLES * T_PER_SAMPLE_MS

    exc_rate = (spike_counts_exc.sum() / n_exc
                / (total_time_ms / 1000.0)).item()
    inh_rate = (spike_counts_inh.sum() / n_inh
                / (total_time_ms / 1000.0)).item()

    # Per-domain
    domain_map = model.astrocytes.domain_map.cpu()
    spikes_per_domain = torch.zeros(n_astro)
    spikes_per_domain.scatter_add_(0, domain_map, spike_counts_exc.cpu())
    rates_per_domain = (spikes_per_domain / n_per_domain
                        / (total_time_ms / 1000.0)).numpy().tolist()

    ca_per_domain = model.astrocytes.ca.cpu().numpy().tolist()
    a_astro_per_domain = model.astrocytes.a_astro.cpu().numpy().tolist()

    ca_threshold = cfg["astrocytes"]["ca_threshold"]
    n_active = sum(1 for c in ca_per_domain if c >= ca_threshold)
    K_actual = n_active / n_astro

    has_nan = False
    for tns in model.state_dict().values():
        if torch.isnan(tns).any() or torch.isinf(tns).any():
            has_nan = True
            break

    result = {
        "params": {
            "weight_scale": scale,
            "w_input": point["w_input"],
            "w_exc_exc": point["w_exc_exc"],
            "input_cp": point["input_cp"],
            "rate_max": point["rate_max"],
            "w_exc_inh_actual": w_exc_inh,
            "w_inh_exc_actual": w_inh_exc,
        },
        # 200мс данные из sweep_v2 (для сравнения)
        "from_sweep_200ms": {
            "exc_rate": point["exc_rate_mean"],
            "inh_rate": point["inh_rate_mean"],
            "ca_mean": point["ca_mean"],
            "a_astro_max": point["a_astro_max"],
            "K_actual": point["K_actual"],
            "v_exc_min": point["v_exc_min"],
            "score": point.get("_score_v2", float("nan")),
        },
        # 1000мс свежий прогон
        "verified_1000ms": {
            "exc_rate": exc_rate,
            "inh_rate": inh_rate,
            "ca_mean": sum(ca_per_domain) / n_astro,
            "ca_max": max(ca_per_domain),
            "ca_min": min(ca_per_domain),
            "a_astro_mean": sum(a_astro_per_domain) / n_astro,
            "a_astro_max": max(a_astro_per_domain),
            "K_actual": K_actual,
            "n_domains_active": n_active,
            "v_exc_min": v_exc_min,
            "has_nan_inf": has_nan,
        },
        "per_domain_1000ms": {
            "exc_rate": rates_per_domain,
            "ca": ca_per_domain,
            "a_astro": a_astro_per_domain,
        },
        "time_evolution": {
            "snapshot_times_ms": snapshot_times_ms,
            "ca_mean": ca_mean_over_time,
            "ca_max": ca_max_over_time,
            "a_astro_mean": a_astro_mean_over_time,
            "a_astro_max": a_astro_max_over_time,
        },
    }

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="configs/cl_mnist_28.yaml")
    parser.add_argument("--top-n", type=int, default=TOP_N)
    args = parser.parse_args()

    # Загрузка sweep_v2 results
    if not SWEEP_V2_PATH.exists():
        print(f"[ERROR] Not found: {SWEEP_V2_PATH}")
        sys.exit(1)
    with open(SWEEP_V2_PATH, "r", encoding="utf-8") as f:
        sweep_data = json.load(f)
    sweep_results = sweep_data["results"]
    valid = [r for r in sweep_results
             if not r.get("has_nan_inf") and "error" not in r]
    print(f"[INFO] Loaded sweep_v2: {len(valid)} valid points")

    # Сортировка по score
    scored = [(score_point_v2(r), r) for r in valid]
    scored.sort(key=lambda x: x[0])
    top_n = scored[:args.top_n]
    print(f"[INFO] Selected top-{args.top_n}, score range "
          f"{top_n[0][0]:.2f} ... {top_n[-1][0]:.2f}")

    # Запись score в каждую точку (для отчёта)
    top_points = []
    for s, r in top_n:
        r_copy = dict(r)
        r_copy["_score_v2"] = s
        top_points.append(r_copy)

    # Config
    cfg_path = REPO_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["monitoring"]["enabled"] = False
    base_cfg["runtime"]["device"] = args.device

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] cuda requested but not available")
        sys.exit(1)

    print(f"[INFO] Device: {args.device}")
    print(f"[INFO] Per point: {N_SAMPLES} samples x {T_PER_SAMPLE_MS} ms")
    print("[INFO] Loading MNIST...")
    mnist_images = load_mnist_samples(n_samples=N_SAMPLES, seed=SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    t0 = time.perf_counter()

    for i, point in enumerate(top_points, 1):
        scale = point["weight_scale"]
        params_str = (f"scale={scale}, w_in={point['w_input']}, "
                      f"w_ee={point['w_exc_exc']}, cp={point['input_cp']}, "
                      f"rmax={point['rate_max']}")
        print(f"\n=== [{i}/{args.top_n}] {params_str} ===")
        print(f"  sweep_v2 200ms: exc={point['exc_rate_mean']:.1f}, "
              f"inh={point['inh_rate_mean']:.1f}, K={point['K_actual']:.3f}")
        t_pt_start = time.perf_counter()
        result = run_candidate_1000ms(point, base_cfg, mnist_images,
                                       args.device)
        t_pt = time.perf_counter() - t_pt_start
        v = result["verified_1000ms"]
        print(f"  Wall: {t_pt:.1f} s")
        print(f"  1000ms       : exc={v['exc_rate']:.1f}, "
              f"inh={v['inh_rate']:.1f}, K={v['K_actual']:.3f} "
              f"({v['n_domains_active']}/196)")
        print(f"  ca: mean={v['ca_mean']:.4f}, max={v['ca_max']:.4f}, "
              f"min={v['ca_min']:.4f}")
        print(f"  a_astro: mean={v['a_astro_mean']:.4f}, "
              f"max={v['a_astro_max']:.4f}")
        print(f"  v_exc_min={v['v_exc_min']:.2f} mV")
        all_results.append(result)

    elapsed = time.perf_counter() - t0
    print(f"\n[INFO] All {args.top_n} done in {elapsed:.1f} s = "
          f"{elapsed/60:.2f} min")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "n_top": args.top_n,
            "n_samples": N_SAMPLES,
            "t_per_sample_ms": T_PER_SAMPLE_MS,
            "seed": SEED,
            "candidates": all_results,
        }, f, indent=2)
    print(f"[INFO] Saved: {OUTPUT_PATH}")

    # Сводная таблица
    print("\n=== Comparison: 200ms (sweep) vs 1000ms (verified) ===")
    print(f"{'rk':<4}{'scale':>7}{'w_in':>6}{'w_ee':>6}{'cp':>6}{'rmax':>6}"
          f"  | 200ms: exc inh K  | 1000ms: exc inh K_act a_max v_min")
    print("-" * 130)
    for i, r in enumerate(all_results, 1):
        p = r["params"]
        s200 = r["from_sweep_200ms"]
        v1k = r["verified_1000ms"]
        print(f"{i:<4}{p['weight_scale']:>7.2f}{p['w_input']:>6.1f}"
              f"{p['w_exc_exc']:>6.1f}{p['input_cp']:>6.2f}"
              f"{p['rate_max']:>6.0f}  | "
              f"{s200['exc_rate']:>5.1f} {s200['inh_rate']:>5.1f} "
              f"{s200['K_actual']:>4.2f} | "
              f"{v1k['exc_rate']:>5.1f} {v1k['inh_rate']:>5.1f} "
              f"{v1k['K_actual']:>5.2f} {v1k['a_astro_max']:>6.3f} "
              f"{v1k['v_exc_min']:>7.1f}")

    # Категоризация результатов
    silent = [r for r in all_results
              if r["verified_1000ms"]["K_actual"] < 0.01]
    sweet = [r for r in all_results
             if 0.05 <= r["verified_1000ms"]["K_actual"] <= 0.6]
    avalanche = [r for r in all_results
                 if r["verified_1000ms"]["K_actual"] > 0.6]
    print(f"\nClassification on 1000ms:")
    print(f"  Silent     (K<0.01): {len(silent)} / {args.top_n}")
    print(f"  Sweet     (K 0.05-0.6): {len(sweet)} / {args.top_n}")
    print(f"  Avalanche  (K>0.6):  {len(avalanche)} / {args.top_n}")

    if sweet:
        print("\n=== Sweet candidates (K in [0.05, 0.6] на 1000ms) ===")
        for r in sweet:
            p = r["params"]
            v = r["verified_1000ms"]
            print(f"  scale={p['weight_scale']}, w_in={p['w_input']}, "
                  f"w_ee={p['w_exc_exc']}, cp={p['input_cp']}, "
                  f"rmax={p['rate_max']}")
            print(f"    K={v['K_actual']:.3f}, a_max={v['a_astro_max']:.4f}, "
                  f"exc={v['exc_rate']:.1f}, inh={v['inh_rate']:.1f}, "
                  f"v_min={v['v_exc_min']:.1f}")


if __name__ == "__main__":
    main()
