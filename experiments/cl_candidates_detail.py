"""Detailed per-domain analysis of 5 sweet-zone candidates (PATCH-CL-01b §1).

Запускает 5 кандидатов из reanalyze 1024 точек:
  #1: K=25%, exc=49.7, w_in=2.0, w_ie=0.2, w_ee=0.1, cp=0.4, rmax=115
  #2: K=24%, exc=48.9, w_in=2.0, w_ie=0.5, w_ee=0.3, cp=0.6, rmax=115
  #3: K=24%, exc=47.8, w_in=1.0, w_ie=0.5, w_ee=0.5, cp=0.6, rmax=150
  #4: K=23%, exc=46.2, w_in=1.0, w_ie=0.2, w_ee=0.3, cp=0.4, rmax=115
  #5: K=15%, exc=30.9, w_in=1.0, w_ie=0.2, w_ee=0.3, cp=0.25, rmax=150

На каждую точку:
  - 5 MNIST samples × 1000мс
  - Запись per-domain тензоров (Ca, a_astro) каждые 100мс
  - Per-domain spike-counts суммируются по всему прогону

Output: results/etap_cl/candidates_detail.json с полными per-domain
данными.

Wall-time: 5 × 5 × 1000мс × ~0.01 c/мс = ~250 сек GPU ≈ 5 минут.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_candidates_detail

Отклонение от PATCH-CL-01b §1.1: per-step `v_min.item()`
(50000 GPU↔CPU sync/кандидат) заменено на on-device tensor-accumulator
через `torch.minimum` + единичный `.item()` в конце. Тот же фикс, что
в cl_sanity.py и cl_sweep.py. Численная корректность сохранена.
"""

from __future__ import annotations

import copy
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


# --- 5 кандидатов ---
CANDIDATES = [
    {"id": 1, "label": "K25_exc49",
     "w_input": 2.0, "w_inh_exc": 0.2, "w_exc_exc": 0.1, "input_cp": 0.4, "rate_max": 115.0},
    {"id": 2, "label": "K24_exc49",
     "w_input": 2.0, "w_inh_exc": 0.5, "w_exc_exc": 0.3, "input_cp": 0.6, "rate_max": 115.0},
    {"id": 3, "label": "K24_exc48",
     "w_input": 1.0, "w_inh_exc": 0.5, "w_exc_exc": 0.5, "input_cp": 0.6, "rate_max": 150.0},
    {"id": 4, "label": "K23_exc46",
     "w_input": 1.0, "w_inh_exc": 0.2, "w_exc_exc": 0.3, "input_cp": 0.4, "rate_max": 115.0},
    {"id": 5, "label": "K15_exc31",
     "w_input": 1.0, "w_inh_exc": 0.2, "w_exc_exc": 0.3, "input_cp": 0.25, "rate_max": 150.0},
]

# --- Параметры прогона ---
N_SAMPLES = 5
T_PER_SAMPLE_MS = 1000.0  # 1 сек — даём mGluR ~39% steady-state
SNAPSHOT_INTERVAL_MS = 100.0  # снэпшот Ca/a_astro каждые 100мс
SEED = 42

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
RESULTS_PATH = RESULTS_DIR / "candidates_detail.json"


def run_candidate(candidate: dict, base_cfg: dict, mnist_images: torch.Tensor,
                   device: str) -> dict:
    """Прогнать одного кандидата с полной per-domain записью."""
    cfg = copy.deepcopy(base_cfg)
    cfg["_override_input_w_mean"] = candidate["w_input"]
    cfg["_override_input_inh_w_mean"] = candidate["w_input"]
    cfg["_override_input_conn_prob"] = candidate["input_cp"]
    cfg["_override_w_inh_exc"] = candidate["w_inh_exc"]
    cfg["_override_w_exc_exc"] = candidate["w_exc_exc"]

    torch.manual_seed(SEED)
    model = ACMSNNNetwork(cfg).to(device)
    model.eval()
    model.reset()

    encoder = PoissonEncoder(
        rate_min=10.0,
        rate_max=candidate["rate_max"],
        dt=cfg["simulation"]["dt"],
    )

    rng_input = torch.Generator(device="cpu").manual_seed(SEED + 1)

    n_steps_per_sample = int(round(T_PER_SAMPLE_MS / cfg["simulation"]["dt"]))
    snapshot_every = int(round(SNAPSHOT_INTERVAL_MS / cfg["simulation"]["dt"]))
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    n_astro = model.astrocytes.n_astrocytes
    domain_size = cfg["architecture"]["astrocyte_domain_size"]
    n_per_domain = domain_size ** 2  # 16

    # --- Аккумуляторы ---
    spike_counts_exc = torch.zeros(n_exc, device=device)
    spike_counts_inh = torch.zeros(n_inh, device=device)

    # v_min на device — снимает 50000 sync/кандидат
    v_exc_min_acc = torch.full((), float("inf"), device=device)

    # Snapshots Ca и a_astro каждые 100мс (это нужные CPU-копии, оставляем)
    ca_snapshots = []
    a_astro_snapshots = []
    snapshot_times_ms = []

    with torch.no_grad():
        for sample_i in range(N_SAMPLES):
            spikes_in = encoder.encode(
                mnist_images[sample_i], T_ms=T_PER_SAMPLE_MS, generator=rng_input
            ).to(device)

            for t in range(n_steps_per_sample):
                model.step(spikes_in[t], learn=False)
                spike_counts_exc += model.exc_spikes_prev
                spike_counts_inh += model.inh_spikes_prev

                v_exc_min_acc = torch.minimum(
                    v_exc_min_acc, model.exc_neurons.v.min())

                # Snapshot every SNAPSHOT_INTERVAL_MS
                if t % snapshot_every == 0:
                    ca_snapshots.append(model.astrocytes.ca.detach().cpu().clone())
                    a_astro_snapshots.append(model.astrocytes.a_astro.detach().cpu().clone())
                    snapshot_times_ms.append(
                        sample_i * T_PER_SAMPLE_MS + t * cfg["simulation"]["dt"]
                    )

    if device == "cuda":
        torch.cuda.synchronize()

    v_exc_min = v_exc_min_acc.item()

    # --- Финальный per-domain расчёт ---
    total_time_ms = N_SAMPLES * T_PER_SAMPLE_MS

    # Per-neuron rates
    exc_rates_per_neuron = (spike_counts_exc / (total_time_ms / 1000.0)).cpu().numpy().tolist()
    inh_rates_per_neuron = (spike_counts_inh / (total_time_ms / 1000.0)).cpu().numpy().tolist()

    # Per-domain агрегация спайков exc через domain_map
    domain_map = model.astrocytes.domain_map.cpu()
    spike_counts_per_domain = torch.zeros(n_astro)
    spike_counts_per_domain.scatter_add_(0, domain_map, spike_counts_exc.cpu())
    rates_per_domain = (spike_counts_per_domain / n_per_domain / (total_time_ms / 1000.0)).numpy().tolist()

    # Финальные Ca / a_astro
    final_ca = model.astrocytes.ca.cpu().numpy().tolist()
    final_a_astro = model.astrocytes.a_astro.cpu().numpy().tolist()

    # Расчёт K (доля активных доменов)
    ca_threshold = cfg["astrocytes"]["ca_threshold"]
    K_actual = sum(1 for c in final_ca if c >= ca_threshold) / n_astro
    K_predicted = max(0, (sum(final_ca) / n_astro - 0.05) / 0.85)

    # NaN/Inf check
    has_nan = False
    for tns in model.state_dict().values():
        if torch.isnan(tns).any() or torch.isinf(tns).any():
            has_nan = True
            break

    result = {
        "candidate_id": candidate["id"],
        "label": candidate["label"],
        "params": {k: candidate[k] for k in ("w_input", "w_inh_exc", "w_exc_exc", "input_cp", "rate_max")},
        "summary": {
            "exc_rate_mean": sum(exc_rates_per_neuron) / n_exc,
            "inh_rate_mean": sum(inh_rates_per_neuron) / n_inh,
            "exc_rate_std": float(torch.tensor(exc_rates_per_neuron).std()),
            "inh_rate_std": float(torch.tensor(inh_rates_per_neuron).std()),
            "ca_mean": sum(final_ca) / n_astro,
            "ca_max": max(final_ca),
            "ca_min": min(final_ca),
            "a_astro_mean": sum(final_a_astro) / n_astro,
            "a_astro_max": max(final_a_astro),
            "v_exc_min": v_exc_min,
            "K_actual": K_actual,
            "K_predicted_from_mean": K_predicted,
            "n_domains_active": int(K_actual * n_astro),
            "has_nan_inf": has_nan,
        },
        "per_domain": {
            "ca_final": final_ca,
            "a_astro_final": final_a_astro,
            "exc_rate_per_domain_hz": rates_per_domain,
        },
        "per_neuron_summary": {
            "exc_rate_top10": sorted(exc_rates_per_neuron, reverse=True)[:10],
            "exc_rate_bottom10": sorted(exc_rates_per_neuron)[:10],
            "inh_rate_top10": sorted(inh_rates_per_neuron, reverse=True)[:10],
            "n_silent_exc": sum(1 for r in exc_rates_per_neuron if r < 0.1),
            "n_active_exc": sum(1 for r in exc_rates_per_neuron if r >= 1.0),
        },
        "time_evolution": {
            "snapshot_times_ms": snapshot_times_ms,
            "ca_mean_over_time": [c.mean().item() for c in ca_snapshots],
            "ca_max_over_time": [c.max().item() for c in ca_snapshots],
            "a_astro_mean_over_time": [a.mean().item() for a in a_astro_snapshots],
            "a_astro_max_over_time": [a.max().item() for a in a_astro_snapshots],
            "ca_snapshots": [c.numpy().tolist() for c in ca_snapshots],
            "a_astro_snapshots": [a.numpy().tolist() for a in a_astro_snapshots],
        },
    }

    # Cleanup
    del model
    import gc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="configs/cl_mnist_28.yaml")
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["monitoring"]["enabled"] = False
    base_cfg["runtime"]["device"] = args.device

    print(f"[INFO] Device: {args.device}")
    print(f"[INFO] N candidates: {len(CANDIDATES)}")
    print(f"[INFO] Per candidate: {N_SAMPLES} samples x {T_PER_SAMPLE_MS} ms")

    print("[INFO] Loading MNIST...")
    mnist_images = load_mnist_samples(n_samples=N_SAMPLES, seed=SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []

    t0 = time.perf_counter()
    for i, cand in enumerate(CANDIDATES, 1):
        print(f"\n=== Candidate {cand['id']} ({cand['label']}) ===")
        print(f"  Params: {cand}")
        t_cand_start = time.perf_counter()
        result = run_candidate(cand, base_cfg, mnist_images, args.device)
        t_cand = time.perf_counter() - t_cand_start
        s = result["summary"]
        print(f"  Wall: {t_cand:.1f} s")
        print(f"  exc_rate={s['exc_rate_mean']:.2f}+-{s['exc_rate_std']:.2f}, "
              f"inh_rate={s['inh_rate_mean']:.2f}+-{s['inh_rate_std']:.2f}")
        print(f"  ca: mean={s['ca_mean']:.4f}, max={s['ca_max']:.4f}, min={s['ca_min']:.4f}")
        print(f"  a_astro: mean={s['a_astro_mean']:.4f}, max={s['a_astro_max']:.4f}")
        print(f"  K_actual={s['K_actual']:.3f} ({s['n_domains_active']}/196), K_pred={s['K_predicted_from_mean']:.3f}")
        print(f"  v_exc_min={s['v_exc_min']:.2f} mV")
        all_results.append(result)

    elapsed = time.perf_counter() - t0
    print(f"\n[INFO] All candidates done in {elapsed:.1f} s = {elapsed/60:.2f} min")

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"candidates": all_results, "n_samples": N_SAMPLES,
                   "t_per_sample_ms": T_PER_SAMPLE_MS, "seed": SEED}, f, indent=2)
    print(f"[INFO] Results saved: {RESULTS_PATH}")

    print("\n=== Summary table ===")
    print(f"{'ID':<3}{'label':<15}{'exc':>8}{'inh':>8}{'K_act':>8}{'K_pred':>8}{'a_max':>8}{'v_min':>8}")
    for r in all_results:
        s = r["summary"]
        print(f"{r['candidate_id']:<3}{r['label']:<15}"
              f"{s['exc_rate_mean']:>8.2f}{s['inh_rate_mean']:>8.2f}"
              f"{s['K_actual']:>8.3f}{s['K_predicted_from_mean']:>8.3f}"
              f"{s['a_astro_max']:>8.4f}{s['v_exc_min']:>8.1f}")


if __name__ == "__main__":
    main()
