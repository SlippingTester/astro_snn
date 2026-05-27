"""5D sweep v2 with per-domain telemetry (PATCH-CL-01b §2).

Сетка 576 точек:
  weight_scale: {0.05, 0.1, 0.2, 0.3} -> (w_exc_inh, w_inh_exc) пары 4:5
    (0.2, 0.25), (0.4, 0.5), (0.8, 1.0), (1.2, 1.5)
  w_input:      {1.0, 1.5, 2.0, 2.8}    # 4 значения
  w_exc_exc:    {0.1, 0.3, 0.5, 0.8}    # 4 значения
  input_cp:     {0.1, 0.25, 0.4}        # 3 значения
  rate_max:     {80, 115, 150}          # 3 значения

Итого: 4 × 4 × 4 × 3 × 3 = 576.

Per-domain телеметрия в JSON:
  - exc_rate_per_domain (среднее по 16 нейронам каждого домена) — 196 значений
  - ca_per_domain (final) — 196 значений
  - a_astro_per_domain (final) — 196 значений

Длительность: 5 samples × 200 мс на точку.
Wall: 576 × ~20 сек = ~3.2 ч на GPU.
Checkpoint каждые 32 точки.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_sweep_v2 --device cuda

Отклонение от PATCH-CL-01b §2.1: per-step `v_min.item()` заменено
на on-device `torch.minimum` accumulator + 1 sync в конце.
Аналогично cl_sanity / cl_sweep / cl_candidates_detail.
"""

from __future__ import annotations

import argparse
import copy
import gc
import itertools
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


# --- 5D grid с пропорцией 4:5 ---
WEIGHT_SCALES = [0.05, 0.1, 0.2, 0.3]  # w_exc_inh = scale*4, w_inh_exc = scale*5
SWEEP_GRID = {
    "weight_scale": WEIGHT_SCALES,
    "w_input":      [1.0, 1.5, 2.0, 2.8],
    "w_exc_exc":    [0.1, 0.3, 0.5, 0.8],
    "input_cp":     [0.1, 0.25, 0.4],
    "rate_max":     [80.0, 115.0, 150.0],
}

N_SAMPLES = 5
T_PER_SAMPLE_MS = 200.0
SEED = 42
CHECKPOINT_EVERY = 32

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
CHECKPOINT_PATH = RESULTS_DIR / "sweep_v2_checkpoint.json"
FINAL_RESULTS_PATH = RESULTS_DIR / "sweep_v2_results.json"


def make_point_key(point: dict) -> str:
    return "|".join(f"{k}={v}" for k, v in sorted(point.items())
                    if k not in ("_key", "w_exc_inh", "w_inh_exc"))


def run_one_point(point: dict, base_cfg: dict, mnist_images: torch.Tensor,
                   device: str) -> dict:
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

    n_steps = int(round(T_PER_SAMPLE_MS / cfg["simulation"]["dt"]))
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    n_astro = model.astrocytes.n_astrocytes
    domain_size = cfg["architecture"]["astrocyte_domain_size"]
    n_per_domain = domain_size ** 2

    # Per-neuron spike counts → агрегация в per-domain
    spike_counts_exc = torch.zeros(n_exc, device=device)
    spike_counts_inh = torch.zeros(n_inh, device=device)
    v_exc_min_acc = torch.full((), float("inf"), device=device)

    with torch.no_grad():
        for s in range(N_SAMPLES):
            spikes_in = encoder.encode(
                mnist_images[s], T_ms=T_PER_SAMPLE_MS, generator=rng_input
            ).to(device)
            for t in range(n_steps):
                model.step(spikes_in[t], learn=False)
                spike_counts_exc += model.exc_spikes_prev
                spike_counts_inh += model.inh_spikes_prev
                v_exc_min_acc = torch.minimum(
                    v_exc_min_acc, model.exc_neurons.v.min())

    if device == "cuda":
        torch.cuda.synchronize()

    v_exc_min = v_exc_min_acc.item()

    total_time_ms = N_SAMPLES * T_PER_SAMPLE_MS
    exc_rate_mean = (spike_counts_exc.sum() / n_exc
                     / (total_time_ms / 1000.0)).item()
    inh_rate_mean = (spike_counts_inh.sum() / n_inh
                     / (total_time_ms / 1000.0)).item()

    # Per-domain rates
    domain_map = model.astrocytes.domain_map.cpu()
    spikes_per_domain = torch.zeros(n_astro)
    spikes_per_domain.scatter_add_(0, domain_map, spike_counts_exc.cpu())
    rates_per_domain = (spikes_per_domain / n_per_domain
                        / (total_time_ms / 1000.0))

    # Per-domain Ca, a_astro (final)
    ca_per_domain = model.astrocytes.ca.cpu()
    a_astro_per_domain = model.astrocytes.a_astro.cpu()

    # K: доля доменов с Ca >= threshold
    ca_threshold = base_cfg["astrocytes"]["ca_threshold"]
    n_active = int((ca_per_domain >= ca_threshold).sum().item())
    K_actual = n_active / n_astro
    K_predicted = max(0.0, (ca_per_domain.mean().item() - 0.05) / 0.85)

    # NaN check
    has_nan = False
    for tns in model.state_dict().values():
        if torch.isnan(tns).any() or torch.isinf(tns).any():
            has_nan = True
            break

    result = {
        **point,
        "w_exc_inh_actual": w_exc_inh,
        "w_inh_exc_actual": w_inh_exc,
        "exc_rate_mean": exc_rate_mean,
        "inh_rate_mean": inh_rate_mean,
        "ca_mean": ca_per_domain.mean().item(),
        "ca_max": ca_per_domain.max().item(),
        "a_astro_mean": a_astro_per_domain.mean().item(),
        "a_astro_max": a_astro_per_domain.max().item(),
        "v_exc_min": v_exc_min,
        "K_actual": K_actual,
        "K_predicted": K_predicted,
        "n_domains_active": n_active,
        "has_nan_inf": has_nan,
        "per_domain": {
            "exc_rate": rates_per_domain.numpy().tolist(),
            "ca": ca_per_domain.numpy().tolist(),
            "a_astro": a_astro_per_domain.numpy().tolist(),
        },
    }

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return result


def load_checkpoint() -> dict[str, dict]:
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {r["_key"]: r for r in data["results"]}
    return {}


def save_checkpoint(all_results: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT_PATH.with_suffix(".tmp")
    payload = {
        "grid": SWEEP_GRID,
        "n_total": len(list(itertools.product(*SWEEP_GRID.values()))),
        "n_done": len(all_results),
        "results": all_results,
    }
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(CHECKPOINT_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="configs/cl_mnist_28.yaml")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["monitoring"]["enabled"] = False
    base_cfg["runtime"]["device"] = args.device

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] cuda requested but not available")
        sys.exit(1)

    keys = list(SWEEP_GRID.keys())
    all_points = []
    for combo in itertools.product(*[SWEEP_GRID[k] for k in keys]):
        point = dict(zip(keys, combo))
        point["_key"] = make_point_key(point)
        all_points.append(point)
    n_total = len(all_points)
    print(f"[INFO] Total points: {n_total}")

    done = {} if args.fresh else load_checkpoint()
    print(f"[INFO] Resuming with {len(done)} done")
    pending = [p for p in all_points if p["_key"] not in done]
    print(f"[INFO] Pending: {len(pending)}")

    print("[INFO] Loading MNIST...")
    mnist_images = load_mnist_samples(n_samples=N_SAMPLES, seed=SEED)

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    all_results = list(done.values())
    t_sweep_start = time.perf_counter()

    for i, point in enumerate(pending):
        t_point_start = time.perf_counter()
        try:
            result = run_one_point(point, base_cfg, mnist_images, args.device)
        except Exception as e:
            print(f"[ERROR] Point {point['_key']}: {type(e).__name__}: {e}")
            result = {**point, "error": str(e), "has_nan_inf": True,
                      "per_domain": {}}

        all_results.append(result)
        t_point = time.perf_counter() - t_point_start
        done_total = len(all_results)

        if done_total % 8 == 0 or done_total == n_total:
            elapsed = time.perf_counter() - t_sweep_start
            n_run = max(1, done_total - len(done))
            eta = (elapsed / n_run) * (n_total - done_total)
            print(
                f"  [{done_total:4d}/{n_total}] {t_point:.1f}s | "
                f"elapsed {elapsed/60:.1f}m | ETA {eta/60:.1f}m | "
                f"K={result.get('K_actual', 0):.2f}, "
                f"exc={result.get('exc_rate_mean', 0):.1f}, "
                f"inh={result.get('inh_rate_mean', 0):.1f}"
            )

        if done_total % CHECKPOINT_EVERY == 0:
            save_checkpoint(all_results)

    save_checkpoint(all_results)

    with open(FINAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "grid": SWEEP_GRID,
            "n_total": n_total, "n_done": len(all_results),
            "results": all_results,
        }, f, indent=2)

    elapsed = time.perf_counter() - t_sweep_start
    print(f"\n[INFO] Sweep complete: {len(all_results)} in "
          f"{elapsed/60:.1f} min")
    print(f"[INFO] Final: {FINAL_RESULTS_PATH}")

    if args.device == "cuda":
        mem_peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"[INFO] VRAM peak: {mem_peak:.1f} MiB")


if __name__ == "__main__":
    main()
