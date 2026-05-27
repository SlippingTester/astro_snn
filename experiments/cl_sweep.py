"""5D parameter sweep for cl_mnist_28 (PATCH-CL-01).

Sweep по:
  w_input   in {0.5, 1.0, 1.5, 2.0}
  w_inh_exc in {0.2, 0.5, 1.0, 1.5}
  w_exc_exc in {0.1, 0.3, 0.5, 0.8}
  input_cp  in {0.1, 0.25, 0.4, 0.6}
  rate_max  in {50, 80, 115, 150}

Итого 4^5 = 1024 точки.

На каждую точку:
  - build модели с overrides
  - 5 MNIST samples × 200 мс на GPU
  - сбор метрик: exc_rate, inh_rate, ca_mean, a_astro_mean, v_exc_min

Checkpoint каждые 32 точки -> results/etap_cl/sweep_checkpoint.json.
Resume автоматический при повторном запуске.

Wall-time: ~5.8 часа на RTX 5060 Ti.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_sweep

Отклонения от PATCH-CL-01 §3.1:
    - per-step `.item()` (3 sync × 10000 steps × 1024 points = 30M sync)
      заменено на tensor-аккумуляторы на device + 3 sync/point после inner
      loop. Аккумуляторы: spikes_exc_acc, spikes_inh_acc, v_exc_min_acc
      (через `torch.minimum`). Тот же фикс, что в cl_sanity.py — снимает
      артефактный overhead GPU↔CPU sync без изменения метрик.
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


# --- Sweep grid ---
SWEEP_GRID = {
    "w_input":    [0.5, 1.0, 1.5, 2.0],
    "w_inh_exc":  [0.2, 0.5, 1.0, 1.5],
    "w_exc_exc":  [0.1, 0.3, 0.5, 0.8],
    "input_cp":   [0.1, 0.25, 0.4, 0.6],
    "rate_max":   [50.0, 80.0, 115.0, 150.0],
}

# --- Constants ---
N_SAMPLES = 5
T_PER_SAMPLE_MS = 200.0
SEED = 42
CHECKPOINT_EVERY = 32
RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
CHECKPOINT_PATH = RESULTS_DIR / "sweep_checkpoint.json"
FINAL_RESULTS_PATH = RESULTS_DIR / "sweep_results.json"


def make_point_key(point: dict) -> str:
    """Уникальный ключ точки для resume-логики.

    Сортируем по имени параметра, исключаем служебный _key (если есть).
    """
    items = sorted((k, v) for k, v in point.items() if not k.startswith("_"))
    return "|".join(f"{k}={v}" for k, v in items)


def run_one_point(
    point: dict,
    base_cfg: dict,
    mnist_images: torch.Tensor,
    device: str,
) -> dict:
    """Прогнать одну точку sweep. Возвращает dict с метриками."""
    cfg = copy.deepcopy(base_cfg)
    # Apply overrides
    cfg["_override_input_w_mean"] = point["w_input"]
    cfg["_override_input_inh_w_mean"] = point["w_input"]
    cfg["_override_input_conn_prob"] = point["input_cp"]
    cfg["_override_w_inh_exc"] = point["w_inh_exc"]
    cfg["_override_w_exc_exc"] = point["w_exc_exc"]
    # w_exc_inh оставляем default (2.0 hardcoded) — sweep по 5 параметрам.

    torch.manual_seed(SEED)
    model = ACMSNNNetwork(cfg).to(device)
    model.eval()

    encoder = PoissonEncoder(
        rate_min=10.0,
        rate_max=point["rate_max"],
        dt=cfg["simulation"]["dt"],
    )

    model.reset()
    rng_input = torch.Generator(device="cpu").manual_seed(SEED + 1)

    n_steps_per_sample = int(round(T_PER_SAMPLE_MS / cfg["simulation"]["dt"]))
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]

    # На-устройстве аккумуляторы — single .item() в самом конце вместо
    # 3 sync/step. См. отклонение в шапке файла.
    spikes_exc_acc = torch.zeros((), device=device)
    spikes_inh_acc = torch.zeros((), device=device)
    v_exc_min_acc = torch.full((), float("inf"), device=device)

    with torch.no_grad():
        for i in range(N_SAMPLES):
            spikes_in = encoder.encode(
                mnist_images[i], T_ms=T_PER_SAMPLE_MS, generator=rng_input
            ).to(device)

            for t in range(n_steps_per_sample):
                model.step(spikes_in[t], learn=False)
                # exc_spikes_prev / inh_spikes_prev — буферы со свежими
                # спайками шага (acm_snn.py:456-457).
                spikes_exc_acc += model.exc_spikes_prev.sum()
                spikes_inh_acc += model.inh_spikes_prev.sum()
                v_exc_min_acc = torch.minimum(
                    v_exc_min_acc, model.exc_neurons.v.min())

    if device == "cuda":
        torch.cuda.synchronize()

    # 3 sync на точку — финальные .item().
    total_spikes_exc = spikes_exc_acc.item()
    total_spikes_inh = spikes_inh_acc.item()
    v_exc_min = v_exc_min_acc.item()

    total_time_ms = N_SAMPLES * T_PER_SAMPLE_MS
    exc_rate = total_spikes_exc / (n_exc * total_time_ms / 1000.0)
    inh_rate = total_spikes_inh / (n_inh * total_time_ms / 1000.0)
    ca_mean = model.astrocytes.ca.mean().item()
    a_astro_mean = model.astrocytes.a_astro.mean().item()

    # NaN/Inf check
    has_nan = False
    for t in model.state_dict().values():
        if torch.isnan(t).any() or torch.isinf(t).any():
            has_nan = True
            break

    # Cleanup
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        **{k: v for k, v in point.items() if not k.startswith("_")},
        "_key": point.get("_key", make_point_key(point)),
        "exc_rate": exc_rate,
        "inh_rate": inh_rate,
        "ca_mean": ca_mean,
        "a_astro_mean": a_astro_mean,
        "v_exc_min": v_exc_min,
        "has_nan_inf": has_nan,
    }


def load_checkpoint() -> dict[str, dict]:
    """Загрузить результаты предыдущего прогона. dict[point_key] = result."""
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {r["_key"]: r for r in data["results"]}
    return {}


def save_checkpoint(all_results: list[dict]) -> None:
    """Сохранить результаты атомарно (через tmp + replace)."""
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
    parser = argparse.ArgumentParser(description="5D sweep cl_mnist_28")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument(
        "--config", default="configs/cl_mnist_28.yaml",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Игнорировать checkpoint, начать с нуля",
    )
    args = parser.parse_args()

    # Load base cfg
    cfg_path = REPO_ROOT / args.config
    if not cfg_path.exists():
        print(f"[ERROR] Config not found: {cfg_path}")
        sys.exit(1)
    with open(cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["monitoring"]["enabled"] = False
    base_cfg["runtime"]["device"] = args.device

    # Sanity device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] cuda requested but not available")
        sys.exit(1)

    # Generate all points
    keys = list(SWEEP_GRID.keys())
    all_points = []
    for combo in itertools.product(*[SWEEP_GRID[k] for k in keys]):
        point = dict(zip(keys, combo))
        point["_key"] = make_point_key(point)
        all_points.append(point)
    n_total = len(all_points)
    print(f"[INFO] Total points: {n_total}")

    # Load checkpoint
    done = {} if args.fresh else load_checkpoint()
    print(f"[INFO] Resuming with {len(done)} points already done")

    pending = [p for p in all_points if p["_key"] not in done]
    print(f"[INFO] Pending: {len(pending)} points")

    # Load MNIST once
    print("[INFO] Loading MNIST samples...")
    mnist_images = load_mnist_samples(n_samples=N_SAMPLES, seed=SEED)

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Sweep loop
    all_results = list(done.values())
    t_sweep_start = time.perf_counter()

    for i, point in enumerate(pending):
        t_point_start = time.perf_counter()
        try:
            result = run_one_point(point, base_cfg, mnist_images, args.device)
        except Exception as e:
            print(f"[ERROR] Point {point['_key']} failed: "
                  f"{type(e).__name__}: {e}")
            result = {
                **{k: v for k, v in point.items() if not k.startswith("_")},
                "_key": point["_key"],
                "error": str(e),
                "has_nan_inf": True,
            }

        all_results.append(result)
        t_point = time.perf_counter() - t_point_start
        done_total = len(all_results)

        # Прогресс каждые 8 точек
        if done_total % 8 == 0 or done_total == n_total:
            elapsed = time.perf_counter() - t_sweep_start
            n_new_done = max(1, done_total - len(done))
            eta = (elapsed / n_new_done) * (n_total - done_total)
            print(
                f"  [{done_total:4d}/{n_total}] {t_point:.1f} s | "
                f"elapsed {elapsed/60:.1f} min | ETA {eta/60:.1f} min | "
                f"point: {point['_key']} | "
                f"exc={result.get('exc_rate', float('nan')):.2f} Hz"
            )

        # Checkpoint каждые CHECKPOINT_EVERY точек
        if done_total % CHECKPOINT_EVERY == 0:
            t_ckpt0 = time.perf_counter()
            save_checkpoint(all_results)
            print(f"  [CKPT] saved at {done_total} points "
                  f"(write took {time.perf_counter()-t_ckpt0:.2f}s)")

    # Финальное сохранение
    save_checkpoint(all_results)

    # Копия в final
    with open(FINAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "grid": SWEEP_GRID,
                "n_total": n_total,
                "n_done": len(all_results),
                "results": all_results,
            },
            f, indent=2,
        )

    elapsed = time.perf_counter() - t_sweep_start
    print(f"\n[INFO] Sweep complete: {len(all_results)} points in "
          f"{elapsed/60:.1f} min")
    print(f"[INFO] Final results: {FINAL_RESULTS_PATH}")

    if args.device == "cuda":
        mem_peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"[INFO] VRAM peak: {mem_peak:.1f} MiB")


if __name__ == "__main__":
    main()
