"""Микро-бенчмарк: измерить steps/sec для MNIST sweet point при dt=0.1 и dt=0.5.

Не запускает CL — только steps/sec, чтобы оценить wall-time гейта.
"""
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import yaml

sys.path.insert(0, ".")
from network.acm_snn import ACMSNNNetwork


def bench(dt: float, n_steps: int = 2000, n_warmup: int = 50) -> dict:
    with open("configs/cl_mnist_28_sweet.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = "cuda"
    cfg["simulation"]["dt"] = dt
    cfg["monitoring"]["enabled"] = False
    cfg["astrocytes"]["gamma"] = 1.0

    torch.manual_seed(42)
    torch.cuda.empty_cache()
    model = ACMSNNNetwork(cfg).to("cuda")
    n_input = cfg["architecture"]["n_input"]

    x = (torch.rand(n_input, device="cuda") < 0.1).float()

    with torch.no_grad():
        for _ in range(n_warmup):
            model.step(x, learn=True)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_steps):
            model.step(x, learn=True)
    torch.cuda.synchronize()
    dt_wall = time.perf_counter() - t0

    sps = n_steps / dt_wall

    # Финальный sanity
    ca_has_nan = torch.isnan(model.astrocytes.ca).any().item()
    w_has_nan = torch.isnan(model.syn_exc_exc.w_eff).any().item()
    v_has_nan = torch.isnan(model.exc_neurons.v).any().item()

    return {
        "dt": dt,
        "n_steps": n_steps,
        "wall_s": round(dt_wall, 2),
        "sps": round(sps, 1),
        "n_input": n_input,
        "n_exc": cfg["architecture"]["n_excitatory"],
        "ca_nan": ca_has_nan,
        "w_eff_nan": w_has_nan,
        "v_nan": v_has_nan,
        "ca_mean_final": float(model.astrocytes.ca.mean().item()),
        "v_mean_final": float(model.exc_neurons.v.mean().item()),
    }


# План CL прогона (cl_full_run.py constants):
#   T_active=100ms × (50 warmup + 1000 train + 200 test) × 5 tasks = 625,000 ms
#   при dt=0.1 → 6,250,000 шагов
#   при dt=0.5 → 1,250,000 шагов
CL_SIM_MS = 100.0 * (50 + 1000 + 200) * 5  # total sim ms across 5 tasks

print("=" * 60)
print("Bench MNIST sweet point (cl_mnist_28_sweet) — steps/sec")
print("=" * 60)
for dt in [0.1, 0.5]:
    print(f"\n--- dt={dt} ms ---")
    r = bench(dt=dt, n_steps=2000)
    n_steps_cl = int(round(CL_SIM_MS / dt))
    eta_min = n_steps_cl / r["sps"] / 60
    print(f"  wall={r['wall_s']}s  sps={r['sps']}  "
          f"ca={r['ca_mean_final']:.4f}  v={r['v_mean_final']:.2f}  "
          f"nan? ca={r['ca_nan']} w_eff={r['w_eff_nan']} v={r['v_nan']}")
    print(f"  Full CL run (5 tasks × 1250 samples) = {n_steps_cl:,} steps "
          f"→ {eta_min:.0f} min wall")

    torch.cuda.empty_cache()

print("\n" + "=" * 60)
print(f"CL total sim time per gamma+seed: {CL_SIM_MS:.0f} ms")
