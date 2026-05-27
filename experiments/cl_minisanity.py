"""Быстрая проверка физиологии CL-конфига (N samples x T ms).

Используется как pre-flight перед долгим прогоном. Проверяет:
  - сеть строится без ошибок
  - нет NaN/Inf
  - exc_rate в допустимом диапазоне [0.5, 200] Hz
  - v_exc_mean > -200 mV (нет runaway hyperpolarization)

Выход:
  exit 0 -- метрики удовлетворительные
  exit 1 -- что-то не так (см. [FAIL] строки)

Последняя строка stdout содержит машиночитаемый JSON:
  METRICS_JSON: {...}  -- используется cl_gamma_alpha_sweep.py

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_minisanity --device cuda
    .venv\\Scripts\\python.exe -m experiments.cl_minisanity --device cuda ^
        --config configs/cl_mnist_28_sweet.yaml --domain-layout block2d ^
        --gamma 1.0 --alpha 5.0
"""
from __future__ import annotations

import argparse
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
from data.mnist_split import SplitMNIST

# --- Пороги PASS/FAIL ---
EXC_RATE_MIN = 0.5    # Hz  -- ниже: сеть мертва
EXC_RATE_MAX = 200.0  # Hz  -- выше: avalanche / runaway
V_EXC_MIN    = -200.0 # mV  -- ниже: runaway hyperpolarization


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="configs/cl_mnist_28_sweet.yaml")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Override astrocytes.gamma")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Override astrocytes.alpha (Ca2+ gain per spike)")
    parser.add_argument("--domain-layout", default=None,
                        choices=["linear", "block2d"],
                        help="Override _domain_layout")
    parser.add_argument("--n-samples", type=int, default=10,
                        help="Number of MNIST samples to run")
    parser.add_argument("--t-per-sample", type=float, default=100.0,
                        help="ms per sample")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    if not cfg_path.exists():
        print(f"[ERROR] Config not found: {cfg_path}")
        sys.exit(1)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["runtime"]["device"] = args.device
    cfg["monitoring"]["enabled"] = False
    if args.gamma is not None:
        cfg["astrocytes"]["gamma"] = args.gamma
    if args.alpha is not None:
        cfg["astrocytes"]["alpha"] = args.alpha
    if args.domain_layout is not None:
        cfg["_domain_layout"] = args.domain_layout

    gamma_eff  = cfg["astrocytes"]["gamma"]
    alpha_eff  = cfg["astrocytes"]["alpha"]
    layout_eff = cfg.get("_domain_layout", "linear")

    print(f"[MINISANITY] config={args.config}  gamma={gamma_eff}  alpha={alpha_eff}  "
          f"layout={layout_eff}  n={args.n_samples}x{args.t_per_sample}ms  "
          f"device={args.device}")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] CUDA not available")
        sys.exit(1)

    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    try:
        model = ACMSNNNetwork(cfg).to(args.device)
    except Exception as e:
        print(f"[FAIL] Build error: {e}")
        sys.exit(1)
    t_build = time.perf_counter() - t0
    print(f"  build={t_build:.2f}s")

    splits = SplitMNIST(n_train_per_task=max(args.n_samples, 10),
                        n_test_per_task=4, seed=args.seed)
    imgs, _ = splits.get_train(0)
    imgs = imgs[:args.n_samples]

    encoder = PoissonEncoder(rate_min=10.0, rate_max=115.0, dt=cfg["simulation"]["dt"])
    rng = torch.Generator(device="cpu").manual_seed(args.seed + 1)

    model.reset()
    total_exc_spikes = torch.zeros((), device=args.device)

    t_run = time.perf_counter()
    with torch.no_grad():
        for i in range(args.n_samples):
            spk_in = encoder.encode(imgs[i], T_ms=args.t_per_sample,
                                    generator=rng).to(args.device)
            for t in range(spk_in.shape[0]):
                model.step(spk_in[t], learn=False)
                total_exc_spikes += model.exc_spikes_prev.sum()
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_run = time.perf_counter() - t_run

    n_exc   = cfg["architecture"]["n_excitatory"]
    total_ms = args.n_samples * args.t_per_sample
    exc_rate = total_exc_spikes.item() / (n_exc * total_ms / 1000.0)

    ca     = model.astrocytes.ca.detach().cpu()
    a      = model.astrocytes.a_astro.detach().cpu()
    v_exc  = model.exc_neurons.v.detach().cpu()
    w_base = model.syn_exc_exc.w_base.detach().cpu()

    ca_mean    = ca.mean().item()
    ca_max     = ca.max().item()
    a_max      = a.max().item()
    v_mean     = v_exc.mean().item()
    K_domains  = int((ca >= cfg["astrocytes"]["ca_threshold"]).sum().item())
    n_astro    = model.astrocytes.n_astrocytes
    wb_mean    = w_base.mean().item()
    wb_std     = w_base.std().item()
    wb_max     = w_base.max().item()

    has_nan = any(
        torch.isnan(p).any() or torch.isinf(p).any()
        for p in model.state_dict().values()
    )

    print(f"  exc_rate={exc_rate:.2f} Hz  ca_mean={ca_mean:.3f}  ca_max={ca_max:.3f}  "
          f"a_max={a_max:.3f}  K={K_domains}/{n_astro}  v_exc={v_mean:.1f}mV  "
          f"wb_mean={wb_mean:.4f}  wb_std={wb_std:.4f}  wb_max={wb_max:.4f}  "
          f"NaN={has_nan}  wall={t_run:.1f}s")

    # --- PASS/FAIL ---
    checks = [
        ("no NaN/Inf",              not has_nan),
        (f"exc_rate [{EXC_RATE_MIN},{EXC_RATE_MAX}] Hz",
         EXC_RATE_MIN <= exc_rate <= EXC_RATE_MAX),
        (f"v_exc > {V_EXC_MIN} mV", v_mean > V_EXC_MIN),
    ]
    n_pass = sum(1 for _, p in checks if p)
    for name, p in checks:
        print(f"  [{'PASS' if p else 'FAIL'}] {name}")

    ok = n_pass == len(checks)
    print(f"[MINISANITY] {'OK' if ok else 'FAIL'} ({n_pass}/{len(checks)})")

    # Машиночитаемый итог для sweep-скрипта
    summary = {
        "gamma": gamma_eff, "alpha": alpha_eff, "layout": layout_eff,
        "exc_rate": round(exc_rate, 3),
        "ca_mean": round(ca_mean, 4), "ca_max": round(ca_max, 4),
        "K": K_domains, "n_astro": n_astro,
        "a_max": round(a_max, 4),
        "v_exc": round(v_mean, 2),
        "wb_mean": round(wb_mean, 5), "wb_std": round(wb_std, 5),
        "has_nan": has_nan, "ok": ok,
    }
    print(f"METRICS_JSON: {json.dumps(summary)}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
