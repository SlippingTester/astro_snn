"""Одиночный замер VRAM/wall-time — для запуска в subprocess.

Аргументы: --res INT --n-exc INT --B INT --density FLOAT
Печатает результат как JSON в stdout (одна строка).
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from network.acm_snn import ACMSNNNetwork


def build_cfg(res: int, n_exc: int, amp: float = 18.0) -> dict:
    n_input = res * res
    n_inh = n_input
    in_side = res
    exc_side = int(round(n_exc ** 0.5))
    assert exc_side * exc_side == n_exc, f"n_exc {n_exc} не квадрат"
    assert exc_side % in_side == 0, \
        f"exc_side {exc_side} не делится на in_side {in_side}"

    base = ROOT / "configs" / "baseline.yaml"
    with open(base, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["runtime"]["device"]                       = "cuda"
    cfg["architecture"]["n_excitatory"]            = n_exc
    cfg["architecture"]["n_inhibitory"]            = n_inh
    cfg["architecture"]["n_input"]                 = n_input
    cfg["architecture"]["astrocyte_domain_size"]   = 4
    cfg["monitoring"]["enabled"]                   = False
    cfg["_input_mode"]                             = "direct_poisson"
    cfg["_direct_poisson_amp"]                     = amp
    cfg["_domain_layout"]                          = "block2d"
    cfg["astrocytes"]["gamma"]                     = 1.0
    cfg["mgluR"]["use_mgluR"]                      = True
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res",     type=int, required=True)
    p.add_argument("--n-exc",   type=int, required=True)
    p.add_argument("--B",       type=int, required=True)
    p.add_argument("--density", type=float, default=0.10)
    p.add_argument("--n-warmup", type=int, default=5)
    p.add_argument("--n-steps",  type=int, default=100)
    args = p.parse_args()

    info = {
        "res":     args.res,
        "n_input": args.res * args.res,
        "n_exc":   args.n_exc,
        "n_inh":   args.res * args.res,
        "B":       args.B,
        "density": args.density,
        "status":  "?",
    }
    try:
        cfg = build_cfg(args.res, args.n_exc)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = ACMSNNNetwork(cfg).to("cuda")
        torch.cuda.synchronize()
        info["mem_after_build_gb"] = round(
            torch.cuda.memory_allocated() / 1e9, 3)

        info["shapes"] = {
            "syn_exc_exc.w_base": list(model.syn_exc_exc.w_base.shape),
            "syn_exc_exc.w_eff":  list(model.syn_exc_exc.w_eff.shape),
            "syn_exc_exc.mask":   list(model.syn_exc_exc.mask.shape),
            "_dp_mask_exc":       list(model._dp_mask_exc.shape),
            "_dp_mask_inh":       list(model._dp_mask_inh.shape),
        }

        if args.B > 1:
            model.set_batch_size(args.B)
            torch.cuda.synchronize()
            info["mem_after_set_batch_gb"] = round(
                torch.cuda.memory_allocated() / 1e9, 3)
            info["shapes"]["syn_exc_exc.w_eff_batched"] = list(
                model.syn_exc_exc.w_eff.shape)

        n_input = cfg["architecture"]["n_input"]
        shape = (args.B, n_input) if args.B > 1 else (n_input,)
        x = (torch.rand(shape, device="cuda") < args.density).float()

        with torch.no_grad():
            for _ in range(args.n_warmup):
                model.step(x, learn=True)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(args.n_steps):
                model.step(x, learn=True)
        torch.cuda.synchronize()
        dt_wall = time.perf_counter() - t0

        info["peak_mem_gb"]   = round(
            torch.cuda.max_memory_allocated() / 1e9, 3)
        info["steps_per_sec"] = round(args.n_steps / dt_wall, 1)
        info["status"]        = "OK"

    except torch.cuda.OutOfMemoryError as e:
        info["status"] = "OOM"
        info["error"]  = str(e)
    except AssertionError as e:
        info["status"] = "SKIPPED"
        info["reason"] = str(e)
    except Exception:
        info["status"] = "ERR"
        info["error"]  = traceback.format_exc()

    print(json.dumps(info))


if __name__ == "__main__":
    main()
