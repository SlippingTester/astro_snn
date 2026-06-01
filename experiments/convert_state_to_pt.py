"""Convert task_N_state.json → task_N_state.pt (float32 binary).

Reduces load time from ~5 min (1.27 GB JSON parse) to ~5 sec (PyTorch binary).

Usage:
    .venv\Scripts\python.exe -m experiments.convert_state_to_pt
    .venv\Scripts\python.exe -m experiments.convert_state_to_pt --tasks 4
    .venv\Scripts\python.exe -m experiments.convert_state_to_pt --config g00 --tasks 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"

CONFIGS = ["g00", "g10"]
CONFIG_DIRS = {"g00": "cl_full_g00", "g10": "cl_full_g10"}

INT_KEYS = {"_step_counter", "astrocytes.domain_map"}


def convert_file(json_path: Path, pt_path: Path) -> None:
    size_gb = json_path.stat().st_size / 1e9
    print(f"  Loading {json_path.name} ({size_gb:.2f} GB) ...", flush=True)
    t0 = time.perf_counter()
    with open(json_path, encoding="utf-8") as f:
        blob = json.load(f)
    print(f"  JSON parsed in {time.perf_counter()-t0:.1f}s", flush=True)

    data = blob.get("data", {})
    state: dict[str, torch.Tensor] = {}
    for k, v in data.items():
        arr = np.array(v)
        if k in INT_KEYS or arr.dtype.kind in ("i", "u"):
            state[k] = torch.from_numpy(arr.astype(np.int64))
        else:
            state[k] = torch.from_numpy(arr.astype(np.float32))

    t1 = time.perf_counter()
    torch.save(state, pt_path)
    size_mb = pt_path.stat().st_size / 1e6
    print(f"  Saved {pt_path.name} ({size_mb:.0f} MB) in {time.perf_counter()-t1:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert state JSON → PT")
    parser.add_argument("--config", choices=["g00", "g10", "both"], default="both")
    parser.add_argument("--tasks", nargs="+", type=int, default=list(range(5)),
                        help="Which task indices to convert (default: all)")
    args = parser.parse_args()

    configs = ["g00", "g10"] if args.config == "both" else [args.config]

    for cfg in configs:
        cfg_dir = RESULTS_DIR / CONFIG_DIRS[cfg]
        if not cfg_dir.exists():
            print(f"[SKIP] {cfg_dir} not found")
            continue
        print(f"\n=== {cfg} ===")
        for k in args.tasks:
            json_path = cfg_dir / f"task_{k}_state.json"
            pt_path   = cfg_dir / f"task_{k}_state.pt"
            if not json_path.exists():
                print(f"  [SKIP] task_{k}_state.json not found")
                continue
            if pt_path.exists():
                print(f"  [SKIP] task_{k}_state.pt already exists "
                      f"({pt_path.stat().st_size/1e6:.0f} MB)")
                continue
            convert_file(json_path, pt_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
