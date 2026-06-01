"""PATCH-DVS-00 Часть 2: окружение → results/etap_dvs/recon/env.json"""
import json, sys, shutil
from pathlib import Path
import torch

out = {}
out["python_version"] = sys.version
out["torch_version"] = torch.__version__
out["torch_cuda_version"] = torch.version.cuda
out["cuda_available"] = torch.cuda.is_available()
if torch.cuda.is_available():
    out["device_name"] = torch.cuda.get_device_name(0)
    out["device_capability"] = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info(0)
    out["vram_free_gb"]  = round(free  / 1e9, 3)
    out["vram_total_gb"] = round(total / 1e9, 3)
    print(f"[VRAM] free={out['vram_free_gb']:.2f} GB / total={out['vram_total_gb']:.2f} GB")
    if out["vram_free_gb"] < 4.0:
        print("[STOP-A] VRAM < 4 GB — сообщить перед DVS-загрузкой!")
else:
    out["device_name"] = "CPU only"
    print("[WARN] CUDA недоступна")

disk = shutil.disk_usage("D:/")
out["disk_D_free_gb"]  = round(disk.free  / 1e9, 1)
out["disk_D_total_gb"] = round(disk.total / 1e9, 1)
print(f"[Disk D:] free={out['disk_D_free_gb']:.1f} GB")
if out["disk_D_free_gb"] < 10.0:
    print("[STOP-A] Disk < 10 GB — сообщить перед DVS-загрузкой!")

out_path = Path("results/etap_dvs/recon/env.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2))
print(f"[OK] {out_path}")
