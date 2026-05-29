"""PATCH-DVS-00 Часть 3: DVS128 Gesture данные → recon/data_report.md"""
import json
import sys
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

OUT_MD = Path("results/etap_dvs/recon/data_report.md")
OUT_MD.parent.mkdir(parents=True, exist_ok=True)
lines: list[str] = ["# DVS128 Gesture — Recon Report\n"]

# 3.1. tonic
try:
    import tonic
    lines.append(f"## tonic\n- version: `{tonic.__version__}`\n")
    print(f"[OK] tonic {tonic.__version__}")
except Exception:
    tb = traceback.format_exc()
    lines.append(f"## tonic\n- **FAILED**\n```\n{tb}\n```\n")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("[STOP] tonic install failed")
    sys.exit(1)

# 3.2. Download
SAVE_DIR = Path("D:/Fyodor/data/dvs")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
lines.append(f"## Download\n- save_to: `{SAVE_DIR}`\n")

print("[..] Downloading train split...")
trainset = tonic.datasets.DVSGesture(save_to=str(SAVE_DIR), train=True)
print("[..] Downloading test split...")
testset = tonic.datasets.DVSGesture(save_to=str(SAVE_DIR), train=False)

def dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9

ds_gb = dir_size_gb(SAVE_DIR)
lines.append(f"- on-disk: **{ds_gb:.2f} GB**\n"
             f"- train samples: **{len(trainset)}**\n"
             f"- test  samples: **{len(testset)}**\n")
print(f"[OK] train={len(trainset)} test={len(testset)} disk={ds_gb:.2f} GB")

# Sensor size
sens = trainset.sensor_size
lines.append(f"- sensor_size: `{sens}` (W, H, P)\n")

# 3.3. Inspect 5 samples
lines.append("## Sample inspection (5 train samples)\n")
lines.append("| idx | label | n_events | x range | y range | p uniq | "
             "t range (µs) | duration (ms) |")
lines.append("|---|---|---|---|---|---|---|---|")

samples_info: list[dict] = []
for i in range(5):
    ev, lbl = trainset[i]
    x_min, x_max = int(ev["x"].min()), int(ev["x"].max())
    y_min, y_max = int(ev["y"].min()), int(ev["y"].max())
    p_uniq = sorted(set(int(p) for p in ev["p"].tolist()))
    t_min, t_max = int(ev["t"].min()), int(ev["t"].max())
    dur_ms = (t_max - t_min) / 1000.0
    n_ev = int(len(ev))
    lines.append(f"| {i} | {lbl} | {n_ev} | [{x_min},{x_max}] | "
                 f"[{y_min},{y_max}] | {p_uniq} | "
                 f"[{t_min},{t_max}] | {dur_ms:.0f} |")
    samples_info.append({
        "idx": i, "label": int(lbl), "n_events": n_ev,
        "duration_ms": dur_ms, "p_unique": p_uniq,
        "x_range": [x_min, x_max], "y_range": [y_min, y_max],
    })
    print(f"  sample {i}: lbl={lbl} events={n_ev} dur={dur_ms:.0f}ms p={p_uniq}")

# 3.4. Class distribution
from collections import Counter
def class_dist(ds):
    c = Counter()
    for i in range(len(ds)):
        _, lbl = ds[i]
        c[int(lbl)] += 1
    return c

print("[..] Train class distribution...")
train_dist = class_dist(trainset)
print("[..] Test class distribution...")
test_dist = class_dist(testset)

lines.append("\n## Class distribution\n")
lines.append("| class | train | test |\n|---|---|---|")
all_classes = sorted(set(train_dist) | set(test_dist))
for c in all_classes:
    lines.append(f"| {c} | {train_dist.get(c, 0)} | {test_dist.get(c, 0)} |")
lines.append(f"| **total** | **{sum(train_dist.values())}** | "
             f"**{sum(test_dist.values())}** |")
lines.append(f"\nЧисло классов: **{len(all_classes)}**\n")

OUT_MD.write_text("\n".join(lines), encoding="utf-8")

# JSON dump for downstream
json_out = Path("results/etap_dvs/recon/data_summary.json")
json_out.write_text(json.dumps({
    "tonic_version": tonic.__version__,
    "save_to": str(SAVE_DIR),
    "disk_gb": ds_gb,
    "train_n": len(trainset),
    "test_n": len(testset),
    "sensor_size": list(sens),
    "samples": samples_info,
    "train_dist": dict(train_dist),
    "test_dist": dict(test_dist),
}, indent=2))

print(f"[OK] {OUT_MD}")
print(f"[OK] {json_out}")
