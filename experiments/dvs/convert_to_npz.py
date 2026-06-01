"""PATCH-DVS-00 Часть 3: конвертация DVS Gesture .aedat → сегментированные .npz.

Парсит все .aedat файлы, читает соответствующие *_labels.csv, нарезает
события на индивидуальные жесты (один жест = один .npz).

Выходная структура:
    data/dvs_npz/
    ├── train/
    │   └── g_00000_user01_lab_c01.npz   (одна запись жеста)
    ├── test/
    │   └── g_00000_user24_lab_c11.npz
    ├── metadata.json
    └── gesture_mapping.csv (копия)

Каждый .npz содержит ключи:
  x  — uint8  (n_events,)
  y  — uint8  (n_events,)
  p  — uint8  (n_events,)
  t  — int64  (n_events,)  микросекунды, t[0] нормирован в 0

В корневом metadata.json:
{
  "n_train": ...,
  "n_test": ...,
  "sensor": [128, 128, 2],
  "classes": {1: "hand_clapping", ...},
  "train": [{"path": "...", "class": 1, "user": "user01", "light": "lab",
             "duration_us": 5876111, "n_events": 152341}, ...],
  "test":  [...]
}

Запуск:
    .venv\\Scripts\\python.exe -u -m experiments.dvs.convert_to_npz
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from experiments.dvs.aedat_reader import parse_aedat31

# ── Конфиг путей ──────────────────────────────────────────────────────────────

SRC = Path("data/DvsGesture/DvsGesture/DvsGesture")
DST = Path("data/dvs_npz")


def load_split(name: str) -> list[str]:
    """Прочитать trials_to_{train,test}.txt → список baseline-имён без расширения."""
    p = SRC / f"trials_to_{name}.txt"
    lines = p.read_text().splitlines()
    out = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.endswith(".aedat"):
            s = s[:-len(".aedat")]
        out.append(s)
    return out


def load_labels(base: str) -> list[tuple[int, int, int]]:
    """Прочитать <base>_labels.csv → [(class, t_start_us, t_end_us), ...]."""
    p = SRC / f"{base}_labels.csv"
    rows: list[tuple[int, int, int]] = []
    with open(p, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) != 3:
                continue
            cls = int(row[0])
            t_start = int(row[1])
            t_end = int(row[2])
            rows.append((cls, t_start, t_end))
    return rows


def load_gesture_mapping() -> dict[int, str]:
    """gesture_mapping.csv (action, label)."""
    p = SRC / "gesture_mapping.csv"
    out: dict[int, str] = {}
    with open(p, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) != 2:
                continue
            action = row[0].strip()
            lbl = int(row[1])
            out[lbl] = action
    return out


def segment_events(ev: dict[str, np.ndarray],
                   t_start: int, t_end: int) -> dict[str, np.ndarray]:
    """Вырезать события из ev с timestamp в [t_start, t_end). t нормирован в 0."""
    mask = (ev["t"] >= t_start) & (ev["t"] < t_end)
    t = ev["t"][mask].astype(np.int64) - t_start
    return {
        "x": ev["x"][mask].astype(np.uint8),
        "y": ev["y"][mask].astype(np.uint8),
        "p": ev["p"][mask].astype(np.uint8),
        "t": t,
    }


def main():
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "train").mkdir(exist_ok=True)
    (DST / "test").mkdir(exist_ok=True)

    classes = load_gesture_mapping()
    print(f"[info] классов: {len(classes)}")

    splits = {"train": load_split("train"), "test": load_split("test")}
    print(f"[info] train trials: {len(splits['train'])}, "
          f"test trials: {len(splits['test'])}")

    metadata = {
        "sensor": [128, 128, 2],
        "classes": {str(k): v for k, v in classes.items()},
        "train": [],
        "test": [],
    }

    t_start = time.perf_counter()
    for split_name, trials in splits.items():
        gesture_idx = 0
        for trial_i, base in enumerate(trials):
            aedat_path = SRC / f"{base}.aedat"
            if not aedat_path.exists():
                print(f"  [skip] {base}.aedat не найден")
                continue

            t_a = time.perf_counter()
            try:
                ev = parse_aedat31(aedat_path)
            except Exception as e:
                print(f"  [err] {base}: {e}")
                continue
            t_parse = time.perf_counter() - t_a

            labels = load_labels(base)

            # Парсим user/light из имени, e.g. user01_fluorescent_led
            parts = base.split("_", 1)
            user = parts[0]
            light = parts[1] if len(parts) > 1 else "unknown"

            for cls, t_lo, t_hi in labels:
                seg = segment_events(ev, t_lo, t_hi)
                if len(seg["t"]) == 0:
                    continue

                fname = f"g_{gesture_idx:05d}_{user}_{light}_c{cls:02d}.npz"
                out_path = DST / split_name / fname
                np.savez(out_path,
                         x=seg["x"], y=seg["y"], p=seg["p"], t=seg["t"])

                duration_us = int(t_hi - t_lo)
                metadata[split_name].append({
                    "path": f"{split_name}/{fname}",
                    "class": cls,
                    "user": user,
                    "light": light,
                    "duration_us": duration_us,
                    "n_events": int(len(seg["t"])),
                })
                gesture_idx += 1

            print(f"  [{split_name} {trial_i+1}/{len(trials)}] {base}: "
                  f"parse={t_parse:.2f}s "
                  f"events={len(ev['x']):,} "
                  f"gestures={len(labels)}",
                  flush=True)

        metadata[f"n_{split_name}"] = gesture_idx
        print(f"[{split_name}] total gestures: {gesture_idx}")

    # Сохранить metadata.json
    meta_path = DST / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Скопировать gesture_mapping
    import shutil
    shutil.copy(SRC / "gesture_mapping.csv", DST / "gesture_mapping.csv")

    t_total = time.perf_counter() - t_start
    # Размер выхода
    total_size = sum(f.stat().st_size for f in DST.rglob("*.npz"))
    print(f"\n[OK] Конвертация завершена за {t_total/60:.1f} мин")
    print(f"     train: {metadata['n_train']} жестов")
    print(f"     test:  {metadata['n_test']} жестов")
    print(f"     размер выхода: {total_size/1e9:.2f} GB")
    print(f"     metadata: {meta_path}")


if __name__ == "__main__":
    main()
