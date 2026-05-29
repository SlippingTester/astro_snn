"""PATCH-DVS-02 — DVS event encoder: .npz → bin-frames.

Конвертирует один жест (events) в последовательность бинарных кадров для
прямой подачи в direct_poisson вход ACMSNNNetwork.

Формат:
  - входные events: x (uint8), y (uint8), p (uint8), t (int64 микросекунды)
  - downsample 128 → res (целочисленное деление: x_ds = x // (128//res))
  - bin: bin_idx = t // (bin_ms * 1000)
  - 1ch combined: бинарная маска активных пикселей (ON+OFF слиты)
  - 2ch separate: бинарные маски ON и OFF раздельно (для §5 статистики)

Выход:
  frames_1ch: shape (T_bins, res*res), float32, значения {0,1}
  frames_2ch: shape (T_bins, 2*res*res), float32 (если запрошено)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


SENSOR_W = 128
SENSOR_H = 128


def load_gesture(path: str | Path) -> dict[str, np.ndarray]:
    """Загрузить один жест из .npz."""
    data = np.load(path)
    return {k: data[k] for k in ("x", "y", "p", "t")}


def encode_gesture(events: dict[str, np.ndarray],
                   res: int = 64,
                   bin_ms: int = 20,
                   polarity_mode: str = "1ch_combined"
                   ) -> tuple[np.ndarray, dict]:
    """Конвертировать события одного жеста в bin-frames.

    Args:
        events: dict с ключами x, y, p, t (как в data/dvs_npz/*.npz)
        res: целевое разрешение (downsample 128 → res)
        bin_ms: ширина временно́го бина в мс
        polarity_mode: '1ch_combined' (4096), '2ch_separate' (8192)

    Returns:
        frames: (T_bins, n_input) float32 binary
        meta:   dict {T_bins, duration_us, duration_ms, scale, n_input}
    """
    x = events["x"].astype(np.int32)
    y = events["y"].astype(np.int32)
    p = events["p"].astype(np.int32)
    t = events["t"].astype(np.int64)

    duration_us = int(t.max() - t.min()) if len(t) else 0
    duration_ms = duration_us / 1000.0
    T_bins = max(1, int(math.ceil(duration_ms / bin_ms)))

    scale = SENSOR_W // res
    x_ds = np.clip(x // scale, 0, res - 1)
    y_ds = np.clip(y // scale, 0, res - 1)

    bin_idx = ((t - t.min()) // (bin_ms * 1000)).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, T_bins - 1)

    n_pix = res * res

    if polarity_mode == "1ch_combined":
        # Бинарная маска: пиксель активен в bin если ≥1 события
        flat = y_ds * res + x_ds                  # (n_events,)
        # Используем 2D bincount через unique
        keys = bin_idx * n_pix + flat
        unique_keys = np.unique(keys)
        frames = np.zeros((T_bins, n_pix), dtype=np.float32)
        frames.ravel()[unique_keys] = 1.0
        n_input = n_pix
    elif polarity_mode == "2ch_separate":
        # ON канал и OFF канал раздельно
        flat = y_ds * res + x_ds + p * n_pix     # OFF: 0..n_pix-1, ON: n_pix..2*n_pix-1
        keys = bin_idx * (2 * n_pix) + flat
        unique_keys = np.unique(keys)
        frames = np.zeros((T_bins, 2 * n_pix), dtype=np.float32)
        frames.ravel()[unique_keys] = 1.0
        n_input = 2 * n_pix
    else:
        raise ValueError(f"Unknown polarity_mode: {polarity_mode}")

    meta = {
        "T_bins":      T_bins,
        "duration_us": duration_us,
        "duration_ms": duration_ms,
        "scale":       scale,
        "res":         res,
        "bin_ms":      bin_ms,
        "n_input":     n_input,
        "polarity":    polarity_mode,
    }
    return frames, meta


if __name__ == "__main__":
    import json
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Smoke test
    p = Path("data/dvs_npz/train")
    files = sorted(p.glob("*.npz"))[:3]

    for f in files:
        ev = load_gesture(f)
        f1, m1 = encode_gesture(ev, res=64, bin_ms=20, polarity_mode="1ch_combined")
        f2, m2 = encode_gesture(ev, res=64, bin_ms=20, polarity_mode="2ch_separate")
        d1 = f1.mean()
        d2 = f2.mean()
        print(f"{f.name}: dur={m1['duration_ms']:.0f}ms T_bins={m1['T_bins']} "
              f"1ch={f1.shape} d={d1*100:.2f}%  2ch={f2.shape} d={d2*100:.2f}%")
