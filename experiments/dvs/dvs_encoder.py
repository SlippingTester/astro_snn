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
                   polarity_mode: str = "1ch_combined",
                   amp_on: float = 1.0,
                   amp_off: float = 0.5,
                   ) -> tuple[np.ndarray, dict]:
    """Конвертировать события одного жеста в bin-frames.

    Args:
        events: dict с ключами x, y, p, t (как в data/dvs_npz/*.npz)
        res: целевое разрешение (downsample 128 → res)
        bin_ms: ширина временно́го бина в мс
        polarity_mode:
            '1ch_combined' (4096): бинарная маска, ON+OFF слиты в {0,1}
            '2ch_separate' (8192): ON и OFF — раздельные каналы
            '1ch_amp'      (4096): PATCH-DVS-04. Доминирующая полярность →
                                    уровень amp_on/amp_off; tie/ON → amp_on.
                                    Уровень ∈ {0, amp_off, amp_on}.
        amp_on, amp_off: амплитуды для 1ch_amp (default 1.0 / 0.5)

    Returns:
        frames: (T_bins, n_input) float32
        meta:   dict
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
    flat_pix = y_ds * res + x_ds   # (n_events,) pixel index in 0..n_pix-1

    if polarity_mode == "1ch_combined":
        keys = bin_idx * n_pix + flat_pix
        unique_keys = np.unique(keys)
        frames = np.zeros((T_bins, n_pix), dtype=np.float32)
        frames.ravel()[unique_keys] = 1.0
        n_input = n_pix

    elif polarity_mode == "2ch_separate":
        flat = flat_pix + p * n_pix     # OFF: 0..n_pix-1, ON: n_pix..2n-1
        keys = bin_idx * (2 * n_pix) + flat
        unique_keys = np.unique(keys)
        frames = np.zeros((T_bins, 2 * n_pix), dtype=np.float32)
        frames.ravel()[unique_keys] = 1.0
        n_input = 2 * n_pix

    elif polarity_mode == "1ch_amp":
        # Считаем on_count и off_count для каждой пары (bin, pixel)
        # Используем 2D ключ для bincount.
        # keys = bin_idx * n_pix + flat_pix  (одинаковые для ON/OFF)
        keys = bin_idx * n_pix + flat_pix
        n_bins_pix = T_bins * n_pix
        on_mask = (p == 1)
        off_mask = (p == 0)
        # np.bincount даёт count для каждого ключа
        on_counts = np.bincount(keys[on_mask], minlength=n_bins_pix)
        off_counts = np.bincount(keys[off_mask], minlength=n_bins_pix)

        frames_flat = np.zeros(n_bins_pix, dtype=np.float32)
        # ON доминирует ИЛИ tie (ON ≥ OFF и at least one event present)
        any_present = (on_counts + off_counts) > 0
        on_dominant = (on_counts >= off_counts) & any_present
        off_dominant = (off_counts > on_counts)
        frames_flat[on_dominant] = amp_on
        frames_flat[off_dominant] = amp_off

        frames = frames_flat.reshape((T_bins, n_pix))
        n_input = n_pix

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
        "amp_on":      amp_on if polarity_mode == "1ch_amp" else None,
        "amp_off":     amp_off if polarity_mode == "1ch_amp" else None,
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
        f3, m3 = encode_gesture(ev, res=64, bin_ms=20, polarity_mode="1ch_amp",
                                amp_on=1.0, amp_off=0.5)
        n_on_dom  = (f3 == 1.0).sum()
        n_off_dom = (f3 == 0.5).sum()
        n_empty   = (f3 == 0.0).sum()
        print(f"{f.name}: dur={m1['duration_ms']:.0f}ms T_bins={m1['T_bins']}")
        print(f"  1ch_combined: d={f1.mean()*100:.2f}%")
        print(f"  2ch_separate: d={f2.mean()*100:.2f}%")
        print(f"  1ch_amp:      ON-dom={n_on_dom} OFF-dom={n_off_dom} "
              f"empty={n_empty}  mean_level={f3.mean():.4f}")
