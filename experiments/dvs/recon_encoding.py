"""PATCH-DVS-00 Часть 4: энкодинг и временной масштаб → encoding_report.json.

Работает с конвертированными .npz (PATCH-DVS-00 конвертер), без tonic.
Замеряет плотности входа при разных (res, bin_ms), оценивает T_bins и
кандидатные временные мосты M1/M2/M3.
"""
import json
import math
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

DATA   = Path("data/dvs_npz")
OUT    = Path("results/etap_dvs/recon/encoding_report.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

SENSOR_W = 128
SENSOR_H = 128

# Параметры разведки
RES_LIST    = [32, 64, 128]
BIN_MS_LIST = [5, 20, 50]
N_SAMPLES   = 10           # из train для оценок

# Биологические шкалы (для оценки мостов)
TAU_CA_MS    = 3000.0
MGLUR_RAMP_MS = 1000.0


def load_meta() -> dict:
    with open(DATA / "metadata.json") as f:
        return json.load(f)


def encode_density(ev: dict[str, np.ndarray], res: int, bin_ms: int) -> dict:
    """Посчитать плотности для (res, bin_ms) на одном жесте."""
    x = ev["x"].astype(np.int32)
    y = ev["y"].astype(np.int32)
    p = ev["p"].astype(np.int32)
    t = ev["t"].astype(np.int64)  # uint64 → int64 (микросекунды)

    duration_us = int(t.max() - t.min()) if len(t) else 0
    duration_ms = duration_us / 1000.0
    T_bins = max(1, int(math.ceil(duration_ms / bin_ms)))

    scale = SENSOR_W // res
    x_ds = np.clip(x // scale, 0, res - 1)
    y_ds = np.clip(y // scale, 0, res - 1)

    bin_idx = ((t - t.min()) // (bin_ms * 1000)).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, T_bins - 1)

    # 2-канальный вход (ON/OFF разделены)
    flat_2p = y_ds * res + x_ds + p * (res * res)
    n_in_2p = res * res * 2
    keys_2p = bin_idx * n_in_2p + flat_2p
    n_unique_2p = len(np.unique(keys_2p))
    density_total_2p = n_unique_2p / (T_bins * n_in_2p)

    # Покадровые плотности (sample первые 50 bins)
    n_sample_bins = min(T_bins, 50)
    actives_2p, actives_1p = [], []
    for b in range(n_sample_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            actives_2p.append(0)
            actives_1p.append(0)
        else:
            actives_2p.append(len(np.unique(flat_2p[mask])))
            # 1-канал: схлопывание ON+OFF
            flat_1p = y_ds[mask] * res + x_ds[mask]
            actives_1p.append(len(np.unique(flat_1p)))

    n_in_1p = res * res
    density_mean_frame_2p = float(np.mean(actives_2p) / n_in_2p) if actives_2p else 0.0
    density_max_frame_2p  = float(np.max(actives_2p)  / n_in_2p) if actives_2p else 0.0
    density_mean_frame_1p = float(np.mean(actives_1p) / n_in_1p) if actives_1p else 0.0
    density_max_frame_1p  = float(np.max(actives_1p)  / n_in_1p) if actives_1p else 0.0

    return {
        "duration_ms":            duration_ms,
        "T_bins":                  T_bins,
        "density_mean_frame_2p":   density_mean_frame_2p,
        "density_max_frame_2p":    density_max_frame_2p,
        "density_total_2p":        float(density_total_2p),
        "density_mean_frame_1p":   density_mean_frame_1p,
        "density_max_frame_1p":    density_max_frame_1p,
        "size_f32_2p_mb_per_gest": float(T_bins * n_in_2p * 4 / 1e6),
        "size_u8_2p_mb_per_gest":  float(T_bins * n_in_2p / 1e6),
    }


def main() -> None:
    meta = load_meta()
    train_entries = meta["train"]

    # Возьмём первые N_SAMPLES train жестов
    samples = []
    for entry in train_entries[:N_SAMPLES]:
        ev = np.load(DATA / entry["path"])
        samples.append({"meta": entry,
                        "ev": {k: ev[k] for k in ("x", "y", "p", "t")}})

    grid = []
    for res in RES_LIST:
        for bin_ms in BIN_MS_LIST:
            per_sample = []
            for s in samples:
                stats = encode_density(s["ev"], res, bin_ms)
                stats["class"] = s["meta"]["class"]
                per_sample.append(stats)

            # Агрегаты
            agg = {
                "res":     res,
                "bin_ms":  bin_ms,
                "n_input_2polarity": res * res * 2,
                "n_input_1polarity": res * res,
                "density_mean_frame_2p": float(
                    np.mean([s["density_mean_frame_2p"] for s in per_sample])),
                "density_max_frame_2p":  float(
                    np.max([s["density_max_frame_2p"]  for s in per_sample])),
                "density_mean_frame_1p": float(
                    np.mean([s["density_mean_frame_1p"] for s in per_sample])),
                "density_max_frame_1p":  float(
                    np.max([s["density_max_frame_1p"]  for s in per_sample])),
                "T_bins_mean": float(
                    np.mean([s["T_bins"] for s in per_sample])),
                "duration_ms_mean": float(
                    np.mean([s["duration_ms"] for s in per_sample])),
                "size_f32_2p_mb_mean": float(
                    np.mean([s["size_f32_2p_mb_per_gest"] for s in per_sample])),
                "per_sample": per_sample,
            }
            grid.append(agg)
            print(f"res={res:>3} bin={bin_ms:>2}ms: "
                  f"T_bins~{agg['T_bins_mean']:>4.0f}  "
                  f"d_mean_1p={agg['density_mean_frame_1p']*100:>5.2f}%  "
                  f"d_max_1p={agg['density_max_frame_1p']*100:>5.2f}%  "
                  f"d_mean_2p={agg['density_mean_frame_2p']*100:>5.2f}%  "
                  f"size_f32={agg['size_f32_2p_mb_mean']:.1f}MB",
                  flush=True)

    # Временны́е мосты (фиксируем bin_ms, выводим sim-стоимость)
    # mean_dur — из той же сетки (res=64, bin=20 для стабильности)
    ref = next((g for g in grid if g["res"] == 64 and g["bin_ms"] == 20), None)
    mean_dur_ms = ref["duration_ms_mean"] if ref else 6000.0

    bridges = []
    for bin_ms in BIN_MS_LIST:
        T_bins = math.ceil(mean_dur_ms / bin_ms)
        bridges.append({
            "bin_ms": bin_ms,
            "T_bins": T_bins,
            "M1_bin_eq_simstep": {
                "dt_ms":          0.1,
                "sim_steps":      T_bins,
                "sim_time_ms":    T_bins * 0.1,
                "ca_will_engage": T_bins * 0.1 >= MGLUR_RAMP_MS,
                "comment":        "sim_time << τ_Ca, Ca не разгорится",
            },
            "M2_bin_held_for_N_steps": {
                "dt_ms":          0.1,
                "hold_steps":     int(round(bin_ms / 0.1)),
                "sim_steps":      T_bins * int(round(bin_ms / 0.1)),
                "sim_time_ms":    T_bins * bin_ms,
                "ca_will_engage": T_bins * bin_ms >= MGLUR_RAMP_MS,
                "comment":        "Точная кинетика, очень много шагов",
            },
            "M3_larger_dt": {
                "dt_ms":          1.0,
                "sim_steps":      int(round(mean_dur_ms / 1.0)),
                "sim_time_ms":    mean_dur_ms,
                "ca_will_engage": mean_dur_ms >= MGLUR_RAMP_MS,
                "comment":        "Компромисс: dt=1, нужна ре-валидация",
            },
        })

    out = {
        "grid":                       grid,
        "bridges":                    bridges,
        "mean_gesture_duration_ms":   mean_dur_ms,
        "tau_ca_ms":                  TAU_CA_MS,
        "mgluR_ramp_ms":              MGLUR_RAMP_MS,
        "n_samples_used":             N_SAMPLES,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[OK] {OUT}")
    print(f"     mean gesture duration: {mean_dur_ms:.0f} ms")


if __name__ == "__main__":
    main()
