"""PATCH-DVS-02 — Sanity diagnostic на DVS Gesture.

Прогоняет 16 жестов (4 класса × 4 жеста) через сеть с dt=0.5, dvs-вход (1ch),
без обучения. Снимает:
  - траектории Ca/w_eff/spike-rate во времени (§4.2)
  - агрегаты per gesture (§4.4) — firing rate, NaN sentinel
  - метрики насыщения (§4.3) — t_sat_ms, frac_saturated, ca_engaged
  - separability без обучения (§6) — rate-вектор и Ca-поле
  - polarity статистика 1ch vs 2ch (§5)

Wall-time оценка: 16 жестов × 6850мс / 0.5 = 219k шагов × 1/141sps ≈ 26 мин.

Использование:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u -m experiments.dvs.sanity_diag
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from network.acm_snn import ACMSNNNetwork
from experiments.dvs.dvs_encoder import load_gesture, encode_gesture

# ── Конфигурация sanity ───────────────────────────────────────────────────────

RES         = 64
BIN_MS      = 20
HOLD_STEPS  = 40              # 20ms / 0.5dt = 40 шагов на bin
DT          = 0.5
N_CLASSES   = 4               # первые 4 уникальных класса
N_GESTS     = 4               # жестов на класс
N_INPUT     = RES * RES       # 4096 (1ch combined)
N_EXC       = RES * RES       # 4096
N_INH       = N_INPUT
DOMAIN_SIZE = 4
GAMMA       = 1.0
AMP         = 18.0
TELEMETRY_K = HOLD_STEPS      # снимать каждые 40 шагов (= раз в бин)
SEED        = 42
W_SAT_THR   = 1.99            # порог насыщения для t_sat_ms
CA_ENGAGED_MIN = 0.30         # порог Ca-engagement (как в MNIST sweet)

DATA_DIR = ROOT / "data" / "dvs_npz"
OUT_DIR  = ROOT / "results" / "etap_dvs" / "sanity_diag"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Sample selection (§4.1) ───────────────────────────────────────────────────

def select_gestures(n_classes: int = N_CLASSES,
                    n_per_class: int = N_GESTS) -> list[dict]:
    """Выбрать первые n_classes уникальных класса × n_per_class жестов из train."""
    with open(DATA_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    train = meta["train"]

    by_class: dict[int, list[dict]] = {}
    for entry in train:
        by_class.setdefault(entry["class"], []).append(entry)
    available = sorted(by_class.keys())[:n_classes]

    selection = []
    for cls in available:
        for entry in by_class[cls][:n_per_class]:
            selection.append({
                "path":   DATA_DIR / entry["path"],
                "class":  cls,
                "user":   entry["user"],
                "light":  entry["light"],
                "n_events":    entry["n_events"],
                "duration_us": entry["duration_us"],
            })
    return selection


# ── Network setup ─────────────────────────────────────────────────────────────

def build_cfg() -> dict:
    """Sanity конфиг: sweet point + dt=0.5 + n_input=4096 + dvs scale."""
    with open(ROOT / "configs" / "cl_mnist_28_sweet.yaml",
              encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"]     = "cuda"
    cfg["simulation"]["dt"]      = DT
    cfg["monitoring"]["enabled"] = False
    cfg["architecture"]["n_excitatory"]            = N_EXC
    cfg["architecture"]["n_inhibitory"]            = N_INH
    cfg["architecture"]["n_input"]                 = N_INPUT
    cfg["architecture"]["astrocyte_domain_size"]   = DOMAIN_SIZE
    cfg["_input_mode"]            = "direct_poisson"
    cfg["_direct_poisson_amp"]    = AMP
    cfg["_domain_layout"]         = "block2d"
    cfg["astrocytes"]["gamma"]    = GAMMA
    cfg["mgluR"]["use_mgluR"]     = True
    return cfg


def build_model(cfg: dict) -> ACMSNNNetwork:
    torch.manual_seed(SEED)
    torch.cuda.empty_cache()
    model = ACMSNNNetwork(cfg).to("cuda")
    return model


# ── Single gesture run with telemetry ─────────────────────────────────────────

def run_gesture(model: ACMSNNNetwork,
                frames: np.ndarray,           # (T_bins, n_input)
                meta: dict,
                gesture_info: dict) -> dict:
    """Прогнать один жест: hold каждый кадр HOLD_STEPS шагов.

    Снимает траектории каждые TELEMETRY_K шагов.
    Возвращает {trajectory, aggregates, saturation, final_state}.
    """
    T_bins = frames.shape[0]
    total_steps = T_bins * HOLD_STEPS
    sim_time_ms = total_steps * DT

    # Sanity §2.2: sim_time ≈ duration_ms (расхождение < 1 bin)
    assert abs(sim_time_ms - meta["duration_ms"]) <= BIN_MS, (
        f"sim_time_ms={sim_time_ms} ≠ duration_ms={meta['duration_ms']}")

    # Реset model perед каждым жестом
    model.reset()
    model.eval()

    frames_gpu = torch.from_numpy(frames).to("cuda")    # (T_bins, n_input)

    # Накопители per-step exc-spikes для firing rate агрегата
    total_exc_spikes = 0.0
    total_inh_spikes = 0.0

    # Траектория (раз в бин)
    traj: list[dict] = []

    # Rate-вектор аккумулятор (для separability §6.1)
    rate_accum = torch.zeros(N_EXC, device="cuda")

    # Per-bin spike count для траектории
    spikes_since_last_tele = 0.0

    with torch.no_grad():
        for bin_i in range(T_bins):
            x = frames_gpu[bin_i]    # (n_input,) бинарный кадр

            for hold_j in range(HOLD_STEPS):
                model.step(x, learn=False)

                exc_spikes = model.exc_spikes_prev
                inh_spikes = model.inh_spikes_prev
                step_exc = float(exc_spikes.sum().item())
                step_inh = float(inh_spikes.sum().item())

                total_exc_spikes += step_exc
                total_inh_spikes += step_inh
                spikes_since_last_tele += step_exc

                rate_accum += exc_spikes.float()

            # Телеметрия раз в bin
            ca       = model.astrocytes.ca
            a_astro  = model.astrocytes.a_astro
            w_eff_ee = model.syn_exc_exc.w_eff

            ca_thresh = float(model.astrocytes.ca_threshold)
            traj.append({
                "step":               (bin_i + 1) * HOLD_STEPS,
                "sim_time_ms":        (bin_i + 1) * HOLD_STEPS * DT,
                "ca_mean":            float(ca.mean()),
                "ca_max":             float(ca.max()),
                "a_astro_mean":       float(a_astro.mean()),
                "a_astro_max":        float(a_astro.max()),
                "w_eff_max":          float(w_eff_ee.max()),
                "w_eff_mean":         float(w_eff_ee.mean()),
                "exc_spike_count":    float(spikes_since_last_tele),
                "n_active_domains":   int((ca >= ca_thresh).sum().item()),
            })
            spikes_since_last_tele = 0.0

    # ── Агрегаты per gesture (§4.4) ────────────────────────────────────────────
    exc_rate_hz = total_exc_spikes / N_EXC / (sim_time_ms / 1000.0)
    inh_rate_hz = total_inh_spikes / N_INH / (sim_time_ms / 1000.0)

    rate_vector = (rate_accum / total_steps).cpu().numpy()    # (n_exc,)
    ca_final    = model.astrocytes.ca.detach().cpu().numpy()  # (n_astro,)

    # Sentinel
    nan_ca   = int(np.isnan(ca_final).sum())
    nan_we   = int(torch.isnan(model.syn_exc_exc.w_eff).sum().item())
    nan_v    = int(torch.isnan(model.exc_neurons.v).sum().item())

    # ── Saturation (§4.3) ──────────────────────────────────────────────────────
    we_max_traj = np.array([s["w_eff_max"] for s in traj])
    sat_mask = we_max_traj >= W_SAT_THR
    t_sat_ms = None
    if sat_mask.any():
        first_idx = int(np.argmax(sat_mask))
        t_sat_ms = traj[first_idx]["sim_time_ms"]
    frac_saturated = float(sat_mask.mean())

    ca_mean_final = traj[-1]["ca_mean"] if traj else 0.0
    ca_engaged = ca_mean_final >= CA_ENGAGED_MIN

    return {
        "gesture": {
            "class":       gesture_info["class"],
            "user":        gesture_info["user"],
            "light":       gesture_info["light"],
            "path":        gesture_info["path"].name,
            "duration_ms": meta["duration_ms"],
            "T_bins":      T_bins,
            "total_steps": total_steps,
            "sim_time_ms": sim_time_ms,
        },
        "trajectory": traj,
        "aggregates": {
            "exc_rate_hz":      float(exc_rate_hz),
            "inh_rate_hz":      float(inh_rate_hz),
            "ca_mean_final":    float(ca_mean_final),
            "a_astro_max_final":float(traj[-1]["a_astro_max"]) if traj else None,
            "w_eff_max_final":  float(traj[-1]["w_eff_max"]) if traj else None,
            "nan_ca":           nan_ca,
            "nan_w_eff":        nan_we,
            "nan_v":            nan_v,
        },
        "saturation": {
            "t_sat_ms":         t_sat_ms,
            "frac_saturated":   frac_saturated,
            "ca_engaged":       bool(ca_engaged),
            "ca_engaged_value": float(ca_mean_final),
        },
        "rate_vector":  rate_vector,    # для §6 separability
        "ca_final":     ca_final,       # для §6 separability
    }


# ── Separability §6 ───────────────────────────────────────────────────────────

def cosine_dist_matrix(vectors: np.ndarray) -> np.ndarray:
    """Попарная косинус-дистанция (1 - cosine_similarity)."""
    n = vectors.shape[0]
    eps = 1e-12
    norm = np.linalg.norm(vectors, axis=1, keepdims=True) + eps
    normed = vectors / norm
    sim = normed @ normed.T
    return 1.0 - sim


def compute_separability(per_gesture: list[dict], key: str) -> dict:
    """Inter-class vs intra-class cosine distance.

    Args:
        per_gesture: list of dict с 'class' и `key` = (D,) вектор
        key: 'rate_vector' или 'ca_final'

    Returns:
        {intra_mean, inter_mean, separability, pairwise_dist (16×16)}
    """
    vectors = np.array([g[key] for g in per_gesture])
    labels  = np.array([g["class"] for g in per_gesture])

    dist = cosine_dist_matrix(vectors)
    n = len(vectors)

    intra_dists, inter_dists = [], []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(dist[i, j])
            if labels[i] == labels[j]:
                intra_dists.append(d)
            else:
                inter_dists.append(d)

    intra_mean = float(np.mean(intra_dists)) if intra_dists else 0.0
    inter_mean = float(np.mean(inter_dists)) if inter_dists else 0.0
    separability = inter_mean / intra_mean if intra_mean > 1e-9 else float("inf")

    return {
        "key":          key,
        "intra_mean":   intra_mean,
        "inter_mean":   inter_mean,
        "separability": separability,
        "n_intra":      len(intra_dists),
        "n_inter":      len(inter_dists),
        "labels":       labels.tolist(),
        "pairwise_dist": dist.tolist(),
    }


# ── Polarity statistics §5 ────────────────────────────────────────────────────

def polarity_statistics(selection: list[dict]) -> dict:
    """Без прогона через сеть: статистика 1ch combined vs 2ch ON/OFF.

    Метрики:
      - средняя плотность активных входов per bin (1ch, 2ch_ON, 2ch_OFF)
      - средняя межклассовая L2 по ON-полю и OFF-полю (для оценки полезности 2ch)
    """
    per_gesture_density: list[dict] = []
    per_class_on_centroids:  dict[int, list[np.ndarray]] = {}
    per_class_off_centroids: dict[int, list[np.ndarray]] = {}

    for g in selection:
        ev = load_gesture(g["path"])
        # 1ch combined
        f1, m1 = encode_gesture(ev, res=RES, bin_ms=BIN_MS,
                                polarity_mode="1ch_combined")
        # 2ch separate
        f2, m2 = encode_gesture(ev, res=RES, bin_ms=BIN_MS,
                                polarity_mode="2ch_separate")

        n_pix = RES * RES
        # 2ch — первые n_pix = OFF (p=0), вторые n_pix = ON (p=1)
        off_field = f2[:, :n_pix]
        on_field  = f2[:, n_pix:]

        d_1ch      = float(f1.mean())
        d_2ch_off  = float(off_field.mean())
        d_2ch_on   = float(on_field.mean())

        on_centroid = on_field.mean(axis=0)        # (n_pix,) усредн. по времени
        off_centroid = off_field.mean(axis=0)

        per_class_on_centroids.setdefault(g["class"], []).append(on_centroid)
        per_class_off_centroids.setdefault(g["class"], []).append(off_centroid)

        per_gesture_density.append({
            "class":     g["class"],
            "d_1ch":     d_1ch,
            "d_2ch_on":  d_2ch_on,
            "d_2ch_off": d_2ch_off,
        })

    # Межклассовая L2 для ON и OFF (по средним классовым центроидам)
    def inter_class_l2(centroids_by_class: dict[int, list[np.ndarray]]) -> float:
        means = {c: np.mean(vecs, axis=0) for c, vecs in centroids_by_class.items()}
        classes = sorted(means.keys())
        dists = []
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                d = float(np.linalg.norm(means[classes[i]] - means[classes[j]]))
                dists.append(d)
        return float(np.mean(dists)) if dists else 0.0

    on_inter_l2  = inter_class_l2(per_class_on_centroids)
    off_inter_l2 = inter_class_l2(per_class_off_centroids)

    return {
        "per_gesture":              per_gesture_density,
        "density_1ch_mean":         float(np.mean([g["d_1ch"]     for g in per_gesture_density])),
        "density_2ch_on_mean":      float(np.mean([g["d_2ch_on"]  for g in per_gesture_density])),
        "density_2ch_off_mean":     float(np.mean([g["d_2ch_off"] for g in per_gesture_density])),
        "inter_class_L2_on_field":  on_inter_l2,
        "inter_class_L2_off_field": off_inter_l2,
        "ratio_off_to_on":          off_inter_l2 / on_inter_l2 if on_inter_l2 > 1e-9 else 0.0,
        "verdict": (
            "1ch sufficient" if off_inter_l2 / max(on_inter_l2, 1e-9) < 0.5
            else "2ch potentially useful (requires production change, ~3-4 days)"
        ),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PATCH-DVS-02 — Sanity Diagnostic")
    print("=" * 60)

    selection = select_gestures(n_classes=N_CLASSES, n_per_class=N_GESTS)
    print(f"\n[selection] {len(selection)} жестов:")
    for g in selection:
        print(f"  c{g['class']:02d} {g['user']:>7} {g['light']:<18} "
              f"dur={g['duration_us']/1000:.0f}ms n_events={g['n_events']:,}")

    cfg = build_cfg()
    print(f"\n[cfg] n_input={N_INPUT}  n_exc={N_EXC}  dt={DT}  "
          f"amp={AMP}  γ={GAMMA}  domain_size={DOMAIN_SIZE}")

    print(f"\n[build] sanity model on CUDA...")
    t0 = time.perf_counter()
    model = build_model(cfg)
    print(f"  build={time.perf_counter()-t0:.2f}s")

    # ── Прогон 16 жестов ──────────────────────────────────────────────────────
    print(f"\n[run] прогон {len(selection)} жестов (B=1 sequential)...")
    per_gesture_results: list[dict] = []
    trajectories_by_class: dict[int, list[dict]] = {}

    for i, g in enumerate(selection):
        ev = load_gesture(g["path"])
        frames, meta = encode_gesture(ev, res=RES, bin_ms=BIN_MS,
                                      polarity_mode="1ch_combined")
        t0 = time.perf_counter()
        result = run_gesture(model, frames, meta, g)
        wall = time.perf_counter() - t0

        agg = result["aggregates"]
        sat = result["saturation"]
        print(f"  [{i+1:2d}/{len(selection)}] c{g['class']:02d} "
              f"dur={meta['duration_ms']:.0f}ms  "
              f"exc_rate={agg['exc_rate_hz']:.1f}Hz  "
              f"inh_rate={agg['inh_rate_hz']:.1f}Hz  "
              f"ca={agg['ca_mean_final']:.3f}  "
              f"w_eff_max={agg['w_eff_max_final']:.3f}  "
              f"sat={sat['frac_saturated']*100:.0f}%  "
              f"wall={wall:.1f}s",
              flush=True)
        per_gesture_results.append(result)

        # Сохраняем первый жест каждого класса как trajectory_<class>.json
        if g["class"] not in trajectories_by_class:
            trajectories_by_class[g["class"]] = []
        if len(trajectories_by_class[g["class"]]) == 0:
            trajectories_by_class[g["class"]].append({
                "gesture":    result["gesture"],
                "trajectory": result["trajectory"],
                "aggregates": result["aggregates"],
                "saturation": result["saturation"],
            })

    # ── Separability §6 ────────────────────────────────────────────────────────
    print(f"\n[separability] inter-class vs intra-class cosine dist")
    per_gesture_for_sep = [{
        "class":       r["gesture"]["class"],
        "rate_vector": r["rate_vector"],
        "ca_final":    r["ca_final"],
    } for r in per_gesture_results]

    sep_rate = compute_separability(per_gesture_for_sep, "rate_vector")
    sep_ca   = compute_separability(per_gesture_for_sep, "ca_final")
    print(f"  rate-vector: intra={sep_rate['intra_mean']:.4f} "
          f"inter={sep_rate['inter_mean']:.4f} "
          f"separability={sep_rate['separability']:.3f}")
    print(f"  Ca-final:    intra={sep_ca['intra_mean']:.4f} "
          f"inter={sep_ca['inter_mean']:.4f} "
          f"separability={sep_ca['separability']:.3f}")

    # ── Polarity §5 ────────────────────────────────────────────────────────────
    print(f"\n[polarity] статистика 1ch vs 2ch (без прогона через сеть)")
    pol = polarity_statistics(selection)
    print(f"  density 1ch={pol['density_1ch_mean']*100:.2f}%  "
          f"2ch_ON={pol['density_2ch_on_mean']*100:.2f}%  "
          f"2ch_OFF={pol['density_2ch_off_mean']*100:.2f}%")
    print(f"  inter-class L2: ON={pol['inter_class_L2_on_field']:.4f} "
          f"OFF={pol['inter_class_L2_off_field']:.4f}  "
          f"ratio={pol['ratio_off_to_on']:.3f}")
    print(f"  verdict: {pol['verdict']}")

    # ── Save артефакты ────────────────────────────────────────────────────────
    print(f"\n[save] артефакты в {OUT_DIR}")

    # per_gesture.json — без rate/ca векторов (тяжёлые)
    per_gesture_light = []
    for r in per_gesture_results:
        per_gesture_light.append({
            "gesture":    r["gesture"],
            "aggregates": r["aggregates"],
            "saturation": r["saturation"],
        })
    (OUT_DIR / "per_gesture.json").write_text(
        json.dumps(per_gesture_light, indent=2), encoding="utf-8")

    # trajectories_<class>.json
    for cls, lst in trajectories_by_class.items():
        (OUT_DIR / f"trajectories_c{cls:02d}.json").write_text(
            json.dumps(lst, indent=2), encoding="utf-8")

    # separability.json
    (OUT_DIR / "separability.json").write_text(
        json.dumps({"rate_vector": sep_rate, "ca_final": sep_ca},
                   indent=2), encoding="utf-8")

    # polarity_verdict.json
    (OUT_DIR / "polarity_verdict.json").write_text(
        json.dumps(pol, indent=2), encoding="utf-8")

    print(f"  ✓ per_gesture.json")
    print(f"  ✓ trajectories_c01..c{max(trajectories_by_class):02d}.json")
    print(f"  ✓ separability.json")
    print(f"  ✓ polarity_verdict.json")
    print(f"\n[OK] Sanity diag completed. Generate report via sanity_report.py")


if __name__ == "__main__":
    main()
