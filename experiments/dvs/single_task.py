"""PATCH-DVS-03 — Single-task DVS readout (combined режим, сокращённый train).

Phase 1: STDP-обучение на ~500 перемешанных жестов train (~6.7 ч).
         В последней трети — сбор train-представлений (combined режим).
Phase 2: Заморозка, сбор test-представлений (~3.8 ч).
Readout: LogisticRegression на rate-вектор и Ca-поле, accuracy + confusion.

Wall-time estimate: ~10.5 часов total.

Использование:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u -m experiments.dvs.single_task

Опциональные параметры:
    --n-train N       сокращённый train (default 500)
    --seed K          shuffle seed (default 42)
    --ckpt-every M    save weights every M gestures (default 200)
    --monitor-every M monitor stats every M gestures (default 50)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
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

# ── Конфигурация ──────────────────────────────────────────────────────────────

RES         = 64
BIN_MS      = 20
HOLD_STEPS  = 40
DT          = 0.5
N_INPUT     = RES * RES        # 4096
N_EXC       = RES * RES
N_INH       = N_INPUT
DOMAIN_SIZE = 4
N_ASTRO     = N_EXC // (DOMAIN_SIZE * DOMAIN_SIZE)  # 256? нет: domain_size=4 → 4×4=16 нейронов/дом
                                                     # n_astro = 4096/16 = 256
GAMMA       = 1.0
AMP         = 18.0
W_SAT_THR   = 1.99

# Default params (overridable via CLI)
DEFAULT_N_TRAIN     = 500
DEFAULT_SEED        = 42
DEFAULT_CKPT_EVERY  = 200
DEFAULT_MONITOR_EVERY = 50

DATA_DIR = ROOT / "data" / "dvs_npz"
OUT_DIR  = ROOT / "results" / "etap_dvs" / "single_task"
CKPT_DIR = OUT_DIR / "ckpt"
REPR_DIR = OUT_DIR / "repr"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(exist_ok=True)
REPR_DIR.mkdir(exist_ok=True)


# ── Выборка train (стратифицированный sample) ─────────────────────────────────

def select_stratified_subset(entries: list[dict], n_total: int,
                             seed: int = 42) -> list[dict]:
    """Стратифицированный по классам sample."""
    by_class: dict[int, list[dict]] = {}
    for e in entries:
        by_class.setdefault(e["class"], []).append(e)

    classes = sorted(by_class.keys())
    # Размер класса пропорционален его доле в датасете
    total = sum(len(v) for v in by_class.values())
    rng = np.random.RandomState(seed)

    selected = []
    for cls in classes:
        cls_size = int(round(len(by_class[cls]) / total * n_total))
        # Перемешать и взять первые cls_size
        idx = rng.permutation(len(by_class[cls]))[:cls_size]
        for i in idx:
            selected.append(by_class[cls][i])

    # Финальный shuffle (важно для STDP — не по классам подряд)
    rng.shuffle(selected)
    return selected


# ── Network ───────────────────────────────────────────────────────────────────

def build_cfg() -> dict:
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
    torch.manual_seed(DEFAULT_SEED)
    torch.cuda.empty_cache()
    model = ACMSNNNetwork(cfg).to("cuda")
    model.eval()
    return model


# ── Прогон одного жеста (без логирования траектории) ──────────────────────────

def run_gesture_minimal(model: ACMSNNNetwork,
                        frames: np.ndarray,
                        learn: bool) -> dict:
    """Прогнать жест, вернуть представления (rate vec, Ca final) + sanity.

    Не сохраняет траекторию — только финальное состояние и rate-вектор.
    """
    T_bins = frames.shape[0]
    total_steps = T_bins * HOLD_STEPS

    model.reset()
    frames_gpu = torch.from_numpy(frames).to("cuda")

    rate_accum = torch.zeros(N_EXC, device="cuda")
    total_exc_spikes = 0.0
    total_inh_spikes = 0.0

    with torch.no_grad():
        for bin_i in range(T_bins):
            x = frames_gpu[bin_i]
            for _ in range(HOLD_STEPS):
                model.step(x, learn=learn)
                exc_spikes = model.exc_spikes_prev
                inh_spikes = model.inh_spikes_prev
                rate_accum += exc_spikes.float()
                total_exc_spikes += float(exc_spikes.sum().item())
                total_inh_spikes += float(inh_spikes.sum().item())

    sim_time_ms = total_steps * DT
    rate_vector = (rate_accum / total_steps).cpu().numpy().astype(np.float32)
    ca_final = model.astrocytes.ca.detach().cpu().numpy().astype(np.float32)

    exc_rate_hz = total_exc_spikes / N_EXC / (sim_time_ms / 1000.0)
    inh_rate_hz = total_inh_spikes / N_INH / (sim_time_ms / 1000.0)

    return {
        "rate_vector":  rate_vector,
        "ca_final":     ca_final,
        "exc_rate_hz":  float(exc_rate_hz),
        "inh_rate_hz":  float(inh_rate_hz),
        "T_bins":       T_bins,
        "total_steps":  total_steps,
    }


# ── Мониторинг состояния модели ──────────────────────────────────────────────

def snapshot_state(model: ACMSNNNetwork, gesture_idx: int,
                    last_rate_hz: float) -> dict:
    ca = model.astrocytes.ca
    a = model.astrocytes.a_astro
    we = model.syn_exc_exc.w_eff
    wb = model.syn_exc_exc.w_base
    v = model.exc_neurons.v

    we_max = float(we.max())
    ca_thresh = float(model.astrocytes.ca_threshold)
    n_active_astro = int((ca >= ca_thresh).sum().item())
    n_astro_total = int(ca.numel())
    return {
        "gesture_idx":      gesture_idx,
        "ca_mean":          float(ca.mean()),
        "ca_max":           float(ca.max()),
        "n_active_astro":   n_active_astro,
        "n_astro_total":    n_astro_total,
        "frac_active_astro": n_active_astro / n_astro_total,
        "ca_threshold":     ca_thresh,
        "a_astro_mean":     float(a.mean()),
        "a_astro_max":      float(a.max()),
        "w_base_mean":      float(wb.mean()),
        "w_base_std":       float(wb.std()),
        "w_base_max":       float(wb.max()),
        "w_eff_mean":       float(we.mean()),
        "w_eff_max":        we_max,
        "w_eff_saturated":  we_max >= W_SAT_THR,
        "exc_rate_hz":      last_rate_hz,
        "nan_ca":           int(torch.isnan(ca).sum().item()),
        "nan_w_eff":        int(torch.isnan(we).sum().item()),
        "nan_v":            int(torch.isnan(v).sum().item()),
    }


# ── Phase 1: STDP train + last-third representations ──────────────────────────

def phase1_train(model: ACMSNNNetwork, train_list: list[dict],
                 args) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Phase 1: STDP-обучение на shuffled train.

    В последней трети — сбор train-представлений (combined режим).

    Returns:
        train_rate (n_collected, n_exc) float32
        train_ca   (n_collected, n_astro) float32
        train_y    (n_collected,) int
        monitor    list of snapshot dicts
    """
    n_train = len(train_list)
    last_third_start = int(n_train * 2 / 3)
    n_collected = n_train - last_third_start

    print(f"\n[Phase 1] STDP train: {n_train} gestures shuffled (seed={args.seed})")
    print(f"  Last third: collect train representations from #{last_third_start} onwards ({n_collected})")
    print(f"  Checkpoint every: {args.ckpt_every}; Monitor every: {args.monitor_every}")

    train_rate = np.zeros((n_collected, N_EXC), dtype=np.float32)
    train_ca   = np.zeros((n_collected, N_ASTRO * (DOMAIN_SIZE * DOMAIN_SIZE) // (DOMAIN_SIZE * DOMAIN_SIZE)), dtype=np.float32)
    # n_astrocytes = N_EXC / (domain_size * domain_size) — точно из model
    n_astro = model.astrocytes.n_astrocytes
    train_ca = np.zeros((n_collected, n_astro), dtype=np.float32)
    train_y = np.zeros(n_collected, dtype=np.int64)

    monitor: list[dict] = []
    coll_idx = 0
    t_phase = time.perf_counter()

    for i, g in enumerate(train_list):
        ev = load_gesture(DATA_DIR / g["path"])
        frames, meta = encode_gesture(ev, res=RES, bin_ms=BIN_MS,
                                       polarity_mode="1ch_combined")
        t0 = time.perf_counter()
        result = run_gesture_minimal(model, frames, learn=True)
        wall = time.perf_counter() - t0

        # Sanity check: NaN/Inf
        if torch.isnan(model.astrocytes.ca).any() or torch.isnan(model.syn_exc_exc.w_eff).any():
            print(f"  [STOP] NaN detected at gesture #{i}")
            ckpt_path = CKPT_DIR / f"weights_NAN_at_{i}.pt"
            torch.save({
                "w_base": model.syn_exc_exc.w_base.cpu(),
                "stdp_trace_pre": model.stdp_ee.trace_pre.cpu(),
                "stdp_trace_post": model.stdp_ee.trace_post.cpu(),
                "gesture_idx": i,
            }, ckpt_path)
            raise RuntimeError(f"NaN at gesture {i}, ckpt saved to {ckpt_path}")

        # Collect train representations (last third)
        if i >= last_third_start:
            train_rate[coll_idx] = result["rate_vector"]
            train_ca[coll_idx]   = result["ca_final"]
            train_y[coll_idx]    = g["class"]
            coll_idx += 1

        # Monitor
        if (i + 1) % args.monitor_every == 0 or i == n_train - 1:
            snap = snapshot_state(model, i, result["exc_rate_hz"])
            elapsed_min = (time.perf_counter() - t_phase) / 60
            eta_min = elapsed_min * (n_train - i - 1) / (i + 1)
            snap["wall_min_elapsed"] = round(elapsed_min, 2)
            monitor.append(snap)
            collected_so_far = coll_idx
            print(f"  [{i+1:4d}/{n_train}] "
                  f"el={elapsed_min:.1f}m ETA={eta_min:.1f}m | "
                  f"exc={result['exc_rate_hz']:.1f}Hz "
                  f"ca={snap['ca_mean']:.3f}/{snap['ca_max']:.2f} "
                  f"K={snap['n_active_astro']}/{snap['n_astro_total']} "
                  f"wb={snap['w_base_mean']:.3f}±{snap['w_base_std']:.3f}/{snap['w_base_max']:.2f} "
                  f"we_max={snap['w_eff_max']:.2f}{'!' if snap['w_eff_saturated'] else ''} "
                  f"coll={collected_so_far}",
                  flush=True)

        # Checkpoint
        if (i + 1) % args.ckpt_every == 0 or i == n_train - 1:
            ckpt_path = CKPT_DIR / f"weights_{i+1:05d}.pt"
            torch.save({
                "w_base":           model.syn_exc_exc.w_base.cpu(),
                "stdp_trace_pre":   model.stdp_ee.trace_pre.cpu(),
                "stdp_trace_post":  model.stdp_ee.trace_post.cpu(),
                "gesture_idx":      i,
            }, ckpt_path)

    # Trim if collected < n_collected (due to last_third_start rounding)
    train_rate = train_rate[:coll_idx]
    train_ca   = train_ca[:coll_idx]
    train_y    = train_y[:coll_idx]

    print(f"\n[Phase 1 done] elapsed {(time.perf_counter()-t_phase)/60:.1f} min, "
          f"collected {coll_idx} train representations")
    return train_rate, train_ca, train_y, monitor


# ── Phase 2: frozen test sweep ────────────────────────────────────────────────

def phase2_test(model: ACMSNNNetwork, test_list: list[dict]
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    n_test = len(test_list)
    n_astro = model.astrocytes.n_astrocytes
    test_rate = np.zeros((n_test, N_EXC), dtype=np.float32)
    test_ca   = np.zeros((n_test, n_astro), dtype=np.float32)
    test_y    = np.zeros(n_test, dtype=np.int64)

    nan_count = 0
    rate_acc = []

    print(f"\n[Phase 2] frozen test sweep: {n_test} gestures (learn=False)")
    t_phase = time.perf_counter()

    for i, g in enumerate(test_list):
        ev = load_gesture(DATA_DIR / g["path"])
        frames, meta = encode_gesture(ev, res=RES, bin_ms=BIN_MS,
                                       polarity_mode="1ch_combined")
        result = run_gesture_minimal(model, frames, learn=False)
        test_rate[i] = result["rate_vector"]
        test_ca[i]   = result["ca_final"]
        test_y[i]    = g["class"]
        rate_acc.append(result["exc_rate_hz"])

        if torch.isnan(model.astrocytes.ca).any():
            nan_count += 1

        if (i + 1) % 50 == 0 or i == n_test - 1:
            elapsed_min = (time.perf_counter() - t_phase) / 60
            eta_min = elapsed_min * (n_test - i - 1) / (i + 1)
            print(f"  [{i+1:3d}/{n_test}] el={elapsed_min:.1f}m ETA={eta_min:.1f}m "
                  f"avg_rate={np.mean(rate_acc):.2f}Hz",
                  flush=True)

    sentinel = {
        "nan_count":           nan_count,
        "mean_exc_rate_hz":    float(np.mean(rate_acc)),
        "std_exc_rate_hz":     float(np.std(rate_acc)),
    }
    print(f"[Phase 2 done] elapsed {(time.perf_counter()-t_phase)/60:.1f} min")
    return test_rate, test_ca, test_y, sentinel


# ── Readout ────────────────────────────────────────────────────────────────────

def train_readout(X_train: np.ndarray, y_train: np.ndarray,
                  X_test: np.ndarray, y_test: np.ndarray,
                  label: str) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix

    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    clf.fit(X_train, y_train)
    train_acc = clf.score(X_train, y_train)
    test_acc  = clf.score(X_test, y_test)

    pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=sorted(set(y_test) | set(y_train)))

    # Per-class accuracy
    per_class: dict[int, float] = {}
    classes_sorted = sorted(set(y_test))
    for cls in classes_sorted:
        mask = y_test == cls
        if mask.sum() > 0:
            per_class[int(cls)] = float((pred[mask] == cls).sum() / mask.sum())

    # Top confused pairs
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    confused_pairs = []
    classes_in_cm = sorted(set(y_test) | set(y_train))
    flat_idx = np.argsort(cm_no_diag.flatten())[::-1][:10]
    for fi in flat_idx:
        i_true, i_pred = np.unravel_index(fi, cm.shape)
        if cm[i_true, i_pred] > 0:
            confused_pairs.append({
                "true_class": int(classes_in_cm[i_true]),
                "pred_class": int(classes_in_cm[i_pred]),
                "count":      int(cm[i_true, i_pred]),
            })

    return {
        "label":         label,
        "train_acc":     float(train_acc),
        "test_acc":      float(test_acc),
        "per_class_acc": per_class,
        "confusion":     cm.tolist(),
        "classes_in_cm": classes_in_cm,
        "top_confused":  confused_pairs[:5],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train",      type=int, default=DEFAULT_N_TRAIN)
    parser.add_argument("--seed",         type=int, default=DEFAULT_SEED)
    parser.add_argument("--ckpt-every",   type=int, default=DEFAULT_CKPT_EVERY)
    parser.add_argument("--monitor-every",type=int, default=DEFAULT_MONITOR_EVERY)
    args = parser.parse_args()

    print("=" * 60)
    print("PATCH-DVS-03 — Single-task DVS readout (combined, сокр)")
    print("=" * 60)
    print(f"  n_train requested: {args.n_train}")
    print(f"  seed: {args.seed}")

    # Load metadata
    with open(DATA_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    train_all = meta["train"]
    test_all  = meta["test"]
    print(f"  total train: {len(train_all)}, test: {len(test_all)}")

    # Stratified subset
    train_list = select_stratified_subset(train_all, args.n_train, seed=args.seed)
    print(f"  selected train subset: {len(train_list)} gestures")
    print(f"  class dist: {dict(sorted(Counter(g['class'] for g in train_list).items()))}")

    # Build network
    cfg = build_cfg()
    print(f"\n  cfg: n_input={N_INPUT} n_exc={N_EXC} dt={DT} amp={AMP} γ={GAMMA}")
    model = build_model(cfg)
    print(f"  n_astrocytes: {model.astrocytes.n_astrocytes}")

    # Phase 1: STDP train + last-third representations
    train_rate, train_ca, train_y, monitor = phase1_train(model, train_list, args)
    np.save(REPR_DIR / "train_rate.npy", train_rate)
    np.save(REPR_DIR / "train_ca.npy", train_ca)
    np.save(REPR_DIR / "train_y.npy", train_y)
    (OUT_DIR / "train_monitor.json").write_text(
        json.dumps(monitor, indent=2), encoding="utf-8")
    print(f"  saved train repr ({train_rate.shape[0]} samples)")

    # Phase 2: frozen test
    test_rate, test_ca, test_y, sentinel = phase2_test(model, test_all)
    np.save(REPR_DIR / "test_rate.npy", test_rate)
    np.save(REPR_DIR / "test_ca.npy", test_ca)
    np.save(REPR_DIR / "test_y.npy", test_y)
    print(f"  saved test repr ({test_rate.shape[0]} samples)")

    # Readout
    print(f"\n[Readout] LogisticRegression on rate and Ca")
    res_rate = train_readout(train_rate, train_y, test_rate, test_y, "rate")
    res_ca   = train_readout(train_ca,   train_y, test_ca,   test_y, "ca_final")
    print(f"  rate: train={res_rate['train_acc']:.4f}  test={res_rate['test_acc']:.4f}")
    print(f"  ca:   train={res_ca['train_acc']:.4f}  test={res_ca['test_acc']:.4f}")

    # Baselines
    n_classes = len(set(test_y))
    random_baseline = 1.0 / n_classes
    cls_counts = Counter(test_y)
    majority_class = cls_counts.most_common(1)[0][0]
    majority_baseline = cls_counts[majority_class] / len(test_y)

    # Save results
    results = {
        "head": "ec99e80",
        "config": {
            "n_train_requested":   args.n_train,
            "n_train_actual":      len(train_list),
            "n_test":              len(test_all),
            "seed":                args.seed,
            "dt":                  DT,
            "n_input":             N_INPUT,
            "n_exc":               N_EXC,
            "gamma":               GAMMA,
            "amp":                 AMP,
            "polarity":            "1ch_combined",
            "mode":                "combined (last third of STDP)",
        },
        "n_train_repr_collected": int(train_rate.shape[0]),
        "n_test_repr_collected":  int(test_rate.shape[0]),
        "baselines": {
            "random":         random_baseline,
            "majority_class": majority_class,
            "majority_acc":   majority_baseline,
            "n_classes":      n_classes,
        },
        "readout_rate":  res_rate,
        "readout_ca":    res_ca,
        "sentinel_test": sentinel,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2),
                                          encoding="utf-8")
    print(f"\n[SAVED] {OUT_DIR/'results.json'}")

    # Summary
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ")
    print("=" * 60)
    print(f"  Baselines:")
    print(f"    random:           {random_baseline*100:.1f}%")
    print(f"    majority class:   {majority_baseline*100:.1f}% (class {majority_class})")
    print(f"  Readouts (test):")
    print(f"    rate-vector:      {res_rate['test_acc']*100:.1f}%  (train {res_rate['train_acc']*100:.1f}%)")
    print(f"    Ca-final:         {res_ca['test_acc']*100:.1f}%  (train {res_ca['train_acc']*100:.1f}%)")
    print(f"  Sentinel test:      NaN={sentinel['nan_count']}  "
          f"avg_rate={sentinel['mean_exc_rate_hz']:.2f}Hz")


if __name__ == "__main__":
    main()
