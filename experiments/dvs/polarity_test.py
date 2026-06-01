"""PATCH-DVS-04 — Дешёвый тест полярности через амплитуду (encoder-only).

Сравнивает 3 схемы энкодинга на ОДНОМ random frozen reservoir:
  combined: бинарная маска (baseline, как single-task)
  amp:      ON=1.0, OFF=0.5 (гипотеза студента)
  amp2:     ON=1.0, OFF=0.3 (если amp дал сдвиг)

Выборка: 6 классов (c2,c3 контроль; c4-7 мишень с CW/CCW симметрией).
~20 train + полный test per class, окно 2000мс (усечение для изоляции энкодера).

Wall-time: ~2-3 часа в зависимости от amp2.

Использование:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u -m experiments.dvs.polarity_test
"""
from __future__ import annotations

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from network.acm_snn import ACMSNNNetwork
from experiments.dvs.dvs_encoder import load_gesture, encode_gesture

# ── Конфигурация ──────────────────────────────────────────────────────────────

RES         = 64
BIN_MS      = 20
HOLD_STEPS  = 40
DT          = 0.5
N_INPUT     = RES * RES
N_EXC       = RES * RES
N_INH       = N_INPUT
DOMAIN_SIZE = 4
GAMMA       = 1.0
AMP_DP      = 18.0
SEED        = 42

# Усечение окна для изоляции энкодера
T_WINDOW_MS = 2000.0
MAX_BINS    = int(T_WINDOW_MS / BIN_MS)  # 100 бинов

# Выборка
CLASSES_TARGET  = [2, 3, 4, 5, 6, 7]    # 6 классов
N_TRAIN_PER_CLS = 20
N_TEST_PER_CLS  = 24

# Схемы энкодинга
SCHEMES = {
    "combined": {"polarity_mode": "1ch_combined"},
    "amp":      {"polarity_mode": "1ch_amp", "amp_on": 1.0, "amp_off": 0.5},
    "amp2":     {"polarity_mode": "1ch_amp", "amp_on": 1.0, "amp_off": 0.3},
}

DATA_DIR = ROOT / "data" / "dvs_npz"
OUT_DIR  = ROOT / "results" / "etap_dvs" / "polarity_test"
REPR_DIR = OUT_DIR / "repr"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPR_DIR.mkdir(exist_ok=True)


# ── Выборка ───────────────────────────────────────────────────────────────────

def select_subset(meta_entries: list[dict],
                  n_per_class: int,
                  classes: list[int],
                  seed: int) -> list[dict]:
    """Стратифицированный sample n_per_class на каждый класс."""
    by_class: dict[int, list[dict]] = {c: [] for c in classes}
    for e in meta_entries:
        if e["class"] in by_class:
            by_class[e["class"]].append(e)

    rng = np.random.RandomState(seed)
    selected = []
    for cls in classes:
        avail = by_class[cls]
        if len(avail) == 0:
            print(f"  [WARN] class {cls}: no samples in split")
            continue
        n_take = min(n_per_class, len(avail))
        idx = rng.permutation(len(avail))[:n_take]
        for i in idx:
            selected.append(avail[i])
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
    cfg["_direct_poisson_amp"]    = AMP_DP
    cfg["_domain_layout"]         = "block2d"
    cfg["astrocytes"]["gamma"]    = GAMMA
    cfg["mgluR"]["use_mgluR"]     = True
    return cfg


def build_frozen_reservoir(cfg: dict) -> ACMSNNNetwork:
    torch.manual_seed(SEED)
    torch.cuda.empty_cache()
    model = ACMSNNNetwork(cfg).to("cuda")
    model.eval()
    return model


# ── Прогон одного жеста ──────────────────────────────────────────────────────

def run_gesture_truncated(model: ACMSNNNetwork,
                          frames: np.ndarray,
                          max_bins: int = MAX_BINS) -> dict:
    """Прогнать первые max_bins бинов жеста, frozen reservoir.

    Returns rate_vector и ca_final, плюс firing rate.
    """
    T_bins_full = frames.shape[0]
    T_bins = min(T_bins_full, max_bins)
    # Если жест короче окна — паддинг нулями
    if T_bins_full < max_bins:
        pad = np.zeros((max_bins - T_bins_full, frames.shape[1]),
                       dtype=frames.dtype)
        frames_eff = np.concatenate([frames, pad], axis=0)
    else:
        frames_eff = frames[:max_bins]
    n_eff = frames_eff.shape[0]
    total_steps = n_eff * HOLD_STEPS
    sim_time_ms = total_steps * DT

    model.reset()
    frames_gpu = torch.from_numpy(frames_eff).to("cuda")
    rate_accum = torch.zeros(N_EXC, device="cuda")
    total_exc_spikes = 0.0

    with torch.no_grad():
        for bin_i in range(n_eff):
            x = frames_gpu[bin_i]
            for _ in range(HOLD_STEPS):
                model.step(x, learn=False)
                exc_spikes = model.exc_spikes_prev
                rate_accum += exc_spikes.float()
                total_exc_spikes += float(exc_spikes.sum().item())

    exc_rate_hz = total_exc_spikes / N_EXC / (sim_time_ms / 1000.0)
    rate_vector = (rate_accum / total_steps).cpu().numpy().astype(np.float32)
    ca_final = model.astrocytes.ca.detach().cpu().numpy().astype(np.float32)

    return {
        "rate_vector":  rate_vector,
        "ca_final":     ca_final,
        "exc_rate_hz":  float(exc_rate_hz),
        "T_bins_used":  int(n_eff),
    }


# ── Прогон одной схемы ────────────────────────────────────────────────────────

def collect_repr(scheme_name: str, scheme_cfg: dict,
                 train_list: list[dict], test_list: list[dict],
                 model: ACMSNNNetwork) -> dict:
    """Прогнать train+test через frozen reservoir с заданной схемой энкодинга."""
    print(f"\n[scheme '{scheme_name}'] mode={scheme_cfg['polarity_mode']}", flush=True)
    n_astro = model.astrocytes.n_astrocytes

    def _collect(lst: list[dict], label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        n = len(lst)
        ca = np.zeros((n, n_astro), dtype=np.float32)
        rate = np.zeros((n, N_EXC), dtype=np.float32)
        y = np.zeros(n, dtype=np.int64)
        rates_hz = []
        nan_count = 0
        t0 = time.perf_counter()
        for i, g in enumerate(lst):
            ev = load_gesture(DATA_DIR / g["path"])
            frames, _meta = encode_gesture(
                ev, res=RES, bin_ms=BIN_MS, **scheme_cfg)
            result = run_gesture_truncated(model, frames, max_bins=MAX_BINS)
            ca[i] = result["ca_final"]
            rate[i] = result["rate_vector"]
            y[i] = g["class"]
            rates_hz.append(result["exc_rate_hz"])

            if torch.isnan(model.astrocytes.ca).any():
                nan_count += 1

            if (i + 1) % 50 == 0 or i == n - 1:
                el = (time.perf_counter() - t0) / 60
                eta = el * (n - i - 1) / (i + 1)
                print(f"    [{label}][{scheme_name}] [{i+1:3d}/{n}] "
                      f"el={el:.1f}m ETA={eta:.1f}m  "
                      f"avg_rate={np.mean(rates_hz):.2f}Hz",
                      flush=True)
        return rate, ca, y, {
            "nan_count":       int(nan_count),
            "mean_rate_hz":    float(np.mean(rates_hz)),
            "std_rate_hz":     float(np.std(rates_hz)),
            "wall_min":        round((time.perf_counter() - t0) / 60, 2),
        }

    tr_rate, tr_ca, tr_y, tr_stats = _collect(train_list, "train")
    te_rate, te_ca, te_y, te_stats = _collect(test_list, "test")

    # Сохранение
    np.save(REPR_DIR / f"repr_{scheme_name}_train_ca.npy", tr_ca)
    np.save(REPR_DIR / f"repr_{scheme_name}_train_rate.npy", tr_rate)
    np.save(REPR_DIR / f"repr_{scheme_name}_train_y.npy", tr_y)
    np.save(REPR_DIR / f"repr_{scheme_name}_test_ca.npy", te_ca)
    np.save(REPR_DIR / f"repr_{scheme_name}_test_rate.npy", te_rate)
    np.save(REPR_DIR / f"repr_{scheme_name}_test_y.npy", te_y)

    return {
        "scheme":      scheme_name,
        "train_stats": tr_stats,
        "test_stats":  te_stats,
        "train_rate":  tr_rate, "train_ca": tr_ca, "train_y": tr_y,
        "test_rate":   te_rate, "test_ca":  te_ca, "test_y":  te_y,
    }


# ── Readout + confusion ───────────────────────────────────────────────────────

def readout_eval(X_tr, y_tr, X_te, y_te) -> dict:
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    classes = sorted(set(y_te.tolist()) | set(y_tr.tolist()))
    cm = confusion_matrix(y_te, pred, labels=classes)

    per_class = {}
    for cls in sorted(set(y_te.tolist())):
        mask = y_te == cls
        if mask.sum() > 0:
            per_class[int(cls)] = float((pred[mask] == cls).sum() / mask.sum())

    # Симметричные путаницы по индексам классов
    confusions = {}
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    for (t, p) in [(5, 4), (4, 5), (7, 6), (6, 7)]:
        if t in cls_to_idx and p in cls_to_idx:
            confusions[f"c{t}->c{p}"] = int(cm[cls_to_idx[t], cls_to_idx[p]])

    return {
        "train_acc":     float(clf.score(X_tr, y_tr)),
        "test_acc":      float(clf.score(X_te, y_te)),
        "per_class_acc": per_class,
        "confusion":     cm.tolist(),
        "classes":       [int(c) for c in classes],
        "sym_confusions": confusions,
    }


def evaluate_scheme(res: dict) -> dict:
    """Linear readout для Ca и Rate, метрики путаницы."""
    rate_eval = readout_eval(res["train_rate"], res["train_y"],
                              res["test_rate"],  res["test_y"])
    ca_eval = readout_eval(res["train_ca"],   res["train_y"],
                            res["test_ca"],    res["test_y"])
    return {
        "scheme":      res["scheme"],
        "train_stats": res["train_stats"],
        "test_stats":  res["test_stats"],
        "readout_rate": rate_eval,
        "readout_ca":   ca_eval,
    }


# ── Verdict §4.3 ──────────────────────────────────────────────────────────────

def verdict(scheme_eval: dict, baseline_eval: dict) -> dict:
    """Сравнить scheme против baseline (combined) по §4.3."""
    # Симметричная путаница (по Ca readout — он сильнее)
    def total_sym(e: dict) -> int:
        return sum(e["readout_ca"]["sym_confusions"].values())

    sym_b = total_sym(baseline_eval)
    sym_s = total_sym(scheme_eval)
    sym_drop_abs = sym_b - sym_s
    sym_drop_rel = sym_drop_abs / max(sym_b, 1)

    # Контроль c2,c3 (acc по Ca readout)
    def ctrl_acc(e: dict) -> float:
        pc = e["readout_ca"]["per_class_acc"]
        accs = [pc.get(2, 0.0), pc.get(3, 0.0)]
        return float(np.mean([a for a in accs if a is not None]))

    ctrl_b = ctrl_acc(baseline_eval)
    ctrl_s = ctrl_acc(scheme_eval)
    ctrl_drop = ctrl_b - ctrl_s

    # Решение
    if sym_drop_rel >= 0.30 and ctrl_drop <= 0.05:
        v = "WIN"
        reason = (f"sym confusion ↓{sym_drop_rel*100:.0f}% (≥30%) AND "
                  f"control drop {ctrl_drop*100:+.1f}pp (≤5pp)")
    elif sym_drop_rel >= 0.10:
        v = "PARTIAL"
        reason = (f"sym confusion ↓{sym_drop_rel*100:.0f}% (in 10-30%) "
                  f"OR control drop {ctrl_drop*100:+.1f}pp")
    else:
        v = "FAIL"
        reason = (f"sym confusion drop {sym_drop_rel*100:+.0f}% (<10%) "
                  f"OR control drop {ctrl_drop*100:+.1f}pp")

    return {
        "verdict":         v,
        "reason":          reason,
        "sym_total_baseline": sym_b,
        "sym_total_scheme":   sym_s,
        "sym_drop_abs":       int(sym_drop_abs),
        "sym_drop_rel":       round(float(sym_drop_rel), 4),
        "ctrl_acc_baseline":  round(ctrl_b, 4),
        "ctrl_acc_scheme":    round(ctrl_s, 4),
        "ctrl_drop":          round(ctrl_drop, 4),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PATCH-DVS-04 — Polarity test (amplitude encoding)")
    print("=" * 60)

    # Selection
    with open(DATA_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    train_list = select_subset(meta["train"], N_TRAIN_PER_CLS,
                                CLASSES_TARGET, seed=SEED)
    test_list = select_subset(meta["test"], N_TEST_PER_CLS,
                                CLASSES_TARGET, seed=SEED + 1)

    print(f"\n[selection] classes={CLASSES_TARGET}")
    print(f"  train: {len(train_list)} ({dict(sorted(Counter(g['class'] for g in train_list).items()))})")
    print(f"  test:  {len(test_list)} ({dict(sorted(Counter(g['class'] for g in test_list).items()))})")
    print(f"  train users: {sorted(set(g['user'] for g in train_list))}")
    print(f"  test users:  {sorted(set(g['user'] for g in test_list))}")
    user_overlap = set(g['user'] for g in train_list) & set(g['user'] for g in test_list)
    print(f"  user overlap: {sorted(user_overlap)} (must be empty)")
    if user_overlap:
        print("  [STOP] user overlap detected")
        return

    # Cfg + reservoir
    cfg = build_cfg()
    print(f"\n[cfg] n_input={N_INPUT} n_exc={N_EXC} dt={DT} γ={GAMMA} "
          f"window={T_WINDOW_MS}ms ({MAX_BINS} bins)")
    print(f"  Reservoir: random frozen, seed={SEED}, learn=False")

    # Прогон 3 схем — модель строим заново для каждой, чтобы Ca/буферы
    # были чистыми (но веса с одним и тем же seed → identical reservoir).
    all_results: dict = {}
    t_start = time.perf_counter()

    for scheme_name, scheme_cfg in [
        ("combined", SCHEMES["combined"]),
        ("amp",      SCHEMES["amp"]),
    ]:
        model = build_frozen_reservoir(cfg)
        res = collect_repr(scheme_name, scheme_cfg,
                            train_list, test_list, model)
        evaluation = evaluate_scheme(res)
        all_results[scheme_name] = evaluation
        del model
        torch.cuda.empty_cache()
        print(f"  [{scheme_name}] ca_test_acc={evaluation['readout_ca']['test_acc']:.4f}  "
              f"rate_test_acc={evaluation['readout_rate']['test_acc']:.4f}",
              flush=True)

    # Решение про amp2
    v_amp = verdict(all_results["amp"], all_results["combined"])
    print(f"\n[verdict amp vs combined] {v_amp['verdict']}: {v_amp['reason']}")

    if v_amp["sym_drop_abs"] > 0:
        print(f"  amp дал сдвиг ({v_amp['sym_drop_abs']} меньше путаниц) → запускаем amp2")
        model = build_frozen_reservoir(cfg)
        res = collect_repr("amp2", SCHEMES["amp2"],
                            train_list, test_list, model)
        evaluation = evaluate_scheme(res)
        all_results["amp2"] = evaluation
        del model
        torch.cuda.empty_cache()
        v_amp2 = verdict(all_results["amp2"], all_results["combined"])
        print(f"  [amp2 vs combined] {v_amp2['verdict']}: {v_amp2['reason']}")
    else:
        v_amp2 = None
        print(f"  amp не дал сдвига → amp2 пропущен (экономия времени)")

    # Save results
    output = {
        "head": "8ca4bb1",
        "config": {
            "seed":          SEED,
            "dt":            DT,
            "n_input":       N_INPUT,
            "n_exc":         N_EXC,
            "n_astro":       int(all_results["combined"]["readout_ca"]["confusion"]),  # placeholder
            "gamma":         GAMMA,
            "amp_dp":        AMP_DP,
            "T_window_ms":   T_WINDOW_MS,
            "max_bins":      MAX_BINS,
            "classes":       CLASSES_TARGET,
            "n_train_per_class": N_TRAIN_PER_CLS,
            "n_test_per_class":  N_TEST_PER_CLS,
            "n_train_actual":    len(train_list),
            "n_test_actual":     len(test_list),
            "learn":             False,
        },
        "schemes": {
            sn: {
                "scheme":      ev["scheme"],
                "train_stats": ev["train_stats"],
                "test_stats":  ev["test_stats"],
                "readout_rate": ev["readout_rate"],
                "readout_ca":   ev["readout_ca"],
            }
            for sn, ev in all_results.items()
        },
        "verdict_amp_vs_combined":  v_amp,
        "verdict_amp2_vs_combined": v_amp2,
        "total_wall_min": round((time.perf_counter() - t_start) / 60, 2),
    }
    # Fix placeholder (was for type)
    output["config"]["n_astro"] = int(np.load(REPR_DIR / "repr_combined_test_ca.npy").shape[1])

    (OUT_DIR / "results.json").write_text(
        json.dumps(output, indent=2, default=lambda o: int(o) if hasattr(o, "item") else str(o)),
        encoding="utf-8")
    print(f"\n[SAVED] {OUT_DIR/'results.json'}")
    print(f"  Total wall: {output['total_wall_min']:.1f} min")

    # Print summary
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ")
    print("=" * 60)
    print(f"  {'scheme':<10}{'Ca test':<10}{'rate test':<11}{'sym_total':<11}")
    print(f"  " + "-" * 42)
    for sn, ev in all_results.items():
        sym_t = sum(ev["readout_ca"]["sym_confusions"].values())
        print(f"  {sn:<10}{ev['readout_ca']['test_acc']*100:>6.1f}%   "
              f"{ev['readout_rate']['test_acc']*100:>6.1f}%    "
              f"{sym_t:>4}")
    print()
    print(f"  Verdict (amp vs combined): {v_amp['verdict']}")
    if v_amp2:
        print(f"  Verdict (amp2 vs combined): {v_amp2['verdict']}")


if __name__ == "__main__":
    main()
