"""Восстановить results.json + отчёт из сохранённых repr/*.npy и train_monitor.

Эксперимент прошёл полностью, но финальный json.dumps упал на int64 типе.
Этот скрипт — recovery без перезапуска симуляции.
"""
import json
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent.parent
OUT  = ROOT / "results" / "etap_dvs" / "single_task"
REPR = OUT / "repr"

# JSON helpers — конвертация numpy типов
def _to_py(o):
    if isinstance(o, np.integer):  return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray):  return o.tolist()
    if isinstance(o, dict):  return {str(_to_py(k)): _to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_to_py(x) for x in o]
    return o

# Load
train_rate = np.load(REPR / "train_rate.npy")
train_ca   = np.load(REPR / "train_ca.npy")
train_y    = np.load(REPR / "train_y.npy")
test_rate  = np.load(REPR / "test_rate.npy")
test_ca    = np.load(REPR / "test_ca.npy")
test_y     = np.load(REPR / "test_y.npy")

print(f"train: rate={train_rate.shape} ca={train_ca.shape} y={train_y.shape}")
print(f"test:  rate={test_rate.shape}  ca={test_ca.shape}  y={test_y.shape}")
print(f"train classes: {sorted(set(train_y))}")
print(f"test classes:  {sorted(set(test_y))}")
print(f"train class dist: {dict(sorted(Counter(train_y).items()))}")
print(f"test class dist:  {dict(sorted(Counter(test_y).items()))}")


def train_readout(X_tr, y_tr, X_te, y_te, label):
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    clf.fit(X_tr, y_tr)
    tr_acc = float(clf.score(X_tr, y_tr))
    te_acc = float(clf.score(X_te, y_te))
    pred = clf.predict(X_te)
    classes = sorted(set(y_te.tolist()) | set(y_tr.tolist()))
    cm = confusion_matrix(y_te, pred, labels=classes)

    per_class = {}
    for cls in sorted(set(y_te.tolist())):
        mask = y_te == cls
        if mask.sum() > 0:
            per_class[int(cls)] = float((pred[mask] == cls).sum() / mask.sum())

    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    flat_idx = np.argsort(cm_no_diag.flatten())[::-1][:10]
    confused = []
    for fi in flat_idx:
        i_t, i_p = np.unravel_index(fi, cm.shape)
        if cm[i_t, i_p] > 0:
            confused.append({
                "true_class": int(classes[i_t]),
                "pred_class": int(classes[i_p]),
                "count":      int(cm[i_t, i_p]),
            })

    return {
        "label":         label,
        "train_acc":     tr_acc,
        "test_acc":      te_acc,
        "per_class_acc": per_class,
        "confusion":     cm.tolist(),
        "classes_in_cm": [int(c) for c in classes],
        "top_confused":  confused[:5],
    }


print("\n[Readout] LogisticRegression")
res_rate = train_readout(train_rate, train_y, test_rate, test_y, "rate")
res_ca   = train_readout(train_ca,   train_y, test_ca,   test_y, "ca_final")
print(f"  rate: train={res_rate['train_acc']:.4f}  test={res_rate['test_acc']:.4f}")
print(f"  ca:   train={res_ca['train_acc']:.4f}    test={res_ca['test_acc']:.4f}")

# Baselines
n_classes = len(set(test_y.tolist()))
random_baseline = 1.0 / n_classes
cls_counts = Counter(test_y.tolist())
majority_class = cls_counts.most_common(1)[0][0]
majority_baseline = cls_counts[majority_class] / len(test_y)

# Read monitor (для wall-time и насыщения)
monitor = []
mp = OUT / "train_monitor.json"
if mp.exists():
    with open(mp, encoding="utf-8") as f:
        monitor = json.load(f)

frac_saturated_train = float(sum(1 for s in monitor if s.get("w_eff_saturated")) / max(len(monitor), 1))
t_sat_first = None
for s in monitor:
    if s.get("w_eff_saturated"):
        t_sat_first = s["gesture_idx"]
        break

# Wall-time из stdout (читаем "Phase 1 done" и "Phase 2 done")
stdout = (OUT / "single_task_stdout.txt").read_text(encoding="utf-8")
wall_phase1 = wall_phase2 = None
for line in stdout.splitlines():
    if "Phase 1 done" in line and "elapsed" in line:
        # "[Phase 1 done] elapsed 732.5 min, collected 168 train representations"
        try:
            wall_phase1 = float(line.split("elapsed ")[1].split(" min")[0])
        except Exception: pass
    if "Phase 2 done" in line and "elapsed" in line:
        try:
            wall_phase2 = float(line.split("elapsed ")[1].split(" min")[0])
        except Exception: pass

results = {
    "head": "ec99e80",
    "config": {
        "n_train_actual":      int(train_rate.shape[0]),  # collected (168)
        "n_test":              int(test_rate.shape[0]),
        "seed":                42,
        "dt":                  0.5,
        "n_input":             4096,
        "n_exc":               4096,
        "n_astro":             256,
        "gamma":               1.0,
        "amp":                 18.0,
        "polarity":            "1ch_combined",
        "mode":                "combined (last third of STDP)",
    },
    "wall_min": {
        "phase1_stdp_train": wall_phase1,
        "phase2_frozen_test": wall_phase2,
        "total": (wall_phase1 or 0) + (wall_phase2 or 0),
    },
    "n_train_repr_collected": int(train_rate.shape[0]),
    "n_test_repr_collected":  int(test_rate.shape[0]),
    "baselines": {
        "random":         float(random_baseline),
        "majority_class": int(majority_class),
        "majority_acc":   float(majority_baseline),
        "n_classes":      int(n_classes),
    },
    "readout_rate":  res_rate,
    "readout_ca":    res_ca,
    "monitor_summary": {
        "n_snapshots":          len(monitor),
        "frac_saturated_train": frac_saturated_train,
        "t_sat_first_gesture":  t_sat_first,
        "final_wb_mean":        monitor[-1]["w_base_mean"]  if monitor else None,
        "final_wb_std":         monitor[-1]["w_base_std"]   if monitor else None,
        "final_wb_max":         monitor[-1]["w_base_max"]   if monitor else None,
    },
}

# Cleanly serialize
results_py = _to_py(results)
(OUT / "results.json").write_text(json.dumps(results_py, indent=2),
                                  encoding="utf-8")

print("\n" + "=" * 60)
print("РЕЗУЛЬТАТЫ")
print("=" * 60)
print(f"  Baselines:")
print(f"    random:           {random_baseline*100:.1f}%")
print(f"    majority class:   {majority_baseline*100:.1f}% (class {majority_class})")
print(f"  Readouts (test):")
print(f"    rate-vector:      {res_rate['test_acc']*100:.1f}%  (train {res_rate['train_acc']*100:.1f}%)")
print(f"    Ca-final:         {res_ca['test_acc']*100:.1f}%  (train {res_ca['train_acc']*100:.1f}%)")
print(f"  Wall:               P1={wall_phase1:.0f}m + P2={wall_phase2:.0f}m = {(wall_phase1+wall_phase2)/60:.1f}h")
print(f"  Saved: {OUT/'results.json'}")
