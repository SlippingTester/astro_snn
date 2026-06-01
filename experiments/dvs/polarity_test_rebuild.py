"""Восстановить results.json для PATCH-DVS-04 из сохранённых repr."""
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
OUT  = ROOT / "results" / "etap_dvs" / "polarity_test"
REPR = OUT / "repr"

SCHEMES = ["combined", "amp", "amp2"]


def _to_py(o):
    if isinstance(o, np.integer):  return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray):  return o.tolist()
    if isinstance(o, dict):  return {str(_to_py(k)): _to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_to_py(x) for x in o]
    return o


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
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    confusions = {}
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
        "sym_total":     int(sum(confusions.values())),
    }


def verdict(scheme: dict, baseline: dict) -> dict:
    sym_b = baseline["readout_ca"]["sym_total"]
    sym_s = scheme["readout_ca"]["sym_total"]
    sym_drop_abs = sym_b - sym_s
    sym_drop_rel = sym_drop_abs / max(sym_b, 1)
    pc_b = baseline["readout_ca"]["per_class_acc"]
    pc_s = scheme["readout_ca"]["per_class_acc"]
    ctrl_b = float(np.mean([pc_b.get(2, 0.0), pc_b.get(3, 0.0)]))
    ctrl_s = float(np.mean([pc_s.get(2, 0.0), pc_s.get(3, 0.0)]))
    ctrl_drop = ctrl_b - ctrl_s
    if sym_drop_rel >= 0.30 and ctrl_drop <= 0.05:
        v = "WIN"
        reason = f"sym ↓{sym_drop_rel*100:.0f}% AND control drop {ctrl_drop*100:+.1f}pp"
    elif sym_drop_rel >= 0.10 and ctrl_drop <= 0.05:
        v = "PARTIAL"
        reason = f"sym ↓{sym_drop_rel*100:.0f}% in 10-30% AND control intact"
    elif sym_drop_rel >= 0.10 and ctrl_drop > 0.05:
        v = "PARTIAL/control-loss"
        reason = (f"sym ↓{sym_drop_rel*100:.0f}% but control dropped "
                  f"{ctrl_drop*100:+.1f}pp (>5pp)")
    else:
        v = "FAIL"
        reason = f"sym drop {sym_drop_rel*100:+.0f}% (<10%) or control {ctrl_drop*100:+.1f}pp"
    return {
        "verdict":      v,
        "reason":       reason,
        "sym_total_baseline": int(sym_b),
        "sym_total_scheme":   int(sym_s),
        "sym_drop_abs":       int(sym_drop_abs),
        "sym_drop_rel":       round(float(sym_drop_rel), 4),
        "ctrl_acc_baseline":  round(ctrl_b, 4),
        "ctrl_acc_scheme":    round(ctrl_s, 4),
        "ctrl_drop":          round(ctrl_drop, 4),
    }


# Load all schemes
all_eval: dict = {}
for sn in SCHEMES:
    p = REPR / f"repr_{sn}_train_ca.npy"
    if not p.exists():
        print(f"  [skip] {sn}: missing repr")
        continue
    tr_rate = np.load(REPR / f"repr_{sn}_train_rate.npy")
    tr_ca   = np.load(REPR / f"repr_{sn}_train_ca.npy")
    tr_y    = np.load(REPR / f"repr_{sn}_train_y.npy")
    te_rate = np.load(REPR / f"repr_{sn}_test_rate.npy")
    te_ca   = np.load(REPR / f"repr_{sn}_test_ca.npy")
    te_y    = np.load(REPR / f"repr_{sn}_test_y.npy")

    rate_eval = readout_eval(tr_rate, tr_y, te_rate, te_y)
    ca_eval   = readout_eval(tr_ca,   tr_y, te_ca,   te_y)
    all_eval[sn] = {
        "scheme":       sn,
        "readout_rate": rate_eval,
        "readout_ca":   ca_eval,
    }
    print(f"  {sn:<10} Ca test={ca_eval['test_acc']*100:.2f}%  "
          f"rate test={rate_eval['test_acc']*100:.2f}%  "
          f"sym_total(Ca)={ca_eval['sym_total']}")

# Verdicts
v_amp  = verdict(all_eval["amp"],  all_eval["combined"]) if "amp"  in all_eval else None
v_amp2 = verdict(all_eval["amp2"], all_eval["combined"]) if "amp2" in all_eval else None

print()
if v_amp:
    print(f"[amp vs combined] {v_amp['verdict']}: {v_amp['reason']}")
if v_amp2:
    print(f"[amp2 vs combined] {v_amp2['verdict']}: {v_amp2['reason']}")

# n_astro from shape
n_astro = int(np.load(REPR / "repr_combined_test_ca.npy").shape[1])

output = {
    "head": "8ca4bb1",
    "config": {
        "seed":          42,
        "dt":            0.5,
        "n_input":       4096,
        "n_exc":         4096,
        "n_astro":       n_astro,
        "gamma":         1.0,
        "amp_dp":        18.0,
        "T_window_ms":   2000.0,
        "max_bins":      100,
        "classes":       [2, 3, 4, 5, 6, 7],
        "n_train_per_class": 20,
        "n_test_per_class":  24,
        "learn":         False,
        "polarity_schemes": {
            "combined": "1ch_combined (binary OR)",
            "amp":      "1ch_amp ON=1.0 OFF=0.5",
            "amp2":     "1ch_amp ON=1.0 OFF=0.3",
        },
    },
    "schemes":                  _to_py(all_eval),
    "verdict_amp_vs_combined":  _to_py(v_amp)  if v_amp  else None,
    "verdict_amp2_vs_combined": _to_py(v_amp2) if v_amp2 else None,
}

(OUT / "results.json").write_text(json.dumps(output, indent=2),
                                  encoding="utf-8")
print(f"\n[SAVED] {OUT/'results.json'}")
