"""PATCH-DVS-03 §1 GATE: проверка user-disjoint train/test split."""
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent.parent
META = ROOT / "data" / "dvs_npz" / "metadata.json"
OUT  = ROOT / "results" / "etap_dvs" / "single_task" / "split_check.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

with open(META, encoding="utf-8") as f:
    meta = json.load(f)

train_users = set()
test_users = set()
for e in meta["train"]:
    train_users.add(e["user"])
for e in meta["test"]:
    test_users.add(e["user"])

overlap = train_users & test_users

# Дополнительно: classes distribution
from collections import Counter
tr_classes = Counter(e["class"] for e in meta["train"])
te_classes = Counter(e["class"] for e in meta["test"])

result = {
    "n_train":              len(meta["train"]),
    "n_test":               len(meta["test"]),
    "n_users_train":        len(train_users),
    "n_users_test":         len(test_users),
    "users_train":          sorted(train_users),
    "users_test":           sorted(test_users),
    "user_overlap":         sorted(overlap),
    "user_overlap_count":   len(overlap),
    "user_disjoint":        len(overlap) == 0,
    "class_dist_train":     dict(sorted(tr_classes.items())),
    "class_dist_test":      dict(sorted(te_classes.items())),
}

OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

print("=" * 60)
print("PATCH-DVS-03 §1 GATE: user-disjoint check")
print("=" * 60)
print(f"  train: {result['n_train']} gestures, {result['n_users_train']} unique users")
print(f"  test:  {result['n_test']} gestures, {result['n_users_test']} unique users")
print(f"  users train: {result['users_train']}")
print(f"  users test:  {result['users_test']}")
print(f"  OVERLAP: {result['user_overlap']}")
print()
if result["user_disjoint"]:
    print("  ✓ user-disjoint: PASS — можно идти в обучение")
else:
    print(f"  ✗ STOP: пересечение {result['user_overlap_count']} subjects")
print()
print(f"  Class distribution (train): {result['class_dist_train']}")
print(f"  Class distribution (test):  {result['class_dist_test']}")
print(f"\n  Saved: {OUT}")
