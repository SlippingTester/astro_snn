"""Reanalyze CL results: where does forgetting happen? (PATCH-CL-04)

Работает на сохранённых данных (0 GPU):
  - readout_oracle.json: накопленные train spike-counts + labels + task_ids
  - readout_sequential.json: per-task train spike-counts + labels
  - task_*_per_domain.json: Ca/a_astro после каждой task

ВАЖНО: для accuracy matrix нужны TEST spike-counts. Если они НЕ были
сохранены в исходном run (только train counts в readout файлах), Блоки
1-2 используют held-out split train counts как proxy для test.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_full_reanalyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
N_TASKS = 5

CONFIGS = {
    "g00": {"dir": "cl_full_g00", "gamma": 0.0, "label": "SNN baseline"},
    "g10": {"dir": "cl_full_g10", "gamma": 1.0, "label": "ACM gamma=1"},
}

TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}


def load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_oracle(config_dir: str):
    """Загрузить readout_oracle.json → (X, y, task_ids)."""
    blob = load_json(RESULTS_DIR / config_dir / "readout_oracle.json")
    if blob is None:
        return None
    data = blob["data"]
    X = np.array(data["spike_counts"], dtype=np.float32)
    y = np.array(data["labels"], dtype=np.int64)
    task_ids = np.array(data["task_ids"], dtype=np.int64)
    return X, y, task_ids


def load_sequential(config_dir: str):
    """Загрузить readout_sequential.json → dict[task_id] -> (X, y)."""
    blob = load_json(RESULTS_DIR / config_dir / "readout_sequential.json")
    if blob is None:
        return None
    data = blob["data"]
    result = {}
    for k_str, task_data in data.items():
        k = int(k_str)
        X = np.array(task_data["spike_counts"], dtype=np.float32)
        y = np.array(task_data["labels"], dtype=np.int64)
        result[k] = (X, y)
    return result


def train_test_split_by_task(X, y, task_ids, test_frac=0.2, seed=42):
    """Разбить накопленные данные на train/test внутри каждой task."""
    rng = np.random.RandomState(seed)
    train_idx, test_idx = [], []
    for t in np.unique(task_ids):
        idx = np.where(task_ids == t)[0]
        rng.shuffle(idx)
        n_test = int(len(idx) * test_frac)
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    return np.array(train_idx), np.array(test_idx)


# ============================================================
# БЛОК 1 — Sequential / context-specific readout
# ============================================================
def block1_sequential_readout(config_dir: str, label: str):
    """Per-task classifier, тестируем на held-out той же task.

    Это context-specific: classifier обучен на counts task k из момента
    предъявления k, тестируется на held-out counts той же task k.
    Если accuracy высокая для ВСЕХ task → reservoir сохранил информацию.
    """
    from sklearn.linear_model import LogisticRegression

    print(f"\n{'='*70}")
    print(f"БЛОК 1 — Context-specific (sequential) readout: {label}")
    print(f"{'='*70}")

    seq = load_sequential(config_dir)
    if seq is None:
        print("  [SKIP] readout_sequential.json не найден")
        return None

    results = {}
    print(f"  {'task':<6}{'classes':<10}{'n_samples':<12}{'self_acc':<10}")
    for k in sorted(seq.keys()):
        X, y = seq[k]
        # Held-out split внутри task
        rng = np.random.RandomState(42 + k)
        idx = np.arange(len(X))
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * 0.2))
        test_i, train_i = idx[:n_test], idx[n_test:]

        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(X[train_i], y[train_i])
        acc = clf.score(X[test_i], y[test_i])
        results[k] = acc
        print(f"  {k:<6}{str(TASK_CLASSES[k]):<10}{len(X):<12}{acc:<10.4f}")

    mean_self = np.mean(list(results.values()))
    print(f"  Mean self-accuracy (context-specific): {mean_self:.4f}")
    return results


# ============================================================
# БЛОК 2 — Oracle vs Sequential cross-task matrix
# ============================================================
def block2_cross_task_matrix(config_dir: str, label: str):
    """Построить две accuracy matrix:
    - Oracle: единый classifier на всех накопленных данных
    - Cross-task: classifier task k тестируется на task s counts

    Если cross-task[k, k] высокая, но oracle путает старые tasks → readout
    artifact (H1). Если cross-task[s, s] для старых s тоже падает → H2.
    """
    from sklearn.linear_model import LogisticRegression

    print(f"\n{'='*70}")
    print(f"БЛОК 2 — Cross-task representation matrix: {label}")
    print(f"{'='*70}")

    seq = load_sequential(config_dir)
    if seq is None:
        print("  [SKIP] sequential data missing")
        return None

    # Обучаем classifier на каждой task, тестируем на каждой другой
    # cross[k][s] = точность clf(task k) на данных task s
    # Поскольку у разных tasks РАЗНЫЕ классы, тестируем только k==s
    # (классы не пересекаются). Поэтому диагональ = retention.
    #
    # Но для проверки контекстного сдвига полезно: обучить на task k,
    # применить к task k данным, СОБРАННЫМ ПОЗЖЕ (если есть в oracle).

    print("  Диагональ cross-task (self-classification retention):")
    diag = {}
    for k in sorted(seq.keys()):
        X, y = seq[k]
        rng = np.random.RandomState(100 + k)
        idx = np.arange(len(X))
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * 0.2))
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(X[idx[n_test:]], y[idx[n_test:]])
        diag[k] = clf.score(X[idx[:n_test]], y[idx[:n_test]])

    for k, acc in diag.items():
        print(f"    task {k}: {acc:.4f}")
    return diag


# ============================================================
# БЛОК 3 — Per-domain Ca divergence между tasks
# ============================================================
def block3_ca_divergence(config_dir: str, label: str):
    """Насколько различаются Ca-паттерны между tasks.

    Высокая дивергенция = контекстное переключение работает (астроциты
    кодируют разные tasks разными доменами).
    """
    print(f"\n{'='*70}")
    print(f"БЛОК 3 — Per-domain Ca divergence: {label}")
    print(f"{'='*70}")

    ca_patterns = {}
    a_patterns = {}
    for k in range(N_TASKS):
        blob = load_json(RESULTS_DIR / config_dir / f"task_{k}_per_domain.json")
        if blob is None:
            continue
        ca_patterns[k] = np.array(blob["data"]["per_domain"]["ca"])
        a_patterns[k] = np.array(blob["data"]["per_domain"]["a_astro"])

    if len(ca_patterns) < 2:
        print("  [SKIP] недостаточно per-domain snapshots")
        return None

    keys = sorted(ca_patterns.keys())
    print(f"  Попарная L2-дистанция Ca-паттернов между tasks:")
    print(f"  {'':>6}", end="")
    for k in keys:
        print(f"{'t'+str(k):>9}", end="")
    print()
    divergences = []
    for i in keys:
        print(f"  {'t'+str(i):>6}", end="")
        for j in keys:
            dist = np.linalg.norm(ca_patterns[i] - ca_patterns[j])
            print(f"{dist:>9.3f}", end="")
            if i < j:
                divergences.append(dist)
        print()
    mean_div = np.mean(divergences) if divergences else 0.0
    print(f"  Mean pairwise Ca divergence: {mean_div:.4f}")

    # Корреляция Ca-паттернов (1.0 = идентичны, 0 = ортогональны)
    print(f"\n  Попарная корреляция Ca-паттернов:")
    print(f"  {'':>6}", end="")
    for k in keys:
        print(f"{'t'+str(k):>9}", end="")
    print()
    for i in keys:
        print(f"  {'t'+str(i):>6}", end="")
        for j in keys:
            if ca_patterns[i].std() > 1e-9 and ca_patterns[j].std() > 1e-9:
                corr = np.corrcoef(ca_patterns[i], ca_patterns[j])[0, 1]
            else:
                corr = float("nan")
            print(f"{corr:>9.3f}", end="")
        print()

    return {"mean_divergence": mean_div, "ca_patterns": {k: v.tolist() for k, v in ca_patterns.items()}}


# ============================================================
# БЛОК 4 — Context-aware potential (task-level)
# ============================================================
def block4_context_aware(config_dir: str, label: str):
    """Оценить потенциал ACM при context-aware декодере.

    Идея: если бы декодер ЗНАЛ, какая task сейчас (через Ca-состояние),
    он бы выбрал правильный per-task classifier. Это верхняя граница
    производительности при идеальном контекстном переключении.

    Ограничение: per-sample Ca не сохранён, поэтому это task-level оценка.
    Мы считаем mean self-accuracy всех per-task classifiers как proxy
    для "context-aware accuracy".
    """
    from sklearn.linear_model import LogisticRegression

    print(f"\n{'='*70}")
    print(f"БЛОК 4 — Context-aware decoder potential: {label}")
    print(f"{'='*70}")

    seq = load_sequential(config_dir)
    if seq is None:
        print("  [SKIP] sequential data missing")
        return None

    # Context-aware = для каждой task используем ЕЁ classifier
    # Это даёт верхнюю границу: каждая task декодируется своим декодером
    accs = []
    for k in sorted(seq.keys()):
        X, y = seq[k]
        rng = np.random.RandomState(200 + k)
        idx = np.arange(len(X))
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * 0.2))
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(X[idx[n_test:]], y[idx[n_test:]])
        acc = clf.score(X[idx[:n_test]], y[idx[:n_test]])
        accs.append(acc)

    context_aware_acc = np.mean(accs)
    print(f"  Context-aware avg accuracy (task-level upper bound): {context_aware_acc:.4f}")
    print(f"  (vs oracle avg accuracy — см. final_results.json)")

    # Сравнить с oracle
    final = load_json(RESULTS_DIR / config_dir / "final_results.json")
    if final:
        oracle_avg = final["summary"]["average_accuracy"]
        print(f"  Oracle avg accuracy: {oracle_avg:.4f}")
        print(f"  Context-aware GAIN:  {context_aware_acc - oracle_avg:+.4f}")
        if context_aware_acc - oracle_avg > 0.2:
            print(f"  -> БОЛЬШОЙ выигрыш от context-aware: forgetting в декодере (H1)")
        elif context_aware_acc - oracle_avg > 0.05:
            print(f"  -> Умеренный выигрыш: частично декодер, частично reservoir")
        else:
            print(f"  -> Малый выигрыш: forgetting в reservoir (H2)")

    return {"context_aware_acc": context_aware_acc}


def main():
    print("=" * 70)
    print("PATCH-CL-04 REANALYZE: где происходит forgetting?")
    print("=" * 70)

    summary = {}
    for key, info in CONFIGS.items():
        cdir = info["dir"]
        label = info["label"]
        if not (RESULTS_DIR / cdir).exists():
            print(f"\n[WARN] {cdir} не найдена, пропуск")
            continue

        b1 = block1_sequential_readout(cdir, label)
        b2 = block2_cross_task_matrix(cdir, label)
        b3 = block3_ca_divergence(cdir, label)
        b4 = block4_context_aware(cdir, label)

        summary[key] = {
            "label": label,
            "block1_sequential": b1,
            "block3_ca_divergence": b3["mean_divergence"] if b3 else None,
            "block4_context_aware": b4["context_aware_acc"] if b4 else None,
        }

    # --- Итоговое сравнение ---
    print("\n" + "=" * 70)
    print("ИТОГ: интерпретация")
    print("=" * 70)
    if "g00" in summary and "g10" in summary:
        g00 = summary["g00"]
        g10 = summary["g10"]

        print(f"\n  Context-aware avg accuracy:")
        print(f"    baseline (g00): {g00['block4_context_aware']:.4f}")
        print(f"    ACM (g10):      {g10['block4_context_aware']:.4f}")

        print(f"\n  Mean pairwise Ca divergence:")
        print(f"    baseline (g00): {g00['block3_ca_divergence']:.4f}")
        print(f"    ACM (g10):      {g10['block3_ca_divergence']:.4f}")

        if g10["block3_ca_divergence"] and g00["block3_ca_divergence"]:
            ratio = g10["block3_ca_divergence"] / max(g00["block3_ca_divergence"], 1e-9)
            print(f"    ACM/baseline divergence ratio: {ratio:.2f}x")
            if ratio > 1.5:
                print(f"    -> ACM имеет СУЩЕСТВЕННО больший контекстный сдвиг Ca")
                print(f"      Это объясняет мгновенную амнезию через context shift")

    # Save
    out_path = RESULTS_DIR / "cl_reanalyze_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[INFO] Saved: {out_path}")


if __name__ == "__main__":
    main()
