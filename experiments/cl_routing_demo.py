"""PATCH-CL-06: Context-aware routing demonstration.

Показывает, что Ca-сигнатуры ACM (g10) позволяют маршрутизировать
тест-образцы к правильному per-task декодеру без меток задач.

Работает только на CPU, только на сохранённых данных (~5 мин).

Разделы:
  A. Ca-сигнатуры — geометрический анализ, routing radii
  B. Monte Carlo routing accuracy vs шум (σ) для g10 и g00
  C. Oracle routing accuracy (верхняя граница, sklearn)
  D. Routing gain vs CL-03/05: итоговая таблица

Ключевой тезис для ВКР:
  ACM создаёт монотонно растущие Ca-сигнатуры, в которых СТАРЫЕ
  задачи наиболее различимы (большой routing radius). Baseline (γ=0)
  не даёт такой различимости. Это означает, что механизм, наиболее
  критичный для continual learning (не забывать старые задачи),
  естественно реализуется через Ca.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_routing_demo
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
N_TASKS = 5
N_MONTE_CARLO = 5000   # trials per (task, sigma)

CONFIGS = {
    "g00": {"dir": "cl_full_g00", "gamma": 0.0, "label": "SNN baseline (γ=0)"},
    "g10": {"dir": "cl_full_g10", "gamma": 1.0, "label": "ACM-SNN   (γ=1)"},
}
TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}

SIGMA_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]


# ── helpers ────────────────────────────────────────────────────────────────

def load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_ca_signatures(config_dir: str) -> np.ndarray:
    """Загрузить Ca-сигнатуры для всех задач → [N_TASKS, n_domains]."""
    sigs = []
    for k in range(N_TASKS):
        p = RESULTS_DIR / config_dir / f"task_{k}_per_domain.json"
        blob = load_json(p)
        if blob is None:
            raise FileNotFoundError(f"task_{k}_per_domain.json not found in {config_dir}")
        sigs.append(np.array(blob["data"]["per_domain"]["ca"], dtype=np.float32))
    return np.stack(sigs)  # [5, 196]


def routing_radius(ca_sigs: np.ndarray) -> np.ndarray:
    """Для каждой задачи: минимальное расстояние до ближайшей другой / 2.

    Это безопасный радиус шума, при котором 1-NN routing гарантированно
    правильный (граница Вороного).
    """
    n = len(ca_sigs)
    radii = np.zeros(n)
    for k in range(n):
        dists = np.array([np.linalg.norm(ca_sigs[k] - ca_sigs[j])
                          for j in range(n) if j != k])
        radii[k] = dists.min() / 2.0
    return radii


# ── Секция A: геометрический анализ ────────────────────────────────────────

def section_a(config_dir: str, label: str) -> dict:
    """Ca pairwise distances + routing radii."""
    ca = load_ca_signatures(config_dir)
    n = len(ca)

    print(f"\n{'='*68}")
    print(f"СЕКЦИЯ A — Ca-сигнатуры: {label}")
    print(f"{'='*68}")

    # Pairwise L2
    dist_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist_mat[i, j] = np.linalg.norm(ca[i] - ca[j])

    print("\n  Попарная L2-дистанция Ca между задачами:")
    header = f"  {'':>6}" + "".join(f"{'t'+str(k):>8}" for k in range(n))
    print(header)
    for i in range(n):
        row = f"  {'t'+str(i):>6}"
        for j in range(n):
            row += f"{dist_mat[i,j]:>8.3f}"
        print(row)

    radii = routing_radius(ca)
    print(f"\n  Routing radius (min dist/2) per task:")
    print(f"  {'task':<8}", end="")
    for k in range(n):
        print(f"{'t'+str(k):>8}", end="")
    print()
    print(f"  {'radius':<8}", end="")
    for k in range(n):
        print(f"{radii[k]:>8.3f}", end="")
    print()

    print(f"\n  Min routing radius: {radii.min():.3f}  "
          f"(задача {radii.argmin()}: {TASK_CLASSES[int(radii.argmin())]})")
    print(f"  Max routing radius: {radii.max():.3f}  "
          f"(задача {radii.argmax()}: {TASK_CLASSES[int(radii.argmax())]})")
    print(f"  Mean routing radius: {radii.mean():.3f}")

    # Ca mean evolution
    print(f"\n  Ca mean по задачам:")
    for k in range(n):
        print(f"    t{k}: mean={ca[k].mean():.3f}, std={ca[k].std():.3f}, "
              f"max={ca[k].max():.3f}")

    return {
        "ca_sigs": ca,
        "dist_mat": dist_mat,
        "radii": radii,
    }


# ── Секция B: Monte Carlo routing accuracy vs σ ────────────────────────────

def section_b(res_a: dict, label: str) -> dict:
    """Моделируем routing с Гауссовым шумом на Ca.

    Сценарий: в момент инференса Ca сети = Ca_task_k + ε (ε ~ N(0, σ²I)).
    Router использует 1-NN к пяти эталонным Ca-сигнатурам.
    Routing accuracy = P(correct task identified).
    """
    ca = res_a["ca_sigs"]
    rng = np.random.RandomState(42)

    print(f"\n{'='*68}")
    print(f"СЕКЦИЯ B — Monte Carlo routing accuracy vs шум: {label}")
    print(f"{'='*68}")
    print(f"  (N={N_MONTE_CARLO} попыток на каждую задачу × σ)\n")

    per_task_acc = {}   # sigma → [acc_t0, acc_t1, ...]
    mean_acc = {}       # sigma → mean across tasks

    header = f"  {'σ':>6}" + "".join(f"{'t'+str(k):>8}" for k in range(N_TASKS))
    header += f"{'mean':>8}"
    print(header)
    print("  " + "-" * (6 + 8 * N_TASKS + 8))

    for sigma in SIGMA_GRID:
        task_accs = []
        for k in range(N_TASKS):
            correct = 0
            for _ in range(N_MONTE_CARLO):
                if sigma == 0.0:
                    query = ca[k].copy()
                else:
                    noise = rng.normal(0, sigma, size=ca[k].shape).astype(np.float32)
                    query = ca[k] + noise
                # 1-NN routing
                dists = np.array([np.linalg.norm(query - ca[j])
                                  for j in range(N_TASKS)])
                pred = int(dists.argmin())
                if pred == k:
                    correct += 1
            task_accs.append(correct / N_MONTE_CARLO)
        per_task_acc[sigma] = task_accs
        mean_acc[sigma] = np.mean(task_accs)

        row = f"  {sigma:>6.2f}" + "".join(f"{a:>8.3f}" for a in task_accs)
        row += f"{mean_acc[sigma]:>8.3f}"
        print(row)

    # Критический σ (где mean_acc падает ниже 0.8)
    critical = None
    for sigma in SIGMA_GRID:
        if mean_acc[sigma] < 0.80:
            critical = sigma
            break
    if critical is not None:
        print(f"\n  Критический σ (mean acc < 0.80): {critical:.2f}")
    else:
        print(f"\n  Mean acc > 0.80 для всех σ ≤ {SIGMA_GRID[-1]:.1f}")

    return {"per_task_acc": per_task_acc, "mean_acc": mean_acc, "critical_sigma": critical}


# ── Секция C: Oracle routing accuracy ─────────────────────────────────────

def section_c(config_dir: str, label: str) -> dict:
    """Верхняя граница: classifier task k тестируется на task k данных.

    Это accuracy, достижимая при идеальном routing (задача известна).
    Использует sequential spike counts (снятые во ВРЕМЯ обучения task k).
    """
    from sklearn.linear_model import LogisticRegression

    print(f"\n{'='*68}")
    print(f"СЕКЦИЯ C — Oracle routing accuracy: {label}")
    print(f"{'='*68}")

    blob = load_json(RESULTS_DIR / config_dir / "readout_sequential.json")
    if blob is None:
        print("  [SKIP] readout_sequential.json не найден")
        return {}

    per_task = {}
    print(f"  {'task':<6}{'classes':<10}{'clf_acc':<10}")
    for k in range(N_TASKS):
        data = blob["data"][str(k)]
        X = np.array(data["spike_counts"], dtype=np.float32)
        y = np.array(data["labels"], dtype=np.int64)

        rng = np.random.RandomState(42 + k)
        idx = np.arange(len(X))
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * 0.2))
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(X[idx[n_test:]], y[idx[n_test:]])
        acc = clf.score(X[idx[:n_test]], y[idx[:n_test]])
        per_task[k] = acc
        print(f"  {k:<6}{str(TASK_CLASSES[k]):<10}{acc:<10.4f}")

    mean_acc = np.mean(list(per_task.values()))
    print(f"  Oracle routing mean accuracy: {mean_acc:.4f}")

    return {"per_task": per_task, "mean": mean_acc}


# ── Секция D: итоговая таблица ─────────────────────────────────────────────

def section_d(results: dict) -> None:
    """Сводная таблица: все методы × оба конфига."""
    print(f"\n{'='*68}")
    print("СЕКЦИЯ D — Итоговое сравнение")
    print(f"{'='*68}")

    # Значения из предыдущих экспериментов
    CL03 = {"g00": 0.3180, "g10": 0.2080}   # cumulative oracle (CL-03)
    CL05_late = {"g00": 0.9625, "g10": 0.9563}  # late-context oracle (CL-05)

    print(f"\n  {'Метод':<40} {'g00 baseline':>14} {'g10 ACM':>12}")
    print("  " + "-" * 68)
    print(f"  {'Cumulative oracle (CL-03)':<40} "
          f"{CL03['g00']:>14.4f} {CL03['g10']:>12.4f}")

    for key in ["g00", "g10"]:
        pass  # print later

    # Oracle routing (Section C)
    for key in ["g00", "g10"]:
        if key in results and "oracle_routing" in results[key]:
            pass

    g00_oracle = results.get("g00", {}).get("oracle_routing", {}).get("mean", None)
    g10_oracle = results.get("g10", {}).get("oracle_routing", {}).get("mean", None)

    g00_str = f"{g00_oracle:.4f}" if g00_oracle is not None else "  N/A"
    g10_str = f"{g10_oracle:.4f}" if g10_oracle is not None else "  N/A"
    print(f"  {'Oracle routing (CL-06 Sec.C)':<40} "
          f"{g00_str:>14} {g10_str:>12}")

    # Late-context oracle (CL-05)
    print(f"  {'Late-context oracle (CL-05)':<40} "
          f"{CL05_late['g00']:>14.4f} {CL05_late['g10']:>12.4f}")

    # Routing gain
    print(f"\n  {'Routing gain (oracle vs cumulative)':<40} "
          f"{CL05_late['g00'] - CL03['g00']:>+14.4f} "
          f"{CL05_late['g10'] - CL03['g10']:>+12.4f}")

    # Ca routing robustness comparison
    print(f"\n  Ca routing radius (min / mean / max):")
    for key in ["g00", "g10"]:
        if key not in results or "routing_analysis" not in results[key]:
            continue
        radii = results[key]["routing_analysis"]["radii"]
        label = CONFIGS[key]["label"]
        print(f"    {label}: {radii.min():.3f} / {radii.mean():.3f} / {radii.max():.3f}")

    print(f"\n  Ca routing critical σ (mean acc drops to 0.8):")
    for key in ["g00", "g10"]:
        if key not in results or "routing_mc" not in results[key]:
            continue
        c = results[key]["routing_mc"].get("critical_sigma")
        label = CONFIGS[key]["label"]
        c_str = f"{c:.2f}" if c is not None else "> 2.0"
        print(f"    {label}: σ_crit = {c_str}")

    # Routing radius old tasks specifically
    print(f"\n  Routing radius для СТАРЫХ задач (t0, t1, t2):")
    for key in ["g00", "g10"]:
        if key not in results or "routing_analysis" not in results[key]:
            continue
        radii = results[key]["routing_analysis"]["radii"]
        label = CONFIGS[key]["label"]
        old = radii[:3]
        print(f"    {label}: {[round(r, 3) for r in old.tolist()]}, mean={old.mean():.3f}")

    print(f"\n  ★ ВЫВОД:")
    g00r = results.get("g00", {}).get("routing_analysis", {}).get("radii")
    g10r = results.get("g10", {}).get("routing_analysis", {}).get("radii")
    if g00r is not None and g10r is not None:
        ratio_old = g10r[:3].mean() / max(g00r[:3].mean(), 1e-9)
        print(f"    ACM routing radius для старых задач (t0-t2) в {ratio_old:.1f}× "
              f"больше baseline.")
        print(f"    Это позволяет Ca-based routing надёжно идентифицировать")
        print(f"    именно те задачи, которые наиболее подвержены forgetting.")


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 68)
    print("PATCH-CL-06: Context-aware routing demonstration")
    print("=" * 68)

    all_results = {}

    for key, info in CONFIGS.items():
        cdir = info["dir"]
        label = info["label"]
        if not (RESULTS_DIR / cdir).exists():
            print(f"\n[WARN] {cdir} не найдена, пропуск")
            continue

        print(f"\n{'#'*68}")
        print(f"# {label}")
        print(f"{'#'*68}")

        res_a = section_a(cdir, label)
        res_b = section_b(res_a, label)
        res_c = section_c(cdir, label)

        all_results[key] = {
            "label": label,
            "routing_analysis": {
                "dist_mat": res_a["dist_mat"].tolist(),
                "radii": res_a["radii"],
            },
            "routing_mc": res_b,
            "oracle_routing": res_c,
        }

    section_d(all_results)

    # Сохранение
    serializable = {}
    for key, v in all_results.items():
        serializable[key] = {
            "label": v["label"],
            "routing_radii": v["routing_analysis"]["radii"].tolist(),
            "routing_mc_mean": {str(s): v["routing_mc"]["mean_acc"].get(s)
                                for s in SIGMA_GRID},
            "oracle_routing_mean": v["oracle_routing"].get("mean"),
            "oracle_routing_per_task": {
                str(k): acc for k, acc in v["oracle_routing"].get("per_task", {}).items()
            },
        }
    out = RESULTS_DIR / "cl_routing_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] Saved: {out}")


if __name__ == "__main__":
    main()
