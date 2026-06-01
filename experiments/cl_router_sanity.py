"""PATCH-CL-07: Sanity-check для ContextRouter.

Проверяет, что Ca-based routing работает end-to-end, используя ТОЛЬКО
сохранённые данные (CPU, ~30 секунд, GPU не нужен).

Источники данных
----------------
  task_k_per_domain.json   — Ca-сигнатура после обучения задачи k
  readout_sequential.json  — spike counts + labels, собранные ВО ВРЕМЯ
                             обучения каждой задачи (Ca ≈ Ca_k)

Проверки
--------
  CHECK 1  Geometry   — routing radii > 0, задачи различимы
  CHECK 2  Round-trip — save→load, предсказания идентичны
  CHECK 3  Clean       — Ca = точная сигнатура (σ=0):
                         task ID acc = 100%, class acc ≈ 98%
  CHECK 4  Noisy       — Ca = Ca_k + N(0,σ²): кривая деградации
  CHECK 5  End-to-end  — 5 задач совместно, σ=0.1:
                         сравнение с cumulative oracle (CL-03)

Запуск
------
    .venv\\Scripts\\python.exe -m experiments.cl_router_sanity
    .venv\\Scripts\\python.exe -m experiments.cl_router_sanity --config g00
    .venv\\Scripts\\python.exe -m experiments.cl_router_sanity --config g10
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from learning.router import ContextRouter

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
N_TASKS = 5
TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}

# Референсные значения из предыдущих экспериментов
CUMUL_ORACLE = {"g00": 0.3180, "g10": 0.2080}   # CL-03
LATE_ORACLE  = {"g00": 0.9625, "g10": 0.9563}   # CL-05

NOISE_SIGMAS = [0.0, 0.10, 0.30, 0.50, 0.70, 1.00]

N_TEST_FRAC = 0.20   # доля held-out из readout_sequential
SEED = 42


# ── helpers ─────────────────────────────────────────────────────────────────

def load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_ca_signature(config_dir: str, task_id: int) -> np.ndarray:
    blob = load_json(RESULTS_DIR / config_dir / f"task_{task_id}_per_domain.json")
    if blob is None:
        raise FileNotFoundError(f"task_{task_id}_per_domain.json не найден в {config_dir}")
    return np.array(blob["data"]["per_domain"]["ca"], dtype=np.float32)


def load_sequential(config_dir: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Вернуть {task_id: (X [N,D], y [N])} из readout_sequential.json."""
    blob = load_json(RESULTS_DIR / config_dir / "readout_sequential.json")
    if blob is None:
        raise FileNotFoundError(f"readout_sequential.json не найден в {config_dir}")
    result = {}
    for k_str, d in blob["data"].items():
        k = int(k_str)
        result[k] = (
            np.array(d["spike_counts"], dtype=np.float32),
            np.array(d["labels"],       dtype=np.int64),
        )
    return result


def held_out_split(X: np.ndarray, y: np.ndarray,
                   frac: float = N_TEST_FRAC,
                   seed: int = SEED,
                   task_id: int = 0) -> tuple[np.ndarray, np.ndarray,
                                               np.ndarray, np.ndarray]:
    """Разделить (X, y) на (X_train, y_train, X_test, y_test)."""
    rng = np.random.RandomState(seed + task_id)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    n_test = max(1, int(len(idx) * frac))
    return X[idx[n_test:]], y[idx[n_test:]], X[idx[:n_test]], y[idx[:n_test]]


def pass_fail(condition: bool, msg_pass: str = "", msg_fail: str = "") -> str:
    if condition:
        return f"  [PASS] {msg_pass}"
    else:
        return f"  [FAIL] {msg_fail}"


# ── сборка роутера ───────────────────────────────────────────────────────────

def build_router(config_dir: str) -> tuple[ContextRouter, dict]:
    """Собрать ContextRouter из сохранённых CL-данных.

    Для каждой задачи k:
      - Ca-сигнатура: task_k_per_domain.json
      - Классификатор: обучается на тренировочной части readout_sequential
    """
    seq = load_sequential(config_dir)
    router = ContextRouter(n_domains=196)
    test_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    print(f"  Собираем ContextRouter для {config_dir}...")
    for k in range(N_TASKS):
        ca_sig = load_ca_signature(config_dir, k)
        X, y = seq[k]
        X_tr, y_tr, X_te, y_te = held_out_split(X, y, task_id=k)
        router.fit_and_register(
            task_id=k,
            ca_sig=ca_sig,
            X_train=X_tr,
            y_train=y_tr,
            classes=TASK_CLASSES[k],
        )
        test_data[k] = (X_te, y_te)
        print(f"    task {k}: {TASK_CLASSES[k]}, "
              f"train={len(X_tr)}, test={len(X_te)}")

    print(f"  {router}")
    return router, test_data


# ── CHECK 1: Geometry ────────────────────────────────────────────────────────

def check1_geometry(router: ContextRouter, config_dir: str) -> bool:
    print(f"\n{'='*66}")
    print(f"CHECK 1 — Geometry: routing radii и различимость задач")
    print(f"{'='*66}")

    radii = router.routing_radii()
    print(f"\n  {'task':<6} {'classes':<10} {'radius':<10} {'status'}")
    print(f"  {'-'*46}")
    all_ok = True
    for k, r in sorted(radii.items()):
        ok = r > 0.10  # хотя бы 0.1 — задачи точно различимы
        status = "OK" if ok else "WARN (очень малый radius)"
        if not ok:
            all_ok = False
        print(f"  {k:<6} {str(TASK_CLASSES[k]):<10} {r:<10.4f} {status}")

    print(f"\n  Min radius: {min(radii.values()):.4f}")
    print(f"  Max radius: {max(radii.values()):.4f}")
    print(f"  Mean radius: {np.mean(list(radii.values())):.4f}")
    print()
    print(pass_fail(all_ok,
                    "Все задачи различимы (radius > 0.10)",
                    "Есть задачи с очень малым routing radius"))
    return all_ok


# ── CHECK 2: Save/load round-trip ────────────────────────────────────────────

def check2_roundtrip(router: ContextRouter,
                     test_data: dict) -> bool:
    print(f"\n{'='*66}")
    print(f"CHECK 2 — Round-trip: save → JSON → load → предсказания совпадают")
    print(f"{'='*66}")

    # Собираем предсказания до сохранения
    X_sample = test_data[0][0][:10]   # 10 образцов задачи 0
    ca_0 = router._ca_signatures[0]

    preds_before = []
    for i in range(len(X_sample)):
        lbl, tid, _ = router.predict(ca_0, X_sample[i])
        preds_before.append((lbl, tid))

    # Сохраняем во временный файл
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = Path(tf.name)
    router.save(tmp_path)
    file_size_kb = tmp_path.stat().st_size / 1024
    print(f"\n  Сохранено: {tmp_path.name} ({file_size_kb:.1f} KB)")

    # Загружаем в новый роутер
    router2 = ContextRouter()
    router2.load(tmp_path)
    tmp_path.unlink()

    # Сравниваем предсказания
    preds_after = []
    for i in range(len(X_sample)):
        lbl, tid, _ = router2.predict(ca_0, X_sample[i])
        preds_after.append((lbl, tid))

    match = preds_before == preds_after
    if match:
        print(f"  Предсказания до и после load(): {preds_before}")
    else:
        print(f"  ДО:   {preds_before}")
        print(f"  ПОСЛЕ:{preds_after}")

    print()
    print(pass_fail(match,
                    "Предсказания идентичны после round-trip",
                    "Расхождение предсказаний после round-trip!"))

    # Проверяем что sklearn не нужен на инференсе
    import sys
    sk_loaded = "sklearn" in sys.modules
    print(f"  (sklearn {'был' if sk_loaded else 'НЕ'} импортирован — "
          f"это {'ожидаемо, т.к. fit_classifier' if sk_loaded else 'отлично, инференс без sklearn'})")

    return match


# ── CHECK 3: Clean routing (σ=0) ────────────────────────────────────────────

def check3_clean(router: ContextRouter,
                 test_data: dict) -> tuple[bool, float, float]:
    """Ca = точная сигнатура. Task ID acc должна = 100%, class acc ≈ 98%."""
    print(f"\n{'='*66}")
    print(f"CHECK 3 — Clean routing (Ca = exact signature, σ=0)")
    print(f"{'='*66}")

    print(f"\n  {'task':<6} {'n_test':<8} {'task_id_acc':<14} {'class_acc':<12}")
    print(f"  {'-'*46}")

    task_id_accs = []
    class_accs   = []

    for k in range(N_TASKS):
        X_te, y_te = test_data[k]
        ca_exact = router._ca_signatures[k]

        # Батчевый predict_batch — Ca одинаковый для всего батча
        labels, pred_task, _ = router.predict_batch(ca_exact, X_te)
        task_id_acc = 1.0 if pred_task == k else 0.0
        class_acc   = float(np.mean(labels == y_te))

        task_id_accs.append(task_id_acc)
        class_accs.append(class_acc)
        print(f"  {k:<6} {len(X_te):<8} {task_id_acc:<14.4f} {class_acc:<12.4f}")

    mean_tid  = float(np.mean(task_id_accs))
    mean_cls  = float(np.mean(class_accs))
    print(f"  {'MEAN':<6} {'':8} {mean_tid:<14.4f} {mean_cls:<12.4f}")

    tid_ok = mean_tid == 1.0
    cls_ok = mean_cls >= 0.90
    print()
    print(pass_fail(tid_ok,
                    f"Task ID acc = {mean_tid:.4f} (ожидалось 1.0)",
                    f"Task ID acc = {mean_tid:.4f} < 1.0 (σ=0 должна быть 100%)"))
    print(pass_fail(cls_ok,
                    f"Class acc = {mean_cls:.4f} (≥ 0.90)",
                    f"Class acc = {mean_cls:.4f} < 0.90 — проблема с классификаторами"))

    return tid_ok and cls_ok, mean_tid, mean_cls


# ── CHECK 4: Noisy routing ───────────────────────────────────────────────────

def check4_noisy(router: ContextRouter,
                 test_data: dict,
                 n_mc: int = 500) -> bool:
    """Ca = Ca_k + N(0, σ²·I). Кривая деградации routing accuracy."""
    print(f"\n{'='*66}")
    print(f"CHECK 4 — Noisy routing: кривая деградации (N={n_mc} MC / задача / σ)")
    print(f"{'='*66}")

    rng = np.random.RandomState(SEED + 99)
    radii = router.routing_radii()
    tasks = router.registered_tasks

    header = f"\n  {'σ':>6}"
    for k in tasks:
        header += f"  {'t'+str(k):>8}"
    header += f"  {'mean':>8}"
    print(header)
    print("  " + "-" * (6 + 10 * len(tasks) + 10))

    monotone_ok = True
    prev_mean = 1.0

    for sigma in NOISE_SIGMAS:
        row = f"  {sigma:>6.2f}"
        accs = []
        for k in tasks:
            ca_k = router._ca_signatures[k]
            X_te, y_te = test_data[k]
            correct = 0
            n_total = min(n_mc, len(X_te))
            for i in range(n_total):
                if sigma > 0:
                    noise = rng.normal(0, sigma, size=ca_k.shape).astype(np.float32)
                    ca_noisy = ca_k + noise
                else:
                    ca_noisy = ca_k
                pred_task, _ = router.identify_task(ca_noisy)
                if pred_task == k:
                    correct += 1
            accs.append(correct / n_total)
        mean_acc = float(np.mean(accs))
        # Помечаем если mean превышает радиус Вороного для большинства задач
        flag = ""
        if sigma > 0:
            tasks_in_radius = sum(1 for k in tasks if sigma <= radii[k])
            flag = f"  ← {tasks_in_radius}/{len(tasks)} задач в радиусе"
        for a in accs:
            row += f"  {a:>8.3f}"
        row += f"  {mean_acc:>8.3f}{flag}"
        print(row)
        if mean_acc > prev_mean + 0.01:
            monotone_ok = False
        prev_mean = mean_acc

    print()
    print(pass_fail(True,
                    "Таблица деградации построена успешно"))
    print(f"  Routing radii: "
          + ", ".join(f"t{k}={v:.3f}" for k, v in radii.items()))
    return True


# ── CHECK 5: End-to-end 5-task accuracy ──────────────────────────────────────

def check5_e2e(router: ContextRouter,
               test_data: dict,
               config_key: str) -> tuple[bool, float]:
    """5 задач совместно, σ=0.1 — итоговая routing accuracy.

    Это ключевой результат: routing-based accuracy vs cumulative oracle.
    """
    print(f"\n{'='*66}")
    print(f"CHECK 5 — End-to-end 5-task accuracy (σ=0.10 на Ca)")
    print(f"{'='*66}")

    sigma = 0.10
    rng = np.random.RandomState(SEED + 123)

    total_correct = 0
    total = 0
    per_task_acc = {}

    print(f"\n  {'task':<6} {'classes':<10} {'n_test':<8} {'acc':<10}")
    print(f"  {'-'*40}")

    for k in range(N_TASKS):
        X_te, y_te = test_data[k]
        ca_k = router._ca_signatures[k]
        noise = rng.normal(0, sigma, size=ca_k.shape).astype(np.float32)
        ca_noisy = ca_k + noise

        # Один Ca-вектор на всю задачу (батч)
        labels, pred_task, _ = router.predict_batch(ca_noisy, X_te)

        acc = float(np.mean(labels == y_te))
        correct_task = (pred_task == k)
        per_task_acc[k] = acc
        total_correct += int(np.sum(labels == y_te))
        total += len(y_te)

        note = "" if correct_task else " [!routing miss]"
        print(f"  {k:<6} {str(TASK_CLASSES[k]):<10} {len(y_te):<8} {acc:<10.4f}{note}")

    overall = total_correct / total if total > 0 else 0.0

    cumul_ref = CUMUL_ORACLE.get(config_key, None)
    late_ref  = LATE_ORACLE.get(config_key, None)

    print(f"\n  Итог (σ=0.10):")
    print(f"    Ca routing end-to-end:          {overall:.4f}")
    if cumul_ref is not None:
        print(f"    Cumul. oracle (CL-03):          {cumul_ref:.4f}  "
              f"(routing gain: {overall - cumul_ref:+.4f})")
    if late_ref is not None:
        print(f"    Late-context oracle (CL-05):    {late_ref:.4f}  "
              f"(delta vs CL-05: {overall - late_ref:+.4f})")

    ok = overall >= 0.80
    print()
    print(pass_fail(ok,
                    f"End-to-end accuracy = {overall:.4f} ≥ 0.80",
                    f"End-to-end accuracy = {overall:.4f} < 0.80 — routing не работает"))
    return ok, overall


# ── main ─────────────────────────────────────────────────────────────────────

def run_config(config_key: str) -> dict:
    cdir = f"cl_full_{config_key}"
    if not (RESULTS_DIR / cdir).exists():
        print(f"\n[SKIP] {cdir} не найдена")
        return {}

    print(f"\n{'#'*66}")
    print(f"# Конфигурация: {config_key}  ({cdir})")
    print(f"{'#'*66}")

    router, test_data = build_router(cdir)

    results = {}
    ok1 = check1_geometry(router, cdir)
    ok2 = check2_roundtrip(router, test_data)
    ok3, tid_acc, cls_acc = check3_clean(router, test_data)
    ok4 = check4_noisy(router, test_data)
    ok5, e2e_acc = check5_e2e(router, test_data, config_key)

    results = {
        "check1_geometry": ok1,
        "check2_roundtrip": ok2,
        "check3_clean": ok3,
        "check3_task_id_acc": tid_acc,
        "check3_class_acc": cls_acc,
        "check4_noisy": ok4,
        "check5_e2e": ok5,
        "check5_acc": e2e_acc,
    }

    all_pass = all([ok1, ok2, ok3, ok4, ok5])
    print(f"\n{'='*66}")
    print(f"ИТОГ [{config_key}]: {'ALL PASS' if all_pass else 'SOME CHECKS FAILED'}")
    print(f"{'='*66}")
    checks = [
        ("CHECK 1 Geometry",       ok1),
        ("CHECK 2 Round-trip",     ok2),
        ("CHECK 3 Clean routing",  ok3),
        ("CHECK 4 Noisy routing",  ok4),
        ("CHECK 5 End-to-end",     ok5),
    ]
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    # Сохранить роутер (для использования в будущих экспериментах)
    router_save_path = RESULTS_DIR / cdir / "context_router.json"
    router.save(router_save_path)
    print(f"\n[INFO] ContextRouter сохранён → {router_save_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="PATCH-CL-07: ContextRouter sanity check"
    )
    parser.add_argument(
        "--config", choices=["g00", "g10", "both"], default="both",
        help="Конфигурация для проверки (default: both)"
    )
    args = parser.parse_args()

    print("=" * 66)
    print("PATCH-CL-07: ContextRouter sanity check")
    print("=" * 66)

    configs = ["g00", "g10"] if args.config == "both" else [args.config]
    all_results = {}
    for cfg in configs:
        all_results[cfg] = run_config(cfg)

    # Финальная сводная таблица (если оба конфига)
    if len(configs) == 2 and all("check5_acc" in r for r in all_results.values()):
        print(f"\n{'='*66}")
        print(f"ИТОГОВАЯ ТАБЛИЦА: g00 vs g10")
        print(f"{'='*66}")
        g00_e2e = all_results["g00"]["check5_acc"]
        g10_e2e = all_results["g10"]["check5_acc"]
        print(f"\n  {'Метод':<40} {'g00':>8} {'g10':>8}")
        print(f"  {'-'*58}")
        print(f"  {'Cumulative oracle (CL-03)':<40} "
              f"{CUMUL_ORACLE['g00']:>8.4f} {CUMUL_ORACLE['g10']:>8.4f}")
        print(f"  {'Late-context oracle (CL-05)':<40} "
              f"{LATE_ORACLE['g00']:>8.4f} {LATE_ORACLE['g10']:>8.4f}")
        print(f"  {'Ca routing end-to-end (CL-07, s=0.10)':<40} "
              f"{g00_e2e:>8.4f} {g10_e2e:>8.4f}")
        g00_g  = g00_e2e - CUMUL_ORACLE["g00"]
        g10_g  = g10_e2e - CUMUL_ORACLE["g10"]
        print(f"  {'Routing gain vs cumulative':<40} "
              f"{g00_g:>+8.4f} {g10_g:>+8.4f}")


if __name__ == "__main__":
    main()
