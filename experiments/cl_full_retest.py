"""PATCH-CL-05: Decisive cross-context test.

Разрешает вопрос H1 vs H2: информация о старых задачах сохранена в reservoir
или реально разрушена после обучения всех 5 tasks?

Протокол:
  1. Загрузить task_4_state.json для g00 и g10 (финальные веса + Ca).
  2. Пересъём 5 test-sets через финальную сеть (learn=False) —
     "поздние" spike-counts в едином финальном контексте.
  3. Cross-context декодирование:
       clf_k = обучен на "ранних" counts (readout_sequential.json, момент task k)
       применяется к "поздним" counts той же task k
       Если accuracy высокая → информация сохранена несмотря на context drift (H1 строгая)
       Если низкая → представления task k реально деградировали (H2)
  4. Late-context unified oracle:
       10-классовый clf на ВСЕХ поздних counts (единый контекст)
       Если высокий → в фиксированном контексте всё разделимо → H1 строгая
       Если старые tasks падают → H2

Wall: ~60-90 мин GPU (1000 тестовых образцов × learn=False).

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_full_retest [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder
from data.mnist_split import SplitMNIST
import yaml

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"

# Константы — те же что в cl_full_run.py
N_TEST_PER_TASK = 200
T_ACTIVE_MS = 100.0
RATE_MIN = 10.0
RATE_MAX = 115.0
N_TASKS = 5
SEED = 42

CONFIGS = {
    "g00": {"dir": "cl_full_g00", "gamma": 0.0, "label": "SNN baseline (γ=0)"},
    "g10": {"dir": "cl_full_g10", "gamma": 1.0, "label": "ACM-SNN (γ=1)"},
}

TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}


# ── helpers ────────────────────────────────────────────────────────────────

def load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, summary: dict, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "data": data}, f, indent=2)
    tmp.replace(path)


def load_state_dict_json(model, path: Path, device: str) -> None:
    """Восстановить полный state_dict из JSON (включая Ca/a_astro)."""
    print(f"    Loading state from {path.name} ({path.stat().st_size / 1024**2:.0f} MB)...",
          flush=True)
    t0 = time.perf_counter()
    with open(path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    sd_loaded = {k: torch.tensor(v) for k, v in blob["data"].items()}
    sd_ref = model.state_dict()
    sd_to_load = {}
    for k, ref_t in sd_ref.items():
        if k in sd_loaded:
            sd_to_load[k] = sd_loaded[k].to(dtype=ref_t.dtype, device=device)
        else:
            sd_to_load[k] = ref_t.to(device=device)
    model.load_state_dict(sd_to_load, strict=True)
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s", flush=True)


def build_model(cfg_path: str, gamma: float, device: str) -> tuple:
    """Создать модель и encoder по конфигу."""
    with open(REPO_ROOT / cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = device
    cfg["astrocytes"]["gamma"] = gamma
    model = ACMSNNNetwork(cfg)
    model = model.to(device)
    encoder = PoissonEncoder(rate_min=RATE_MIN, rate_max=RATE_MAX)
    return model, encoder, cfg


def encode_and_run(model, encoder, image: torch.Tensor,
                   T_ms: float, device: str,
                   rng: torch.Generator) -> torch.Tensor:
    """Прогнать образец (learn=False), вернуть exc spike counts (CPU)."""
    spikes_in = encoder.encode(image, T_ms=T_ms, generator=rng).to(device)
    n_steps = spikes_in.shape[0]
    counts = torch.zeros_like(model.exc_neurons.v)
    with torch.no_grad():
        for t in range(n_steps):
            model.step(spikes_in[t], learn=False)
            counts += model.exc_spikes_prev
    return counts.detach().cpu()


# ── core procedure ─────────────────────────────────────────────────────────

def collect_late_counts(model, encoder, dataset: SplitMNIST,
                        device: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Пересъём всех 5 test-sets через модель В ЕЁ ТЕКУЩЕМ СОСТОЯНИИ.

    Состояние (Ca, w_base) НЕ сбрасывается между образцами — это намеренно:
    мы хотим знать, что видит сеть в финальном контексте.

    Returns dict: task_id → (X [N, n_exc], y [N])
    """
    rng = torch.Generator(device=device)
    rng.manual_seed(SEED + 999)

    late_counts = {}
    total = N_TASKS * N_TEST_PER_TASK
    done = 0
    t_start = time.perf_counter()

    for task_id in range(N_TASKS):
        images, labels = dataset.get_test(task_id)
        images_float = images.float()  # [N, 28, 28] — encoder ожидает 2D
        X_task = []
        for i, img in enumerate(images_float):
            img_t = img.to(device)  # shape: (28, 28)
            counts = encode_and_run(model, encoder, img_t, T_ACTIVE_MS, device, rng)
            X_task.append(counts.numpy())
            done += 1
            if done % 100 == 0:
                el = (time.perf_counter() - t_start) / 60
                eta = el / done * (total - done)
                ca_mean = model.astrocytes.ca.mean().item()
                print(f"    [{done:>4}/{total}] el {el:.1f}m ETA {eta:.1f}m "
                      f"| Ca_mean={ca_mean:.3f}", flush=True)
        late_counts[task_id] = (np.array(X_task), labels.numpy())
        print(f"    Task {task_id} done: {len(X_task)} samples, "
              f"labels={sorted(set(labels.numpy().tolist()))}", flush=True)

    return late_counts


def cross_context_decode(late_counts: dict, seq_data: dict, label: str) -> dict:
    """Cross-context декодирование: clf из момента t_k → поздние counts t_k.

    seq_data: readout_sequential — spike counts снятые ВО ВРЕМЯ обучения task k.
    late_counts: spike counts снятые через ФИНАЛЬНУЮ сеть.
    """
    from sklearn.linear_model import LogisticRegression

    print(f"\n  --- Cross-context decoding ({label}) ---")
    results = {}
    for k in range(N_TASKS):
        if k not in late_counts or str(k) not in seq_data:
            continue
        # Ранние counts (из момента task k)
        X_early = np.array(seq_data[str(k)]["spike_counts"], dtype=np.float32)
        y_early = np.array(seq_data[str(k)]["labels"], dtype=np.int64)
        # Поздние counts (финальный контекст)
        X_late, y_late = late_counts[k]
        X_late = X_late.astype(np.float32)

        # Обучаем на ранних, тестируем на поздних
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(X_early, y_early)
        acc = clf.score(X_late, y_late)
        results[k] = acc
        print(f"    task {k} {TASK_CLASSES[k]}: "
              f"early→late acc = {acc:.4f}  (n_early={len(X_early)}, n_late={len(X_late)})")

    mean_acc = np.mean(list(results.values())) if results else 0.0
    print(f"    Mean cross-context acc: {mean_acc:.4f}")

    # Интерпретация по порогу
    old_tasks = {k: v for k, v in results.items() if k < N_TASKS - 1}
    mean_old = np.mean(list(old_tasks.values())) if old_tasks else 0.0
    if mean_old > 0.7:
        verdict = "H1 (СТРОГАЯ): представления стабильны через context shift"
    elif mean_old > 0.3:
        verdict = "Частичное H1/H2: умеренная деградация"
    else:
        verdict = "H2: представления разрушены — реальное забывание"
    print(f"    Вердикт ({label}): {verdict}")

    return {"per_task": results, "mean": mean_acc, "mean_old_tasks": mean_old,
            "verdict": verdict}


def late_context_oracle(late_counts: dict, label: str) -> dict:
    """Единый late-context oracle: 10-классовый clf на всех поздних counts.

    Если все 10 классов разделимы в едином контексте → H1 строгая.
    """
    from sklearn.linear_model import LogisticRegression

    print(f"\n  --- Late-context unified oracle ({label}) ---")
    all_X, all_y = [], []
    for k in range(N_TASKS):
        if k not in late_counts:
            continue
        X, y = late_counts[k]
        all_X.append(X.astype(np.float32))
        all_y.append(y)
    if not all_X:
        print("    [SKIP] нет данных")
        return {}

    X_all = np.concatenate(all_X)
    y_all = np.concatenate(all_y)

    # Train/test split 80/20 внутри каждого класса
    rng = np.random.RandomState(42)
    train_idx, test_idx = [], []
    for cls in np.unique(y_all):
        idx = np.where(y_all == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * 0.2))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)

    clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    clf.fit(X_all[train_idx], y_all[train_idx])
    overall_acc = clf.score(X_all[test_idx], y_all[test_idx])
    print(f"    Overall 10-class acc (late context): {overall_acc:.4f}")

    # Per-task accuracy: применяем общий clf к held-out каждой task
    per_task = {}
    for k in range(N_TASKS):
        if k not in late_counts:
            continue
        X_k, y_k = late_counts[k]
        X_k = X_k.astype(np.float32)
        rng2 = np.random.RandomState(42 + k)
        idx_k = np.arange(len(X_k))
        rng2.shuffle(idx_k)
        n_test_k = max(1, int(len(idx_k) * 0.2))
        acc_k = clf.score(X_k[idx_k[:n_test_k]], y_k[idx_k[:n_test_k]])
        per_task[k] = acc_k
        print(f"    task {k} {TASK_CLASSES[k]}: {acc_k:.4f}")

    mean_old = np.mean([per_task[k] for k in range(N_TASKS - 1) if k in per_task])
    if mean_old > 0.7:
        verdict = "H1 (СТРОГАЯ): в едином позднем контексте все задачи разделимы"
    elif mean_old > 0.3:
        verdict = "Частичное: некоторые задачи сохранены, другие нет"
    else:
        verdict = "H2: в позднем контексте старые задачи НЕ разделимы"
    print(f"    Вердикт ({label}): {verdict}")
    print(f"    Mean old tasks acc: {mean_old:.4f}")

    return {"overall": overall_acc, "per_task": per_task,
            "mean_old_tasks": mean_old, "verdict": verdict}


# ── main ───────────────────────────────────────────────────────────────────

def run_one_config(key: str, device: str) -> dict:
    info = CONFIGS[key]
    cdir = RESULTS_DIR / info["dir"]
    label = info["label"]

    print(f"\n{'='*70}")
    print(f"PATCH-CL-05: {label}")
    print(f"{'='*70}")

    # --- Загрузка модели и финального state ---
    state_path = cdir / "task_4_state.json"
    late_counts_path = cdir / "late_counts.json"

    # --- Resume: если late_counts уже сохранены — пропускаем пересъём ---
    if late_counts_path.exists():
        print(f"  [RESUME] late_counts.json найден — пропускаем пересъём.", flush=True)
        blob_lc = load_json(late_counts_path)
        late_counts = {
            int(k): (np.array(v["spike_counts"], dtype=np.float32),
                     np.array(v["labels"], dtype=np.int64))
            for k, v in blob_lc["data"].items()
        }
    else:
        if not state_path.exists():
            print(f"  [ERROR] {state_path} не найден")
            return {}

        model, encoder, cfg = build_model(
            "configs/cl_mnist_28_sweet.yaml", info["gamma"], device
        )
        model.eval()
        load_state_dict_json(model, state_path, device)

        ca = model.astrocytes.ca.detach().cpu()
        print(f"  Ca после загрузки: mean={ca.mean():.4f}, std={ca.std():.4f}, "
              f"max={ca.max():.4f}", flush=True)
        cfg_loaded = cfg
        n_active = int((ca >= cfg_loaded["astrocytes"]["ca_threshold"]).sum().item())
        print(f"  n_active_domains: {n_active}/196", flush=True)

        dataset = SplitMNIST(n_train_per_task=1000,
                             n_test_per_task=N_TEST_PER_TASK,
                             seed=SEED)

        print(f"\n  Пересъём {N_TASKS} × {N_TEST_PER_TASK} test-samples "
              f"через финальную сеть...", flush=True)
        t_enc = time.perf_counter()
        late_counts = collect_late_counts(model, encoder, dataset, device)
        print(f"  Пересъём завершён: {(time.perf_counter()-t_enc)/60:.1f} мин")

        late_data = {
            str(k): {"spike_counts": X.tolist(), "labels": y.tolist()}
            for k, (X, y) in late_counts.items()
        }
        write_json(late_counts_path,
                   {"gamma": info["gamma"], "source": "task_4_final_state"},
                   late_data)
        print(f"  Saved: late_counts.json")

    # --- Загружаем ранние counts для cross-context ---
    seq_blob = load_json(cdir / "readout_sequential.json")
    if seq_blob is None:
        print("  [ERROR] readout_sequential.json не найден")
        return {}
    seq_data = seq_blob["data"]

    # --- Блок A: Cross-context декодирование ---
    res_cc = cross_context_decode(late_counts, seq_data, label)

    # --- Блок B: Late-context unified oracle ---
    res_lo = late_context_oracle(late_counts, label)

    return {
        "label": label,
        "cross_context": res_cc,
        "late_oracle": res_lo,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config-only", choices=["g00", "g10"],
                        help="Запустить только один конфиг")
    args = parser.parse_args()

    print("=" * 70)
    print("PATCH-CL-05: Cross-context decisive test")
    print("=" * 70)

    summary = {}
    configs_to_run = ([args.config_only] if args.config_only
                      else list(CONFIGS.keys()))

    for key in configs_to_run:
        result = run_one_config(key, args.device)
        summary[key] = result

    # --- Итоговое сравнение ---
    print("\n" + "=" * 70)
    print("ИТОГ PATCH-CL-05")
    print("=" * 70)

    for key, res in summary.items():
        if not res:
            continue
        label = res["label"]
        cc = res.get("cross_context", {})
        lo = res.get("late_oracle", {})
        print(f"\n  [{label}]")
        if cc:
            print(f"  Cross-context mean acc: {cc.get('mean', 0):.4f} "
                  f"(old tasks: {cc.get('mean_old_tasks', 0):.4f})")
            print(f"  Вердикт cross-context: {cc.get('verdict', 'N/A')}")
        if lo:
            print(f"  Late-oracle overall: {lo.get('overall', 0):.4f} "
                  f"(old tasks: {lo.get('mean_old_tasks', 0):.4f})")
            print(f"  Вердикт late-oracle: {lo.get('verdict', 'N/A')}")

    # --- Сохранение ---
    out_path = RESULTS_DIR / "cl_retest_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        # Сериализуем: per_task dict может иметь int ключи → str
        def make_serializable(obj):
            if isinstance(obj, dict):
                return {str(k): make_serializable(v) for k, v in obj.items()}
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            return obj
        json.dump(make_serializable(summary), f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] Saved: {out_path}")


if __name__ == "__main__":
    main()
