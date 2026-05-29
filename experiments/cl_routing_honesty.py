"""PATCH-CL-08: Routing honesty test — временной ряд опознания контекста.

Вопрос: Ca-routing честен?
  - Честный:   router опознаёт task уже за 20-100 мс по Ca-отклику на входной образец
  - Слабее:    routing требует ~500 мс накопленного контекста (блок образцов)
  - Нечестный: accuracy остаётся низкой — банк несопоставим / routing не работает

Дизайн:
  Для каждой task k: N_SAMPLES тестовых образцов, каждый прогоняется T_TOTAL_MS мс.
  Каждые SNAP_MS мс снимается Ca → 1-NN по банку сигнатур → routing acc.

Два режима старта:
  A (t4-context): Ca/a_astro восстановлены из конца обучения task 4.
                  Router стартует в "чужом" контексте.
  B (reset):      Ca сброшен в ca_base. Изолирует чистый вклад входного образца.

  A vs B = вклад истории vs входного образца.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_routing_honesty --device cuda
    .venv\\Scripts\\python.exe -m experiments.cl_routing_honesty --device cpu
"""
from __future__ import annotations

import argparse
import json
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder
from data.mnist_split import SplitMNIST

# ── Параметры ────────────────────────────────────────────────────────────────

N_SAMPLES_PER_TASK = 50        # образцов на task; override via --n-samples
T_TOTAL_MS         = 1000.0    # длительность прогона одного образца (мс); override via --t-total-ms
SNAP_MS            = 20.0      # интервал снимков Ca (мс)
RATE_MIN           = 10.0
RATE_MAX           = 115.0
N_TASKS            = 5
SEED               = 42

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"

CONFIGS = {
    "g00": {"dir": "cl_full_g00", "gamma": 0.0},
    "g10": {"dir": "cl_full_g10", "gamma": 1.0},
}

TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_bank(config_dir: str) -> np.ndarray:
    """Загрузить банк Ca-сигнатур (5 × 196) из task_k_per_domain.json."""
    bank = []
    for k in range(N_TASKS):
        p = RESULTS_DIR / config_dir / f"task_{k}_per_domain.json"
        with open(p) as f:
            blob = json.load(f)
        bank.append(np.array(blob["data"]["per_domain"]["ca"], dtype=np.float32))
    return np.array(bank)  # (5, 196)


def route_1nn(ca: np.ndarray, bank: np.ndarray) -> int:
    """1-NN: индекс ближайшей сигнатуры в банке."""
    dists = np.linalg.norm(bank - ca[None, :], axis=1)
    return int(np.argmin(dists))


def load_and_apply_state(model: ACMSNNNetwork,
                         config_dir: str,
                         device: str) -> bool:
    """Загрузить task_4_state (.pt или .json) в модель через load_state_dict.

    Возвращает True если Ca/a_astro ключи присутствовали в state.
    Предпочитает .pt (быстро); падает на .json если .pt нет.
    """
    pt_path   = RESULTS_DIR / config_dir / "task_4_state.pt"
    json_path = RESULTS_DIR / config_dir / "task_4_state.json"

    if pt_path.exists():
        print(f"    Загружаю t4 state из {pt_path.name} ...", end=" ", flush=True)
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
    elif json_path.exists():
        print(f"    Загружаю t4 state из {json_path.name} (JSON, медленно) ...",
              end=" ", flush=True)
        with open(json_path) as f:
            blob = json.load(f)
        data = blob.get("data", {})
    else:
        return False

    sd_ref = model.state_dict()
    sd_load = {}
    loaded_keys = []
    for k, ref_t in sd_ref.items():
        if k in data:
            v = data[k]
            if not isinstance(v, torch.Tensor):
                v = torch.tensor(v, dtype=ref_t.dtype)
            sd_load[k] = v.to(dtype=ref_t.dtype, device=device)
            loaded_keys.append(k)
        else:
            sd_load[k] = ref_t.to(device)

    model.load_state_dict(sd_load, strict=True)
    ca_keys = [k for k in loaded_keys if "ca" in k or "a_astro" in k]
    print(f"OK ({len(loaded_keys)} ключей, Ca-related: {ca_keys})")
    return len(ca_keys) > 0


def snapshot_ca_state(model: ACMSNNNetwork) -> dict[str, torch.Tensor]:
    """Сохранить Ca/a_astro состояние (только ~196 float каждый)."""
    return {
        "ca":     model.astrocytes.ca.detach().clone(),
        "a_astro": model.astrocytes.a_astro.detach().clone(),
    }


def restore_ca_state(model: ACMSNNNetwork,
                     snap: dict[str, torch.Tensor]) -> None:
    """Восстановить Ca/a_astro in-place (обращение к буферам напрямую)."""
    model.astrocytes.ca.copy_(snap["ca"])
    model.astrocytes.a_astro.copy_(snap["a_astro"])


# ── Основной цикл ────────────────────────────────────────────────────────────

def run_mode(model: ACMSNNNetwork,
             encoder: PoissonEncoder,
             splits: SplitMNIST,
             bank: np.ndarray,
             mode: str,
             device: str,
             dt: float,
             t4_ca_snap: dict[str, torch.Tensor] | None) -> dict:
    """Прогнать тест для одного режима (A или B).

    mode A: перед каждым образцом восстанавливаем Ca/a_astro в t4-состояние.
            Веса не меняются (learn=False), поэтому не нужно их копировать.
    mode B: перед каждым образцом полный reset (Ca → ca_base).
    """
    n_steps   = int(round(T_TOTAL_MS / dt))
    snap_step = int(round(SNAP_MS / dt))
    n_snaps   = n_steps // snap_step
    snap_times_ms = [(s + 1) * SNAP_MS for s in range(n_snaps)]

    # [task, snapshot, sample] → 0/1 и L2
    routing_hits = np.zeros((N_TASKS, n_snaps, N_SAMPLES_PER_TASK), dtype=np.float32)
    l2_to_correct = np.zeros((N_TASKS, n_snaps, N_SAMPLES_PER_TASK), dtype=np.float32)

    rng_enc = torch.Generator(device="cpu")
    rng_enc.manual_seed(SEED + 77)

    for task_k in range(N_TASKS):
        test_imgs, _ = splits.get_test(task_k)
        n_use = min(N_SAMPLES_PER_TASK, len(test_imgs))

        for si in range(n_use):
            # --- Стартовое состояние ---
            if mode == "A":
                # Восстановить Ca/a_astro в t4-контекст.
                # Нейронные потенциалы и синаптические токи сброшены.
                model.reset()
                assert t4_ca_snap is not None
                restore_ca_state(model, t4_ca_snap)
            else:  # mode B
                model.reset()  # Ca → ca_base, всё нулевое

            # --- Закодировать образец ---
            img = test_imgs[si].float()  # (28, 28)
            spikes_in = encoder.encode(
                img, T_ms=T_TOTAL_MS, generator=rng_enc
            ).to(device)  # (n_steps, 784)

            # --- Прогнать, снимать Ca ---
            with torch.no_grad():
                snap_idx = 0
                for t in range(n_steps):
                    model.step(spikes_in[t], learn=False)
                    if (t + 1) % snap_step == 0 and snap_idx < n_snaps:
                        ca_now = model.astrocytes.ca.detach().cpu().numpy()
                        pred   = route_1nn(ca_now, bank)
                        routing_hits[task_k, snap_idx, si]   = 1.0 if pred == task_k else 0.0
                        l2_to_correct[task_k, snap_idx, si]  = float(
                            np.linalg.norm(bank[task_k] - ca_now)
                        )
                        snap_idx += 1

        pct_final = routing_hits[task_k, -1, :n_use].mean() * 100
        print(f"    [mode {mode}] task {task_k} ({TASK_CLASSES[task_k]}): "
              f"acc@{T_TOTAL_MS:.0f}ms = {pct_final:.1f}%")

    # --- Агрегация по образцам ---
    acc_mean = routing_hits.mean(axis=2)   # (5, n_snaps)
    acc_std  = routing_hits.std(axis=2)
    l2_mean  = l2_to_correct.mean(axis=2)
    l2_std   = l2_to_correct.std(axis=2)

    return {
        "mode": mode,
        "snap_times_ms": snap_times_ms,
        # per-task кривые
        "acc_per_task":  acc_mean.tolist(),
        "acc_std_per_task": acc_std.tolist(),
        "l2_per_task":   l2_mean.tolist(),
        "l2_std_per_task": l2_std.tolist(),
        # среднее по tasks
        "acc_overall":   acc_mean.mean(axis=0).tolist(),
    }


# ── Config runner ─────────────────────────────────────────────────────────────

def run_config(config_key: str, device: str) -> dict:
    info       = CONFIGS[config_key]
    config_dir = info["dir"]
    gamma      = info["gamma"]

    print(f"\n{'='*62}")
    print(f"CONFIG {config_key}  (γ={gamma})")
    print(f"{'='*62}")

    # --- Загрузка конфига ---
    cfg_path = REPO_ROOT / "configs" / "cl_mnist_28_sweet.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"]    = device
    cfg["astrocytes"]["gamma"]  = gamma
    cfg["monitoring"]["enabled"] = False
    dt = float(cfg["simulation"]["dt"])

    # --- Сборка модели ---
    torch.manual_seed(SEED)
    model = ACMSNNNetwork(cfg).to(device)
    model.eval()

    # --- Загрузка финального state (t4) ---
    t4_loaded = load_and_apply_state(model, config_dir, device)
    if not t4_loaded:
        print("  [WARN] Ca-буферы не найдены в state. Режим A = reset без Ca-контекста.")

    # Сохраняем Ca-снимок t4 (только ~196+196 float)
    t4_ca_snap = snapshot_ca_state(model) if t4_loaded else None
    if t4_ca_snap:
        ca_mean = t4_ca_snap["ca"].mean().item()
        a_mean  = t4_ca_snap["a_astro"].mean().item()
        print(f"  t4 Ca snap: ca_mean={ca_mean:.4f}, a_astro_mean={a_mean:.4f}")

    # --- Банк сигнатур ---
    bank = load_bank(config_dir)
    print(f"  Банк Ca-сигнатур: shape={bank.shape}, "
          f"mean per task={bank.mean(axis=1).round(3).tolist()}")

    # --- Dataset и encoder ---
    splits  = SplitMNIST(n_train_per_task=1000, n_test_per_task=200, seed=SEED)
    encoder = PoissonEncoder(rate_min=RATE_MIN, rate_max=RATE_MAX, dt=dt)

    # --- Режим A (t4-контекст) ---
    results = {}
    print(f"\n  Mode A: t4-контекст (сколько нужно времени, чтобы пробиться через t4-Ca?)")
    t0 = time.perf_counter()
    results["A"] = run_mode(
        model, encoder, splits, bank, "A", device, dt, t4_ca_snap
    )
    print(f"  Mode A завершён за {(time.perf_counter()-t0)/60:.1f} мин")

    # --- Режим B (reset) ---
    print(f"\n  Mode B: reset (чистый вклад входного образца)")
    t0 = time.perf_counter()
    results["B"] = run_mode(
        model, encoder, splits, bank, "B", device, dt, None
    )
    print(f"  Mode B завершён за {(time.perf_counter()-t0)/60:.1f} мин")

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PATCH-CL-08: Ca routing honesty test"
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="both", choices=["g00", "g10", "both"])
    parser.add_argument("--t-total-ms", type=float, default=None,
                        help="Override T_TOTAL_MS (мс на один образец)")
    parser.add_argument("--n-samples", type=int, default=None,
                        help="Override N_SAMPLES_PER_TASK")
    args = parser.parse_args()

    if args.t_total_ms is not None:
        global T_TOTAL_MS
        T_TOTAL_MS = args.t_total_ms
        print(f"[INFO] T_TOTAL_MS overridden → {T_TOTAL_MS:.0f} ms")
    if args.n_samples is not None:
        global N_SAMPLES_PER_TASK
        N_SAMPLES_PER_TASK = args.n_samples
        print(f"[INFO] N_SAMPLES_PER_TASK overridden → {N_SAMPLES_PER_TASK}")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] CUDA недоступна, используй --device cpu")
        sys.exit(1)

    configs = ["g00", "g10"] if args.config == "both" else [args.config]

    all_results: dict = {}
    for ck in configs:
        if not (RESULTS_DIR / CONFIGS[ck]["dir"]).exists():
            print(f"[SKIP] {CONFIGS[ck]['dir']} не найдена")
            continue
        all_results[ck] = run_config(ck, args.device)

    # --- Сохранение ---
    out_path = RESULTS_DIR / "cl_routing_honesty.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Saved: {out_path}")

    # --- Итоговый вывод ---
    print("\n" + "=" * 62)
    print("ИТОГ: routing accuracy во времени")
    print("=" * 62)

    snap_times = None

    for ck, res in all_results.items():
        gamma = CONFIGS[ck]["gamma"]
        print(f"\n  {ck} (γ={gamma}):")
        for mode, data in res.items():
            acc = data["acc_overall"]
            times = data["snap_times_ms"]
            if snap_times is None:
                snap_times = times

            # Ключевые временны́е точки (по индексу)
            def acc_at(ms):
                idx = int(round(ms / SNAP_MS)) - 1
                return acc[idx] if 0 <= idx < len(acc) else None

            t80 = next((times[i] for i, a in enumerate(acc) if a >= 0.80), None)
            t95 = next((times[i] for i, a in enumerate(acc) if a >= 0.95), None)

            print(f"    Mode {mode}:  "
                  f"@20ms={acc_at(20):.3f}  "
                  f"@100ms={acc_at(100):.3f}  "
                  f"@500ms={acc_at(500):.3f}  "
                  f"@1000ms={acc[-1]:.3f}  "
                  f"| t→80%: {t80} ms  t→95%: {t95} ms")

    print()
    print("  ИНТЕРПРЕТАЦИЯ:")
    print("  acc@20-100ms высокая → routing честный (опознаёт по входу)")
    print("  acc растёт к 500ms  → нужен контекст-блок (~τ_Ca/10)")
    print("  acc всегда низкая   → банк mismatch или routing не работает")
    print()
    print("  Если A << B → t4-контекст «перебивает» старые задачи")
    print("           (это прямая иллюстрация context contamination)")


if __name__ == "__main__":
    main()
