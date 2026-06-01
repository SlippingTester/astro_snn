"""PATCH-DVS-05 — Финальный CL-прогон DVS Gesture (режим A: Reduced, γ=1 only).

5 задач по 2 класса, последовательное STDP-обучение, замер забывания:
  T0(c2,c3) T1(c4,c5) T2(c6,c7) T3(c8,c9) T4(c10,c11);  probe = c1 (никогда не виден).
Симметричные пары вращений (c4/c5, c6/c7) держатся ВНУТРИ одной задачи (§2 патча) —
иначе внутрипарная путаница замаскировала бы межзадачное забывание.

Метрики (§5 патча):
  §5.1  accuracy matrix 5×5 (нижнетреугольная), readout rate-вектор И Ca-поле,
        cumulative oracle (классификатор растёт после каждой задачи).
  §5.2  late-context oracle — linear-probe (5-fold CV) на представлениях
        ФИНАЛЬНОГО замороженного состояния. Высокий oracle + забывание в матрице
        = контаминация декодера (тезис Этапа 9); низкий = деградация (расхождение).
  §5.3  gradient Ca-routing (200мс окно) на финальном состоянии. g10 (γ=1 этого
        прогона). g00 — отдельным `--gamma 0.0` прогоном (отложено в режиме A).
  §5.4  probe c1: распределение предсказаний финального oracle на невиданном
        жесте — куда «затягивается» неизвестный класс.
  §5.5  Ca-дивергенция γ=1/γ=0 — ОТЛОЖЕНА (требует γ=0 прогона).
  §5.6  DVS-телеметрия: frac_saturated w_eff, ca_max, K, firing rate, sentinel —
        раз в ~50 жестов и агрегат на задачу.

Энкодер: amp2 (1ch_amp, ON=1.0 / OFF=0.3) — выбор PATCH-DVS-04.
Полный жест, dt=0.5. Прерываемо-восстановимый (§4): чекпоинт после каждой
задачи, рестарт продолжает с последней завершённой.

Бюджет (полный режим A): ~21 ч.

Запуск (полный, режим A):
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u -m experiments.dvs.cl_final

Запуск (pre-flight, ~<1 мин — проверка трубы, НЕ результаты):
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u -m experiments.dvs.cl_final --preflight

Параметры:
    --train-volume {reduced,full}  reduced=80/task (default), full=весь train задачи
    --n-train N        переопределить train/задачу (0 = весь)
    --n-test  N        test/задачу (default 0 = весь test обоих классов)
    --n-bank  N        образцов на задачу для gradient-банка (default 20)
    --gamma  G         модуляция (default 1.0; G=0.0 для контрольного g00-прогона)
    --max-bins N       усечь жест до N бинов (default 0 = полный)
    --n-tasks N        число задач (default 5)
    --seed K           shuffle seed (default 42)
    --out NAME         подпапка в results/etap_dvs/ (default cl_final)
    --no-resume        не продолжать с чекпоинтов (начать заново)
    --no-state-save    не сохранять .pt состояния между задачами (ломает resume)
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

# ── Конфигурация (sweet point, как single_task) ──────────────────────────────

RES         = 64
BIN_MS      = 20
HOLD_STEPS  = 40
DT          = 0.5
N_INPUT     = RES * RES        # 4096
N_EXC       = RES * RES
N_INH       = N_INPUT
DOMAIN_SIZE = 4
AMP_DP      = 18.0            # _direct_poisson_amp (НЕ менять, §3)
AMP_ON      = 1.0            # amp2 encoder
AMP_OFF     = 0.3
W_SAT_THR   = 1.99
T_ROUTE_MS  = 200.0          # окно gradient-роутинга (= 400 шагов @ dt=0.5)
MONITOR_EVERY = 50           # §5.6: телеметрия раз в ~50 жестов

# CL-разбиение задач (каждая = пара классов), §2 патча
TASK_CLASSES = {0: (2, 3), 1: (4, 5), 2: (6, 7), 3: (8, 9), 4: (10, 11)}
PROBE_CLASS  = 1

DEFAULT_N_TRAIN = 80         # reduced
DEFAULT_N_BANK  = 20
DEFAULT_SEED    = 42

DATA_DIR = ROOT / "data" / "dvs_npz"


# ── Выборка ───────────────────────────────────────────────────────────────────

def select_task_train(entries: list[dict], classes: tuple[int, ...],
                      n_total: int, seed: int) -> list[dict]:
    """Стратифицированный по двум классам sample, затем shuffle.

    n_total=0 → весь train обоих классов (train-volume=full).
    """
    rng = np.random.RandomState(seed)
    selected: list[dict] = []
    if n_total == 0:
        for cls in classes:
            pool = [e for e in entries if e["class"] == cls]
            selected.extend(pool)
    else:
        per_cls = max(1, n_total // len(classes))
        for cls in classes:
            pool = [e for e in entries if e["class"] == cls]
            idx = rng.permutation(len(pool))[:per_cls]
            selected.extend(pool[i] for i in idx)
    rng.shuffle(selected)
    return selected


def select_task_test(entries: list[dict], classes: tuple[int, ...],
                     n_per_task: int) -> list[dict]:
    """Test-жесты задачи. n_per_task=0 → весь test обоих классов."""
    pool = [e for e in entries if e["class"] in classes]
    pool.sort(key=lambda e: (e["class"], e["path"]))
    if n_per_task and n_per_task < len(pool):
        per_cls = max(1, n_per_task // len(classes))
        out: list[dict] = []
        for cls in classes:
            out.extend([e for e in pool if e["class"] == cls][:per_cls])
        return out
    return pool


# ── Сеть ──────────────────────────────────────────────────────────────────────

def build_cfg(gamma: float) -> dict:
    with open(ROOT / "configs" / "cl_mnist_28_sweet.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"]     = "cuda"
    cfg["simulation"]["dt"]      = DT
    cfg["monitoring"]["enabled"] = False
    cfg["architecture"]["n_excitatory"]          = N_EXC
    cfg["architecture"]["n_inhibitory"]          = N_INH
    cfg["architecture"]["n_input"]               = N_INPUT
    cfg["architecture"]["astrocyte_domain_size"] = DOMAIN_SIZE
    cfg["_input_mode"]           = "direct_poisson"
    cfg["_direct_poisson_amp"]   = AMP_DP
    cfg["_domain_layout"]        = "block2d"
    cfg["astrocytes"]["gamma"]   = gamma
    cfg["mgluR"]["use_mgluR"]    = True
    return cfg


def build_model(cfg: dict, seed: int) -> ACMSNNNetwork:
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    model = ACMSNNNetwork(cfg).to("cuda")
    model.eval()
    return model


def encode(entry: dict) -> np.ndarray:
    ev = load_gesture(DATA_DIR / entry["path"])
    frames, _ = encode_gesture(ev, res=RES, bin_ms=BIN_MS,
                               polarity_mode="1ch_amp",
                               amp_on=AMP_ON, amp_off=AMP_OFF)
    return frames


# ── Прогон одного жеста ───────────────────────────────────────────────────────

def run_gesture(model: ACMSNNNetwork, frames: np.ndarray, learn: bool,
                max_bins: int = 0) -> dict:
    """Полный (или усечённый до max_bins) прогон жеста с per-gesture reset."""
    if max_bins:
        frames = frames[:max_bins]
    T_bins = frames.shape[0]
    total_steps = T_bins * HOLD_STEPS

    model.reset()
    frames_gpu = torch.from_numpy(frames).to("cuda")
    rate_accum = torch.zeros(N_EXC, device="cuda")
    total_exc = 0.0
    total_inh = 0.0

    with torch.no_grad():
        for bin_i in range(T_bins):
            x = frames_gpu[bin_i]
            for _ in range(HOLD_STEPS):
                model.step(x, learn=learn)
                exc = model.exc_spikes_prev
                rate_accum += exc.float()
                total_exc += float(exc.sum().item())
                total_inh += float(model.inh_spikes_prev.sum().item())

    sim_ms = total_steps * DT
    ca = model.astrocytes.ca
    we = model.syn_exc_exc.w_eff
    return {
        "rate_vector": (rate_accum / total_steps).cpu().numpy().astype(np.float32),
        "ca_final":    ca.detach().cpu().numpy().astype(np.float32),
        "exc_rate_hz": total_exc / N_EXC / (sim_ms / 1000.0),
        "inh_rate_hz": total_inh / N_INH / (sim_ms / 1000.0),
        "nan":         bool(torch.isnan(ca).any() or torch.isnan(we).any()),
    }


def run_route(model: ACMSNNNetwork, frames: np.ndarray,
              n_route_bins: int) -> np.ndarray:
    """dCa за первые n_route_bins (≈T_ROUTE_MS) от ca_base, frozen."""
    frames = frames[:n_route_bins]
    model.reset()
    ca0 = model.astrocytes.ca.detach().cpu().numpy().copy()
    frames_gpu = torch.from_numpy(frames).to("cuda")
    with torch.no_grad():
        for bin_i in range(frames.shape[0]):
            x = frames_gpu[bin_i]
            for _ in range(HOLD_STEPS):
                model.step(x, learn=False)
    ca1 = model.astrocytes.ca.detach().cpu().numpy()
    return (ca1 - ca0).astype(np.float32)


# ── Телеметрия (§5.6) ────────────────────────────────────────────────────────

def snapshot(model: ACMSNNNetwork, task_id: int, gesture_idx: int,
             last_rate: float) -> dict:
    ca = model.astrocytes.ca
    we = model.syn_exc_exc.w_eff
    wb = model.syn_exc_exc.w_base
    thr = float(model.astrocytes.ca_threshold)
    we_max = float(we.max())
    return {
        "task_id":         task_id,
        "gesture_idx":     gesture_idx,
        "ca_mean":         float(ca.mean()),
        "ca_max":          float(ca.max()),
        "n_active_astro":  int((ca >= thr).sum().item()),
        "n_astro_total":   int(ca.numel()),
        "w_base_mean":     float(wb.mean()),
        "w_base_std":      float(wb.std()),
        "w_eff_mean":      float(we.mean()),
        "w_eff_max":       we_max,
        "frac_saturated":  float((we >= W_SAT_THR).float().mean()),
        "w_eff_saturated": we_max >= W_SAT_THR,
        "exc_rate_hz":     last_rate,
        "nan_ca":          int(torch.isnan(ca).sum().item()),
    }


# ── Readout ───────────────────────────────────────────────────────────────────

def fit_clf(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    clf.fit(X, y)
    return clf


def cv_probe(X: np.ndarray, y: np.ndarray) -> dict:
    """Linear-probe accuracy через stratified k-fold CV (late-context oracle)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    counts = Counter(y.tolist())
    min_count = min(counts.values()) if counts else 0
    n_classes = len(counts)
    if min_count < 2 or n_classes < 2:
        return {"acc": None, "note": "too few samples for CV",
                "n": int(len(y)), "n_classes": n_classes}
    cv = int(max(2, min(5, min_count)))
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv)
    return {"acc": float(scores.mean()), "std": float(scores.std()),
            "cv": cv, "n": int(len(y)), "n_classes": n_classes}


# ── Resume helpers (§4) ───────────────────────────────────────────────────────

def save_progress(out_dir: Path, completed: list[int]) -> None:
    (out_dir / "progress.json").write_text(
        json.dumps({"completed_tasks": sorted(completed)}), encoding="utf-8")


def load_progress(out_dir: Path) -> list[int]:
    p = out_dir / "progress.json"
    if p.exists():
        return json.load(open(p, encoding="utf-8")).get("completed_tasks", [])
    return []


# ── Routing + дивергенция Ca-сигнатур (§5.3 + §5.5) ──────────────────────────

def run_routing(model, task_train, task_test, n_tasks, n_route_bins, n_bank,
                is_g0, gamma, out_dir: Path, repr_dir: Path) -> tuple:
    """Gradient Ca-routing на текущих весах + дивергенция per-task dCa-сигнатур.

    Банк и тест строятся на ОДНИХ (текущих) весах — правило согласованности.
    signature_divergence = средняя попарная L2 между 5 dCa-сигнатурами задач
    (геометрическая разделённость Ca; отношение g10/g00 — аналог дивергенции
    Этапа 9 ×1.77).
    """
    print(f"\n=== §5.3 gradient routing ({T_ROUTE_MS:.0f}ms окно, "
          f"n_bank={n_bank}/task)  g{'00' if is_g0 else '10'} ===", flush=True)
    t_rt = time.perf_counter()
    bank = []
    for k in range(n_tasks):
        deltas = [run_route(model, encode(g), n_route_bins)
                  for g in task_train[k][:n_bank]]
        bank.append(np.mean(deltas, axis=0).astype(np.float32))
    bank = np.array(bank)
    np.save(repr_dir / "route_bank.npy", bank)
    l2s = [float(np.linalg.norm(bank[i] - bank[j]))
           for i in range(n_tasks) for j in range(i + 1, n_tasks)]
    sig_div = float(np.mean(l2s)) if l2s else 0.0

    route_hits = np.zeros(n_tasks); route_tot = np.zeros(n_tasks)
    for k in range(n_tasks):
        for g in task_test[k]:
            dca = run_route(model, encode(g), n_route_bins)
            k_hat = int(np.argmin(np.linalg.norm(bank - dca[None, :], axis=1)))
            route_hits[k] += (k_hat == k); route_tot[k] += 1
    route_per_task = (route_hits / np.maximum(route_tot, 1)).tolist()
    route_overall  = float(route_hits.sum() / max(route_tot.sum(), 1))
    print(f"    routing per-task: " +
          "  ".join(f"t{k}={route_per_task[k]*100:.0f}%" for k in range(n_tasks)))
    print(f"    routing overall: {route_overall*100:.1f}%  sig_div={sig_div:.3f}  "
          f"({(time.perf_counter()-t_rt)/60:.1f}m)", flush=True)
    label = "g00" if is_g0 else "g10"
    (out_dir / "routing.json").write_text(json.dumps({
        "label": label, "gamma": gamma, "t_window_ms": T_ROUTE_MS,
        "n_bank": n_bank, "per_task": route_per_task, "overall": route_overall,
        "signature_divergence": sig_div,
    }, indent=2), encoding="utf-8")
    (out_dir / "divergence.json").write_text(json.dumps({
        "gamma": gamma, "label": label, "signature_divergence": sig_div,
        "n_tasks": n_tasks,
        "note": "mean pairwise L2 of per-task dCa-сигнатур. Отношение g10/g00 — "
                "аналог дивергенции Ca-геометрии Этапа 9 (там ×1.77).",
    }, indent=2), encoding="utf-8")
    return route_per_task, route_overall, sig_div


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-volume", choices=["reduced", "full"],
                        default="reduced")
    parser.add_argument("--n-train", type=int, default=-1,
                        help="Переопределить train/задачу (0=весь, -1=по train-volume)")
    parser.add_argument("--n-test",  type=int, default=0)
    parser.add_argument("--n-bank",  type=int, default=DEFAULT_N_BANK)
    parser.add_argument("--gamma",   type=float, default=1.0)
    parser.add_argument("--max-bins", type=int, default=0)
    parser.add_argument("--n-tasks", type=int, default=5)
    parser.add_argument("--seed",    type=int, default=DEFAULT_SEED)
    parser.add_argument("--out",     default="cl_final")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-state-save", action="store_true")
    parser.add_argument("--final-eval-only", action="store_true",
                        help="Обучение всех задач, но accuracy-матрица только после "
                             "T<last> (пропуск промежуточных строк). BWT/забывание N/A. "
                             "Для γ=0 контроля без полной матрицы (~13ч вместо 21ч).")
    parser.add_argument("--routing-only", action="store_true",
                        help="Без обучения: загрузить --load-ckpt, посчитать только "
                             "routing + дивергенцию Ca-сигнатур. ~0.3ч.")
    parser.add_argument("--load-ckpt", default=None,
                        help="Путь к after_T<k>.pt — загрузить веса перед стартом.")
    parser.add_argument("--preflight", action="store_true",
                        help="Крошечный прогон для проверки трубы (НЕ результаты).")
    args = parser.parse_args()

    # train-volume → n_train (если --n-train не задан явно)
    if args.n_train < 0:
        args.n_train = DEFAULT_N_TRAIN if args.train_volume == "reduced" else 0

    if args.preflight:
        args.n_tasks  = min(args.n_tasks, 2)
        args.n_train  = 2
        args.n_test   = 1
        args.n_bank   = 2
        args.max_bins = 5
        args.out      = "cl_final_preflight"
        args.no_state_save = True
        args.no_resume = True

    if not torch.cuda.is_available():
        print("[ERROR] CUDA недоступна"); sys.exit(1)

    out_dir  = ROOT / "results" / "etap_dvs" / args.out
    repr_dir = out_dir / "repr"
    ckpt_dir = out_dir / "ckpt"
    for d in (out_dir, repr_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    n_tasks = args.n_tasks
    n_route_bins = max(1, int(round(T_ROUTE_MS / BIN_MS)))
    is_g0 = abs(args.gamma) < 1e-9

    print("=" * 64)
    tag = "[PRE-FLIGHT]" if args.preflight else f"(режим A, γ={args.gamma})"
    print(f"PATCH-DVS-05 — Финальный CL-прогон  {tag}")
    print("=" * 64)
    print(f"  tasks={n_tasks}  train-volume={args.train_volume}  "
          f"n_train/task={'all' if args.n_train == 0 else args.n_train}  "
          f"n_test/task={'all' if args.n_test == 0 else args.n_test}  "
          f"n_bank={args.n_bank}  max_bins={'full' if args.max_bins == 0 else args.max_bins}")
    print(f"  encoder=amp2(ON={AMP_ON}/OFF={AMP_OFF})  dt={DT}  γ={args.gamma}  amp={AMP_DP}")

    with open(DATA_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    train_all, test_all = meta["train"], meta["test"]

    task_train = {k: select_task_train(train_all, TASK_CLASSES[k], args.n_train,
                                       args.seed + k) for k in range(n_tasks)}
    task_test  = {k: select_task_test(test_all, TASK_CLASSES[k], args.n_test)
                  for k in range(n_tasks)}
    for k in range(n_tasks):
        print(f"  task {k} {TASK_CLASSES[k]}: train={len(task_train[k])} "
              f"test={len(task_test[k])}")

    cfg = build_cfg(args.gamma)
    model = build_model(cfg, args.seed)
    n_astro = model.astrocytes.n_astrocytes
    print(f"  n_astrocytes={n_astro}")

    if args.load_ckpt:
        sd = torch.load(args.load_ckpt, map_location="cuda", weights_only=True)
        model.load_state_dict(sd, strict=True)
        print(f"  [load-ckpt] {args.load_ckpt}")

    # --- routing-only: без обучения, только routing + дивергенция ---
    if args.routing_only:
        if not args.load_ckpt:
            print("[ERROR] --routing-only требует --load-ckpt"); sys.exit(1)
        run_routing(model, task_train, task_test, n_tasks, n_route_bins,
                    args.n_bank, is_g0, args.gamma, out_dir, repr_dir)
        print(f"\n[routing-only] g{'00' if is_g0 else '10'} → "
              f"routing.json, divergence.json в {out_dir}")
        return

    # --- Состояние, потенциально восстанавливаемое (§4) ---
    cum_rate: list[np.ndarray] = []
    cum_ca:   list[np.ndarray] = []
    cum_y:    list[int] = []
    acc_rate = np.full((n_tasks, n_tasks), -1.0, dtype=np.float64)
    acc_ca   = np.full((n_tasks, n_tasks), -1.0, dtype=np.float64)
    monitor: list[dict] = []      # intra-task снапшоты (§5.6)
    telemetry: list[dict] = []    # per-task агрегат (§5.6)
    sentinel = {"nan_count": 0, "rate_samples": []}
    completed: list[int] = []

    resume = (not args.no_resume) and (not args.no_state_save)
    if resume:
        completed = load_progress(out_dir)
        if completed:
            last = max(completed)
            sp = ckpt_dir / f"after_T{last}.pt"
            if sp.exists():
                sd = torch.load(sp, map_location="cuda", weights_only=True)
                model.load_state_dict(sd, strict=True)
                cum_rate = list(np.load(repr_dir / "cum_rate.npy"))
                cum_ca   = list(np.load(repr_dir / "cum_ca.npy"))
                cum_y    = list(np.load(repr_dir / "cum_y.npy").tolist())
                am = json.load(open(out_dir / "accuracy_matrix.json", encoding="utf-8"))
                acc_rate = np.array(am["acc_rate"]); acc_ca = np.array(am["acc_ca"])
                if (out_dir / "cl_monitor.json").exists():
                    cm = json.load(open(out_dir / "cl_monitor.json", encoding="utf-8"))
                    monitor = cm.get("per_gesture", []); telemetry = cm.get("per_task", [])
                print(f"[RESUME] восстановлено с T{last}: "
                      f"{len(cum_y)} train-reprs, задачи {completed}", flush=True)
            else:
                print(f"[WARN] чекпоинт after_T{last}.pt не найден — начинаю заново")
                completed = []

    t_start = time.perf_counter()

    # === ОСНОВНОЙ ЦИКЛ ПО ЗАДАЧАМ ===
    for task_id in range(n_tasks):
        if task_id in completed:
            print(f"\n=== TASK {task_id} {TASK_CLASSES[task_id]} — пропуск (resume) ===")
            continue
        print(f"\n=== TASK {task_id} {TASK_CLASSES[task_id]} ===", flush=True)

        # --- STDP train (learn=True), сбор train-представлений ---
        t_tr = time.perf_counter()
        last_rate = 0.0
        ntr = len(task_train[task_id])
        for i, g in enumerate(task_train[task_id]):
            res = run_gesture(model, encode(g), learn=True, max_bins=args.max_bins)
            if res["nan"]:
                ckpt = ckpt_dir / f"weights_NAN_t{task_id}_{i}.pt"
                torch.save({"w_base": model.syn_exc_exc.w_base.cpu(),
                            "task": task_id, "i": i}, ckpt)
                raise RuntimeError(f"NaN at task {task_id} gesture {i}, ckpt={ckpt}")
            cum_rate.append(res["rate_vector"])
            cum_ca.append(res["ca_final"])
            cum_y.append(g["class"])
            last_rate = res["exc_rate_hz"]
            if (i + 1) % MONITOR_EVERY == 0:
                snap = snapshot(model, task_id, i, last_rate)
                monitor.append(snap)
                el = (time.perf_counter() - t_tr) / 60
                print(f"    train [{i+1:3d}/{ntr}] el={el:.1f}m exc={last_rate:.1f}Hz "
                      f"ca={snap['ca_mean']:.3f}/{snap['ca_max']:.2f} "
                      f"K={snap['n_active_astro']}/{snap['n_astro_total']} "
                      f"sat={snap['frac_saturated']*100:.1f}%", flush=True)
        snap = snapshot(model, task_id, ntr - 1, last_rate)
        telemetry.append(snap)
        print(f"    [STDP done] {(time.perf_counter()-t_tr)/60:.1f}m | "
              f"ca={snap['ca_mean']:.3f}/{snap['ca_max']:.2f} "
              f"K={snap['n_active_astro']}/{snap['n_astro_total']} "
              f"wb={snap['w_base_mean']:.3f}±{snap['w_base_std']:.3f} "
              f"we_max={snap['w_eff_max']:.2f} sat={snap['frac_saturated']*100:.1f}%"
              f"{' !' if snap['w_eff_saturated'] else ''}", flush=True)

        # --- Представления (для cum_*.npy и oracle) ---
        Xr = np.array(cum_rate); Xc = np.array(cum_ca); y = np.array(cum_y)
        is_final_row = (task_id == n_tasks - 1)
        do_eval = is_final_row or not args.final_eval_only
        final_test_rate, final_test_ca, final_test_y = [], [], []

        # --- Accuracy matrix: frozen-тест на задачах 0..task_id ---
        # Под --final-eval-only промежуточные строки пропускаются (только финал).
        if do_eval:
            clf_rate = fit_clf(Xr, y)
            clf_ca   = fit_clf(Xc, y)
            t_ac = time.perf_counter()
            for prev in range(task_id + 1):
                tr, tc, ty = [], [], []
                for g in task_test[prev]:
                    res = run_gesture(model, encode(g), learn=False,
                                      max_bins=args.max_bins)
                    tr.append(res["rate_vector"]); tc.append(res["ca_final"])
                    ty.append(g["class"])
                    if res["nan"]:
                        sentinel["nan_count"] += 1
                    sentinel["rate_samples"].append(res["exc_rate_hz"])
                ty = np.array(ty)
                acc_rate[task_id, prev] = float(clf_rate.score(np.array(tr), ty))
                acc_ca[task_id, prev]   = float(clf_ca.score(np.array(tc), ty))
                print(f"    acc[t{task_id}|test t{prev}]  "
                      f"rate={acc_rate[task_id, prev]:.3f}  ca={acc_ca[task_id, prev]:.3f}",
                      flush=True)
                if is_final_row:
                    final_test_rate.extend(tr); final_test_ca.extend(tc)
                    final_test_y.extend(ty.tolist())
            print(f"    [matrix row] {(time.perf_counter()-t_ac)/60:.1f}m", flush=True)
        else:
            print(f"    [matrix row] пропущен (--final-eval-only, не финал)", flush=True)

        # --- Промежуточное сохранение + чекпоинт (§4 resume) ---
        np.save(repr_dir / "cum_rate.npy", Xr)
        np.save(repr_dir / "cum_ca.npy", Xc)
        np.save(repr_dir / "cum_y.npy", y)
        if is_final_row:
            np.save(repr_dir / "final_test_rate.npy", np.array(final_test_rate))
            np.save(repr_dir / "final_test_ca.npy", np.array(final_test_ca))
            np.save(repr_dir / "final_test_y.npy", np.array(final_test_y))
        (out_dir / "accuracy_matrix.json").write_text(json.dumps({
            "current_task": task_id, "gamma": args.gamma,
            "acc_rate": acc_rate.tolist(), "acc_ca": acc_ca.tolist(),
            "task_classes": {str(k): list(v) for k, v in TASK_CLASSES.items()
                             if k < n_tasks},
        }, indent=2), encoding="utf-8")
        (out_dir / "cl_monitor.json").write_text(json.dumps({
            "per_gesture": monitor, "per_task": telemetry,
        }, indent=2), encoding="utf-8")
        completed.append(task_id)
        if not args.no_state_save:
            torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                       ckpt_dir / f"after_T{task_id}.pt")
            save_progress(out_dir, completed)

    # --- Восстановить final_test reprs если финальная задача была пропущена resume ---
    if (repr_dir / "final_test_y.npy").exists():
        final_test_rate = np.load(repr_dir / "final_test_rate.npy")
        final_test_ca   = np.load(repr_dir / "final_test_ca.npy")
        final_test_y    = np.load(repr_dir / "final_test_y.npy")
    else:
        final_test_rate = np.array(final_test_rate)
        final_test_ca   = np.array(final_test_ca)
        final_test_y    = np.array(final_test_y)

    # === §5.2 late-context oracle (linear-probe на ФИНАЛЬНЫХ reprs) ===
    print(f"\n=== §5.2 late-context oracle (CV-probe, финальное состояние) ===",
          flush=True)
    oracle_rate = cv_probe(np.array(final_test_rate), np.array(final_test_y))
    oracle_ca   = cv_probe(np.array(final_test_ca),   np.array(final_test_y))
    print(f"    oracle rate={oracle_rate.get('acc')}  ca={oracle_ca.get('acc')}")
    (out_dir / "oracle.json").write_text(json.dumps({
        "gamma": args.gamma, "method": "5-fold CV linear probe on final frozen reprs",
        "rate": oracle_rate, "ca": oracle_ca,
        "n_samples": int(len(final_test_y)),
    }, indent=2), encoding="utf-8")

    # === §5.3 gradient Ca-routing + §5.5 дивергенция (финал после T<last>) ===
    route_per_task, route_overall, sig_div = run_routing(
        model, task_train, task_test, n_tasks, n_route_bins, args.n_bank,
        is_g0, args.gamma, out_dir, repr_dir)

    # === §5.4 probe c1: распределение предсказаний финального oracle ===
    print(f"\n=== §5.4 probe c{PROBE_CLASS} (невиданный жест) ===", flush=True)
    probe_test = [e for e in test_all if e["class"] == PROBE_CLASS]
    if args.preflight:
        probe_test = probe_test[:2]
    clf_rate = fit_clf(np.array(cum_rate), np.array(cum_y))
    clf_ca   = fit_clf(np.array(cum_ca),   np.array(cum_y))
    probe_pred_rate, probe_pred_ca = [], []
    for g in probe_test:
        res = run_gesture(model, encode(g), learn=False, max_bins=args.max_bins)
        probe_pred_rate.append(int(clf_rate.predict(res["rate_vector"][None, :])[0]))
        probe_pred_ca.append(int(clf_ca.predict(res["ca_final"][None, :])[0]))
    dist_rate = dict(sorted(Counter(probe_pred_rate).items()))
    dist_ca   = dict(sorted(Counter(probe_pred_ca).items()))
    print(f"    probe pred (rate): {dist_rate}")
    print(f"    probe pred (ca):   {dist_ca}")
    (out_dir / "probe_c1.json").write_text(json.dumps({
        "probe_class": PROBE_CLASS, "n": len(probe_test),
        "pred_dist_rate": {str(k): v for k, v in dist_rate.items()},
        "pred_dist_ca":   {str(k): v for k, v in dist_ca.items()},
        "note": "невиданный класс; распределение по предсказанным классам обученного oracle",
    }, indent=2), encoding="utf-8")

    # === Сводка ===
    final_rate = acc_rate[n_tasks - 1]; final_ca = acc_ca[n_tasks - 1]
    avg_rate = float(final_rate[final_rate >= 0].mean())
    avg_ca   = float(final_ca[final_ca >= 0].mean())

    def bwt(mat: np.ndarray) -> float:
        vals = [mat[n_tasks - 1, k] - mat[k, k] for k in range(n_tasks - 1)
                if mat[n_tasks - 1, k] >= 0 and mat[k, k] >= 0]
        return float(np.mean(vals)) if vals else 0.0

    sent = {
        "nan_count": sentinel["nan_count"],
        "mean_exc_rate_hz": float(np.mean(sentinel["rate_samples"])) if sentinel["rate_samples"] else 0.0,
        "std_exc_rate_hz":  float(np.std(sentinel["rate_samples"])) if sentinel["rate_samples"] else 0.0,
    }
    results = {
        "mode": "preflight" if args.preflight else
                ("A_reduced_g00" if is_g0 else "A_reduced_g10"),
        "config": {
            "n_tasks": n_tasks, "train_volume": args.train_volume,
            "n_train_per_task": args.n_train, "n_test_per_task": args.n_test,
            "n_bank": args.n_bank, "max_bins": args.max_bins, "seed": args.seed,
            "dt": DT, "gamma": args.gamma, "amp_dp": AMP_DP,
            "encoder": f"amp2(ON={AMP_ON}/OFF={AMP_OFF})",
            "task_classes": {str(k): list(v) for k, v in TASK_CLASSES.items()
                             if k < n_tasks},
            "probe_class": PROBE_CLASS,
        },
        "M4_accuracy_matrix": {"acc_rate": acc_rate.tolist(), "acc_ca": acc_ca.tolist()},
        "M2_late_oracle": {"rate": oracle_rate, "ca": oracle_ca,
                           "final_row_rate": final_rate.tolist(),
                           "final_row_ca": final_ca.tolist(),
                           "avg_acc_rate": avg_rate, "avg_acc_ca": avg_ca,
                           "bwt_rate": bwt(acc_rate), "bwt_ca": bwt(acc_ca)},
        "M1_routing": {"label": "g00" if is_g0 else "g10",
                       "per_task": route_per_task, "overall": route_overall,
                       "signature_divergence": sig_div},
        "M3_divergence": {"label": "g00" if is_g0 else "g10",
                          "signature_divergence": sig_div,
                          "note": "отношение g10/g00 даёт аналог дивергенции Этапа 9 "
                                  "(×1.77); второй γ — отдельным прогоном"},
        "final_eval_only": args.final_eval_only,
        "probe": {"class": PROBE_CLASS,
                  "pred_dist_rate": {str(k): v for k, v in dist_rate.items()},
                  "pred_dist_ca":   {str(k): v for k, v in dist_ca.items()}},
        "telemetry_per_task": telemetry,
        "sentinel": sent,
        "wall_min": round((time.perf_counter() - t_start) / 60, 2),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2),
                                          encoding="utf-8")

    print("\n" + "=" * 64)
    print("РЕЗУЛЬТАТЫ" + ("  [PRE-FLIGHT — числа не показательны]" if args.preflight else ""))
    print("=" * 64)
    print(f"  M4 матрица: см. accuracy_matrix.json")
    print(f"  M2 late oracle (CV-probe, финал): "
          f"rate={oracle_rate.get('acc')}  ca={oracle_ca.get('acc')}")
    print(f"     accuracy matrix финал. строка: avg rate={avg_rate*100:.1f}% ca={avg_ca*100:.1f}%")
    print(f"     BWT rate={bwt(acc_rate):+.3f}  ca={bwt(acc_ca):+.3f}")
    print(f"  M1 routing g{'00' if is_g0 else '10'} overall: {route_overall*100:.1f}%")
    print(f"  probe c{PROBE_CLASS} dist (ca): {dist_ca}")
    print(f"  sentinel: NaN={sent['nan_count']} mean_rate={sent['mean_exc_rate_hz']:.2f}Hz")
    print(f"  wall: {results['wall_min']:.1f} мин")
    print(f"\n[SAVED] {out_dir}")
    for fn in ("accuracy_matrix.json", "oracle.json", "routing.json",
               "probe_c1.json", "cl_monitor.json", "results.json"):
        print(f"  - {fn}")


if __name__ == "__main__":
    main()
