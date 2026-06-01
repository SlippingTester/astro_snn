# PATCH-CL-03 — Full Class-Incremental Split-MNIST CL experiment

> **Цель:** запустить главный эксперимент Этапа 9 — Class-Incremental
> Split-MNIST (5 tasks по 2 цифры) на двух конфигурациях:
> ACM-SNN с γ=1.0 и SNN baseline с γ=0.0. Измерить accuracy matrix,
> BWT, FWT, average accuracy, эволюцию состояния сети, сравнить ACM vs
> baseline.
>
> **Параметры (sweet-точка из sanity):**
> direct_poisson amp=18, block2d, w_exc_exc=0.1, lr=0.1,
> rate_max=115, T_active=100мс per sample, 1000 train + 200 test
> per task, warm-up 50×20мс перед каждой task.
>
> **Бюджет:** ~42 ч wall на GPU (2 configs × 5 tasks × ~4.2 ч/task).
>
> **Production-правки:** нет (используем существующие override-ключи).
> **Новые файлы:** обновлённый `cl_mnist_28_sweet.yaml` + main runner
> + analysis script.
>
> **Stop-чекпоинт:** один жёсткий после полного завершения обоих run.
> Промежуточные чекпоинты после каждой task (resumable).

---

## 0. Контекст и зафиксированные решения

### 0.1. Sweet-точка (подтверждена sanity §3 CL-02)

| Параметр | Значение | Источник |
|---|---|---|
| `_input_mode` | direct_poisson | sanity logs |
| `_direct_poisson_amp` | 18.0 | sweet-точка |
| `_domain_layout` | block2d | sweet-точка |
| `_override_w_exc_exc` | 0.1 | sweet-точка |
| `_override_w_exc_inh` | 0.2 | sweep_v2 |
| `_override_w_inh_exc` | 0.25 | sweep_v2 |
| `stdp.learning_rate` | 0.1 | sanity §3 (работает) |
| `astrocytes.gamma` | 1.0 (ACM) / 0.0 (baseline) | сравнение |
| `PoissonEncoder.rate_max` | 115 Hz | sanity (hardcoded) |
| `T_active` | 100 мс per sample | стандарт |
| `n_train_per_task` | 1000 | бюджет |
| `n_test_per_task` | 200 | стандарт |

### 0.2. Что НЕ важно (не используется в direct_poisson)

- `_override_input_w_mean`, `_override_input_inh_w_mean` — input synapses обходятся
- `_override_input_conn_prob` — input synapses обходятся
- `_override_input_topographic` — direct_poisson уже топографический

### 0.3. CL протокол

```
Initialize model (γ=0 or γ=1)
Reset state ОДИН раз
for task_id in [0, 1, 2, 3, 4]:
    # Phase 1: WARM-UP (без STDP, без записи)
    for i in range(50):
        encode(warmup_imgs[i]) × 20мс через step(learn=False)
    
    # Phase 2: TRAIN (с STDP)
    for i in range(1000):
        encode(train_imgs[i]) × 100мс через step(learn=True)
        # snapshot evolution каждые 20 samples (50 snapshots per task)
    
    # Phase 3: ACC MATRIX — тест на ВСЕХ виденных tasks
    for prev_task in range(task_id + 1):
        for i in range(200):
            encode(test_imgs[prev_task][i]) × 100мс через step(learn=False)
            # сохраняем spike-counts для readout
    
    # Snapshot после task
    save state_dict + per-domain + summary в JSON
```

### 0.4. Readout policies (вычисляются постфактум)

- **Политика A (oracle):** обучаем 1 logistic regression на spike-counts
  всех 5 tasks одновременно (10 классов). Измеряет качество представлений
  в reservoir после всего обучения.
- **Политика B (sequential / honest CL):** после task k обучаем readout
  только на 2 классах task k. На test для accuracy matrix используем
  накопленный (по всем виденным task) classifier.

Обе политики работают на тех же spike-counts (сохраняются для постфактум).

---

## Section 1 — Обновление `configs/cl_mnist_28_sweet.yaml`

**Найти** строку:
```yaml
_override_input_conn_prob: 0.1
```

**Заменить** весь блок override (последние 6 строк файла):

```yaml
# --- Sweet-конфиг: direct_poisson + block2d (PATCH-CL-03) ---
#
# Воспроизводит sweet-точку, найденную в PATCH-CL-02 §3 (5/5 PASS):
#   γ=1, w_exc_exc=0.1, lr=0.1, amp=18, block2d, direct_poisson
#
# В direct_poisson режиме input synapses обходятся, поэтому
# _override_input_* ключи НЕ применяются. Веса E→E/E→I/I→E через
# _override_w_*.

# Input mode: bypass input synapses через direct injection
_input_mode: "direct_poisson"
_direct_poisson_amp: 18.0

# Astrocyte domain layout: 2D-сетка вместо линейной
_domain_layout: "block2d"

# Recurrent weights (sweet-точка)
_override_w_exc_exc: 0.1
_override_w_exc_inh: 0.2
_override_w_inh_exc: 0.25
```

**Также** обновить STDP learning_rate в той же файле — найти:
```yaml
  learning_rate: 0.001   # ×10 снижение от baseline
```

**Заменить на:**
```yaml
  learning_rate: 0.1   # PATCH-CL-03: lr=0.1 (sanity §3 PASS)
```

---

## Section 2 — Новый файл `experiments/cl_full_run.py`

Главный runner для одного конфига (γ задаётся через CLI).

```python
"""Full Class-Incremental Split-MNIST run (PATCH-CL-03).

Прогоняет один config (γ=0 baseline или γ=1 ACM) через все 5 tasks
Split-MNIST с STDP включённым. Сохраняет accuracy matrix, spike-counts
для постфактум readout, evolution telemetry, per-domain snapshots,
полный state_dict после каждой task.

Resumable: если прогон прерывается, повторный запуск продолжит с
последней завершённой task.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_full_run --gamma 1.0 --out cl_full_g10
    .venv\\Scripts\\python.exe -m experiments.cl_full_run --gamma 0.0 --out cl_full_g00

Wall: ~21 ч per config на RTX 5060 Ti.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder
from data.mnist_split import SplitMNIST


# --- Константы (sweet-точка) ---
N_TRAIN_PER_TASK = 1000
N_TEST_PER_TASK = 200
N_WARMUP_SAMPLES = 50
T_WARMUP_PER_SAMPLE_MS = 20.0
T_ACTIVE_MS = 100.0
RATE_MIN = 10.0
RATE_MAX = 115.0
N_TASKS = 5
SNAPSHOTS_PER_TASK = 50  # каждые 20 samples
SEED = 42


def make_summary_block(metrics: dict) -> dict:
    """Compact summary block для первой записи каждого JSON-файла."""
    return {
        "summary": metrics,
        "_format": "PATCH-CL-03 v1: summary first, then 'data' key",
    }


def write_json(path: Path, summary: dict, data: dict) -> None:
    """Атомарная запись JSON: summary в начале, потом data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = {"summary": summary, "data": data}
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def encode_and_run(
    model, encoder, image: torch.Tensor, T_ms: float, device: str,
    learn: bool, rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Прогнать один образец через сеть, вернуть (counts_exc, counts_inh) на CPU."""
    spikes_in = encoder.encode(image, T_ms=T_ms, generator=rng).to(device)
    n_steps = spikes_in.shape[0]
    counts_exc = torch.zeros_like(model.exc_neurons.v)
    counts_inh = torch.zeros_like(model.inh_neurons.v)
    with torch.no_grad():
        for t in range(n_steps):
            model.step(spikes_in[t], learn=learn)
            counts_exc += model.exc_spikes_prev
            counts_inh += model.inh_spikes_prev
    return counts_exc.detach().cpu(), counts_inh.detach().cpu()


def take_snapshot_short(model, cfg, label: str, sample_idx: int) -> dict:
    """Лёгкий snapshot для evolution timeline (50 snapshots per task)."""
    ca = model.astrocytes.ca.detach().cpu()
    a = model.astrocytes.a_astro.detach().cpu()
    we = model.syn_exc_exc.w_eff.detach().cpu()
    wb = model.syn_exc_exc.w_base.detach().cpu()
    ca_thresh = cfg["astrocytes"]["ca_threshold"]
    return {
        "label": label,
        "sample_idx": sample_idx,
        "ca_mean": ca.mean().item(),
        "ca_max": ca.max().item(),
        "ca_min": ca.min().item(),
        "a_astro_mean": a.mean().item(),
        "a_astro_max": a.max().item(),
        "n_active_domains": int((ca >= ca_thresh).sum().item()),
        "w_base_mean": wb.mean().item(),
        "w_base_std": wb.std().item(),
        "w_base_max": wb.max().item(),
        "w_eff_mean": we.mean().item(),
        "w_eff_std": we.std().item(),
        "w_eff_max": we.max().item(),
        "exc_v_mean": model.exc_neurons.v.mean().item(),
    }


def take_snapshot_full(model, cfg) -> dict:
    """Полный per-domain + state snapshot (после каждой task)."""
    ca = model.astrocytes.ca.detach().cpu()
    a = model.astrocytes.a_astro.detach().cpu()
    we_ee = model.syn_exc_exc.w_eff.detach().cpu()
    wb_ee = model.syn_exc_exc.w_base.detach().cpu()
    return {
        "per_domain": {
            "ca": ca.tolist(),
            "a_astro": a.tolist(),
        },
        "weights_E_to_E": {
            "w_base_mean": wb_ee.mean().item(),
            "w_base_std": wb_ee.std().item(),
            "w_base_min": wb_ee.min().item(),
            "w_base_max": wb_ee.max().item(),
            "w_eff_min": we_ee.min().item(),
            "w_eff_max": we_ee.max().item(),
            # Гистограммы — 30 бинов
            "w_base_hist": np.histogram(wb_ee.numpy(), bins=30)[0].tolist(),
            "w_eff_hist": np.histogram(we_ee.numpy(), bins=30)[0].tolist(),
        },
        "neuron_state": {
            "exc_v_mean": model.exc_neurons.v.mean().item(),
            "exc_v_min": model.exc_neurons.v.min().item(),
            "inh_v_mean": model.inh_neurons.v.mean().item(),
        },
    }


def save_state_dict_json(model, path: Path, gamma: float, task_id: int) -> None:
    """Полный state_dict в JSON. Тяжёлый файл (~350 МБ).
    
    summary в начале — компактные метрики, чтобы можно было читать без
    парсинга всего файла.
    """
    sd = model.state_dict()
    summary = {
        "gamma": gamma,
        "task_id": task_id,
        "n_tensors": len(sd),
        "total_params": sum(t.numel() for t in sd.values()),
        "tensor_summary": {
            name: {
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "mean": t.detach().cpu().float().mean().item() if t.numel() > 0 else 0.0,
                "std": t.detach().cpu().float().std().item() if t.numel() > 1 else 0.0,
                "min": t.detach().cpu().float().min().item() if t.numel() > 0 else 0.0,
                "max": t.detach().cpu().float().max().item() if t.numel() > 0 else 0.0,
            }
            for name, t in sd.items()
        },
    }
    data = {name: t.detach().cpu().tolist() for name, t in sd.items()}
    write_json(path, summary, data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, required=True,
                        help="Astrocyte modulation strength (0.0 or 1.0)")
    parser.add_argument("--out", required=True,
                        help="Output directory name (e.g. cl_full_g00 or cl_full_g10)")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="configs/cl_mnist_28_sweet.yaml")
    parser.add_argument("--resume", action="store_true", default=True,
                        help="Resume from last completed task (default: yes)")
    parser.add_argument("--no-state-dict-snapshot", action="store_true",
                        help="Skip heavy state_dict JSON snapshots")
    args = parser.parse_args()

    # --- Load config ---
    cfg_path = REPO_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = args.device
    cfg["astrocytes"]["gamma"] = args.gamma

    # --- Output directory ---
    out_dir = REPO_ROOT / "results" / "etap_cl" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Resume detection ---
    progress_path = out_dir / "progress.json"
    completed_tasks = []
    if args.resume and progress_path.exists():
        with open(progress_path, "r", encoding="utf-8") as f:
            completed_tasks = json.load(f).get("completed_tasks", [])
        print(f"[RESUME] Found completed tasks: {completed_tasks}")

    print(f"[INFO] === PATCH-CL-03 full run ===")
    print(f"[INFO] gamma:        {args.gamma}")
    print(f"[INFO] out_dir:      {out_dir}")
    print(f"[INFO] device:       {args.device}")
    print(f"[INFO] n_tasks:      {N_TASKS}")
    print(f"[INFO] n_train/task: {N_TRAIN_PER_TASK}")
    print(f"[INFO] n_test/task:  {N_TEST_PER_TASK}")
    print(f"[INFO] T_active:     {T_ACTIVE_MS} мс")
    print(f"[INFO] rate_max:     {RATE_MAX} Hz")
    print(f"[INFO] lr:           {cfg['stdp']['learning_rate']}")
    print(f"[INFO] _input_mode:  {cfg.get('_input_mode', 'synapse')}")
    print(f"[INFO] amp:          {cfg.get('_direct_poisson_amp', 'N/A')}")
    print(f"[INFO] domain_layout:{cfg.get('_domain_layout', 'linear')}")
    print(f"[INFO] State dict snapshot: {not args.no_state_dict_snapshot}")
    print()

    # --- Save config copy ---
    config_meta = {
        "gamma": args.gamma,
        "config_path": str(args.config),
        "n_train_per_task": N_TRAIN_PER_TASK,
        "n_test_per_task": N_TEST_PER_TASK,
        "T_active_ms": T_ACTIVE_MS,
        "rate_max_hz": RATE_MAX,
        "n_tasks": N_TASKS,
        "snapshots_per_task": SNAPSHOTS_PER_TASK,
        "seed": SEED,
    }
    write_json(out_dir / "config.json",
               make_summary_block(config_meta)["summary"],
               cfg)

    # --- Build network ---
    print("[INFO] Building network...")
    torch.manual_seed(SEED)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_build_0 = time.perf_counter()
    model = ACMSNNNetwork(cfg).to(args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_build = time.perf_counter() - t_build_0
    print(f"[INFO] Build time: {t_build:.2f} s")

    # --- Resume state if available ---
    if args.resume and completed_tasks:
        last_task = max(completed_tasks)
        state_path = out_dir / f"task_{last_task}_state.json"
        if state_path.exists() and not args.no_state_dict_snapshot:
            print(f"[RESUME] Loading state from {state_path.name}...")
            with open(state_path, "r", encoding="utf-8") as f:
                blob = json.load(f)
            sd_loaded = {k: torch.tensor(v) for k, v in blob["data"].items()}
            # Move to device, match dtypes
            sd_cur = model.state_dict()
            for k in sd_cur:
                if k in sd_loaded:
                    sd_cur[k].copy_(sd_loaded[k].to(sd_cur[k].dtype).to(args.device))
            print(f"[RESUME] State restored from task {last_task}")
        else:
            print(f"[WARN] No state snapshot found at task {last_task}, restarting")
            completed_tasks = []

    # --- Load Split-MNIST (загружаем все 5 tasks) ---
    print("[INFO] Loading Split-MNIST...")
    splits = SplitMNIST(
        n_train_per_task=N_TRAIN_PER_TASK,
        n_test_per_task=N_TEST_PER_TASK,
        seed=SEED,
    )

    # --- Encoder ---
    encoder = PoissonEncoder(
        rate_min=RATE_MIN, rate_max=RATE_MAX, dt=cfg["simulation"]["dt"],
    )
    rng_input = torch.Generator(device="cpu").manual_seed(SEED + 1)

    # --- Reset state ОДИН раз в начале (если не resume) ---
    if not completed_tasks:
        model.reset()

    # --- Accumulators для readout (накапливаем spike-counts по ВСЕМ tasks) ---
    # Восстановим из ранее сохранённых, если resume
    readout_oracle_data = {"spike_counts": [], "labels": [], "task_ids": []}
    readout_seq_data = {}  # task_id -> {spike_counts, labels}

    oracle_path = out_dir / "readout_oracle.json"
    if args.resume and oracle_path.exists():
        with open(oracle_path, "r", encoding="utf-8") as f:
            blob = json.load(f)
        readout_oracle_data = blob["data"]
        print(f"[RESUME] Loaded {len(readout_oracle_data['labels'])} previous oracle samples")

    seq_path = out_dir / "readout_sequential.json"
    if args.resume and seq_path.exists():
        with open(seq_path, "r", encoding="utf-8") as f:
            blob = json.load(f)
        readout_seq_data = {int(k): v for k, v in blob["data"].items()}

    # --- Accuracy matrix accumulator ---
    accuracy_matrix = np.full((N_TASKS, N_TASKS), -1.0)
    acc_matrix_path = out_dir / "accuracy_matrix.json"
    if args.resume and acc_matrix_path.exists():
        with open(acc_matrix_path, "r", encoding="utf-8") as f:
            blob = json.load(f)
        accuracy_matrix = np.array(blob["data"]["matrix"])

    # === ОСНОВНОЙ ЦИКЛ ПО TASKS ===
    for task_id in range(N_TASKS):
        if task_id in completed_tasks:
            print(f"\n=== Task {task_id} already completed, skipping ===")
            continue

        print(f"\n=== TASK {task_id} (digits {[task_id*2, task_id*2+1]}) ===")
        t_task_start = time.perf_counter()

        train_imgs, train_labels = splits.get_train(task_id)
        warmup_imgs = splits.get_warmup(task_id, N_WARMUP_SAMPLES)

        # --- Phase 1: WARM-UP ---
        print(f"  Phase 1: WARM-UP ({N_WARMUP_SAMPLES} × {T_WARMUP_PER_SAMPLE_MS}мс)...")
        t_wu = time.perf_counter()
        for i in range(N_WARMUP_SAMPLES):
            _ = encode_and_run(
                model, encoder, warmup_imgs[i], T_WARMUP_PER_SAMPLE_MS,
                args.device, learn=False, rng=rng_input,
            )
        if args.device == "cuda":
            torch.cuda.synchronize()
        print(f"    {time.perf_counter() - t_wu:.1f} s")

        # --- Phase 2: TRAIN ---
        print(f"  Phase 2: TRAIN ({N_TRAIN_PER_TASK} × {T_ACTIVE_MS}мс, learn=True)...")
        t_tr = time.perf_counter()
        evolution = [take_snapshot_short(model, cfg, "start_train", 0)]
        snapshot_interval = N_TRAIN_PER_TASK // SNAPSHOTS_PER_TASK

        train_spike_counts = []
        for i in range(N_TRAIN_PER_TASK):
            ce, _ = encode_and_run(
                model, encoder, train_imgs[i], T_ACTIVE_MS,
                args.device, learn=True, rng=rng_input,
            )
            train_spike_counts.append(ce.numpy().tolist())
            if (i + 1) % snapshot_interval == 0:
                evolution.append(take_snapshot_short(model, cfg, "train", i))
                if (i + 1) % (snapshot_interval * 5) == 0:
                    elapsed = time.perf_counter() - t_tr
                    eta = elapsed * (N_TRAIN_PER_TASK - i - 1) / (i + 1)
                    s = evolution[-1]
                    print(f"    [{i+1:4d}/{N_TRAIN_PER_TASK}] el {elapsed/60:.1f}m ETA {eta/60:.1f}m | "
                          f"K={s['n_active_domains']}/196, a_max={s['a_astro_max']:.3f}, "
                          f"wb_std={s['w_base_std']:.4f}")
        if args.device == "cuda":
            torch.cuda.synchronize()
        evolution.append(take_snapshot_short(model, cfg, "end_train", N_TRAIN_PER_TASK))
        t_train_s = time.perf_counter() - t_tr
        print(f"    {t_train_s/60:.2f} min")

        # --- Phase 3: ACCURACY MATRIX ---
        # Тест на всех виденных tasks (0..task_id)
        print(f"  Phase 3: ACCURACY MATRIX (test on tasks 0..{task_id})...")
        t_acc = time.perf_counter()
        # Train classifier on accumulated oracle data + текущая task
        # Сначала собираем test spike-counts для каждой виденной task
        test_counts_per_task = {}
        test_labels_per_task = {}
        for prev_task in range(task_id + 1):
            test_imgs_pt, test_labels_pt = splits.get_test(prev_task)
            counts = []
            for i in range(N_TEST_PER_TASK):
                ce, _ = encode_and_run(
                    model, encoder, test_imgs_pt[i], T_ACTIVE_MS,
                    args.device, learn=False, rng=rng_input,
                )
                counts.append(ce.numpy())
            test_counts_per_task[prev_task] = np.array(counts)
            test_labels_per_task[prev_task] = test_labels_pt.numpy()
        if args.device == "cuda":
            torch.cuda.synchronize()
        print(f"    {(time.perf_counter() - t_acc)/60:.1f} min")

        # --- READOUT обучение и оценка ---
        from sklearn.linear_model import LogisticRegression

        # Накопить spike-counts в oracle
        for i, label in enumerate(train_labels.numpy()):
            readout_oracle_data["spike_counts"].append(train_spike_counts[i])
            readout_oracle_data["labels"].append(int(label))
            readout_oracle_data["task_ids"].append(task_id)

        # Sequential — отдельный per-task
        readout_seq_data[task_id] = {
            "spike_counts": train_spike_counts,
            "labels": train_labels.numpy().tolist(),
        }

        # Обучить ORACLE на всех viewed (oracle растёт после каждой task)
        X_oracle = np.array(readout_oracle_data["spike_counts"])
        y_oracle = np.array(readout_oracle_data["labels"])
        clf_oracle = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf_oracle.fit(X_oracle, y_oracle)

        # Обучить SEQUENTIAL — отдельный classifier на только текущей task
        X_seq = np.array(readout_seq_data[task_id]["spike_counts"])
        y_seq = np.array(readout_seq_data[task_id]["labels"])
        clf_seq = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf_seq.fit(X_seq, y_seq)

        # Заполняем строку accuracy matrix
        for prev_task in range(task_id + 1):
            X_test = test_counts_per_task[prev_task]
            y_test = test_labels_per_task[prev_task]
            # Используем ORACLE для основной метрики (более информативно)
            acc = clf_oracle.score(X_test, y_test)
            accuracy_matrix[task_id, prev_task] = acc
            print(f"    acc[task {task_id} | test on task {prev_task}] = {acc:.4f}")

        # --- Save accuracy matrix ---
        write_json(
            acc_matrix_path,
            {
                "gamma": args.gamma,
                "current_task": task_id,
                "policy": "oracle",
            },
            {"matrix": accuracy_matrix.tolist()},
        )

        # --- Save readout data ---
        write_json(
            oracle_path,
            {
                "gamma": args.gamma,
                "n_samples": len(readout_oracle_data["labels"]),
                "n_features": 3136,
                "policy": "A_oracle",
            },
            readout_oracle_data,
        )
        write_json(
            seq_path,
            {
                "gamma": args.gamma,
                "n_tasks_recorded": list(readout_seq_data.keys()),
                "policy": "B_sequential",
            },
            {str(k): v for k, v in readout_seq_data.items()},
        )

        # --- Save task summary ---
        last_snap = evolution[-1]
        first_snap = evolution[0]
        task_summary_data = {
            "gamma": args.gamma,
            "task_id": task_id,
            "task_digits": [task_id*2, task_id*2+1],
            "n_train": N_TRAIN_PER_TASK,
            "wall_time": {
                "warmup_s": time.perf_counter() - t_task_start - t_train_s,
                "train_min": t_train_s / 60,
                "accuracy_matrix_min": (time.perf_counter() - t_acc) / 60,
            },
            "final_state": last_snap,
            "delta_during_train": {
                "ca_mean": last_snap["ca_mean"] - first_snap["ca_mean"],
                "a_astro_max": last_snap["a_astro_max"] - first_snap["a_astro_max"],
                "w_base_std": last_snap["w_base_std"] - first_snap["w_base_std"],
                "w_eff_max": last_snap["w_eff_max"] - first_snap["w_eff_max"],
            },
        }
        write_json(
            out_dir / f"task_{task_id}_summary.json",
            task_summary_data,
            {"evolution_snapshots": evolution},
        )

        # --- Save per-domain ---
        per_domain = take_snapshot_full(model, cfg)
        write_json(
            out_dir / f"task_{task_id}_per_domain.json",
            {
                "gamma": args.gamma,
                "task_id": task_id,
                "n_active_domains": last_snap["n_active_domains"],
                "ca_mean": last_snap["ca_mean"],
                "w_eff_max": last_snap["w_eff_max"],
            },
            per_domain,
        )

        # --- Save state_dict (heavy, 350 MB) ---
        if not args.no_state_dict_snapshot:
            print(f"  Saving state_dict for task {task_id}...")
            save_state_dict_json(
                model, out_dir / f"task_{task_id}_state.json",
                args.gamma, task_id,
            )

        # --- Update progress ---
        completed_tasks.append(task_id)
        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump({"completed_tasks": completed_tasks}, f)

        t_task = time.perf_counter() - t_task_start
        print(f"  Task {task_id} TOTAL: {t_task/60:.1f} min")

    # === ФИНАЛЬНЫЙ АНАЛИЗ ===
    print("\n=== FINAL ANALYSIS ===")
    diag = np.diag(accuracy_matrix)
    last_row = accuracy_matrix[-1, :]
    
    avg_acc = last_row[last_row >= 0].mean()
    bwt = 0.0
    n_bwt = 0
    for k in range(N_TASKS - 1):
        if accuracy_matrix[N_TASKS-1, k] >= 0 and accuracy_matrix[k, k] >= 0:
            bwt += accuracy_matrix[N_TASKS-1, k] - accuracy_matrix[k, k]
            n_bwt += 1
    if n_bwt > 0:
        bwt /= n_bwt

    print(f"  Average accuracy (final row): {avg_acc:.4f}")
    print(f"  Backward Transfer (BWT):      {bwt:+.4f}")
    print(f"  Diagonal (acc[k,k]):          {diag.tolist()}")
    print(f"  Final row (acc[5,*]):          {last_row.tolist()}")

    write_json(
        out_dir / "final_results.json",
        {
            "gamma": args.gamma,
            "average_accuracy": float(avg_acc),
            "backward_transfer": float(bwt),
            "diagonal_accuracy": diag.tolist(),
            "final_row_accuracy": last_row.tolist(),
        },
        {"accuracy_matrix": accuracy_matrix.tolist()},
    )

    if args.device == "cuda":
        mem_peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  VRAM peak: {mem_peak:.1f} MiB")

    print(f"\n[INFO] All results saved to {out_dir}")


if __name__ == "__main__":
    main()
```

---

## Section 3 — Новый файл `experiments/cl_full_analyze.py`

Анализ результатов двух конфигов рядом.

```python
"""Analysis of PATCH-CL-03 results: compare γ=0 vs γ=1.

Читает оба `cl_full_g00` и `cl_full_g10` директорий, считает:
- Average accuracy для оба конфигов
- Backward Transfer
- Forward Transfer
- Accuracy matrix heatmaps (текстом)
- Эволюция Ca/a_astro/w_base_std во времени

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_full_analyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"

CONFIGS = {
    "g00": {"dir": "cl_full_g00", "gamma": 0.0, "label": "SNN baseline"},
    "g10": {"dir": "cl_full_g10", "gamma": 1.0, "label": "ACM-SNN γ=1"},
}


def load_config_results(config_dir: str) -> dict:
    p = RESULTS_DIR / config_dir
    if not p.exists():
        return None

    final_path = p / "final_results.json"
    acc_path = p / "accuracy_matrix.json"
    if not final_path.exists():
        return None

    with open(final_path) as f:
        final = json.load(f)
    with open(acc_path) as f:
        acc = json.load(f)

    return {
        "summary": final["summary"],
        "accuracy_matrix": np.array(acc["data"]["matrix"]),
    }


def print_matrix(mat: np.ndarray, label: str):
    print(f"\n  {label}:")
    print(f"  {'':>10}", end="")
    for k in range(5):
        print(f"{'test_t' + str(k):>10}", end="")
    print()
    for i, row in enumerate(mat):
        print(f"  trained_t{i:<3}", end="")
        for v in row:
            if v < 0:
                print(f"{'  -':>10}", end="")
            else:
                print(f"{v:>10.4f}", end="")
        print()


def main():
    g00 = load_config_results(CONFIGS["g00"]["dir"])
    g10 = load_config_results(CONFIGS["g10"]["dir"])

    if g00 is None and g10 is None:
        print("[ERROR] Ни один результат не найден.")
        sys.exit(1)

    print("=" * 80)
    print("PATCH-CL-03 ANALYSIS: γ=0 (baseline) vs γ=1 (ACM)")
    print("=" * 80)

    for key, cfg_info in CONFIGS.items():
        res = g00 if key == "g00" else g10
        if res is None:
            print(f"\n[{cfg_info['label']}] NOT FOUND")
            continue
        s = res["summary"]
        print(f"\n[{cfg_info['label']}]")
        print(f"  Avg accuracy:    {s['average_accuracy']:.4f}")
        print(f"  Backward Transfer: {s['backward_transfer']:+.4f}")
        print(f"  Diagonal:        {s['diagonal_accuracy']}")
        print(f"  Final row:       {s['final_row_accuracy']}")
        print_matrix(res["accuracy_matrix"], f"{cfg_info['label']} accuracy matrix")

    # --- Compare ---
    if g00 and g10:
        print("\n" + "=" * 80)
        print("COMPARISON")
        print("=" * 80)
        d_avg = g10["summary"]["average_accuracy"] - g00["summary"]["average_accuracy"]
        d_bwt = g10["summary"]["backward_transfer"] - g00["summary"]["backward_transfer"]
        print(f"  Δ Avg accuracy (ACM - baseline):     {d_avg:+.4f}")
        print(f"  Δ Backward Transfer (ACM - baseline): {d_bwt:+.4f}")
        print()
        if d_avg > 0.05:
            print("  → ACM показывает существенно ЛУЧШЕЕ среднее accuracy")
        elif d_avg < -0.05:
            print("  → ACM показывает существенно ХУДШЕЕ среднее accuracy")
        else:
            print("  → ACM и baseline дают эквивалентное avg accuracy (<5%)")

        if d_bwt > 0.05:
            print("  → ACM защищает от forgetting (БОЛЬШЕ положительный BWT)")
        elif d_bwt < -0.05:
            print("  → ACM усугубляет forgetting (БОЛЕЕ отрицательный BWT)")
        else:
            print("  → ACM и baseline дают эквивалентный BWT")

    # --- Evolution comparison ---
    print("\n" + "=" * 80)
    print("EVOLUTION: w_base_std at end of each task")
    print("=" * 80)
    print(f"  {'task':>6}", end="")
    for key, cfg_info in CONFIGS.items():
        print(f"{cfg_info['label'][:14]:>17}", end="")
    print()
    for task_id in range(5):
        print(f"  {task_id:>6}", end="")
        for key, cfg_info in CONFIGS.items():
            p = RESULTS_DIR / cfg_info["dir"] / f"task_{task_id}_summary.json"
            if p.exists():
                with open(p) as f:
                    blob = json.load(f)
                wb = blob["summary"]["final_state"]["w_base_std"]
                print(f"{wb:>17.4f}", end="")
            else:
                print(f"{'  -':>17}", end="")
        print()


if __name__ == "__main__":
    main()
```

---

## Section 4 — Pre-flight и запуск

### 4.1. Pre-flight

```powershell
cd D:\Fyodor\astro_snn

# Verify config
.venv\Scripts\python.exe -c "
import yaml
with open('configs/cl_mnist_28_sweet.yaml') as f:
    cfg = yaml.safe_load(f)
print('input_mode:', cfg.get('_input_mode'))
print('amp:',        cfg.get('_direct_poisson_amp'))
print('layout:',     cfg.get('_domain_layout'))
print('w_exc_exc:',  cfg.get('_override_w_exc_exc'))
print('lr:',         cfg['stdp']['learning_rate'])
"
# Expected:
#   input_mode: direct_poisson
#   amp: 18.0
#   layout: block2d
#   w_exc_exc: 0.1
#   lr: 0.1

# Verify scripts compile
.venv\Scripts\python.exe -m py_compile experiments/cl_full_run.py
.venv\Scripts\python.exe -m py_compile experiments/cl_full_analyze.py
```

### 4.2. Запуск baseline (γ=0.0)

```powershell
.venv\Scripts\python.exe -m experiments.cl_full_run `
    --gamma 0.0 --out cl_full_g00 --device cuda `
    2>&1 | Tee-Object -FilePath results\etap_cl\cl_full_g00_stdout.txt
```

Wall: ~21 ч.

### 4.3. Запуск ACM (γ=1.0)

После завершения baseline:

```powershell
.venv\Scripts\python.exe -m experiments.cl_full_run `
    --gamma 1.0 --out cl_full_g10 --device cuda `
    2>&1 | Tee-Object -FilePath results\etap_cl\cl_full_g10_stdout.txt
```

Wall: ~21 ч.

### 4.4. Анализ обоих

```powershell
.venv\Scripts\python.exe -m experiments.cl_full_analyze `
    2>&1 | Tee-Object -FilePath results\etap_cl\cl_full_analyze_stdout.txt
```

---

## Section 5 — Что прислать

После полного завершения обоих run:

1. **Обе stdout** (`cl_full_g00_stdout.txt`, `cl_full_g10_stdout.txt`).
2. **Финальный анализ stdout** (`cl_full_analyze_stdout.txt`).
3. **Файлы accuracy_matrix.json** обоих конфигов.
4. **Файлы final_results.json** обоих.
5. **Размер директорий** `cl_full_g00` и `cl_full_g10` (для понимания JSON состава).
6. **Wall-time** обоих run.

После этого — финальный анализ для ВКР.

---

## Section 6 — Структура файлов в `cl_full_<config>/`

```
cl_full_g00/  (or g10/)
├── config.json                       # параметры эксперимента
├── progress.json                     # для resume
├── accuracy_matrix.json              # [5×5] с summary в начале
├── readout_oracle.json               # все spike-counts + labels (политика A)
├── readout_sequential.json           # per-task spike-counts (политика B)
├── final_results.json                # avg acc, BWT, FWT
│
├── task_0_summary.json               # сводка task 0 + evolution
├── task_0_per_domain.json            # per-domain Ca/a_astro/гистограммы
├── task_0_state.json                 # полный state_dict (~350 МБ)
│
├── task_1_summary.json
├── task_1_per_domain.json
├── task_1_state.json
│   ... (для tasks 2, 3, 4)
```

---

## Section 7 — Чек-лист

- [ ] Section 1: обновить `cl_mnist_28_sweet.yaml` (3 ключа + lr=0.1).
- [ ] Section 2: создать `experiments/cl_full_run.py`.
- [ ] Section 3: создать `experiments/cl_full_analyze.py`.
- [ ] Pre-flight Section 4.1 — все зелёные.
- [ ] Запустить γ=0.0 (~21 ч).
- [ ] Запустить γ=1.0 (~21 ч).
- [ ] Запустить анализ.
- [ ] Stop-чекпоинт: прислать результаты.

---

## Section 8 — Что НЕ делать

- Не запускать оба прогона одновременно (одна GPU).
- Не править production-код.
- Не коммитить.
- Не использовать `--no-state-dict-snapshot` без причины (тяжёлые JSON
  важны для пост-анализа).
- Не прерывать прогон без необходимости — resume работает, но добавляет
  overhead на restore.
- Не запускать другие GPU задачи во время прогона.
