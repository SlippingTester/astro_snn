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
from learning.readout import LinearReadout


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
    """Полный state_dict в JSON (тяжёлый файл, ~350 МБ).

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


def load_state_dict_json(model, path: Path, device: str) -> None:
    """Восстановить state_dict из JSON-снапшота.

    Использует model.load_state_dict() для корректного обновления всех
    параметров и буферов (state_dict() возвращает копии, поэтому прямая
    copy_() на них не обновила бы модель).
    """
    with open(path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    sd_loaded = {k: torch.tensor(v) for k, v in blob["data"].items()}
    # Приводим dtype и device к тому, что ожидает модель
    sd_ref = model.state_dict()
    sd_to_load = {}
    for k, ref_t in sd_ref.items():
        if k in sd_loaded:
            sd_to_load[k] = sd_loaded[k].to(dtype=ref_t.dtype, device=device)
        else:
            # Ключ отсутствует в снапшоте — оставляем текущий буфер
            sd_to_load[k] = ref_t.to(device=device)
    model.load_state_dict(sd_to_load, strict=True)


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
                        help="Skip heavy state_dict JSON snapshots (~350 MB each)")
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
    write_json(out_dir / "config.json", config_meta, cfg)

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

    # n_astrocytes — из модели, не захардкожено
    n_astro = model.astrocytes.n_astrocytes

    # --- Resume state if available ---
    if args.resume and completed_tasks:
        last_task = max(completed_tasks)
        state_path = out_dir / f"task_{last_task}_state.json"
        if state_path.exists() and not args.no_state_dict_snapshot:
            print(f"[RESUME] Loading state from {state_path.name}...")
            load_state_dict_json(model, state_path, args.device)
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
        t_wu_end = time.perf_counter()
        print(f"    {t_wu_end - t_wu:.1f} s")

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
                          f"K={s['n_active_domains']}/{n_astro}, a_max={s['a_astro_max']:.3f}, "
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
        t_acc_s = time.perf_counter() - t_acc
        print(f"    {t_acc_s/60:.1f} min")

        # --- READOUT обучение и оценка ---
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
        clf_oracle = LinearReadout(C=1.0, max_iter=1000)
        clf_oracle.fit(X_oracle, y_oracle)

        # Обучить SEQUENTIAL — отдельный classifier на только текущей task
        X_seq = np.array(readout_seq_data[task_id]["spike_counts"])
        y_seq = np.array(readout_seq_data[task_id]["labels"])
        clf_seq = LinearReadout(C=1.0, max_iter=1000)
        clf_seq.fit(X_seq, y_seq)

        # Заполняем строку accuracy matrix (oracle policy)
        for prev_task in range(task_id + 1):
            X_test = test_counts_per_task[prev_task]
            y_test = test_labels_per_task[prev_task]
            acc = clf_oracle.score(X_test, y_test)
            accuracy_matrix[task_id, prev_task] = acc
            print(f"    acc[task {task_id} | test task {prev_task}] = {acc:.4f}")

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
                "n_features": cfg["architecture"]["n_excitatory"],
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
            "task_digits": [task_id * 2, task_id * 2 + 1],
            "n_train": N_TRAIN_PER_TASK,
            "wall_time": {
                "warmup_s": t_wu_end - t_wu,        # warmup wall-time
                "train_min": t_train_s / 60,
                "accuracy_matrix_min": t_acc_s / 60,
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

        # --- Save state_dict (heavy, ~350 MB) ---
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
        if accuracy_matrix[N_TASKS - 1, k] >= 0 and accuracy_matrix[k, k] >= 0:
            bwt += accuracy_matrix[N_TASKS - 1, k] - accuracy_matrix[k, k]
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
        mem_peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"  VRAM peak: {mem_peak:.1f} MiB")

    print(f"\n[INFO] All results saved to {out_dir}")


if __name__ == "__main__":
    main()
