# PATCH-CL-02 — Sanity на 1 task с STDP (Class-Incremental Split-MNIST)

> **Цель:** Прогнать **одну** Split-MNIST task (digits 0, 1) на конфигурации
> кандидата #10 (sweet zone из top20_detail) с **включённым** STDP.
> Убедиться, что (а) physiology не разваливается при learn=True, (б)
> reservoir + linear readout даёт accuracy > 70% на бинарной классификации,
> (в) per-domain активация работает в режиме STDP.
>
> **Изменения в production-коде:** нет (используем существующие override-ключи
> + новый параметр learning_rate через config).
> **Новые файлы:** `configs/cl_mnist_28_sweet.yaml` (production CL-конфиг),
> `data/mnist_split.py` (Split-MNIST helper), `learning/readout.py` (linear
> readout wrapper), `experiments/cl_task_sanity.py` (sanity runner).
>
> **Длительность:** ~30 минут wall на GPU.
> **Stop-чекпоинт:** один жёсткий после прогона. Анализ accuracy + физиологии
> → решение про PATCH-CL-03 (полный CL run).

---

## 0. Контекст и зафиксированные решения

### 0.1. Кандидат #10 из top20_detail (sweet zone)

```
weight_scale = 0.05  → w_exc_inh = 0.20, w_inh_exc = 0.25
w_input      = 2.0
w_exc_exc    = 0.1
input_cp     = 0.1
rate_max     = 115 Hz
```

**Подтверждённая физиология** (1000мс, learn=False):
- exc_rate = 20.0 Hz, inh_rate = 54.9 Hz
- K_actual = 0.337 (66/196 доменов активны)
- a_astro_max = 0.634 (mGluR разогрет ~63% steady-state)
- ca_mean = 0.292, v_exc_min = -72 mV

### 0.2. Дизайн CL для sanity

- **Task:** только task 0 (digits 0, 1).
- **n_train = 1000** samples (500 нулей + 500 единиц).
- **n_test = 200** samples (100 нулей + 100 единиц).
- **Warm-up phase:** 50 случайных samples из task × 20мс = 1000мс. Без STDP, без записи spike-counts.
- **Active phase:** 1200 samples × 100мс per sample = 120 секунд биологического
  времени. STDP включён на train, выключен на test. Spike-counts записываются.
- **Reset state:** ОДИН раз в начале run. Между samples — НЕТ reset.
- **STDP learning_rate:** 0.001 (×10 снижение от baseline для CL-стабильности).
- **Monitor:** включён с буфером 2000 шагов, для эволюции Ca/a_astro/w_eff.

### 0.3. Что мы проверяем sanity

**Жёсткие критерии (PASS/FAIL):**
1. Нет NaN/Inf в state_dict после run.
2. exc_rate в конце train в диапазоне [5, 50] Hz.
3. w_eff в [0, 1.5] (clamp работает).
4. Accuracy на test > 70% (бинарная классификация на reservoir + logreg).
5. v_exc_min > -100 mV (нет runaway).

**Soft-критерии (для решения о next step):**
6. K_actual в конце train > 0.10 (астроциты остались активны).
7. w_eff_std > 0.05 (STDP сформировал гетерогенность весов).
8. Wall-time на task < 45 минут (для бюджета полного run × 10).

---

## Section 1 — `configs/cl_mnist_28_sweet.yaml`

Новый файл — production CL конфиг с параметрами кандидата #10.

```yaml
# CL MNIST 28×28 sweet configuration for Этап 9.
# Параметры кандидата #10 из top20_detail (sweep_v2 + 1000ms verification).
#
# Подтверждено физиологически (learn=False, 1000мс):
#   exc=20 Hz, inh=55 Hz, K=0.337, a_max=0.63, v_min=-72 mV

# --- Runtime ---
runtime:
  device: 'auto'

# --- Monitoring (включён для записи эволюции) ---
monitoring:
  enabled: true
  buffer_size: 2000      # ~200мс при dt=0.1
  record_voltage: false  # не нужно для CL
  record_isi: true       # spike-pattern полезен
  snapshot_path: null

# --- Симуляция ---
simulation:
  dt: 0.1
  duration: 500.0        # не используется напрямую — управляется из script
  seed: 42

# --- Архитектура (как cl_mnist_28.yaml) ---
architecture:
  n_excitatory: 3136
  n_inhibitory: 784
  n_input: 784
  connection_prob: 0.2
  astrocyte_domain_size: 4

# --- LIF (как baseline) ---
neurons:
  excitatory:
    tau_m: 20.0
    v_rest: -65.0
    v_threshold: -50.0
    v_reset: -70.0
    t_ref: 5.0
    r_membrane: 60.0
  inhibitory:
    tau_m: 10.0
    v_rest: -65.0
    v_threshold: -50.0
    v_reset: -70.0
    t_ref: 2.0
    r_membrane: 30.0

# --- Синапсы (как baseline) ---
synapses:
  w_exc_mean: 0.5
  w_exc_std: 0.1
  w_inh_mean: 0.5
  w_inh_std: 0.1
  w_min: 0.0
  w_max: 1.0
  delay_min: 1.0
  delay_max: 5.0
  ampa:
    tau_rise: 1.0
    tau_decay: 5.0
  gaba:
    tau_rise: 1.0
    tau_decay: 10.0

# --- Астроциты (как baseline) ---
astrocytes:
  tau_ca: 3000.0
  ca_base: 0.05
  ca_threshold: 0.3
  alpha: 10.0
  gamma: 2.0
  use_sigmoid: false
  sigmoid_slope: 10.0
  overlap_sigma: 0.0
  gap_junction:
    enabled: true
    g_gap: 0.05
    dynamic_gap: true
    k_half: 0.1
    gap_form: "linear_denom"

# --- mGluR ---
mgluR:
  use_mgluR: true
  tau_rise_ms: 500.0
  tau_decay_ms: 2000.0

# --- STDP — learning_rate СНИЖЕН для CL стабильности ---
stdp:
  a_plus: 0.01
  a_minus: 0.01
  tau_plus: 20.0
  tau_minus: 20.0
  learning_rate: 0.001   # ×10 снижение от baseline (масштабирование сети 256→3136)
  w_min: 0.0
  w_max: 1.0

# --- Ситуационное обучение (legacy, не используется) ---
situational_learning:
  pool_size: 7
  n_cycles: 9
  presentation_time: 200.0
  pretraining_epochs: 10

testing:
  noise_levels: [0.0]
  n_test_patterns: 10
  pattern_size: 28

# --- Override-ключи: кандидат #10 sweet zone ---
_override_input_conn_prob: 0.1
_override_input_w_mean: 2.0
_override_input_inh_w_mean: 2.0
_override_w_exc_exc: 0.1
_override_w_exc_inh: 0.2      # weight_scale × 4
_override_w_inh_exc: 0.25     # weight_scale × 5
```

---

## Section 2 — `data/mnist_split.py`

Split-MNIST helper. Только для нашей CL-задачи.

```python
"""Split-MNIST helper для Class-Incremental learning (Этап 9).

Разбивает MNIST по парам классов:
    Task 0: digits 0, 1
    Task 1: digits 2, 3
    Task 2: digits 4, 5
    Task 3: digits 6, 7
    Task 4: digits 8, 9

Sampling без replacement, shuffled внутри task.

Использование:
    splits = SplitMNIST(n_train_per_task=1000, n_test_per_task=200, seed=42)
    train_imgs, train_labels = splits.get_train(task_id=0)
    test_imgs,  test_labels  = splits.get_test(task_id=0)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


# Split-MNIST стандартное разбиение
TASK_CLASSES = {
    0: (0, 1),
    1: (2, 3),
    2: (4, 5),
    3: (6, 7),
    4: (8, 9),
}


class SplitMNIST:
    """Split-MNIST datasets с детерминированным сэмплингом.

    Parameters
    ----------
    n_train_per_task : int
        Количество train-samples на каждую task (поделено пополам между классами).
    n_test_per_task : int
        Количество test-samples на каждую task.
    seed : int
        Seed для сэмплинга (детерминистический).
    """

    def __init__(
        self,
        n_train_per_task: int = 1000,
        n_test_per_task: int = 200,
        seed: int = 42,
    ):
        self.n_train_per_task = n_train_per_task
        self.n_test_per_task = n_test_per_task
        self.seed = seed
        self._train_ds = None
        self._test_ds = None
        self._task_indices_train = {}
        self._task_indices_test = {}

    def _load(self):
        if self._train_ds is not None:
            return
        try:
            from torchvision import datasets, transforms
        except ImportError:
            raise RuntimeError(
                "torchvision не установлен. "
                "Установи: pip install torchvision "
                "--extra-index-url https://download.pytorch.org/whl/cu128"
            )
        transform = transforms.Compose([transforms.ToTensor()])
        mnist_dir = REPO_ROOT / "data" / "mnist_raw"
        mnist_dir.mkdir(parents=True, exist_ok=True)
        self._train_ds = datasets.MNIST(
            root=str(mnist_dir), train=True, download=True, transform=transform
        )
        self._test_ds = datasets.MNIST(
            root=str(mnist_dir), train=False, download=True, transform=transform
        )

    def _get_task_indices(self, task_id: int, split: str) -> list[int]:
        """Вернуть отсортированные индексы samples task_id из split."""
        if task_id not in TASK_CLASSES:
            raise ValueError(f"task_id must be 0-4, got {task_id}")
        ds = self._train_ds if split == "train" else self._test_ds
        targets = ds.targets if hasattr(ds, "targets") else torch.tensor(
            [ds[i][1] for i in range(len(ds))]
        )
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets)
        classes = TASK_CLASSES[task_id]
        mask = (targets == classes[0]) | (targets == classes[1])
        indices = torch.where(mask)[0].tolist()
        return indices

    def _sample_balanced(
        self,
        task_id: int,
        split: str,
        n_total: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Балансированный сэмплинг (50/50 по двум классам task).

        Returns (images, labels), where labels — это original class IDs (0-9).
        """
        ds = self._train_ds if split == "train" else self._test_ds
        targets = ds.targets if hasattr(ds, "targets") else torch.tensor(
            [ds[i][1] for i in range(len(ds))]
        )
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets)
        classes = TASK_CLASSES[task_id]
        n_per_class = n_total // 2

        rng = torch.Generator().manual_seed(self.seed + task_id * 100 + (0 if split == "train" else 1))
        all_indices = []
        for c in classes:
            class_indices = torch.where(targets == c)[0].tolist()
            perm = torch.randperm(len(class_indices), generator=rng).tolist()
            selected = [class_indices[i] for i in perm[:n_per_class]]
            all_indices.extend(selected)

        # Перемешиваем внутри task
        perm = torch.randperm(len(all_indices), generator=rng).tolist()
        all_indices = [all_indices[i] for i in perm]

        # Грузим
        imgs = []
        labels = []
        for idx in all_indices:
            img, lab = ds[idx]
            imgs.append(img.squeeze(0))  # (28, 28)
            labels.append(int(lab))
        return torch.stack(imgs), torch.tensor(labels, dtype=torch.long)

    def get_train(self, task_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(images, labels) для train task_id, балансированно."""
        self._load()
        return self._sample_balanced(task_id, "train", self.n_train_per_task)

    def get_test(self, task_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(images, labels) для test task_id, балансированно."""
        self._load()
        return self._sample_balanced(task_id, "test", self.n_test_per_task)

    def get_warmup(self, task_id: int, n_samples: int = 50) -> torch.Tensor:
        """Случайные n_samples из train task для warm-up phase. Только images."""
        self._load()
        ds = self._train_ds
        targets = ds.targets if hasattr(ds, "targets") else torch.tensor(
            [ds[i][1] for i in range(len(ds))]
        )
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets)
        classes = TASK_CLASSES[task_id]
        mask = (targets == classes[0]) | (targets == classes[1])
        candidates = torch.where(mask)[0].tolist()

        rng = torch.Generator().manual_seed(self.seed + 999 + task_id)
        perm = torch.randperm(len(candidates), generator=rng).tolist()
        selected = [candidates[i] for i in perm[:n_samples]]

        imgs = []
        for idx in selected:
            img, _ = ds[idx]
            imgs.append(img.squeeze(0))
        return torch.stack(imgs)
```

---

## Section 3 — `learning/readout.py`

Linear readout через sklearn.

```python
"""Linear readout для reservoir computing (Этап 9).

Тонкая обёртка над sklearn.linear_model.LogisticRegression. Принимает
spike-counts vectors и labels, обучает классификатор, возвращает accuracy.

Использование:
    readout = LinearReadout()
    readout.fit(spike_counts_train, labels_train)
    accuracy = readout.score(spike_counts_test, labels_test)
"""
from __future__ import annotations

import numpy as np


class LinearReadout:
    """Linear classifier поверх spike-counts vectors.

    Parameters
    ----------
    C : float
        Inverse regularization strength (sklearn convention).
    max_iter : int
        Max iterations for solver.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        self.C = C
        self.max_iter = max_iter
        self._model = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Обучить classifier. X: (N, D), y: (N,)."""
        from sklearn.linear_model import LogisticRegression
        self._model = LogisticRegression(
            C=self.C, max_iter=self.max_iter, solver="lbfgs"
        )
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("fit() not called")
        return self._model.predict(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Accuracy на тестовых данных."""
        if self._model is None:
            raise RuntimeError("fit() not called")
        return float(self._model.score(X, y))

    def confusion_matrix(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Confusion matrix."""
        from sklearn.metrics import confusion_matrix
        if self._model is None:
            raise RuntimeError("fit() not called")
        pred = self.predict(X)
        return confusion_matrix(y, pred)
```

---

## Section 4 — `experiments/cl_task_sanity.py`

Главный sanity runner.

```python
"""CL sanity для 1 task (digits 0,1) на кандидате #10 с STDP включённым.

Сценарий:
    1. Загрузить cl_mnist_28_sweet.yaml.
    2. Построить ACMSNNNetwork, .to(cuda).
    3. Warm-up phase: 50 samples из task 0 × 20мс = 1000мс, learn=False.
    4. Train phase: 1000 samples × 100мс, learn=True, spike-counts записываются.
    5. Test phase: 200 samples × 100мс, learn=False, spike-counts записываются.
    6. Fit LinearReadout на train spike-counts → predict на test → accuracy.
    7. Печать sanity-метрик: physiology, K, w_eff distribution, accuracy.

Snapshot Ca/a_astro/w_eff каждые 100 samples — для эволюции в графиках ВКР.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_task_sanity --device cuda
"""
from __future__ import annotations

import argparse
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


# --- Параметры sanity ---
TASK_ID = 0                    # digits 0, 1
N_TRAIN = 1000
N_TEST = 200
N_WARMUP_SAMPLES = 50
T_WARMUP_PER_SAMPLE_MS = 20.0
T_ACTIVE_MS = 100.0
SEED = 42
SNAPSHOT_EVERY_N_SAMPLES = 100  # для эволюции

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"


def encode_and_run(
    model,
    encoder,
    image: torch.Tensor,
    T_ms: float,
    device: str,
    learn: bool,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Прогнать один MNIST-образец через сеть.

    Returns
    -------
    spike_counts_exc : (n_exc,) tensor
        Сумма exc спайков за T_ms (на CPU).
    spike_counts_inh : (n_inh,) tensor
        Сумма inh спайков за T_ms (на CPU).
    """
    spikes_in = encoder.encode(image, T_ms=T_ms, generator=rng).to(device)
    n_steps = spikes_in.shape[0]

    counts_exc = torch.zeros_like(model.exc_neurons.v)
    counts_inh = torch.zeros_like(model.inh_neurons.v)

    with torch.no_grad() if not learn else torch.enable_grad():
        for t in range(n_steps):
            model.step(spikes_in[t], learn=learn)
            counts_exc += model.exc_spikes_prev
            counts_inh += model.inh_spikes_prev

    return counts_exc.detach().cpu(), counts_inh.detach().cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="configs/cl_mnist_28_sweet.yaml")
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    if not cfg_path.exists():
        print(f"[ERROR] Config not found: {cfg_path}")
        sys.exit(1)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = args.device

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] cuda requested but not available")
        sys.exit(1)

    # --- Печать config параметров ---
    print(f"[INFO] === PATCH-CL-02 sanity ===")
    print(f"[INFO] Device:           {args.device}")
    print(f"[INFO] Task ID:          {TASK_ID} (digits {[0,1]})")
    print(f"[INFO] n_train:          {N_TRAIN}")
    print(f"[INFO] n_test:           {N_TEST}")
    print(f"[INFO] warm-up:          {N_WARMUP_SAMPLES} × {T_WARMUP_PER_SAMPLE_MS} ms")
    print(f"[INFO] T_active:         {T_ACTIVE_MS} ms per sample")
    print(f"[INFO] STDP learning_rate: {cfg['stdp']['learning_rate']}")
    print(f"[INFO] Monitoring:       enabled={cfg['monitoring']['enabled']}")
    print()

    # --- Postroenie сети ---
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

    # --- Sanity на overrides ---
    w_in = model.syn_input_exc.w_base[model.syn_input_exc.mask > 0].mean().item()
    w_ie = model.syn_inh_exc.w_base.mean().item()
    w_ee = model.syn_exc_exc.w_base.mean().item()
    cp_in = (model.syn_input_exc.mask.sum() / model.syn_input_exc.mask.numel()).item()
    print(f"[INFO] Verified overrides:")
    print(f"  w_input mean: {w_in:.3f}  (target 2.0)")
    print(f"  w_inh_exc mean: {w_ie:.3f}  (target 0.25)")
    print(f"  w_exc_exc mean: {w_ee:.3f}  (target 0.10)")
    print(f"  input cp: {cp_in:.3f}  (target 0.10)")
    print()

    # --- Load MNIST ---
    print("[INFO] Loading Split-MNIST...")
    splits = SplitMNIST(
        n_train_per_task=N_TRAIN, n_test_per_task=N_TEST, seed=SEED
    )
    warmup_imgs = splits.get_warmup(TASK_ID, N_WARMUP_SAMPLES)
    train_imgs, train_labels = splits.get_train(TASK_ID)
    test_imgs, test_labels = splits.get_test(TASK_ID)
    print(f"  Warmup imgs:  {warmup_imgs.shape}")
    print(f"  Train imgs:   {train_imgs.shape}, labels in {sorted(set(train_labels.tolist()))}")
    print(f"  Test imgs:    {test_imgs.shape}, labels in {sorted(set(test_labels.tolist()))}")
    print()

    # --- Encoder ---
    encoder = PoissonEncoder(
        rate_min=10.0, rate_max=115.0, dt=cfg["simulation"]["dt"]
    )

    # --- Reset state ОДИН раз в начале ---
    model.reset()
    rng_input = torch.Generator(device="cpu").manual_seed(SEED + 1)

    # --- Telemetry containers ---
    snapshots = []  # list of dicts с эволюцией

    def snapshot(stage: str, sample_idx: int):
        ca = model.astrocytes.ca.detach().cpu()
        a = model.astrocytes.a_astro.detach().cpu()
        we = model.syn_exc_exc.w_eff.detach().cpu()
        snapshots.append({
            "stage": stage,
            "sample_idx": sample_idx,
            "ca_mean": ca.mean().item(),
            "ca_max": ca.max().item(),
            "ca_min": ca.min().item(),
            "a_astro_mean": a.mean().item(),
            "a_astro_max": a.max().item(),
            "n_active_domains": int((ca >= cfg["astrocytes"]["ca_threshold"]).sum().item()),
            "w_eff_mean": we.mean().item(),
            "w_eff_std": we.std().item(),
            "w_eff_min": we.min().item(),
            "w_eff_max": we.max().item(),
        })

    # === WARM-UP ===
    print("=== Phase 1: WARM-UP (50 samples × 20ms, learn=False) ===")
    t_wu_start = time.perf_counter()
    model.eval()
    for i in range(N_WARMUP_SAMPLES):
        _ = encode_and_run(
            model, encoder, warmup_imgs[i], T_WARMUP_PER_SAMPLE_MS,
            args.device, learn=False, rng=rng_input
        )
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_wu = time.perf_counter() - t_wu_start
    snapshot("after_warmup", -1)
    s = snapshots[-1]
    print(f"  Wall: {t_wu:.2f} s")
    print(f"  ca_mean={s['ca_mean']:.3f}, a_astro_max={s['a_astro_max']:.3f}, "
          f"n_active_dom={s['n_active_domains']}/196")
    print()

    # === TRAIN ===
    print(f"=== Phase 2: TRAIN ({N_TRAIN} samples × {T_ACTIVE_MS}ms, learn=True) ===")
    train_counts = []
    t_train_start = time.perf_counter()
    for i in range(N_TRAIN):
        ce, _ = encode_and_run(
            model, encoder, train_imgs[i], T_ACTIVE_MS,
            args.device, learn=True, rng=rng_input
        )
        train_counts.append(ce.numpy())
        if (i + 1) % SNAPSHOT_EVERY_N_SAMPLES == 0:
            snapshot(f"train_{i+1}", i)
            s = snapshots[-1]
            elapsed = time.perf_counter() - t_train_start
            eta = elapsed * (N_TRAIN - i - 1) / (i + 1)
            print(f"  [{i+1:4d}/{N_TRAIN}] elapsed {elapsed/60:.1f}m ETA {eta/60:.1f}m | "
                  f"ca={s['ca_mean']:.3f}, a_max={s['a_astro_max']:.3f}, "
                  f"K_dom={s['n_active_domains']}/196, w_eff_std={s['w_eff_std']:.3f}")
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_train = time.perf_counter() - t_train_start
    print(f"  Wall: {t_train/60:.2f} min")
    print()

    # === TEST ===
    print(f"=== Phase 3: TEST ({N_TEST} samples × {T_ACTIVE_MS}ms, learn=False) ===")
    test_counts = []
    t_test_start = time.perf_counter()
    model.eval()
    for i in range(N_TEST):
        ce, _ = encode_and_run(
            model, encoder, test_imgs[i], T_ACTIVE_MS,
            args.device, learn=False, rng=rng_input
        )
        test_counts.append(ce.numpy())
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_test = time.perf_counter() - t_test_start
    snapshot("after_test", N_TRAIN + N_TEST - 1)
    print(f"  Wall: {t_test/60:.2f} min")
    print()

    # === READOUT ===
    print("=== Phase 4: READOUT (logistic regression) ===")
    X_train = np.array(train_counts)
    X_test = np.array(test_counts)
    y_train = train_labels.numpy()
    y_test = test_labels.numpy()

    print(f"  X_train shape: {X_train.shape}, range: [{X_train.min():.1f}, {X_train.max():.1f}]")
    print(f"  X_test shape:  {X_test.shape}")
    print(f"  Mean train counts: {X_train.mean():.2f} spikes/neuron per sample")

    # Sanity: проверка что есть какая-то variance
    train_var = X_train.var(axis=0).mean()
    print(f"  Mean per-neuron variance: {train_var:.3f}")

    t_readout_start = time.perf_counter()
    readout = LinearReadout(C=1.0, max_iter=1000)
    readout.fit(X_train, y_train)
    accuracy_train = readout.score(X_train, y_train)
    accuracy_test = readout.score(X_test, y_test)
    t_readout = time.perf_counter() - t_readout_start
    cm = readout.confusion_matrix(X_test, y_test)

    print(f"  Wall (readout): {t_readout:.2f} s")
    print(f"  Train accuracy: {accuracy_train:.4f}")
    print(f"  Test accuracy:  {accuracy_test:.4f}")
    print(f"  Confusion matrix:")
    print(f"    {cm}")
    print()

    # --- Final sanity ---
    print("=== Final sanity checks ===")
    has_nan = False
    for name, t in model.state_dict().items():
        if torch.isnan(t).any() or torch.isinf(t).any():
            has_nan = True
            print(f"  [WARN] NaN/Inf in {name}")
    print(f"  NaN/Inf check: {'FAIL' if has_nan else 'PASS'}")

    final_exc_v = model.exc_neurons.v.mean().item()
    final_inh_v = model.inh_neurons.v.mean().item()
    final_we_max = model.syn_exc_exc.w_eff.max().item()
    final_we_min = model.syn_exc_exc.w_eff.min().item()
    print(f"  Final exc_v mean: {final_exc_v:.2f} mV")
    print(f"  Final inh_v mean: {final_inh_v:.2f} mV")
    print(f"  Final w_eff (E→E) range: [{final_we_min:.4f}, {final_we_max:.4f}]")

    # Rate расчёт
    total_train_spikes = sum(c.sum() for c in train_counts)
    total_test_spikes = sum(c.sum() for c in test_counts)
    n_exc = cfg["architecture"]["n_excitatory"]
    train_rate = total_train_spikes / (n_exc * N_TRAIN * T_ACTIVE_MS / 1000.0)
    test_rate = total_test_spikes / (n_exc * N_TEST * T_ACTIVE_MS / 1000.0)
    print(f"  Mean exc_rate (train): {train_rate:.2f} Hz")
    print(f"  Mean exc_rate (test):  {test_rate:.2f} Hz")

    # VRAM
    if args.device == "cuda":
        mem_peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  VRAM peak: {mem_peak:.1f} MiB")

    # --- Сохранение ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "cl_task_sanity.json"
    payload = {
        "task_id": TASK_ID,
        "config": str(args.config),
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "accuracy_train": accuracy_train,
        "accuracy_test": accuracy_test,
        "confusion_matrix": cm.tolist(),
        "wall_time": {
            "build_s": t_build,
            "warmup_s": t_wu,
            "train_min": t_train / 60,
            "test_min": t_test / 60,
            "readout_s": t_readout,
        },
        "final_state": {
            "exc_v_mean": final_exc_v,
            "inh_v_mean": final_inh_v,
            "w_eff_min": final_we_min,
            "w_eff_max": final_we_max,
            "train_rate_hz": train_rate,
            "test_rate_hz": test_rate,
            "has_nan_inf": has_nan,
        },
        "verified_overrides": {
            "w_input_mean": w_in,
            "w_inh_exc_mean": w_ie,
            "w_exc_exc_mean": w_ee,
            "input_cp": cp_in,
        },
        "snapshots": snapshots,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[INFO] Saved: {out_path}")

    # --- PASS/FAIL Summary ---
    print()
    print("=" * 50)
    print("PASS/FAIL SUMMARY")
    print("=" * 50)
    checks = [
        ("NaN/Inf",          not has_nan),
        ("exc_rate ∈ [5,50]",   5 <= train_rate <= 50),
        ("w_eff ∈ [0, 1.5]",   0 <= final_we_min and final_we_max <= 1.5),
        ("Test accuracy > 70%", accuracy_test > 0.70),
        ("v_exc_min > -100",   final_exc_v > -100),
    ]
    n_pass = sum(1 for _, p in checks if p)
    for name, p in checks:
        print(f"  [{'PASS' if p else 'FAIL'}] {name}")
    print(f"\n  Overall: {n_pass}/{len(checks)} hard checks passed")


if __name__ == "__main__":
    main()
```

---

## Section 5 — Pre-flight checks

```powershell
cd D:\Fyodor\astro_snn

# Syntax checks
.venv\Scripts\python.exe -m py_compile configs/cl_mnist_28_sweet.yaml 2>&1 || `
  .venv\Scripts\python.exe -c "import yaml; yaml.safe_load(open('configs/cl_mnist_28_sweet.yaml'))"
.venv\Scripts\python.exe -m py_compile data/mnist_split.py
.venv\Scripts\python.exe -m py_compile learning/readout.py
.venv\Scripts\python.exe -m py_compile experiments/cl_task_sanity.py

# sklearn available
.venv\Scripts\python.exe -c "from sklearn.linear_model import LogisticRegression; print('sklearn OK')"

# Import sanity
.venv\Scripts\python.exe -c "from data.mnist_split import SplitMNIST; from learning.readout import LinearReadout; print('imports OK')"

# Quick MNIST load test
.venv\Scripts\python.exe -c "
from data.mnist_split import SplitMNIST
s = SplitMNIST(n_train_per_task=10, n_test_per_task=5)
train_imgs, train_labels = s.get_train(0)
print(f'Train: {train_imgs.shape}, labels: {train_labels.tolist()}')
"
```

Если `sklearn` отсутствует:
```powershell
.venv\Scripts\pip install scikit-learn
```

---

## Section 6 — Запуск

```powershell
cd D:\Fyodor\astro_snn

.venv\Scripts\python.exe -m experiments.cl_task_sanity --device cuda `
    2>&1 | Tee-Object -FilePath results\etap_cl\cl_task_sanity_stdout.txt
```

---

## Section 7 — Что прислать

1. Полный stdout `cl_task_sanity_stdout.txt`.
2. JSON-файл `results/etap_cl/cl_task_sanity.json`.
3. Exit code.
4. Краткая выписка из PASS/FAIL summary.

---

## Section 8 — Анализ результата

**Все 5 жёстких PASS** → PATCH-CL-03 (полный 5-task CL run).

**1-2 FAIL, не критичные:**
- `accuracy < 70%` но > 60%: возможно нужен дольше T_active или больше n_train. Обсуждаем.
- `w_eff > 1.5` (e.g. 1.6-2.0): STDP убежал, нужно снизить learning_rate ещё или включить hard clamp.

**Критический FAIL:**
- NaN/Inf или `accuracy < 50%` (хуже случайного): глубокая отладка.

---

## Section 9 — Чек-лист исполнения

- [ ] Создан `configs/cl_mnist_28_sweet.yaml`.
- [ ] Создан `data/mnist_split.py`.
- [ ] Создан `learning/readout.py`.
- [ ] Создан `experiments/cl_task_sanity.py`.
- [ ] Pre-flight checks (Section 5) — все зелёные.
- [ ] sklearn доступен.
- [ ] Sanity запущен (~30 мин wall).
- [ ] stdout и JSON прислать.
- [ ] **Stop-чекпоинт.** Ждать анализа консультанта.

---

## Section 10 — Что НЕ делать

- Не запускать на CPU (~5x медленнее).
- Не править production-код.
- Не запускать одновременно с другими GPU задачами.
- Не коммитить.
- Не идти в полный CL run (PATCH-CL-03) до анализа sanity.
