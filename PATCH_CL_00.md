# PATCH-CL-00 — Sanity-check 28×28 MNIST на 3136-нейронной сети

> **Тип:** infrastructure + sanity-check, без научных claims.
> **Цель:** установить, что (a) сеть 784+3136+784 с sweet-rank #1
> параметрами строится без ошибок, (b) prog wall-time on CPU/GPU
> реалистичен для бюджета Этапа 9, (c) VRAM влезает на 8 ГБ,
> (d) активности сети в разумных пределах.
>
> **Изменения в production-коде:** нет.
> **Новые файлы:** `configs/cl_mnist_28.yaml`,
> `data/__init__.py`, `data/poisson_encoder.py`,
> `experiments/cl_sanity.py`.
> **Wall-time:** оценочно 1-5 мин на CPU, 1-3 мин на GPU.
>
> **Stop-чекпоинт:** один жёсткий после прогона. По результату
> решаем — идти в полный 9.0 (MNIST loader + tests) или ужать
> сеть.

---

## 0. Контекст и обоснования

### 0.1. Зачем sanity до полного 9.0

В рамках Этапа 9 архитектурная масштабная переменная — размер сети
(64+256+64 → 784+3136+784). До того, как писать MNIST loader,
Split-MNIST разбиение и unit-тесты, нужно ответить на четыре
блокирующих вопроса:

1. **Не падает ли** инициализация модели с n_input=784, n_exc=3136?
   Все ли тензоры корректно строятся.
2. **VRAM:** влезает ли в 6.4 ГБ свободного на RTX 5060 Ti?
3. **Wall-time:** реалистична ли оценка ~0.3 c/sample на CPU
   (расчёт исходил из 1.57 ms/step × 200 steps)?
4. **Активности:** при sweet-rank #1 параметрах (w=2.8, cp=0.25,
   rate=150 Hz, lerp [10,150]) — попадаем ли в физиологический
   режим, или сеть либо silent либо avalanche?

Все четыре вопроса проверяются на 10 случайных MNIST-образцов ×
50 мс симуляции каждый, без STDP, без readout.

### 0.2. Что НЕ делаем в PATCH-CL-00

- Не пишем MNIST Split-разбиение (9.0).
- Не пишем reservoir runner (9.1).
- Не пишем readout (9.1).
- Не пишем CL loop (9.2).
- Не запускаем STDP-обучение.
- Не делаем unit-тесты — это **diagnostic script**, не product.

### 0.3. Архитектурные решения, зафиксированные ранее

- `n_input = 784`, `n_excitatory = 3136`, `n_inhibitory = 784`
  (пропорция 1:4:1 из baseline).
- `astrocyte_domain_size = 4` → 196 астроцитов, решётка 14×14
  (3136 = 196 × 16 ✓).
- `connection_prob = 0.2` (recurrent E→E, как baseline).
- `_override_input_conn_prob = 0.25` (sweet-rank #1).
- `_override_input_w_mean = 2.8` (sweet-rank #1).
- `_override_input_inh_w_mean = 2.8` (симметрия).
- Encoder: linear lerp `rate = 10 + (intensity/255) × 140` Гц.
- 50 мс per sample (sanity; в реальном experiment будет 20 мс).
- Без STDP (`learn=False`).
- Все остальные параметры (LIF, mGluR, gap junctions, astro,
  STDP) — из baseline.yaml.

---

## Section 1 — Файлы к созданию

### 1.1. Новый файл `configs/cl_mnist_28.yaml`

```yaml
# CL MNIST 28×28 configuration for Этап 9 (Continual Learning).
#
# Production-конфиг для Class-Incremental Split-MNIST с ACM-SNN.
# Архитектура — пропорциональное масштабирование baseline:
#   64 + 256 + 64 → 784 + 3136 + 784 (×12 по нейронам)
#
# Input-параметры взяты из sweet-rank #1 (REPORT_etap_8_impl §5.8.9):
#   w_input = 2.8, conn_prob = 0.25, rate_peak = 150 Hz
# Background rate = 10 Hz (lerp [10, 150]) — поддерживает spontaneous
# активность на тёмных пикселях.
#
# Остальные секции (synapses, astrocytes, mgluR, stdp) — без изменений
# относительно baseline.yaml.

# --- Runtime ---
runtime:
  device: 'auto'

# --- Monitoring ---
monitoring:
  enabled: false
  buffer_size: 1000
  record_voltage: true
  record_isi: true
  snapshot_path: null

# --- Симуляция ---
simulation:
  dt: 0.1
  duration: 500.0   # 10 sample × 50 ms (для sanity)
  seed: 42

# --- Архитектура (масштабирована ×12 от baseline) ---
architecture:
  n_excitatory: 3136     # 256 × 12.25, ровно 14×14 × 16 = 3136
  n_inhibitory: 784      # 64 × 12.25, пропорция 1:1 с input
  n_input: 784           # 28 × 28 MNIST
  connection_prob: 0.2   # recurrent E→E (как baseline)
  astrocyte_domain_size: 4   # → 3136/16 = 196 астроцитов (14×14)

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

# --- mGluR (как baseline) ---
mgluR:
  use_mgluR: true
  tau_rise_ms: 500.0
  tau_decay_ms: 2000.0

# --- STDP (как baseline; в sanity не используется) ---
stdp:
  a_plus: 0.01
  a_minus: 0.01
  tau_plus: 20.0
  tau_minus: 20.0
  learning_rate: 0.01
  w_min: 0.0
  w_max: 1.0

# --- Ситуационное обучение (legacy, не используется в CL) ---
situational_learning:
  pool_size: 7
  n_cycles: 9
  presentation_time: 200.0
  pretraining_epochs: 10

# --- Тестирование (legacy) ---
testing:
  noise_levels: [0.0]
  n_test_patterns: 10
  pattern_size: 28

# --- Override-ключи: sweet-rank #1 (REPORT_etap_8_impl §5.8.9) ---
_override_input_conn_prob: 0.25
_override_input_w_mean: 2.8
_override_input_inh_w_mean: 2.8
```

### 1.2. Новый файл `data/__init__.py`

Пустой, чтобы `data` стал пакетом.

```python
"""Data utilities for ACM-SNN experiments (Этап 9+)."""
```

### 1.3. Новый файл `data/poisson_encoder.py`

```python
"""Poisson encoder for 2D images (28×28 MNIST для Этапа 9).

Конвертирует изображение [H, W] с интенсивностями [0, 255] в spike-train
длительности T_ms с частотой пропорциональной интенсивности пикселя.

Линейный lerp:
    rate(pixel) = rate_min + (intensity / 255) * (rate_max - rate_min)

Параметры по умолчанию соответствуют sweet-rank #1 калибровке
(REPORT_etap_8_impl §5.8.9): rate_max=150 Hz. Background rate_min=10 Hz
поддерживает spontaneous активность на тёмных пикселях.

Использование:
    encoder = PoissonEncoder(rate_min=10.0, rate_max=150.0, dt=0.1)
    spikes = encoder.encode(image, T_ms=50.0)  # → (n_steps, H*W)
"""

from __future__ import annotations

import torch


class PoissonEncoder:
    """Linear-lerp Poisson encoder для 2D-изображений.

    Parameters
    ----------
    rate_min : float
        Background spike rate (Hz) для пикселя с intensity=0.
        Default 10.0 Hz — поддерживает spontaneous активность.
    rate_max : float
        Peak spike rate (Hz) для пикселя с intensity=255.
        Default 150.0 Hz — соответствует sweet-rank #1.
    dt : float
        Шаг симуляции (мс). Должен совпадать с simulation.dt
        в конфиге сети.
    """

    def __init__(
        self,
        rate_min: float = 10.0,
        rate_max: float = 150.0,
        dt: float = 0.1,
    ):
        if rate_min < 0 or rate_max < rate_min:
            raise ValueError(
                f"Invalid rate range: [{rate_min}, {rate_max}]. "
                f"Required: 0 <= rate_min <= rate_max."
            )
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.rate_min = float(rate_min)
        self.rate_max = float(rate_max)
        self.dt = float(dt)

    def encode(
        self,
        image: torch.Tensor,
        T_ms: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Закодировать изображение в spike-train.

        Parameters
        ----------
        image : torch.Tensor
            2D тензор [H, W] или 3D [B, H, W] с intensity в [0, 1] или
            [0, 255]. Автоматически нормализуется по max() если max>1.
        T_ms : float
            Длительность кодирования в миллисекундах.
        generator : torch.Generator | None
            Опциональный RNG для детерминизма.

        Returns
        -------
        spikes : torch.Tensor
            (n_steps, n_pixels) float32, значения 0/1. n_steps = T_ms/dt.
            n_pixels = H*W (или B*H*W если на входе 3D batch).
        """
        if image.dim() not in (2, 3):
            raise ValueError(
                f"Expected 2D [H,W] or 3D [B,H,W] image, got shape {tuple(image.shape)}"
            )

        # Нормализация в [0, 1]
        img = image.float()
        if img.max() > 1.5:  # heuristic: [0, 255]
            img = img / 255.0
        img = img.clamp(0.0, 1.0)

        # Lerp в rate [Hz]
        rates_hz = self.rate_min + img * (self.rate_max - self.rate_min)

        # Вероятность спайка на шаг dt
        # p_spike = rate_hz * dt / 1000 (dt в мс)
        p_spike = rates_hz * self.dt / 1000.0
        p_spike = p_spike.clamp(0.0, 1.0)  # safety

        # Flatten pixels: [H,W] → [H*W], [B,H,W] → [B*H*W]
        p_flat = p_spike.flatten()  # (n_pixels,)
        n_pixels = p_flat.shape[0]

        # Генерация spike-train
        n_steps = int(round(T_ms / self.dt))
        if n_steps <= 0:
            raise ValueError(f"T_ms={T_ms} с dt={self.dt} даёт {n_steps} шагов")

        # Бернуллиевская выборка: (n_steps, n_pixels) тензор 0/1
        device = image.device
        p_broadcast = p_flat.unsqueeze(0).expand(n_steps, n_pixels).to(device)

        if generator is not None:
            uniform = torch.rand(
                (n_steps, n_pixels), generator=generator, device=device
            )
        else:
            uniform = torch.rand((n_steps, n_pixels), device=device)

        spikes = (uniform < p_broadcast).float()
        return spikes
```

### 1.4. Новый файл `experiments/cl_sanity.py`

```python
"""Sanity-check для CL-конфига 28×28 (PATCH-CL-00).

Прогоняет 10 случайных MNIST-образцов через ACM-SNN с конфигом
configs/cl_mnist_28.yaml. Без STDP, без readout. Цель — установить
работоспособность 3136-нейронной сети и оценить wall-time.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_sanity --device cpu
    .venv\\Scripts\\python.exe -m experiments.cl_sanity --device cuda

Выводит:
    - Wall-time на 10 samples × 50 ms.
    - Per-sample mean wall-time.
    - VRAM peak (только cuda).
    - Активности: exc/inh rates (Hz), Ca²⁺ mean, w_eff range.
    - Sanity: NaN/Inf checks, mask consistency.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

# --- Ensure repo root on sys.path ---
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder


def load_mnist_samples(n_samples: int = 10, seed: int = 42) -> torch.Tensor:
    """Загрузить n случайных MNIST-образцов через torchvision.

    Возвращает (n_samples, 28, 28) float32 [0, 1].
    Скачивает MNIST в data/mnist_raw/ если не загружен.
    """
    try:
        from torchvision import datasets, transforms
    except ImportError:
        print("[ERROR] torchvision не установлен. "
              "Установи: pip install torchvision --extra-index-url "
              "https://download.pytorch.org/whl/cu128")
        sys.exit(1)

    transform = transforms.Compose([transforms.ToTensor()])  # → [0,1] float
    mnist_dir = REPO_ROOT / "data" / "mnist_raw"
    mnist_dir.mkdir(parents=True, exist_ok=True)
    dataset = datasets.MNIST(
        root=str(mnist_dir), train=True, download=True, transform=transform
    )

    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=rng)[:n_samples].tolist()

    images = []
    for idx in indices:
        img, _ = dataset[idx]
        images.append(img.squeeze(0))  # remove channel dim → (28, 28)
    return torch.stack(images)  # (n_samples, 28, 28)


def main():
    parser = argparse.ArgumentParser(description="CL sanity-check (28×28)")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Target compute device",
    )
    parser.add_argument(
        "--config",
        default="configs/cl_mnist_28.yaml",
        help="Path to YAML config",
    )
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--t-per-sample", type=float, default=50.0,
                        help="Длительность одного sample (мс)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # --- Загрузка конфига ---
    config_path = REPO_ROOT / args.config
    if not config_path.exists():
        print(f"[ERROR] Config not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = args.device
    cfg["monitoring"]["enabled"] = False  # sanity = no monitoring

    print(f"[INFO] Device:    {args.device}")
    print(f"[INFO] Config:    {args.config}")
    print(f"[INFO] n_input:   {cfg['architecture']['n_input']}")
    print(f"[INFO] n_exc:     {cfg['architecture']['n_excitatory']}")
    print(f"[INFO] n_inh:     {cfg['architecture']['n_inhibitory']}")
    print(f"[INFO] domain:    {cfg['architecture']['astrocyte_domain_size']}")
    print(f"[INFO] override_cp: {cfg.get('_override_input_conn_prob', 'N/A')}")
    print(f"[INFO] override_w:  {cfg.get('_override_input_w_mean', 'N/A')}")

    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("[ERROR] cuda requested but torch.cuda.is_available() = False")
            sys.exit(1)
        torch.cuda.reset_peak_memory_stats()

    # --- Постройка модели ---
    print("\n[INFO] Building network...")
    torch.manual_seed(args.seed)
    t_build_0 = time.perf_counter()
    model = ACMSNNNetwork(cfg).to(args.device)
    model.eval()
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_build = time.perf_counter() - t_build_0
    print(f"[INFO] Build time: {t_build:.3f} s")

    # --- Sanity на тензорах модели ---
    print("\n=== Pre-run sanity ===")
    n_input = cfg["architecture"]["n_input"]
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    assert model.syn_input_exc.mask.shape == (n_input, n_exc), \
        f"syn_input_exc mask shape {model.syn_input_exc.mask.shape} != ({n_input}, {n_exc})"
    assert model.syn_input_inh.mask.shape == (n_input, n_inh), \
        f"syn_input_inh mask shape {model.syn_input_inh.mask.shape} != ({n_input}, {n_inh})"

    actual_cp_exc = (model.syn_input_exc.mask.sum() / model.syn_input_exc.mask.numel()).item()
    actual_cp_inh = (model.syn_input_inh.mask.sum() / model.syn_input_inh.mask.numel()).item()
    w_input_exc = model.syn_input_exc.w_base[model.syn_input_exc.mask > 0]
    w_input_inh = model.syn_input_inh.w_base[model.syn_input_inh.mask > 0]
    print(f"  actual conn_prob (E): {actual_cp_exc:.4f} (target 0.25)")
    print(f"  actual conn_prob (I): {actual_cp_inh:.4f} (target 0.25)")
    print(f"  w_input_exc mean: {w_input_exc.mean().item():.4f} (target 2.8)")
    print(f"  w_input_inh mean: {w_input_inh.mean().item():.4f} (target 2.8)")
    print(f"  n_astrocytes: {model.astrocytes.n_astrocytes}")
    assert model.astrocytes.n_astrocytes == n_exc // (cfg['architecture']['astrocyte_domain_size'] ** 2), \
        f"n_astrocytes mismatch"

    # --- VRAM перед прогоном ---
    if args.device == "cuda":
        mem_after_build = torch.cuda.memory_allocated() / 1024**2
        print(f"  VRAM allocated after build: {mem_after_build:.1f} MiB")

    # --- Загрузка MNIST ---
    print("\n[INFO] Loading MNIST samples...")
    images = load_mnist_samples(args.n_samples, seed=args.seed)
    print(f"  Loaded: {tuple(images.shape)}, dtype={images.dtype}")
    print(f"  Range: [{images.min().item():.3f}, {images.max().item():.3f}]")
    print(f"  Mean intensity: {images.mean().item():.3f} "
          f"(MNIST natural density ~0.13)")

    # --- Encoder ---
    encoder = PoissonEncoder(
        rate_min=10.0, rate_max=150.0,
        dt=cfg["simulation"]["dt"],
    )

    # --- Прогон 10 sample ---
    print(f"\n=== Running {args.n_samples} samples × {args.t_per_sample} ms ===")
    model.reset()
    rng_input = torch.Generator(device="cpu").manual_seed(args.seed + 1)

    wall_per_sample = []
    total_spikes_exc = 0
    total_spikes_inh = 0

    for i in range(args.n_samples):
        # Encode на CPU (генерация Poisson), потом move to device
        spikes_in = encoder.encode(images[i], T_ms=args.t_per_sample, generator=rng_input)
        spikes_in = spikes_in.to(args.device)
        n_steps = spikes_in.shape[0]

        if args.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            for t in range(n_steps):
                model.step(spikes_in[t], learn=False)
                total_spikes_exc += model.exc_neurons.spikes.sum().item()
                total_spikes_inh += model.inh_neurons.spikes.sum().item()

        if args.device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        wall_per_sample.append(t1 - t0)
        print(f"  sample {i+1}/{args.n_samples}: {t1-t0:.3f} s")

    # --- Финальные активности ---
    print("\n=== Post-run state ===")
    final_v_exc = model.exc_neurons.v.mean().item()
    final_v_inh = model.inh_neurons.v.mean().item()
    final_ca = model.astrocytes.ca.mean().item()
    final_ca_max = model.astrocytes.ca.max().item()
    final_a_astro = model.astrocytes.a_astro.mean().item()
    w_eff_min = model.syn_exc_exc.w_eff.min().item()
    w_eff_max = model.syn_exc_exc.w_eff.max().item()

    print(f"  exc v mean:       {final_v_exc:.3f} mV")
    print(f"  inh v mean:       {final_v_inh:.3f} mV")
    print(f"  ca mean:          {final_ca:.4f}")
    print(f"  ca max:           {final_ca_max:.4f}")
    print(f"  a_astro mean:     {final_a_astro:.4f}")
    print(f"  w_eff (E→E) min:  {w_eff_min:.4f}")
    print(f"  w_eff (E→E) max:  {w_eff_max:.4f}")

    # Rate (Hz) расчёт
    total_steps = args.n_samples * int(round(args.t_per_sample / cfg["simulation"]["dt"]))
    total_time_ms = args.n_samples * args.t_per_sample
    rate_exc = total_spikes_exc / (n_exc * total_time_ms / 1000.0)
    rate_inh = total_spikes_inh / (n_inh * total_time_ms / 1000.0)
    print(f"  exc rate (Hz):    {rate_exc:.2f}")
    print(f"  inh rate (Hz):    {rate_inh:.2f}")

    # --- NaN/Inf check ---
    for name, t in model.state_dict().items():
        if torch.isnan(t).any():
            print(f"  [WARN] NaN in {name}")
        if torch.isinf(t).any():
            print(f"  [WARN] Inf in {name}")

    # --- Wall-time summary ---
    print("\n=== Wall-time summary ===")
    total_wall = sum(wall_per_sample)
    mean_wall = total_wall / args.n_samples
    print(f"  Total: {total_wall:.3f} s for {args.n_samples} samples")
    print(f"  Mean per sample: {mean_wall:.3f} s ({mean_wall*1000:.0f} ms)")
    print(f"  Per step: {mean_wall * 1000 / int(round(args.t_per_sample / cfg['simulation']['dt'])):.3f} ms")

    # Extrapolation
    print("\n=== Extrapolation to full Split-MNIST ===")
    samples_per_task = 6000   # 5000 train + 1000 test
    n_tasks = 5
    total_samples = samples_per_task * n_tasks
    # Real experiment runs at 20 ms per sample, not 50 ms (sanity uses 50ms)
    real_t_per_sample = 20.0
    scale = real_t_per_sample / args.t_per_sample  # 20/50 = 0.4
    est_full = total_samples * mean_wall * scale
    print(f"  Estimated full run (5 tasks × {samples_per_task} samples × 20 ms): "
          f"{est_full:.0f} s = {est_full/3600:.2f} h")
    print(f"  For ACM + baseline (2 configs): {2*est_full/3600:.2f} h")

    # --- VRAM peak ---
    if args.device == "cuda":
        mem_peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"\n  VRAM peak: {mem_peak:.1f} MiB ({mem_peak/1024:.2f} GiB)")

    print("\n=== Sanity check complete ===")


if __name__ == "__main__":
    main()
```

---

## Section 2 — Шаги выполнения

### 2.1. Создать файлы

В порядке:

1. `configs/cl_mnist_28.yaml` (§1.1)
2. `data/__init__.py` (§1.2)
3. `data/poisson_encoder.py` (§1.3)
4. `experiments/cl_sanity.py` (§1.4)

### 2.2. Pre-flight проверки

```powershell
cd D:\Fyodor\astro_snn

# Syntax check
.venv\Scripts\python.exe -m py_compile data\poisson_encoder.py experiments\cl_sanity.py

# Импорты
.venv\Scripts\python.exe -c "from data.poisson_encoder import PoissonEncoder; print('OK')"

# YAML парсится
.venv\Scripts\python.exe -c "import yaml; cfg = yaml.safe_load(open('configs/cl_mnist_28.yaml')); print('config OK:', cfg['architecture'])"

# torchvision доступен (если нет — установить)
.venv\Scripts\python.exe -c "from torchvision import datasets; print('torchvision OK')"
```

Если `torchvision` отсутствует:

```powershell
.venv\Scripts\pip install torchvision --extra-index-url https://download.pytorch.org/whl/cu128
```

### 2.3. Прогон на CPU

```powershell
.venv\Scripts\python.exe -m experiments.cl_sanity --device cpu `
    2>&1 | Tee-Object -FilePath results\etap_cl\sanity_cpu_stdout.txt
```

### 2.4. Прогон на GPU

```powershell
.venv\Scripts\python.exe -m experiments.cl_sanity --device cuda `
    2>&1 | Tee-Object -FilePath results\etap_cl\sanity_gpu_stdout.txt
```

---

## Section 3 — Что прислать

1. Полный stdout `sanity_cpu_stdout.txt` (CPU прогон).
2. Полный stdout `sanity_gpu_stdout.txt` (GPU прогон).
3. Exit codes обоих прогонов.

---

## Section 4 — Что я смотрю в результате

### 4.1. Блокеры (если есть — стоп, чиним)

- Падение при build (assertion в инициализации) → bug.
- VRAM peak > 6 ГБ → нужно уменьшить сеть либо отключить буферы.
- exc_rate < 1 Hz или > 200 Hz → сеть не в физиологическом режиме.
- NaN/Inf в state_dict.

### 4.2. Soft warnings (записываем, но идём дальше)

- exc_rate сильно выше baseline (~21 Hz) — sweet-rank точка
  калибрована под другую density (33%), MNIST даёт ~13%, режим
  может быть сдвинут.
- inh_rate непропорционален exc — балансовая проблема, лечится
  тюнингом w_inh или гарантируется тем, что для CL это не критично.
- ca_mean → 0.05 (равен ca_base) — астроциты не активируются,
  плохой знак для гипотезы про γ-модуляцию.
- ca_mean → 1.0 — насыщение, тоже плохо.

### 4.3. Целевые показатели (нечёткие, ориентиры)

- exc_rate: 5-50 Hz
- inh_rate: 5-100 Hz
- ca_mean: 0.1-0.5 (где-то посередине между ca_base=0.05 и насыщением 1)
- a_astro: > 0 (астроциты периодически активируются)
- wall-time CPU per sample: 0.3-2 s (200 шагов при 50 ms)
- wall-time GPU per sample: 0.5-3 s (overhead launch, но больше нейронов — GPU должна выигрывать)
- VRAM peak: < 2 ГБ для 3136 нейронов

### 4.4. Extrapolation к полному CL

Скрипт сам печатает оценку wall-time на полный Split-MNIST (5 tasks × 6000 samples × 20 ms). По этой оценке решим:

- Если **< 6 часов** → идём в 9.0 без оптимизаций.
- Если **6-24 часа** → идём в 9.0, но рассматриваем сокращение train/test или batching.
- Если **> 24 часов** → нужно либо уменьшить сеть, либо оптимизировать step().

---

## Section 5 — Чек-лист исполнения

- [ ] Создан `configs/cl_mnist_28.yaml` (§1.1).
- [ ] Создан `data/__init__.py` (§1.2).
- [ ] Создан `data/poisson_encoder.py` (§1.3).
- [ ] Создан `experiments/cl_sanity.py` (§1.4).
- [ ] Pre-flight (§2.2) — все 4 команды зелёные.
- [ ] torchvision доступен.
- [ ] Прогон CPU (§2.3), stdout сохранён.
- [ ] Прогон GPU (§2.4), stdout сохранён.
- [ ] Stop, ничего больше не запускать.

---

## Section 6 — Что НЕ делать

- Не запускать с `learn=True` (это sanity, не эксперимент).
- Не править production-код (`acm_snn.py`, `astrocyte.py` и т.д.).
- Не коммитить, не пушить.
- Не запускать на > 10 samples — это **sanity**, не measurement.
- Не править `cl_mnist_28.yaml` после прогона, даже если активности
  выглядят странно — все правки обсуждаются на stop-чекпоинте.

---

## Section 7 — Git state по итогам

**Untracked (new):**
- `configs/cl_mnist_28.yaml`
- `data/__init__.py`
- `data/poisson_encoder.py`
- `experiments/cl_sanity.py`
- `data/mnist_raw/` (скачанный MNIST, в gitignore)
- `results/etap_cl/sanity_cpu_stdout.txt`
- `results/etap_cl/sanity_gpu_stdout.txt`

**Modified:** нет (если торч не нужно ставить через requirements).

Добавить в `.gitignore` если не уже:
```
data/mnist_raw/
```
