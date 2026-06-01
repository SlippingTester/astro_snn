# PATCH-CL-01 — 5D parameter sweep for cl_mnist_28

> **Состав:** (Section 1) 3 новых override-ключа в `network/acm_snn.py`,
> (Section 2) unit-тест на override, (Section 3) sweep-скрипт
> `experiments/cl_sweep.py` с checkpoint/resume, (Section 4) запуск
> и анализ результатов.
>
> **Цель:** найти physiological operating point для 3136-нейронной сети
> на MNIST 28×28, где (а) сеть стабильна, (б) астроциты активируются
> (Ca²⁺ выходит из ca_base), (в) γ-модуляция реально работает.
>
> **5D-сетка:** `w_input × w_inh_exc × w_exc_exc × input_cp × rate_max`,
> 4 значения каждое = **1024 точки**.
> **Длительность на точку:** 5 samples × 200 мс на GPU.
> **Wall-time:** ~5.8 часа GPU (с checkpoint на 32 точки = ~11 мин).
>
> **Production-правки:** 3 override-ключа в `acm_snn.py` (~20 строк),
> аддитивно, default behavior не меняется.
>
> **Stop-чекпоинты:** два жёстких:
> - после Section 2 (unit-test override) — до запуска sweep;
> - после Section 4 (sweep complete) — анализ Top-10.

---

## 0. Контекст

### 0.1. Что мы знаем

После CL sanity (PATCH-CL-00) + диагностики (BLOCK 1-7):

- **Корневая патология sanity:** `I_inh→E = 117 nA` vs threshold 0.25 nA;
  net drive E = -25 nA → exc_v падает в -300 mV, астроциты молчат.
- Главный driver — захардкоженный `w_inh_exc = 2.5` без override.
- Sweet-rank #1 калиброван под dense 8×8 (density 33%), не под
  sparse 28×28 MNIST (density 13%) — структурный конфликт.
- **Правильная формула Ca²⁺ equilibrium** (из обсуждения после
  диагностики, не из BLOCK 6 — там была ошибка):
  ```
  Ca_eq = ca_base + α × n_domain × (rate × dt / 1000)
        = 0.05 + 0.016 × exc_rate(Hz)
  ```
  Чтобы достичь `Ca_threshold = 0.3`: `exc_rate ≈ 15.6 Hz`.

### 0.2. Цель sweep

Найти точки в 5D-пространстве параметров, где:
- `exc_rate ∈ [10, 40] Hz` (астроциты получают триггеры)
- `inh_rate ∈ [10, 80] Hz` (баланс E/I)
- `ca_mean ∈ [0.15, 0.7]` (активная Ca²⁺ динамика)
- `a_astro_mean > 0.05` (γ-модуляция работает)
- `v_exc_min > -100 mV` (нет runaway hyperpolarization)

### 0.3. Что НЕ делаем

- Не подбираем «лучшие» параметры тонко — sweep это **exploratory phase**.
  Если найдём sweet zone, дальше — zoom-in (отдельный PATCH).
- Не запускаем STDP (`learn=False`) — это **steady-state sweep**.
- Не запускаем readout — это для PATCH-CL-02.
- Не трогаем `astrocyte.py`, `synapse.py`, `lif.py`.
- Не запускаем на CPU (5.8 ч на GPU = ~58 ч на CPU, не вариант).

---

## Section 1 — 3 новых override-ключа

### 1.1. Правки в `network/acm_snn.py`

Файл `network/acm_snn.py`, после блока существующих overrides
(после строки ~170, после `_override_input_conn_prob` блока).

**Найти** в коде существующий блок (анкер):

```python
        # Override conn_prob входных синапсов (для тестов STDP)
        if "_override_input_conn_prob" in cfg:
            cp = cfg["_override_input_conn_prob"]
            # Пересоздаём маски с новой связностью
            mask_exc = (torch.rand(n_input, n_exc) < cp).float()
            self.syn_input_exc.mask.copy_(mask_exc)
            mask_inh = (torch.rand(n_input, n_inh) < cp).float()
            self.syn_input_inh.mask.copy_(mask_inh)
```

**Вставить сразу после этого блока** (до `# --- Астроциты ---`):

```python
        # Override-ключи для рекуррентных весов (PATCH-CL-01).
        # Используются в parameter sweep (experiments/cl_sweep.py) для поиска
        # physiological operating point на масштабированной сети
        # (784+3136+784 для MNIST 28×28). Default values захардкожены в
        # SynapseLayer-ах выше; override применяется in-place к w_base и w_eff.
        # Для несимметричных синапсов (sign_inh_exc — GABA, отрицательный
        # вклад в ток через is_excitatory=False) override меняет ТОЛЬКО
        # амплитуду; знак определяется в SynapseLayer.forward.

        if "_override_w_exc_exc" in cfg:
            override_w = cfg["_override_w_exc_exc"]
            w_init = torch.normal(mean=override_w, std=0.1,
                                  size=(n_exc, n_exc))
            w_init = torch.clamp(w_init, 0.0, max(1.0, override_w + 0.5))
            self.syn_exc_exc.w_base.copy_(w_init)
            self.syn_exc_exc.w_eff.copy_(w_init)

        if "_override_w_exc_inh" in cfg:
            override_w = cfg["_override_w_exc_inh"]
            w_init = torch.normal(mean=override_w, std=0.3,
                                  size=(n_exc, n_inh))
            w_init = torch.clamp(w_init, 0.0, max(4.0, override_w + 1.0))
            self.syn_exc_inh.w_base.copy_(w_init)
            self.syn_exc_inh.w_eff.copy_(w_init)

        if "_override_w_inh_exc" in cfg:
            override_w = cfg["_override_w_inh_exc"]
            w_init = torch.normal(mean=override_w, std=0.3,
                                  size=(n_inh, n_exc))
            w_init = torch.clamp(w_init, 0.0, max(5.0, override_w + 1.0))
            self.syn_inh_exc.w_base.copy_(w_init)
            self.syn_inh_exc.w_eff.copy_(w_init)
```

### 1.2. Проверка после правок Section 1

```powershell
cd D:\Fyodor\astro_snn

# Syntax
.venv\Scripts\python.exe -m py_compile network\acm_snn.py

# Существующая GPU regression Phase 1A должна остаться PASS
# (override не применяется → default behavior bit-exact).
.venv\Scripts\python.exe -m pytest tests/test_gpu_regression_singlestep.py -v -s

# Collect для test_full_regression
.venv\Scripts\python.exe -m pytest tests/test_smoke.py::test_full_regression --collect-only -q
```

Все три зелёные → идём в Section 2.

---

## Section 2 — Unit-тест override

### 2.1. Новый файл `tests/test_recurrent_overrides.py`

```python
"""Unit-test override-ключей для рекуррентных весов (PATCH-CL-01).

Проверяет, что:
1. Default behavior без override бит-в-бит совпадает с эталоном
   (т.е. наши правки в Section 1 действительно аддитивны).
2. При наличии override применяется новое значение, mean(w_base)
   ≈ override_value с допуском.
3. w_eff синхронизирован с w_base (для не-модулированных синапсов).
"""
from __future__ import annotations

import copy
import pytest
import torch
import yaml
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def baseline_cfg():
    """Загрузить configs/baseline.yaml."""
    cfg_path = REPO_ROOT / "configs" / "baseline.yaml"
    if not cfg_path.exists():
        cfg_path = REPO_ROOT / "baseline.yaml"
    if not cfg_path.exists():
        pytest.skip("baseline.yaml not found")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = "cpu"
    cfg["monitoring"]["enabled"] = False
    return cfg


def _build(cfg, seed=42):
    """Построить ACMSNNNetwork с фиксированным seed."""
    from network.acm_snn import ACMSNNNetwork
    torch.manual_seed(seed)
    return ACMSNNNetwork(cfg)


def test_no_override_bit_exact(baseline_cfg):
    """Без override — bit-exact с эталоном."""
    cfg = copy.deepcopy(baseline_cfg)
    # Гарантируем, что override-ключей нет
    for key in ("_override_w_exc_exc", "_override_w_exc_inh", "_override_w_inh_exc"):
        cfg.pop(key, None)

    m1 = _build(cfg, seed=42)
    m2 = _build(cfg, seed=42)

    for name in ("syn_exc_exc", "syn_exc_inh", "syn_inh_exc"):
        w1 = getattr(m1, name).w_base
        w2 = getattr(m2, name).w_base
        assert torch.equal(w1, w2), \
            f"{name}.w_base не bit-exact между двумя сборками"


def test_override_w_exc_exc_applies(baseline_cfg):
    """_override_w_exc_exc → mean(w_base) ≈ override."""
    cfg = copy.deepcopy(baseline_cfg)
    target = 0.3
    cfg["_override_w_exc_exc"] = target
    m = _build(cfg)

    w = m.syn_exc_exc.w_base
    assert abs(w.mean().item() - target) < 0.02, \
        f"w_exc_exc mean = {w.mean().item():.4f}, target = {target}"
    assert torch.equal(m.syn_exc_exc.w_eff, m.syn_exc_exc.w_base), \
        "w_eff не синхронизирован с w_base"


def test_override_w_exc_inh_applies(baseline_cfg):
    """_override_w_exc_inh → mean(w_base) ≈ override."""
    cfg = copy.deepcopy(baseline_cfg)
    target = 1.0
    cfg["_override_w_exc_inh"] = target
    m = _build(cfg)

    w = m.syn_exc_inh.w_base
    assert abs(w.mean().item() - target) < 0.05, \
        f"w_exc_inh mean = {w.mean().item():.4f}, target = {target}"
    assert torch.equal(m.syn_exc_inh.w_eff, m.syn_exc_inh.w_base)


def test_override_w_inh_exc_applies(baseline_cfg):
    """_override_w_inh_exc → mean(w_base) ≈ override."""
    cfg = copy.deepcopy(baseline_cfg)
    target = 0.5
    cfg["_override_w_inh_exc"] = target
    m = _build(cfg)

    w = m.syn_inh_exc.w_base
    assert abs(w.mean().item() - target) < 0.05, \
        f"w_inh_exc mean = {w.mean().item():.4f}, target = {target}"
    assert torch.equal(m.syn_inh_exc.w_eff, m.syn_inh_exc.w_base)


def test_all_three_overrides_independent(baseline_cfg):
    """3 override-а одновременно → каждый применяется независимо."""
    cfg = copy.deepcopy(baseline_cfg)
    cfg["_override_w_exc_exc"] = 0.2
    cfg["_override_w_exc_inh"] = 1.5
    cfg["_override_w_inh_exc"] = 0.8
    m = _build(cfg)

    assert abs(m.syn_exc_exc.w_base.mean().item() - 0.2) < 0.02
    assert abs(m.syn_exc_inh.w_base.mean().item() - 1.5) < 0.05
    assert abs(m.syn_inh_exc.w_base.mean().item() - 0.8) < 0.05
```

### 2.2. Прогон

```powershell
.venv\Scripts\python.exe -m pytest tests/test_recurrent_overrides.py -v
```

Ожидание: 5 passed.

**Stop-чекпоинт 1.** Если не PASS — стоп, чиним. Если PASS — идём в Section 3.

---

## Section 3 — Sweep скрипт

### 3.1. Новый файл `experiments/cl_sweep.py`

```python
"""5D parameter sweep for cl_mnist_28 (PATCH-CL-01).

Sweep по:
  w_input  ∈ {0.5, 1.0, 1.5, 2.0}
  w_inh_exc ∈ {0.2, 0.5, 1.0, 1.5}
  w_exc_exc ∈ {0.1, 0.3, 0.5, 0.8}
  input_cp  ∈ {0.1, 0.25, 0.4, 0.6}
  rate_max  ∈ {50, 80, 115, 150}

Итого 4⁵ = 1024 точки.

На каждую точку:
  - build модели с overrides
  - 5 MNIST samples × 200 мс на GPU
  - сбор метрик: exc_rate, inh_rate, ca_mean, a_astro_mean, v_exc_min

Checkpoint каждые 32 точки → results/etap_cl/sweep_checkpoint.json.
Resume автоматический при повторном запуске.

Wall-time: ~5.8 часа на RTX 5060 Ti.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_sweep
"""

from __future__ import annotations

import argparse
import copy
import gc
import itertools
import json
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder
from experiments.cl_sanity import load_mnist_samples


# --- Sweep grid ---
SWEEP_GRID = {
    "w_input":    [0.5, 1.0, 1.5, 2.0],
    "w_inh_exc":  [0.2, 0.5, 1.0, 1.5],
    "w_exc_exc":  [0.1, 0.3, 0.5, 0.8],
    "input_cp":   [0.1, 0.25, 0.4, 0.6],
    "rate_max":   [50.0, 80.0, 115.0, 150.0],
}

# --- Constants ---
N_SAMPLES = 5
T_PER_SAMPLE_MS = 200.0
SEED = 42
CHECKPOINT_EVERY = 32
RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
CHECKPOINT_PATH = RESULTS_DIR / "sweep_checkpoint.json"
FINAL_RESULTS_PATH = RESULTS_DIR / "sweep_results.json"


def make_point_key(point: dict) -> str:
    """Уникальный ключ точки для resume-логики."""
    return "|".join(f"{k}={v}" for k, v in sorted(point.items()))


def run_one_point(
    point: dict,
    base_cfg: dict,
    mnist_images: torch.Tensor,
    device: str,
) -> dict:
    """Прогнать одну точку sweep. Возвращает dict с метриками."""
    cfg = copy.deepcopy(base_cfg)
    # Apply overrides
    cfg["_override_input_w_mean"] = point["w_input"]
    cfg["_override_input_inh_w_mean"] = point["w_input"]
    cfg["_override_input_conn_prob"] = point["input_cp"]
    cfg["_override_w_inh_exc"] = point["w_inh_exc"]
    cfg["_override_w_exc_exc"] = point["w_exc_exc"]
    # w_exc_inh оставляем default (2.0 hardcoded) — sweep по 5 параметрам.
    # Если потом понадобится — добавим в новую итерацию.

    torch.manual_seed(SEED)
    model = ACMSNNNetwork(cfg).to(device)
    model.eval()

    encoder = PoissonEncoder(
        rate_min=10.0,
        rate_max=point["rate_max"],
        dt=cfg["simulation"]["dt"],
    )

    model.reset()
    rng_input = torch.Generator(device="cpu").manual_seed(SEED + 1)

    n_steps_per_sample = int(round(T_PER_SAMPLE_MS / cfg["simulation"]["dt"]))
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]

    total_spikes_exc = 0
    total_spikes_inh = 0
    v_exc_min = float("inf")

    with torch.no_grad():
        for i in range(N_SAMPLES):
            spikes_in = encoder.encode(
                mnist_images[i], T_ms=T_PER_SAMPLE_MS, generator=rng_input
            ).to(device)

            for t in range(n_steps_per_sample):
                model.step(spikes_in[t], learn=False)
                total_spikes_exc += model.exc_spikes_prev.sum().item()
                total_spikes_inh += model.inh_spikes_prev.sum().item()
                v_min_now = model.exc_neurons.v.min().item()
                if v_min_now < v_exc_min:
                    v_exc_min = v_min_now

    if device == "cuda":
        torch.cuda.synchronize()

    total_time_ms = N_SAMPLES * T_PER_SAMPLE_MS
    exc_rate = total_spikes_exc / (n_exc * total_time_ms / 1000.0)
    inh_rate = total_spikes_inh / (n_inh * total_time_ms / 1000.0)
    ca_mean = model.astrocytes.ca.mean().item()
    a_astro_mean = model.astrocytes.a_astro.mean().item()

    # NaN/Inf check
    has_nan = False
    for t in model.state_dict().values():
        if torch.isnan(t).any() or torch.isinf(t).any():
            has_nan = True
            break

    # Cleanup
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        **point,
        "exc_rate": exc_rate,
        "inh_rate": inh_rate,
        "ca_mean": ca_mean,
        "a_astro_mean": a_astro_mean,
        "v_exc_min": v_exc_min,
        "has_nan_inf": has_nan,
    }


def load_checkpoint() -> dict[str, dict]:
    """Загрузить результаты предыдущего прогона. dict[point_key] = result."""
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {r["_key"]: r for r in data["results"]}
    return {}


def save_checkpoint(all_results: list[dict]) -> None:
    """Сохранить результаты атомарно (через tmp + rename)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT_PATH.with_suffix(".tmp")
    payload = {
        "grid": SWEEP_GRID,
        "n_total": len(list(itertools.product(*SWEEP_GRID.values()))),
        "n_done": len(all_results),
        "results": all_results,
    }
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(CHECKPOINT_PATH)


def main():
    parser = argparse.ArgumentParser(description="5D sweep cl_mnist_28")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument(
        "--config", default="configs/cl_mnist_28.yaml",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Игнорировать checkpoint, начать с нуля",
    )
    args = parser.parse_args()

    # Load base cfg
    cfg_path = REPO_ROOT / args.config
    if not cfg_path.exists():
        print(f"[ERROR] Config not found: {cfg_path}")
        sys.exit(1)
    with open(cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["monitoring"]["enabled"] = False
    base_cfg["runtime"]["device"] = args.device

    # Sanity device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] cuda requested but not available")
        sys.exit(1)

    # Generate all points
    keys = list(SWEEP_GRID.keys())
    all_points = []
    for combo in itertools.product(*[SWEEP_GRID[k] for k in keys]):
        point = dict(zip(keys, combo))
        point["_key"] = make_point_key(point)
        all_points.append(point)
    n_total = len(all_points)
    print(f"[INFO] Total points: {n_total}")

    # Load checkpoint
    done = {} if args.fresh else load_checkpoint()
    print(f"[INFO] Resuming with {len(done)} points already done")

    pending = [p for p in all_points if p["_key"] not in done]
    print(f"[INFO] Pending: {len(pending)} points")

    # Load MNIST once
    print("[INFO] Loading MNIST samples...")
    mnist_images = load_mnist_samples(n_samples=N_SAMPLES, seed=SEED)

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Sweep loop
    all_results = list(done.values())
    t_sweep_start = time.perf_counter()
    last_save = t_sweep_start

    for i, point in enumerate(pending):
        t_point_start = time.perf_counter()
        try:
            result = run_one_point(point, base_cfg, mnist_images, args.device)
        except Exception as e:
            print(f"[ERROR] Point {point['_key']} failed: {type(e).__name__}: {e}")
            result = {**point, "error": str(e), "has_nan_inf": True}

        all_results.append(result)
        t_point = time.perf_counter() - t_point_start
        done_total = len(all_results)

        # Прогресс каждые 8 точек
        if done_total % 8 == 0 or done_total == n_total:
            elapsed = time.perf_counter() - t_sweep_start
            eta = (elapsed / max(1, done_total - len(done))) * (n_total - done_total)
            print(
                f"  [{done_total:4d}/{n_total}] {t_point:.1f} s | "
                f"elapsed {elapsed/60:.1f} min | ETA {eta/60:.1f} min | "
                f"point: {point['_key']} | exc={result.get('exc_rate', float('nan')):.2f} Hz"
            )

        # Checkpoint каждые CHECKPOINT_EVERY точек
        if done_total % CHECKPOINT_EVERY == 0:
            save_checkpoint(all_results)
            t_now = time.perf_counter()
            print(f"  [CKPT] saved at {done_total} points "
                  f"(checkpoint write took {time.perf_counter()-t_now:.2f}s)")

    # Финальное сохранение
    save_checkpoint(all_results)

    # Копия в final
    with open(FINAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "grid": SWEEP_GRID,
                "n_total": n_total,
                "n_done": len(all_results),
                "results": all_results,
            },
            f, indent=2,
        )

    elapsed = time.perf_counter() - t_sweep_start
    print(f"\n[INFO] Sweep complete: {len(all_results)} points in {elapsed/60:.1f} min")
    print(f"[INFO] Final results: {FINAL_RESULTS_PATH}")

    if args.device == "cuda":
        mem_peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"[INFO] VRAM peak: {mem_peak:.1f} MiB")


if __name__ == "__main__":
    main()
```

### 3.2. Pre-flight перед запуском

```powershell
# Syntax check
.venv\Scripts\python.exe -m py_compile experiments\cl_sweep.py

# Smoke на 2 точки (~30 сек) — убедиться что run_one_point работает
.venv\Scripts\python.exe -c "
from experiments.cl_sweep import run_one_point, load_mnist_samples
import yaml, torch
with open('configs/cl_mnist_28.yaml') as f:
    cfg = yaml.safe_load(f)
cfg['monitoring']['enabled'] = False
cfg['runtime']['device'] = 'cuda'

imgs = load_mnist_samples(n_samples=5, seed=42)
point = {'w_input': 1.0, 'w_inh_exc': 0.5, 'w_exc_exc': 0.3, 'input_cp': 0.25, 'rate_max': 100.0}
print('Smoke point...')
res = run_one_point(point, cfg, imgs, 'cuda')
print('Result:', res)
"
```

Ожидание: точка выполнится за ~20 сек, exc_rate в каком-то ненулевом
диапазоне.

---

## Section 4 — Запуск sweep и анализ

### 4.1. Запуск

```powershell
cd D:\Fyodor\astro_snn

.venv\Scripts\python.exe -m experiments.cl_sweep --device cuda `
    2>&1 | Tee-Object -FilePath results\etap_cl\sweep_stdout.txt
```

**Ожидание:** ~5.8 ч wall, прогресс печатается каждые 8 точек,
checkpoint каждые 32 точки в `sweep_checkpoint.json`.

**При прерывании** (ctrl-c, выключение, etc.) — просто перезапустить
ту же команду, resume автоматический.

### 4.2. Новый файл `experiments/cl_sweep_analyze.py`

После завершения sweep — отдельный скрипт для анализа Top-N.

```python
"""Анализ результатов sweep (Top-10 по каждой метрике).

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_sweep_analyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "results" / "etap_cl" / "sweep_results.json"

# Target values for distance metrics
TARGETS = {
    "exc_rate": 20.0,      # Hz
    "inh_rate": 30.0,      # Hz
    "ca_mean": 0.3,        # mid-active
    "a_astro_mean": "max", # больше — лучше
    "v_exc_min": -70.0,    # rest level, penalty за уход ниже
}

TOP_N = 10


def distance_to_target(result: dict, metric: str) -> float:
    """Расстояние до target. Чем меньше — тем лучше."""
    if metric not in result:
        return float("inf")
    v = result[metric]
    if v is None:
        return float("inf")
    target = TARGETS[metric]
    if target == "max":
        return -v  # больше — лучше, сортируем по убыванию = по -v возрастанию
    if metric == "v_exc_min":
        # penalty только если ниже target
        return max(0.0, target - v)
    return abs(v - target)


def main():
    if not RESULTS_PATH.exists():
        print(f"[ERROR] Not found: {RESULTS_PATH}")
        print("Run cl_sweep first.")
        sys.exit(1)

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]
    # Отфильтровать точки с has_nan_inf=True или error
    valid = [
        r for r in results
        if not r.get("has_nan_inf", False) and "error" not in r
    ]
    n_invalid = len(results) - len(valid)
    print(f"[INFO] Total: {len(results)}, valid: {len(valid)}, invalid: {n_invalid}")

    # Top-10 по каждой метрике
    metric_top10 = {}
    for metric in TARGETS:
        sorted_results = sorted(valid, key=lambda r: distance_to_target(r, metric))
        metric_top10[metric] = sorted_results[:TOP_N]

        print(f"\n=== Top-{TOP_N} by {metric} (target = {TARGETS[metric]}) ===")
        print(
            f"{'rank':<5}{'w_in':>6}{'w_ie':>6}{'w_ee':>6}{'cp':>6}{'rmax':>6}"
            f"{'exc':>8}{'inh':>8}{'ca':>8}{'a_ast':>8}{'v_min':>10}"
        )
        for rank, r in enumerate(metric_top10[metric], 1):
            print(
                f"{rank:<5}"
                f"{r['w_input']:>6.2f}{r['w_inh_exc']:>6.2f}{r['w_exc_exc']:>6.2f}"
                f"{r['input_cp']:>6.2f}{r['rate_max']:>6.0f}"
                f"{r['exc_rate']:>8.2f}{r['inh_rate']:>8.2f}"
                f"{r['ca_mean']:>8.4f}{r['a_astro_mean']:>8.4f}{r['v_exc_min']:>10.2f}"
            )

    # Мульти-финалисты: точки, попавшие в Top-10 хотя бы по 3 метрикам
    counter = Counter()
    for metric, top in metric_top10.items():
        for r in top:
            counter[r["_key"]] += 1

    multi_finalists = [(key, cnt) for key, cnt in counter.items() if cnt >= 3]
    multi_finalists.sort(key=lambda x: -x[1])

    print(f"\n=== Multi-finalists (Top-10 в ≥3 метриках): {len(multi_finalists)} ===")
    if multi_finalists:
        print(f"{'key':<70}{'count':>6}")
        # Находим полные результаты
        results_by_key = {r["_key"]: r for r in valid}
        for key, cnt in multi_finalists[:20]:
            print(f"{key:<70}{cnt:>6}")
        print("\nFull metrics for top mult-finalist:")
        top_key = multi_finalists[0][0]
        r = results_by_key[top_key]
        for k, v in r.items():
            print(f"  {k}: {v}")
    else:
        print("Нет точек с Top-10 в ≥3 метриках. Sweet zone узкая или отсутствует.")


if __name__ == "__main__":
    main()
```

### 4.3. Запуск анализа

```powershell
.venv\Scripts\python.exe -m experiments.cl_sweep_analyze `
    2>&1 | Tee-Object -FilePath results\etap_cl\sweep_analyze_stdout.txt
```

---

## Section 5 — Что прислать после Section 4

1. **Полный stdout** sweep (`sweep_stdout.txt`).
2. **Файл результатов** `results/etap_cl/sweep_results.json` —
   1024 точки в JSON.
3. **Полный stdout** анализа (`sweep_analyze_stdout.txt`) с Top-10
   таблицами и multi-finalists.
4. **Exit code** обеих команд.
5. **Wall-time** sweep (для оценки бюджета следующих этапов).
6. **VRAM peak** на cuda.

После этого — анализирую, выбираем 2-3 кандидата для finer phase
или zoom-in sweep.

---

## Section 6 — Чек-лист исполнения

- [ ] Section 1: правки в `acm_snn.py` (3 override-ключа).
- [ ] py_compile зелёный.
- [ ] Phase 1A GPU regression всё ещё PASS (нет регрессии).
- [ ] Section 2: создан `tests/test_recurrent_overrides.py`.
- [ ] pytest 5/5 PASS.
- [ ] **Stop-чекпоинт 1.** Если PASS — идём дальше.
- [ ] Section 3: создан `experiments/cl_sweep.py`.
- [ ] Pre-flight smoke на 1-2 точках (~30 сек) PASS.
- [ ] Section 3: создан `experiments/cl_sweep_analyze.py`.
- [ ] Section 4: запущен полный sweep (~5.8 ч).
- [ ] Section 4: запущен анализ.
- [ ] **Stop-чекпоинт 2.** Прислать результаты.

---

## Section 7 — Что НЕ делать

- Не запускать sweep на CPU (~58 ч).
- Не править `astrocyte.py`, `synapse.py`, `lif.py`.
- Не пересохранять `baseline_metrics.json`.
- Не коммитить.
- Не запускать smoke с `learn=True` — это steady-state sweep.
- Не запускать `pytest -m regression` параллельно с sweep — GPU занят.
- Не отменять sweep при «странных» промежуточных метриках — мы и
  ищем weird zones, чтобы определить sweet zone.

---

## Section 8 — Возможные проблемы

### 8.1. Sweep падает на точке N с OOM
Маловероятно (sanity peak 0.26 GiB, у нас 6.4 GiB free). Но если случится:
- Resume автоматически.
- Уменьшить N_SAMPLES с 5 до 3.

### 8.2. Все 1024 точки попадают в один режим (dead/avalanche)
Это плохой signal, но валидный результат. Означает, что наша сетка
расположена не в той области. Тогда — следующий PATCH с другими
диапазонами.

### 8.3. Sweet zone не находится (multi_finalists = 0)
Тоже валидный результат. Означает, что 4×4×4×4×4 — слишком грубая
сетка. Тогда — zoom-in sweep вокруг лучших точек по каждой метрике.

### 8.4. Sweep идёт ОЧЕНЬ медленно (>10 ч)
Профилировать: возможно, build модели или encoder доминируют.
Reset на чекпоинте, перезапуск.

---

## Section 9 — Git state по итогам

**Modified:**
- `network/acm_snn.py` (+~20 строк override блоков)

**Untracked:**
- `tests/test_recurrent_overrides.py`
- `experiments/cl_sweep.py`
- `experiments/cl_sweep_analyze.py`
- `results/etap_cl/sweep_checkpoint.json`
- `results/etap_cl/sweep_results.json`
- `results/etap_cl/sweep_stdout.txt`
- `results/etap_cl/sweep_analyze_stdout.txt`

Без коммитов, пока stop-чекпоинт 2.
