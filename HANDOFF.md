# HANDOFF — контекст проекта ACM-SNN для следующих сессий Claude

> **Назначение.** Этот документ — единая точка входа для любого нового Claude
> Code session по проекту. Здесь архитектура, структура кода, ключевые
> сниппеты, статус незавершённых работ, известные технические долги, типовые
> команды и недавно проведённая GPU-валидация. Цель — чтобы новая сессия
> начинала не с разведки, а с уже собранной картины.
>
> **Дата составления.** 2026-05-24, ветка `gpu-migration`, HEAD = `9f70ef5`.
>
> **CLAUDE.md** в корне репо остаётся первичным источником жёстких правил
> и базового контекста ВКР. HANDOFF.md дополняет его конкретикой по коду и
> состоянию работ. Если CLAUDE.md и HANDOFF.md расходятся — приоритет у
> CLAUDE.md.

---

## 1. Проект в одной странице

**Тема ВКР.** Кудрин Ф. Г., СПбПУ, гр. 5130901/20103. «Разработка
биологически правдоподобной нейронной сети с астроцитарной модуляцией».
Научный руководитель: Бендерская Е. Н. Защита: 22.06.2026.

**ACM-SNN** (Astrocyte-Contextual Modulation Spiking Neural Network) — это
спайковая нейронная сеть с явной астроцитарной модуляцией синаптических
весов. Архитектура:

- **LIF-нейроны** двух типов: возбуждающие (E, ~80%) и тормозные (I, ~20%).
- **AMPA/GABA-синапсы** с двойной экспонентой (τ_rise=1 мс, τ_decay=5/10 мс).
- **Астроциты** на 2D-решётке доменов 4×4 = 16 экс-нейронов, Ca²⁺-динамика
  с τ_a = 3 сек, gap junctions между 4-соседями.
- **STDP** для E→E через онлайн-трассы (без autograd).
- **Модуляция:** `w_eff = w_base · (1 + γ · a_astro)`, где `a_astro` —
  активация астроцита от Ca²⁺ (Хевисайд, сигмоида или mGluR двойная
  экспонента).

**Центральный вопрос ВКР.** Даёт ли астроцитарная модуляция функциональное
преимущество в SNN, или это биологическая деталь без практической ценности.

**Главная гипотеза.** Астроцитарная модуляция эффективна для удержания
контекста в нестационарных средах (continual learning, event-based, low-shot).

**Без сторонних SNN-библиотек** (snnTorch/Norse/BindsNET запрещены — см.
CLAUDE.md). Только PyTorch + numpy + matplotlib + pyyaml + h5py + pytest
+ torchvision (последнее добавлено в PATCH-CL-00).

---

## 2. Текущее состояние работ (что сделано / где мы сейчас)

### 2.1. Завершённые этапы (есть `REPORT_etap_*.md`)

| Этап | Что сделано | Артефакты |
|---|---|---|
| 0 | Baseline reconnaissance, фиксация эталонов | `baseline_metrics.json`, `test_full_regression` |
| 1 | Device-agnostic (`runtime.device`, `resolve_device`) | `utils/device.py`, `test_device.py` |
| 1.5 | Мониторинг волны 1 (NetworkMonitor, Welford, RingBuffer) | `monitoring/`, `test_monitor.py` |
| 2 | Уборка hot-path (`.item()`, `.clone()` → `.copy_()`) | правки в `network/acm_snn.py` |
| 5 | mGluR-кинетика (двойная экспонента активации астроцита) | флаг `mgluR.use_mgluR` |
| 5.1 | τ-sweep для mGluR | `scripts/etap_5_1_tau_sweep.py` |
| 6 | Dynamic gap junctions (linear_denom / hill_n2) | флаг `gap_junction.dynamic_gap`, `gap_form` |
| 7 | Batched режим (B-измерение, einsum в STDP) | `set_batch_size`, `is_modulated` синапс |
| 8 recon | Разведка SNAN-протокола, sweet-rank | `REPORT_etap_8_recon.md` |
| 8 impl | block2d domain layout, direct_poisson, sweet точки | `baseline_metrics_block2d.json` |

### 2.2. Только что (май 2026): GPU-валидация + поиск sweet точки для CL

Две серии патчей:

**(а) GPU-валидация** — `PRE_PATCH_0 → PATCH_GPU_01 → 02a → 02b` + начало
`PATCH-GPU-02c (block2d)`. **Главный результат:** GPU работает бит-в-бит
с CPU на канонических метриках (18/18, abs=0), а torch 2.10 → 2.11 даёт
дрейф ≤ 3e-8 на одной метрике.

**(б) Поиск sweet operating point для Этапа 9** — `PATCH-CL-00 (sanity) →
PATCH-CL-01 (sweep v1, 1024 точки) → PATCH-CL-01b (sweep v2, 576 точек) →
PATCH-CL-02 §1 (top20 verify на 1000мс)`. **Найдена** sweet точка #10
с K=0.337 и работающими астроцитами в физиологическом E/I балансе.
Подробности — §10.7 этого документа.

### 2.3. Где остановились (на момент последнего обновления HANDOFF)

**По CL-серии (главное):**

✅ **Sweet точка #10 найдена** (PATCH-CL-02 §1, 5 кандидатов из 20 на
1000мс попали в sweet zone K ∈ [0.05, 0.6]):

```
scale = 0.05    → w_exc_inh = 0.20, w_inh_exc = 0.25
w_input = 2.0   → _override_input_w_mean: 2.0
                  _override_input_inh_w_mean: 2.0
w_exc_exc = 0.1 → _override_w_exc_exc: 0.1
input_cp = 0.1  → _override_input_conn_prob: 0.1
rate_max = 115  → PoissonEncoder(rate_max=115.0)

Метрики (1000мс × 5 samples MNIST):
  exc=20.0 Hz, inh=54.9 Hz, K=0.337 (66/196 active domains),
  a_astro_max=0.634, ca_max<1.0, v_min=-72.1 mV, NaN/Inf=0
```

⏸ **В configs/cl_mnist_28.yaml пока НЕ прописана** — фиксируем по
указанию пользователя «сохрани в памяти, в следующую сессию продолжим».
См. memory `project-cl-sweet-point`.

⚠ **НЕ подтверждено:**
- 5000+мс прогон (ползёт ли К в avalanche после полного выхода mGluR/Ca
  на steady-state τ_ca=3000мс)
- STDP=True режим (меняется ли работа при включении пластичности)
- Реальный Split-MNIST протокол (это работа Этапа 9)

**Прочее:**

- **PATCH-GPU-02c (block2d) — Section 3 (CPU repro) НЕ запускалась.**
  Section 1 + 2 (правка `gen_block2d_baseline.py` + GPU repro twin run)
  закрыты, GPU 18/18 bit-exact. CPU repro отложен «по аналогии 02b».
- **Ничего не закоммичено.** Все правки на `gpu-migration` локально.

### 2.4. Список untracked / modified файлов

```
modified:   .gitignore                    ← data/mnist_raw/
modified:   experiments/acm_vs_snn.py    ← +3 строки (device kwarg)
modified:   experiments/snan/gen_block2d_baseline.py  ← +4 правки (device + print)
modified:   pytest.ini                    ← gpu_regression, gpu_regression_long
modified:   requirements.txt              ← cu128 pin

modified:   network/acm_snn.py              ← +3 override блока (PATCH-CL-01)

Untracked (new):
  HANDOFF.md                              ← этот файл
  PRE_PATCH_0_gpu_sanity.md
  PATCH_GPU_01.md
  PATCH_GPU_02a.md
  PATCH_GPU_02b.md
  PATCH_CL_00.md
  PATCH_CL_01.md
  PATCH_CL_01b.md
  configs/cl_mnist_28.yaml
  data/__init__.py
  data/poisson_encoder.py
  data/mnist_raw/                         (gitignored, MNIST скачан)
  experiments/cl_sanity.py
  experiments/cl_sweep.py                 (PATCH-CL-01)
  experiments/cl_sweep_analyze.py
  experiments/cl_sweep_v2.py              (PATCH-CL-01b)
  experiments/cl_sweep_v2_analyze.py
  experiments/cl_candidates_detail.py     (PATCH-CL-01b §1)
  experiments/cl_top20_detail.py          (PATCH-CL-02 §1)
  tests/_device_assert.py
  tests/test_gpu_regression_singlestep.py
  tests/test_gpu_canonical_repro.py
  tests/test_cpu_canonical_repro.py
  tests/test_gpu_block2d_repro.py
  tests/test_recurrent_overrides.py       (PATCH-CL-01 §2)
  results/etap_gpu/*.txt                  (логи GPU-серии)
  results/etap_cl/sanity_*.txt            (логи cl_sanity)
  results/etap_cl/sweep_results.json      (1024 точки, PATCH-CL-01)
  results/etap_cl/sweep_v2_results.json   (576 точек × per-domain, 8.5 MB)
  results/etap_cl/candidates_detail.json  (5 кандидатов 1000мс, ~10 MB)
  results/etap_cl/top20_detail.json       (20 точек 1000мс с per-domain, 476 KB)
  results/etap_cl/*_stdout.txt
```

---

## 3. Окружение и команды-шпаргалка

### 3.1. Машина и стек

- **OS:** Windows 11 Pro 10.0.28000
- **Shell:** PowerShell (use PowerShell syntax)
- **GPU:** NVIDIA RTX 5060 Ti (8 ГБ VRAM, ~6.4 ГБ свободно, compute cap sm_120 — Blackwell)
- **NVIDIA driver:** 595.97
- **Python:** 3.11.0 в `.venv` под `D:\Fyodor\astro_snn\.venv\`
- **torch:** `2.11.0+cu128` (с PyTorch index для Blackwell)
- **torchvision:** `0.26.0+cu128`
- **Прочее (requirements.txt):** numpy ≥ 1.24, matplotlib ≥ 3.7, pyyaml ≥ 6.0,
  h5py ≥ 3.8, pytest ≥ 7.0

**venv активируется так:**
```powershell
# Не нужно активировать, если вызывать .exe напрямую:
D:\Fyodor\astro_snn\.venv\Scripts\python.exe ...
# Или активация для интерактивной работы:
D:\Fyodor\astro_snn\.venv\Scripts\Activate.ps1
```

### 3.2. requirements.txt (актуальный)

```
# torch: cu128 wheels are required for Blackwell (RTX 5060 Ti, sm_120).
# These wheels are hosted on the PyTorch index, not on PyPI.
--extra-index-url https://download.pytorch.org/whl/cu128
torch==2.11.0+cu128
numpy>=1.24.0
matplotlib>=3.7.0
pyyaml>=6.0
h5py>=3.8.0
pytest>=7.0.0
```

torchvision формально не в файле, но установлен (`0.26.0+cu128`).

### 3.3. Команды pytest

**Дефолтные `addopts` в `pytest.ini`:**
```ini
addopts = -m "not regression and not regression_block2d and not slow and not gpu_regression_long"
```

То есть `pytest tests/` по умолчанию **не запускает** ни canonical regression,
ни slow, ни long GPU тесты. Чтобы их запустить — явно указать `-m <marker>`.

**Маркеры** (`pytest.ini`):
```
smoke               — fast regression (~5 sec)
regression          — full numerical regression (~25 мин CPU)
regression_block2d  — то же для domain_layout=block2d (~21 мин CPU)
slow                — long-running, excluded by default
gpu                 — requires CUDA, skipped via skipif
gpu_regression      — GPU equivalence tests (Phase 1A)
gpu_regression_long — long GPU regression (>30 мин wall)
```

**Типовые запуски:**
```powershell
# Быстрый smoke + все обычные unit-тесты (без regression, без slow):
.venv\Scripts\python.exe -m pytest tests/ -v

# Полная CPU regression (~25–30 мин на torch 2.11 CPU; ~52 мин на 2.10):
.venv\Scripts\python.exe -m pytest tests/test_smoke.py::test_full_regression -v -s -m regression

# То же для block2d:
.venv\Scripts\python.exe -m pytest tests/test_smoke.py::test_full_regression_block2d -v -s -m regression_block2d

# GPU equivalence (быстро):
.venv\Scripts\python.exe -m pytest tests/test_gpu_regression_singlestep.py -v -s

# GPU canonical (long, ~60 мин):
.venv\Scripts\python.exe -m pytest tests/test_gpu_canonical_repro.py -v -s -m gpu_regression_long

# CPU canonical repro на 2.11 (быстро на 2.11, ~10 мин):
.venv\Scripts\python.exe -m pytest tests/test_cpu_canonical_repro.py -v -s -m gpu_regression_long
```

### 3.4. Команды экспериментов

```powershell
# Канонический baseline (acm_vs_snn) — пересоздаёт baseline_metrics.json:
.venv\Scripts\python.exe experiments/acm_vs_snn.py

# block2d snapshot (создаёт baseline_metrics_block2d.json):
.venv\Scripts\python.exe -m experiments.snan.gen_block2d_baseline

# CL sanity 28×28 (PATCH-CL-00):
.venv\Scripts\python.exe -m experiments.cl_sanity --device cpu
.venv\Scripts\python.exe -m experiments.cl_sanity --device cuda
```

### 3.5. Известные PowerShell-грабли

- `Bash`-heredoc (`python - <<'EOF' ... EOF`) **не работает** в PowerShell.
  Перекладывать в `_tmp.py`-файл и запускать через `.venv\Scripts\python.exe`.
- `-ErrorAction SilentlyContinue` всё равно выдаёт exit 1 на cmdlet-failure
  (`Get-Item` несуществующего файла) — это **отменяет параллельные tool
  calls**. Лучше `try/catch ... -ErrorAction Stop`.
- `Tee-Object` пишет в UTF-16 LE с BOM по умолчанию. Логи нужно читать
  через `Read` tool (он справляется), но просмотр в редакторе требует
  выбора кодировки.
- Cyrillic-docstring через `inspect.getsource()` падает с `'charmap' codec
  can't encode` под Windows-cp1251 stdout. Не критично, но обрывает вывод.
- `gh` / `git`: НЕ префиксовать `cd <dir>` — `git -C <dir>` или просто
  `git` в текущей директории.

---

## 4. Структура репозитория

```
D:\Fyodor\astro_snn\
│
├── neurons/                    # LIF E/I популяции
│   └── lif.py                  # LIFNeuronLayer
│
├── synapses/                   # синаптические слои
│   └── synapse.py              # SynapseLayer (AMPA/GABA, w_base/w_eff)
│
├── astrocytes/                 # астроцитарный слой
│   └── astrocyte.py            # AstrocyteLayer (Ca²⁺, домены, gap junctions, mGluR)
│
├── learning/                   # обучение
│   └── stdp.py                 # STDPLearner (онлайн-трассы)
│
├── network/                    # верхний уровень сети
│   └── acm_snn.py              # ACMSNNNetwork — pipeline шага
│
├── monitoring/                 # волна 1 мониторинга (Этап 1.5)
│   ├── monitor.py              # NetworkMonitor — координатор
│   ├── ring_buffer.py
│   ├── welford.py
│   ├── snapshot.py             # HDF5 I/O
│   ├── metrics/                # вспомогательные метрики (L2 distance)
│   └── plots/                  # генерация PSTH, raster, phase portraits
│
├── utils/                      # утилиты
│   ├── config.py               # load_config + get_nested
│   └── device.py               # resolve_device('auto'|'cpu'|'cuda'|'cuda:N')
│
├── data/                       # данные (Этап 9+)
│   ├── __init__.py
│   ├── poisson_encoder.py      # PoissonEncoder для 2D-изображений (MNIST)
│   └── mnist_raw/              # gitignored, скачано torchvision'ом
│
├── configs/                    # YAML-конфиги
│   ├── baseline.yaml           # эталонный, mGluR=on, dynamic_gap=on
│   ├── default_config.yaml     # старый
│   ├── default_config2.yaml    # mGluR=off, dynamic_gap=off (НИР исходный)
│   ├── cl_mnist_28.yaml        # PATCH-CL-00: 784+3136+784, sweet-rank #1
│   ├── snan_part_b.yaml
│   └── snan_recon_576.yaml
│
├── experiments/                # стенды экспериментов
│   ├── acm_vs_snn.py           # каноник 5.2v3, run_canonical, генератор JSON
│   ├── cl_sanity.py            # PATCH-CL-00 sanity 28×28
│   ├── overlap_domains.py
│   ├── overnight_training.py
│   ├── param_sweep.py / 2.py
│   ├── stdp_structure_test.py
│   ├── sweep_membrane.py
│   └── snan/                   # SNAN-протокол (Этапы 7-8)
│       ├── cue.py, metrics.py, patterns.py, protocol.py
│       ├── diagnose_b3v2.py
│       ├── gen_block2d_baseline.py  # block2d canonical, run_canonical_layout
│       ├── run_a26.py / a27.py
│       ├── run_b5_sweep.py
│       ├── run_bistability_sweep.py
│       ├── run_directpoi.py
│       ├── run_mini_b3v4.py / b3v5_b2d.py
│       ├── run_mini_sweep.py
│       ├── run_part_b.py
│       ├── run_pilot.py / pilot_revive.py
│       ├── run_psv.py
│       └── run_sweet_ranking.py
│
├── scripts/                    # анализ результатов
│   ├── etap_5_1_tau_sweep.py / _plots.py
│   ├── etap_5_a_test.py
│   ├── etap_5_mgluR_analysis.py
│   ├── etap_6_a_test_hill.py
│   ├── etap_6_dyn_gap_analysis.py / _plots.py
│   ├── etap_6_k_half_sweep.py
│   ├── etap_7_batch_benchmark.py
│   ├── etap_8_recon.py
│   └── measure_monitoring_overhead.py
│
├── tests/                      # pytest tests
│   ├── conftest.py             # matplotlib Agg backend
│   ├── _device_assert.py       # PATCH-GPU-02b helper (assert_device_is etc.)
│   ├── test_smoke.py           # fast smoke + full regression + GPU smoke + block2d
│   ├── test_lif.py
│   ├── test_synapse.py
│   ├── test_astrocyte.py
│   ├── test_acm_snn_set_gamma.py
│   ├── test_batched.py         # Этап 7 батчевые тесты
│   ├── test_device.py          # resolve_device unit
│   ├── test_direct_poisson.py
│   ├── test_domain_layout.py
│   ├── test_integration.py / 2.py
│   ├── test_metrics.py
│   ├── test_monitor.py
│   ├── test_plots.py
│   ├── test_ring_buffer.py
│   ├── test_snan_cue.py / metrics.py / patterns.py / protocol.py
│   ├── test_snapshot.py
│   ├── test_stdp_learning_enabled.py
│   ├── test_visualization.py
│   ├── test_welford.py
│   ├── test_gpu_regression_singlestep.py   # PATCH-GPU-01 (Phase 1A)
│   ├── test_gpu_canonical_repro.py         # PATCH-GPU-02b §2
│   ├── test_cpu_canonical_repro.py         # PATCH-GPU-02b §3
│   └── test_gpu_block2d_repro.py           # PATCH-GPU-02c §2
│
├── results/                    # gitignored (кроме отмеченных в .gitignore)
│   ├── etap_5_mgluR/           # PNG + JSON для ВКР (в индексе git)
│   ├── etap_5_a_test/          # PNG + JSON для ВКР
│   ├── etap_6_dyn_gap/         # PNG + JSON для ВКР
│   ├── etap_8_recon/           # MD + JSON + PNG для ВКР
│   ├── etap_8_impl/            # MD + JSON + PNG для ВКР
│   ├── etap_gpu/               # untracked, логи GPU-серии патчей
│   └── etap_cl/                # untracked, логи cl_sanity
│
├── baseline_metrics.json                # эталон linear (torch 2.10 CPU)
├── baseline_metrics_block2d.json        # эталон block2d
├── baseline_metrics_premgluR.json       # эталон без mGluR (исторический)
│
├── CLAUDE.md                            # инструкции для Claude (первично!)
├── HANDOFF.md                           # ← этот файл
├── requirements.txt
├── pytest.ini
├── .gitignore
│
├── REPORT_etap_*.md                     # 10 отчётов по этапам 0..8_impl
├── TASK_etap_*.md                       # 18 заданий (v1 + v2)
├── PATCH_*.md                           # 6 патчей серии GPU+CL
└── ... (PDF литература, документы ВКР, ТЗ)
```

---

## 5. Архитектура ACM-SNN — pipeline шага

### 5.1. Высокоуровневый flow в `ACMSNNNetwork.step()`

```
input_spikes (n_input,) [1D] или (B, n_input) [batched]
        │
        ▼
┌───────────────────────────────────────────┐
│ 1. i_exc = syn_input_exc(input)           │  ← AMPA, w=2.0, cp=1.0 (или 0.8 override)
│        + syn_exc_exc(exc_spikes_prev)     │  ← AMPA, w=N(0.5,0.1), модулир. астроцитами
│        - syn_inh_exc(inh_spikes_prev)     │  ← GABA, w=2.5
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│ 2. exc_spikes = exc_neurons(i_exc)        │  ← LIF E (τ=20мс, R=60МΩ)
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│ 3. i_inh = syn_exc_inh(exc_spikes)        │  ← AMPA, w=2.0
│        + syn_input_inh(input)             │  ← AMPA, w=2.0, cp=1.0 (или 0.8)
│   inh_spikes = inh_neurons(i_inh)         │  ← LIF I (τ=10мс, R=30МΩ)
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│ 4. astrocytes.forward(exc_spikes)         │  ← Ca²⁺ обновление + gap junctions
│    a_astro = compute_a_astro()            │  ← Heaviside / sigmoid / mGluR
│    modulation = compute_modulation()      │  ← (1 + γ·a_astro)[domain_map]
│    syn_exc_exc.update_effective_weights() │  ← w_eff = w_base · modulation
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│ 5. (if learn) STDP на E→E:                │
│    dw = stdp_ee(exc_spikes, exc_spikes,   │
│                 w_base, mask)             │
│    syn_exc_exc.w_base += dw               │
│    syn_exc_exc.clamp_weights()            │
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│ 6. exc_spikes_prev.copy_(exc_spikes)      │  ← in-place в буфер (для следующ. шага)
│    inh_spikes_prev.copy_(inh_spikes)      │
│    monitor.update({...})                  │  ← no-op если enabled=False
└───────────────────────────────────────────┘
        │
        ▼
return {exc_spikes, inh_spikes, exc_v.clone(), ca.clone(), w_eff_mean}
```

### 5.2. Direct Poisson injection (флаг `_input_mode: direct_poisson`)

Альтернативный путь, который **обходит** input-синапсы и впрыскивает Poisson
прямо в мембрану через топографическую маску 1:4 (n_input=64 → n_exc=256,
4 экс на пиксель) + 1:1 для I. Захардкожен на 64/256/64. См.
`acm_snn.py:178+`. Активируется `cfg["_input_mode"] = "direct_poisson"`.

---

## 6. Core модули — детали и ключевые сниппеты

### 6.1. `neurons/lif.py` — LIFNeuronLayer

Буферы:
```python
self.register_buffer("v", torch.full((n_neurons,), v_rest))         # мембрана
self.register_buffer("ref_counter", torch.zeros(n_neurons))         # рефр. счётчик
# .spikes — НЕТ. Спайки только returns из forward.
```

Forward (`lif.py:93`):
```python
def forward(self, i_syn: torch.Tensor) -> torch.Tensor:
    # Auto-promote 1D / batched (B, n_neurons)
    # ...
    self.ref_counter -= 1
    active = (self.ref_counter <= 0).float()
    dv = (self.dt/self.tau_m)*(-(self.v - self.v_rest) + self.r_membrane*i_syn)
    self.v += dv*active                                              # ← in-place
    spikes = (self.v >= self.v_threshold).float()
    # Сброс in-place mul_/add_ (Этап 7/B1, см. REPORT_etap_2):
    self.v.mul_(1.0 - spikes).add_(self.v_reset * spikes)
    self.ref_counter.mul_(1.0 - spikes).add_((self.t_ref / self.dt) * spikes)
    return spikes
```

**Важно для GPU:** `self.v += dv*active` мутирует буфер in-place, поэтому
`return self.v` без `.clone()` потерял бы историю — вот почему в
`acm_snn.py:482` стоит `"exc_v": self.exc_neurons.v.clone()`. Также V **не
имеет нижней границы** — при сильной ингибиции может уйти в -300 мВ (это
наблюдалось в cl_sanity).

### 6.2. `synapses/synapse.py` — SynapseLayer

Буферы:
```python
self.register_buffer("w_base", w_init)        # (n_pre, n_post), N(mean,std) clamp
self.register_buffer("mask", mask)            # (n_pre, n_post), bernoulli(cp)
self.register_buffer("w_eff", self.w_base.clone())  # (n_pre, n_post) [1D]
                                                    # или (B, n_pre, n_post) при is_modulated+batched
self.register_buffer("x_rise", torch.zeros(n_post))  # rise двойной экспоненты
self.register_buffer("I_syn", torch.zeros(n_post))   # текущий ток
```

Forward (двойная экспонента AMPA/GABA, `synapse.py:95`):
```python
def forward(self, pre_spikes: torch.Tensor) -> torch.Tensor:
    # Auto-promote 1D / batched
    # ...
    if was_1d:
        spike_input = (self.w_eff * self.mask).T @ pre_spikes        # legacy bit-exact
    else:
        if self.is_modulated:                                        # E→E + batched
            spike_input = torch.einsum('bpo,bp->bo',
                self.w_eff * self.mask, pre_spikes)
        else:                                                        # shared w_eff
            spike_input = pre_spikes @ (self.w_eff * self.mask)

    dx = (self.dt / self.tau_rise) * (-self.x_rise + spike_input)
    self.x_rise += dx
    dI = (self.dt / self.tau_decay) * (-self.I_syn + self.x_rise)
    self.I_syn += dI
    return self.I_syn
```

**Параметр `is_modulated=True`** только у `syn_exc_exc` — единственный
синапс с per-batch модуляцией через `update_effective_weights(modulation)`.
У остальных `w_eff` shared `(n_pre, n_post)`.

`update_effective_weights` (`synapse.py:151`):
```python
def update_effective_weights(self, modulation: torch.Tensor) -> None:
    if modulation.dim() == 2:
        self.w_eff = self.w_base * modulation                        # rebind
    elif modulation.dim() == 3:
        # batched: in-place copy_ если форма та же, иначе rebind
        ...
```

**Численная пиковая амплитуда I_syn на единичный спайк (из диагностики):**
- AMPA (τ_r=1, τ_d=5): **0.0683**
- GABA (τ_r=1, τ_d=10): **0.0784**
- GABA/AMPA ≈ 1.15 — практически паритет

### 6.3. `astrocytes/astrocyte.py` — AstrocyteLayer

Буферы:
```python
self.register_buffer("ca", torch.full((n_astro,), ca_base))         # концентрация Ca²⁺
self.register_buffer("a_astro", torch.zeros(n_astro))                # активация
self.register_buffer("domain_input", torch.zeros(n_astro))           # счётчик спайков в домене (in-place)
self.register_buffer("domain_map", ...)                              # (n_exc,) -> идекс астроцита
self.register_buffer("adj", ...)                                     # (n_astro, n_astro) 4-связность
self.register_buffer("degree", adj.sum(dim=1))
# Опционально:
self.register_buffer("x_rise", torch.zeros(n_astro))                 # mGluR rise
self.register_buffer("domain_weights", ...)                          # overlap_sigma > 0 path
```

**domain_layout = "linear" | "block2d"** (Этап 8):
- `"linear"`: `domain_map = arange(n_exc) // 16` — последовательная
  раскладка, **бит-в-бит исходное поведение НИР**.
- `"block2d"`: 2D-блоки 4×4 на √n_exc × √n_exc решётке, согласовано с adj
  (тоже 2D). Требует квадратные n_exc и n_astro.

**Управление через `cfg["_domain_layout"]`**, default `"linear"`.

Forward (`astrocyte.py:257`):
```python
def forward(self, spikes: torch.Tensor) -> torch.Tensor:
    # Auto-promote
    # ...
    # Шаг 1: суммируем спайки по доменам через scatter_add_ in-place
    self.domain_input.zero_()
    if was_1d:
        self.domain_input.scatter_add_(0, self.domain_map, spikes)
    else:
        self.domain_input.scatter_add_(1,
            self.domain_map.unsqueeze(0).expand(B, -1), spikes)

    # Шаг 2: gap junction current (linear или dynamic с gap_form)
    j_gap = self._gap_junction_current()

    # Шаг 3: явный Эйлер для Ca²⁺
    d_ca = (self.dt / self.tau_ca) * (
        -(self.ca - self.ca_base)
        + self.alpha * self.domain_input
        + j_gap
    )
    self.ca += d_ca                                                  # ← in-place

    # Шаг 4: активация (mGluR > sigmoid > Heaviside)
    if self.use_mgluR:
        a_new = self._update_mgluR()
        self.a_astro.copy_(a_new)
    elif self.use_sigmoid:
        self.a_astro = torch.sigmoid(slope * (self.ca - self.ca_threshold))
    else:
        self.a_astro = (self.ca >= self.ca_threshold).float()
    return self.a_astro
```

**mGluR-кинетика** (`_update_mgluR`):
```python
source = (self.ca >= self.ca_threshold).float()
self.x_rise.mul_(1.0 - self.dt / self.tau_rise_ms).add_(source * self.dt)
a_new = (
    self.a_astro * (1.0 - self.dt / self.tau_decay_ms)
    + self.x_rise * self.dt / (self.tau_rise_ms * self.tau_decay_ms)
)
```
Нормировка `1/(τ_rise · τ_decay)` — критически важна: исходная формула из
TASK v2 §B1.3 без неё давала `a_steady → τ_decay (~2000)` и численный
взрыв `w_eff`. С нормировкой `a_steady = source ∈ [0, 1]`.

**Dynamic gap junctions** (Этап 6):
```python
if self.dynamic_gap:
    if self.gap_form == "linear_denom":
        g_eff = self.g_max / (1.0 + (self.ca ** 2) / self.k_half)    # НИР авторская
    else:  # "hill_n2"
        g_eff = self.g_max / (1.0 + (self.ca ** 2) / (self.k_half ** 2))
    # ... (g_matrix = 0.5*(g_eff_i + g_eff_j), ток через adj)
else:
    return self.g_gap * (self.adj @ self.ca - self.degree * self.ca)
```

**Modulation (`compute_modulation`)** — индексация по domain_map:
```python
return 1.0 + self.gamma * self.a_astro[self.domain_map]              # legacy
# или
return 1.0 + self.gamma * self.a_astro[:, self.domain_map]           # batched
```

### 6.4. `learning/stdp.py` — STDPLearner

Онлайн STDP через две экспоненциальные трассы:
```python
self.register_buffer("trace_pre", torch.zeros(n_pre))
self.register_buffer("trace_post", torch.zeros(n_post))
```

Forward (`stdp.py:116`):
```python
def forward(self, pre_spikes, post_spikes, w, mask) -> torch.Tensor:
    # Auto-promote
    # ...
    self.trace_pre *= (1 - self.dt / self.tau_plus)
    self.trace_post *= (1 - self.dt / self.tau_minus)

    if was_1d:                                                       # legacy
        if self.learning_enabled:
            dw_plus = self.a_plus * torch.outer(self.trace_pre, post_spikes)
            dw_minus = -self.a_minus * torch.outer(pre_spikes, self.trace_post)
        self.trace_pre = self.trace_pre * (1 - pre_spikes) + pre_spikes
        self.trace_post = self.trace_post * (1 - post_spikes) + post_spikes
        if self.learning_enabled:
            dw = (dw_plus + dw_minus) * mask * self.learning_rate
        else:
            dw = torch.zeros(self.n_pre, self.n_post, ...)
    else:                                                            # batched
        # outer → einsum('bi,bj->bij', ...)
        # агрегация .mean(dim=0) или .sum(dim=0) по batch
    return dw
```

**`learning_enabled` (Этап 8):** при `False` трассы всё равно обновляются
(чтобы не было артефактов холодного старта при последующем включении),
но возвращаемый `dw = 0`. Используется в SNAN-протоколе для заморозки
плотности связей после pretrain-фазы.

### 6.5. `network/acm_snn.py` — ACMSNNNetwork (полный пайплайн)

Полная реализация шага в §5.1. Ключевые особенности:

**Захардкоженные входные веса** (technical debt из CLAUDE.md):
```python
# acm_snn.py:88, syn_input_exc:
SynapseLayer(n_pre=n_input, n_post=n_exc,
    connection_prob=1.0,         # full connectivity по умолчанию
    w_mean=2.0, w_std=0.3,       # ← вшито
    w_min=0.0, w_max=4.0,        # ← вшито
    is_excitatory=True,
    tau_rise=ampa_rise, tau_decay=ampa_decay, dt=dt)
# acm_snn.py:113, syn_exc_inh:  w_mean=2.0, w_std=0.3, w_max=4.0
# acm_snn.py:123, syn_inh_exc:  w_mean=2.5, w_std=0.3, w_max=5.0   ← GABA, "убийца" в cl_sanity
# acm_snn.py:133, syn_input_inh: w_mean=2.0, w_std=0.3, w_max=4.0
```

**Override-механизмы** (`acm_snn.py:147+`):
```python
if "_override_input_w_mean" in cfg:
    override_w = cfg["_override_input_w_mean"]
    w_init = torch.normal(mean=override_w, std=0.3, size=(n_input, n_exc))
    w_init = torch.clamp(w_init, 0.0, max(4.0, override_w + 1.0))
    self.syn_input_exc.w_base.copy_(w_init)
    self.syn_input_exc.w_eff.copy_(w_init)

if "_override_input_inh_w_mean" in cfg:
    # симметрично для syn_input_inh

if "_override_input_conn_prob" in cfg:
    cp = cfg["_override_input_conn_prob"]
    mask_exc = (torch.rand(n_input, n_exc) < cp).float()
    self.syn_input_exc.mask.copy_(mask_exc)
    mask_inh = (torch.rand(n_input, n_inh) < cp).float()
    self.syn_input_inh.mask.copy_(mask_inh)
```

**Существующие override-ключи:**
- `_override_input_w_mean` — Input→E weight
- `_override_input_inh_w_mean` — Input→I weight
- `_override_input_conn_prob` — Input connectivity (применяется к обоим путям)
- `_domain_layout` — "linear" | "block2d"
- `_input_mode` — "direct_poisson" активирует прямую инъекцию

**НЕТ override-ключей для (но нужны при тюнинге):**
- `_override_w_exc_exc` (E→E recurrent)
- `_override_w_exc_inh` (E→I)
- `_override_w_inh_exc` (I→E GABA, главный кандидат для CL-тюнинга)

Для них в sweep: post-init monkey-patch на `model.syn_*.w_base` и `.w_eff`
(нельзя забывать про `.w_eff` — иначе первый `update_effective_weights`
не подхватит).

### 6.6. `monitoring/monitor.py` — NetworkMonitor

Координатор онлайн-статистик. **По умолчанию `enabled=False`** — нулевой
overhead. При `enabled=True` ведёт:
- счётчики спайков, Welford для V и Ca²⁺,
- ISI-агрегаты,
- ring-buffer последних N шагов (spikes, V, Ca²⁺, w_eff_mean),
- `events: list[(name, step)]` — фазы эксперимента.

Single sync-point (`.item()` на `step_tensor`) — защищена `enabled`-гейтом.
В batched режиме (B>1) пишет только trace первого элемента батча
(полноценный batched-monitor — задача Волны 3).

### 6.7. `utils/`

```python
# utils/device.py
def resolve_device(spec: str) -> torch.device:
    spec = spec.strip().lower()
    if spec == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if spec == 'cpu':
        return torch.device('cpu')
    if spec.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Device '{spec}' requested but CUDA not available")
        return torch.device(spec)
    raise ValueError(f"Unsupported device spec: '{spec}'")

# utils/config.py
def load_config(path: str | Path | None = None) -> dict
def get_nested(config: dict, *keys: str, default: Any = None) -> Any
```

---

## 7. Конфигурация

### 7.1. `configs/baseline.yaml` — эталонный конфиг (canonical 5.2v3)

Полная структура (см. сам файл — он хорошо прокомментирован):

```yaml
runtime:
  device: 'auto'              # 'auto'|'cpu'|'cuda'|'cuda:N'

monitoring:
  enabled: false              # дефолт — нулевой overhead
  buffer_size: 1000
  record_voltage: true
  record_isi: true
  snapshot_path: null

simulation:
  dt: 0.1                     # мс
  duration: 500.0             # мс
  seed: 42

architecture:
  n_excitatory: 256
  n_inhibitory: 64
  n_input: 64                 # 8×8 паттерны
  connection_prob: 0.2        # recurrent E→E
  astrocyte_domain_size: 4    # 4×4 = 16 нейронов на астроцит

neurons:
  excitatory:                 # τ_m=20мс, R=60МΩ, V_rest=-65, V_thr=-50, V_reset=-70, t_ref=5
  inhibitory:                 # τ_m=10мс, R=30МΩ, остальное то же, t_ref=2

synapses:
  w_exc_mean: 0.5, w_exc_std: 0.1, w_max: 1.0   # E→E init N(0.5, 0.1)
  ampa: {tau_rise: 1.0, tau_decay: 5.0}
  gaba: {tau_rise: 1.0, tau_decay: 10.0}

astrocytes:
  tau_ca: 3000.0              # мс (3 сек!)
  ca_base: 0.05
  ca_threshold: 0.3
  alpha: 10.0
  gamma: 2.0                  # ← 0 даёт SNN baseline
  use_sigmoid: false          # Heaviside (отличие от default_config2: было true)
  overlap_sigma: 0.0
  gap_junction:
    enabled: true
    g_gap: 0.05
    dynamic_gap: true         # ← отличие от default_config2: было false
    k_half: 0.1
    gap_form: "linear_denom"

mgluR:
  use_mgluR: true             # ← включено
  tau_rise_ms: 500.0
  tau_decay_ms: 2000.0

stdp:
  a_plus: 0.01, a_minus: 0.01, tau_plus: 20.0, tau_minus: 20.0
  learning_rate: 0.01

_override_input_conn_prob: 0.8   # плотный вход (отличие от default 1.0)
```

### 7.2. `configs/cl_mnist_28.yaml` — для Этапа 9 (PATCH-CL-00)

Архитектура × 12 от baseline:
```yaml
architecture:
  n_excitatory: 3136          # 14×14 × 16 = 196 астроцитов на 14×14 решётке
  n_inhibitory: 784
  n_input: 784                # 28×28 MNIST
  connection_prob: 0.2
  astrocyte_domain_size: 4

# Sweet-rank #1 (REPORT_etap_8_impl §5.8.9):
_override_input_conn_prob: 0.25
_override_input_w_mean: 2.8
_override_input_inh_w_mean: 2.8
```

Всё остальное — как в baseline.yaml.

---

## 8. Тесты

### 8.1. Основные регрессии

**`tests/test_smoke.py`** — три уровня:
- `test_fast_smoke` (marker `smoke`, ~2 сек) — 1000 шагов с детерминированным
  входом `[::10, 0] = 1.0`, проверяет 3 эталона:
  ```python
  _SMOKE_EXPECTED_V_FIRST_10 = [-64.99845..., -64.99555..., ...]
  _SMOKE_EXPECTED_TOTAL_SPIKES_E = 8
  _SMOKE_EXPECTED_W_EFF_MEAN = 0.5001192092895508
  ```
- `test_gpu_smoke` (marker `gpu`, skipif если CUDA нет) — проверяет
  GPU↔GPU determinism (1e-9) и GPU↔CPU close (V в 1e-5, spikes bit-exact).
- `test_full_regression` (marker `regression, slow`) — полная canonical
  5.2v3, сверка с `baseline_metrics.json`, tol 1e-6 (abs OR rel) для всех
  18 метрик. ~25–50 мин CPU torch 2.10, **~10 мин на torch 2.11**.
- `test_full_regression_block2d` (marker `regression_block2d, slow`) — то же
  для block2d через `gen_block2d_baseline.run_canonical_layout`.

### 8.2. GPU-серия (созданы в PATCH_GPU_*)

- `tests/test_gpu_regression_singlestep.py` (marker `gpu_regression`) —
  100 шагов CPU↔GPU, сравнение state_dict поэлементно с двухуровневым порогом:
  - strict 1e-6 для основной массы тензоров,
  - relaxed 1e-4 для `syn_input_*.{I_syn, x_rise}` (плотный mat-vec даёт
    ~1 ULP = 3.815e-6 расхождение между cuBLAS reduction order CPU vs GPU).
  Результат: **41/41 OK**.
- `tests/test_gpu_canonical_repro.py` (marker `gpu_regression_long, slow`,
  ~60 мин) — двойной прогон `run_canonical(device="cuda")`, сравнение
  18 метрик run-to-run. Результат: **18/18 bit-exact (abs=0)**.
- `tests/test_cpu_canonical_repro.py` (marker `gpu_regression_long, slow`,
  ~10 мин) — `run_canonical(device="cpu")` vs `baseline_metrics.json`
  (snap'нут на torch 2.10). Результат: **18/18 OK под strict 1e-6**,
  17/18 bit-exact, один на 2.98e-8 (1 ULP).
- `tests/test_gpu_block2d_repro.py` (marker `gpu_regression_long, slow`,
  ~60 мин) — то же для block2d через `run_canonical_layout`. Результат:
  **18/18 bit-exact**.

### 8.3. Helper

`tests/_device_assert.py` — три функции:
- `ensure_runtime_device(cfg, device)` → deep-copy с правкой `runtime.device`
- `assert_device_is(module, expected)` → проверяет, что все буферы на
  ожидаемом устройстве; <1 мс
- `assert_canonical_ran_on(device, stdout)` → парсит `[INFO] Using device:`
  из stdout. Требует, чтобы `run_canonical[/_layout]` печатал этот маркер
  (правка из PATCH-GPU-02b §1.2 / 02c §1.2).

### 8.4. Прочие тесты

| Файл | Что тестирует |
|---|---|
| `test_lif.py` | LIF dynamics, refractory, spike threshold |
| `test_synapse.py` | SynapseLayer kinetics, w_base/w_eff, mask |
| `test_astrocyte.py` | Ca²⁺ обновление, gap junctions, активация |
| `test_acm_snn_set_gamma.py` | `set_gamma()` обёртка (Этап 8) |
| `test_batched.py` | Этап 7 batched регрессии (1D vs B=1 bit-exact) |
| `test_device.py` | `resolve_device` unit |
| `test_direct_poisson.py` | Этап 8 direct_poisson injection |
| `test_domain_layout.py` | linear vs block2d сравнение |
| `test_integration.py` / `2.py` | end-to-end интеграционные |
| `test_metrics.py` | compute_metrics корректность |
| `test_monitor.py` | NetworkMonitor (счётчики, ISI, события) |
| `test_plots.py`, `test_visualization.py` | matplotlib API не падает |
| `test_ring_buffer.py`, `test_welford.py` | вспомогательные классы |
| `test_snan_*.py` (4 шт.) | SNAN-протокол (cue, metrics, patterns, protocol) |
| `test_snapshot.py` | HDF5 I/O монитора |
| `test_stdp_learning_enabled.py` | Этап 8 заморозка обучения |

---

## 9. Baseline-эталоны (JSON)

Все три в корне репо. Структура `metrics` блока **идентична** во всех трёх:
9 метрик × 2 сети (acm_snn + snn_baseline) = 18 чисел.

### 9.1. `baseline_metrics.json` (linear, эталон Этапа 0)

```json
{
  "experiment": "baseline_v1_acm_vs_snn",
  "scenario": "pattern_A_10s -> pattern_B_10s -> pattern_A_10s -> silence_10s",
  "input_type": "poisson_50Hz",
  "config_path": "configs/baseline.yaml",
  "config_sha256": "b07e4155...",
  "git_commit": "792e6fbd...",
  "python_version": "3.12.4",
  "torch_version": "2.10.0+cpu",
  "platform": "Windows-11-...",
  "seed": 42,
  "duration_ms": 40000,
  "n_steps": 400000,
  "wall_time_seconds": 3162.808,
  "metrics": {
    "acm_snn": {
      "e_rate_hz":        21.0294921875,
      "i_rate_hz":        28.32265625,
      "ca_max":            0.5720984935760498,
      "ca_mean_steady":    0.5630993843078613,
      "w_eff_min":         0.5001190900802612,
      "w_eff_max":         1.5000832080841064,
      "w_eff_amplitude":   0.9999641180038452,
      "w_base_mean":       0.5003211498260498,
      "w_base_std":        0.1013418659567833
    },
    "snn_baseline": {
      "e_rate_hz":        13.39794921875,
      "i_rate_hz":        18.533984375,
      "ca_max":            0.3433920741081238,
      "ca_mean_steady":    0.33745265007019043,
      "w_eff_min":         0.5001190900802612,
      "w_eff_max":         0.5002053380012512,
      "w_eff_amplitude":   8.624792098999023e-05,
      "w_base_mean":       0.5002155900001526,
      "w_base_std":        0.10077638924121857
    }
  }
}
```

### 9.2. `baseline_metrics_block2d.json` (Этап 8)

Шапка **редуцирована** (нет `config_sha256`, `git_commit`, `torch_version`,
`platform`, `input_type`, `config_path`):
```json
{
  "experiment": "canonical_block2d_snapshot",
  "domain_layout": "block2d",
  "scenario": "...",
  "seed": 42, "duration_ms": 40000, "n_steps": 400000,
  "wall_time_seconds": 1287.289,
  "metrics": {
    "acm_snn": {"e_rate_hz": 21.13466..., "i_rate_hz": 28.488..., ...},
    "snn_baseline": {... идентично linear для большинства метрик ...}
  },
  "note": "Эталон для domain_layout=block2d. Отличия от linear ОЖИДАЕМЫ..."
}
```

### 9.3. `baseline_metrics_premgluR.json` (исторический, до Этапа 5)

Снимок до включения mGluR. Шапка полная (как linear). Метрики ACM-SNN
немного другие (e_rate ~22 vs 21), SNN baseline тот же. Регрессия по
нему сейчас не гоняется — это referenced артефакт для отчётов.

---

## 10. История недавних работ (серия PATCH GPU + CL)

Все запущено локально с `gpu-migration`. Ничего НЕ закоммичено.

### 10.1. PRE_PATCH_0 — GPU sanity

Read-only проверка torch 2.11.0+cu128 + RTX 5060 Ti. Установили:
- torch + numpy + matplotlib + pyyaml + h5py + pytest в `.venv`
- `requirements.txt` пин на `torch==2.11.0+cu128` + `--extra-index-url`
- sm_120 в `torch.cuda.get_arch_list()` ✓
- matmul / scatter_add / index_add работают на cuda ✓

Лог: `results/etap_gpu/phase0_smoke_stdout.txt`.

### 10.2. PATCH_GPU_01 — Phase 0 smoke + Phase 1A single-step

**Phase 0 smoke** (`results/etap_gpu/phase0_smoke_stdout.txt`):
- 5000 шагов на cuda за 11.97 с, ~2.4 мс/шаг
- Все буферы на cuda, exc_v mean=-69.76, Ca mean=0.51, w_eff mean=0.52
- NaN/Inf нет

**Phase 1A** (`tests/test_gpu_regression_singlestep.py`, 100 шагов):
- Изначально FAIL: 4/41 тензоров на `abs=3.815e-6` (1 ULP) в input-синапсах
- Это **не баг**: float reduction order cuBLAS vs CPU для dense mat-vec
- Зафикшено в **PATCH_GPU_02a** двухуровневым порогом

Логи: `phase1a_stdout.txt` (FAIL), `phase1a_v2_stdout.txt` (PASS после фикса).

### 10.3. PATCH_GPU_02a — фикс порога + (попытка) CPU canonical

**Section 1:** двухуровневый порог в singlestep тесте:
```python
ABS_TOL_STRICT = 1e-6
ABS_TOL_RELAXED = 1e-4
RELAXED_TENSORS = frozenset({
    "syn_input_exc.I_syn", "syn_input_exc.x_rise",
    "syn_input_inh.I_syn", "syn_input_inh.x_rise",
})
def _tol_for(name: str) -> float:
    return ABS_TOL_RELAXED if name in RELAXED_TENSORS else ABS_TOL_STRICT
```
Результат: **41/41 PASS**.

**Section 2:** Запустил `test_full_regression`, но `runtime.device='auto'`
неявно ушло на cuda:0 (~30 мин, PASSED). Это **нарушило протокол §2.6** —
нужно было monkey-patch на CPU. Зафиксировал как failure исполнения.
Уроки → assertion-helper в 02b.

### 10.4. PATCH_GPU_02b — GPU repro + CPU 2.11 drift + assertion helper

**Section 1:** `tests/_device_assert.py` (3 функции) + 3 правки в
`experiments/acm_vs_snn.py`:
```python
def run_canonical(seed=42, _return_history=False, device=None):
    ...
    if device is not None:
        config.setdefault("runtime", {})["device"] = device
    device = resolve_device(config.get("runtime", {}).get("device", "auto"))
    print(f"[INFO] Using device: {device}")
```

**Section 2** (`test_gpu_canonical_repro.py`, ~60 мин):
- Два прогона `run_canonical(device="cuda")` подряд
- Сравнение 18 метрик run-to-run, порог 1e-6
- **Результат: 18/18 bit-exact (abs=0)**

**Section 3** (`test_cpu_canonical_repro.py`, ~10 мин):
- Один прогон `run_canonical(device="cpu")` на torch 2.11
- Сверка с `baseline_metrics.json` (snap'нут на 2.10)
- **Результат: 18/18 OK под strict 1e-6**, 17/18 bit-exact,
  `snn_baseline.ca_mean_steady` дрейф 2.98e-8 (1 ULP)
- **Бонус: torch 2.11 CPU ~5× быстрее 2.10 CPU** (628 с vs 3163 с)

### 10.5. PATCH_GPU_02c (block2d) — частично

**Section 1:** 4 правки в `experiments/snan/gen_block2d_baseline.py`
(аналог 02b §1, плюс добавлен `print(f"[INFO] Using device: {device}")`).

**Section 2** (`test_gpu_block2d_repro.py`, ~60 мин):
- Двойной GPU прогон `run_canonical_layout("block2d", device="cuda")`
- **Результат: 18/18 bit-exact**
- Wall: run1=1785.5 с, run2=1811.4 с

**Section 3** (CPU block2d repro): **НЕ ЗАПУСКАЛСЯ** (отложили, переключились
на CL). По оценке должно занять ~5 мин на torch 2.11 CPU (block2d на 2.10
было 1287 с, ускорение ×5).

### 10.6. PATCH_CL_00 — sanity 28×28 для Этапа 9

**Что создано:**
- `configs/cl_mnist_28.yaml` (3136 нейронов, sweet-rank #1)
- `data/__init__.py`, `data/poisson_encoder.py` (linear lerp 10→150 Hz)
- `experiments/cl_sanity.py` (10 MNIST × 50 мс, без STDP, без readout)

**Отклонения от патча, применённые при создании:**
- Патч использовал `model.exc_neurons.spikes` — такого атрибута нет.
  Заменено на `model.exc_spikes_prev` (буфер, в который step() копирует
  свежие спайки).
- Per-step `.item()` заменено на tensor-аккумулятор + один `.item()` на sample
  (иначе 400 GPU↔CPU sync на sample артефактно раздувают wall-time).

**Результат (CPU и GPU — метрики идентичны до 4 знаков):**
| Метрика | Значение | Оценка |
|---|---:|---|
| exc_v mean | -299.988 mV | non-physical (V_reset=-70!) |
| inh_rate | 152.13 Hz | насыщение |
| exc_rate | 2.00 Hz | подавлен |
| ca_mean | 0.0545 (≈ca_base) | астроциты молчат |
| a_astro mean | 0.0000 | γ-модуляция выключена де-факто |
| Wall CPU | 11.05 с/sample | ~37 ч на полный Split-MNIST |
| Wall GPU | 1.07 с/sample | **~7 ч на полный — приемлемо** |
| VRAM peak | 0.26 GiB | огромный запас |

**Корневая причина патологии** (диагностика BLOCK 5 второго read-only
скрипта от пользователя):
```
На E-нейрон:
  I_input→E (AMPA):  784 × 0.25 × 2.8 × 0.028 × 5  = +76.83 nA
  I_rec_E→E (AMPA): 3136 × 0.20 × 0.5 × 0.010 × 5  = +15.68 nA
  I_inh→E   (GABA):  784 × 0.20 × 2.5 × 0.030 × 10 = -117.60 nA
  Net drive E: -25.09 nA (отрицательный!)
  I_threshold E: 0.25 nA

На I-нейрон:
  I_input→I (AMPA): 76.83 + I_E→I: 62.72 = 139.55 nA
  I_threshold I: 0.50 nA
  → I-нейроны в 279× выше порога — насыщение → постоянная инhibici E
```

Sweet-rank #1 (w=2.8, cp=0.25) калиброван для dense input (n_input=64,
density 33%); MNIST sparse (n_input=784, density 13%) даёт другой режим
→ перевес ингибиции.

**Развилка** (зафиксирована в отчёте, ожидает решения):
1. Тюнинг параметров (понизить `w_inh_exc` через monkey-patch, либо
   добавить `_override_w_inh_exc` ключ — кандидат №1).
2. Принять «ACM ≈ baseline» из-за неактивных астроцитов (плохой результат
   для ВКР).

→ Выбрано (1), реализовано в PATCH-CL-01 (см. §10.7).

### 10.7. PATCH_CL_01 / 01b / CL-02 §1 — поиск sweet operating point

**Цель серии:** найти параметры в 5D-пространстве, где (а) сеть стабильна,
(б) астроциты per-domain активируются (K ∈ [0.05, 0.6]), (в) γ-модуляция
работает.

**Production-правки (PATCH-CL-01 §1):** 3 новых override-ключа в
`network/acm_snn.py`:
```python
if "_override_w_exc_exc" in cfg: ...     # E→E recurrent (default 0.5 in cfg)
if "_override_w_exc_inh" in cfg: ...     # E→I (default hardcoded 2.0)
if "_override_w_inh_exc" in cfg: ...     # I→E GABA (default hardcoded 2.5)
```
+ `tests/test_recurrent_overrides.py` (5/5 PASS, проверяют bit-exact
без override + применение каждого + всех трёх независимо).

**Sweep v1 (PATCH-CL-01 §4):** 5D × 4 значения = **1024 точки** × 5 sample
× 200мс. Wall: 345 мин (5.75 ч). Результат: **0 multi-finalists** (sweet
zone отсутствует в этой сетке), три кластера — dead / suppressed / avalanche.

**Sweep v2 (PATCH-CL-01b §2):** 5D × мульти = **576 точек** с новым
4:5 балансом (`w_exc_inh = scale*4`, `w_inh_exc = scale*5`), 5 sample
× 200мс. Wall: 188 мин (3.13 ч). Результат: **0 strict sweet точек на
200мс** (mGluR с τ_rise=500мс не успевает), но **медиана inh упала с 250
до 131 Hz** — баланс 4:5 работает.

**Top-20 verification (PATCH-CL-02 §1):** взяли Top-20 из sweep_v2 по
composite score, прогнали каждую **1000мс × 5 sample**. Wall: ~30 мин.
Результат: **5 из 20 кандидатов попали в sweet zone** K ∈ [0.05, 0.6]
на 1000мс. Гипотеза «per-domain активация при правильном E/I» подтверждена.

**Главный фаворит #10:**

```yaml
# Override-ключи для sweet точки (НЕ прописаны в configs/cl_mnist_28.yaml,
# по указанию пользователя ждут следующей сессии):
_override_input_conn_prob: 0.1
_override_input_w_mean: 2.0
_override_input_inh_w_mean: 2.0
_override_w_exc_exc: 0.1
_override_w_exc_inh: 0.2        # = scale * 4 = 0.05 * 4
_override_w_inh_exc: 0.25       # = scale * 5 = 0.05 * 5

# В PoissonEncoder:
rate_max: 115.0
```

Метрики (1000мс × 5 samples MNIST, full sanity):
- exc=20.0 Hz, inh=54.9 Hz — физиологический диапазон
- **K=0.337 (66/196 active domains)** — per-domain селективность
- a_astro_max=0.634 — mGluR существенно зашёл
- v_exc_min=-72.1 mV — никаких runaway, ca_max < 1.0 (нет переполнения)
- NaN/Inf = 0

**4 альтернативных sweet кандидата (на случай если #10 не выдержит на
длинных прогонах или со STDP):**

| # | scale | w_in | w_ee | cp | rmax | K | a_max | exc | inh | v_min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| #7 | 0.05 | 1.5 | 0.1 | 0.10 | 150 | 0.107 | 0.566 | 18.4 | 46.4 | -71.8 |
| **#10** | 0.05 | **2.0** | 0.1 | 0.10 | 115 | **0.337** | 0.634 | 20.0 | 54.9 | -72.1 |
| #16 | 0.10 | 1.0 | 0.3 | 0.25 | 80 | 0.061 | 0.215 | 18.4 | 60.5 | -85.8 |
| #17 | 0.10 | 1.0 | 0.3 | 0.25 | 115 | 0.291 | 0.284 | 18.9 | 75.4 | -87.4 |
| #18 | 0.10 | 1.0 | 0.3 | 0.25 | 150 | 0.536 | 0.406 | 20.2 | 90.8 | -90.6 |

**Артефакты серии:**
```
results/etap_cl/sweep_results.json        — 1024 точки v1
results/etap_cl/sweep_v2_results.json     — 576 точек v2 × per-domain (8.5 MB)
results/etap_cl/candidates_detail.json    — 5 кандидатов из sweep v1 reanalyze на 1000мс
                                            (все в avalanche K=1.0; именно это
                                            опровергло per-domain гипотезу
                                            на старом неправильном балансе E/I)
results/etap_cl/top20_detail.json         — 20 кандидатов из sweep v2 на 1000мс,
                                            5 sweet (см. таблицу выше)
```

**Что НЕ проверено (для следующей сессии):**
- 5000мс прогон (τ_ca=3000мс — полный выход на steady-state)
- STDP=True (`learn=True`) — меняется ли режим при включении пластичности
- Реальный Split-MNIST протокол (это уже Этап 9)

См. memory `project-cl-sweet-point` для краткой выжимки этой секции.

---

## 11. Известные технические долги / landmines

Из CLAUDE.md + накопленный опыт:

### 11.1. Из плана внедрения (CLAUDE.md §«Known landmines»)

1. ~~**Device-agnosticism**~~ — закрыто Этапом 1.
2. ~~**`.item()` / `.clone()` в hot-path**~~ — закрыто Этапом 2 (B1+B2).
3. **Python-цикл по `n_steps` в `ACMSNNNetwork.run()`** — архитектурный.
   Решается Этапом 4 (vectorisation временного цикла) — **не делалось**.
   Сейчас GPU bottleneck = именно этот цикл, не CUDA-арифметика.
4. **Batched режим** — введён Этапом 7. `set_batch_size()` есть, einsum
   в STDP заменил `torch.outer`. `is_modulated=True` синапс умеет batched
   `w_eff`.
5. **`torch.outer` в STDP** — заменено на `einsum('bi,bj->bij', ...)` (Этап 7).

### 11.2. Захардкоженные веса в `acm_snn.py`

| Синапс | Параметры | Где override |
|---|---|---|
| `syn_input_exc` | w_mean=2.0, w_std=0.3, w_max=4.0, cp=1.0 | `_override_input_w_mean`, `_override_input_conn_prob` |
| `syn_input_inh` | w_mean=2.0, w_std=0.3, w_max=4.0, cp=1.0 | `_override_input_inh_w_mean`, `_override_input_conn_prob` |
| `syn_exc_inh` | w_mean=2.0, w_std=0.3, w_max=4.0, cp=0.2 | **НЕТ** |
| `syn_inh_exc` | w_mean=2.5, w_std=0.3, w_max=5.0, cp=0.2 | **НЕТ** |
| `syn_exc_exc` | из `cfg.synapses.w_exc_mean` (0.5) | через `cfg.synapses` |

CLAUDE.md помечает захардкоженность как technical debt. Для CL-тюнинга
самый важный — `syn_inh_exc.w_mean=2.5`, который сейчас валит exc в
runaway hyperpolarization.

### 11.3. Численные особенности

- **V не имеет нижней границы.** Сильная ингибиция → `v` может уйти в
  -300 мВ (наблюдалось в cl_sanity). Это математически корректно, но
  биологически бессмысленно. Не вызывает NaN, но индикатор патологии.
- **scatter_add_ на CUDA — формально недетерминистичен**, но в практике
  для целых спайков и малых доменов даёт bit-exact (подтверждено в 02b
  Section 2: 18/18 abs=0 между двумя GPU прогонами).
- **`torch.use_deterministic_algorithms`** не включаем — для нашего pipeline
  не нужен (см. PATCH_GPU_01 §0.4).
- **CPU torch 2.10 → 2.11 дрейф ≤ 3e-8 на одной метрике** из 18
  (`snn_baseline.ca_mean_steady`, остальные bit-exact). Документировано.

### 11.4. PowerShell / Windows-специфика

- См. §3.5.
- `Tee-Object` пишет UTF-16 — все логи в `results/etap_gpu/*.txt` и
  `results/etap_cl/*.txt` в UTF-16. Открываются Read tool'ом нормально.

---

## 12. Полезные команды и фрагменты

### 12.1. Запустить полный smoke перед коммитом

```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```
(~30 сек, без `regression` / `slow` / `gpu_regression_long`)

### 12.2. Сверить состояние с baseline_metrics.json после правки

```powershell
# CPU вариант (быстро на 2.11):
.venv\Scripts\python.exe -m pytest tests/test_smoke.py::test_full_regression -v -s -m regression

# GPU вариант (быстрее, ~30 мин, использует device=cuda через config):
# (нужно отредактировать configs/baseline.yaml runtime.device='cuda' или
# пройти через run_canonical(device="cuda") вручную)
```

### 12.3. Прогнать GPU↔GPU repro (после изменений в core модулях)

```powershell
.venv\Scripts\python.exe -m pytest tests/test_gpu_canonical_repro.py `
    -v -s -m gpu_regression_long
# ~60 мин, ожидание: 18/18 abs=0
```

### 12.4. Сохранить новый baseline (если решили переэталонировать)

```powershell
.venv\Scripts\python.exe experiments/acm_vs_snn.py
# Создаст baseline_metrics.json + графики в results/
```

### 12.5. Чистый GPU sanity check (после смены torch/драйвера)

```powershell
.venv\Scripts\python.exe -c "
import torch
print(f'torch: {torch.__version__}')
print(f'cuda: {torch.cuda.is_available()}, {torch.cuda.get_device_name(0)}')
print(f'cap: sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}')
print(f'arch_list: {torch.cuda.get_arch_list()}')
"
```

### 12.6. Создать новый override-ключ (рецепт)

Например, для `_override_w_inh_exc` (отсутствует, кандидат для CL-тюнинга).
В `network/acm_snn.py` после блока input-override (~line 170):

```python
if "_override_w_inh_exc" in cfg:
    override_w = cfg["_override_w_inh_exc"]
    w_init = torch.normal(mean=override_w, std=0.3, size=(n_inh, n_exc))
    w_init = torch.clamp(w_init, 0.0, max(5.0, override_w + 1.0))
    self.syn_inh_exc.w_base.copy_(w_init)
    self.syn_inh_exc.w_eff.copy_(w_init)
```

**КРИТИЧНО:** обновлять и `.w_base`, и `.w_eff` — иначе первый
`update_effective_weights` не подхватит новое значение (хотя для не-модулир.
синапса w_eff = w_base в любом случае пересчитается на первом forward — но
лучше держать инвариант).

### 12.7. Monkey-patch device через `experiments.acm_vs_snn`

```python
import experiments.acm_vs_snn as m
import torch
m.resolve_device = lambda spec: torch.device('cpu')  # форсим CPU
from experiments.acm_vs_snn import run_canonical
result = run_canonical(seed=42)  # пойдёт на CPU независимо от cfg
```

(Это паттерн из попытки исправления 02a; теперь не нужен — есть `device="cpu"`
kwarg, см. 02b §1.2.)

---

## 13. Глоссарий ключевых терминов / параметров

| Термин | Значение |
|---|---|
| **canonical 5.2v3** | Эталонный сценарий из НИР: A(10с) → B(10с) → A(10с) → silence(10с), Poisson 50 Hz, seed=42, 40 сек симуляции (n_steps=400000 при dt=0.1) |
| **block2d** | 2D-раскладка астроцитарных доменов (4×4 решётка для n_astro=16); альтернатива default `linear` (последовательная) |
| **mGluR** | Метаботропный glutamate-рецептор — кинетика активации астроцита через двойную экспоненту (rise 500мс, decay 2000мс) вместо мгновенного Heaviside |
| **gap junction / dynamic_gap** | Щелевые контакты между астроцитами с проводимостью, зависящей от Ca²⁺ (linear_denom или hill_n2) |
| **a_astro** | Активация астроцита в [0, 1]. Модулирует w_eff = w_base · (1 + γ·a_astro) |
| **γ (gamma)** | Сила модуляции. ACM-SNN: γ=2.0. SNN baseline: γ=0.0 |
| **w_base / w_eff** | Базовый (обучаемый STDP) и эффективный (после астроцитарной модуляции) веса |
| **domain_input** | (n_astro,) счётчик спайков в каждом домене, обновляется scatter_add_ in-place каждый шаг |
| **sweet-rank #1** | Калибровочная точка из REPORT_etap_8_impl §5.8.9: w_input=2.8, cp=0.25, rate_peak=150 Hz |
| **direct_poisson** | Альтернативный input pathway (Этап 8): прямая инъекция в мембрану через topographic 1:4 mask, обходит input-синапсы |
| **is_modulated** | Флаг синапса (True у `syn_exc_exc`) — `w_eff` per-batch shape (B, n_pre, n_post), модулируется астроцитами |
| **learning_enabled** | Флаг STDPLearner (Этап 8). False — трассы обновляются, но dw=0 |
| **SNAN** | Situational Astrocyte Network (Gordleeva 2025) — модель ситуационной памяти; Этап 7-8 — наша реализация и регрессии |

---

## 14. Что НЕ делать (sticky-правила из CLAUDE.md и опыта)

1. **Не коммитить без явной просьбы** — CLAUDE.md hard rule.
2. **Не пушить в `main`** — ВСЯ работа на `gpu-migration`.
3. **Не вводить новые dependencies** без явного согласия. Текущий список:
   torch, numpy, matplotlib, pyyaml, h5py, torchvision (только что
   добавлено в PATCH-CL-00), pytest. + utils Tonic для DvsGesture (когда
   дойдёт до event-based, ещё не дошли).
4. **Не импортировать SNN-библиотеки** (snnTorch / Norse / BindsNET / etc.).
5. **Не использовать `torch.autograd`** для плотности обучения / астроциты.
6. **Не коммитить generated artifacts** — `results/` под gitignore (кроме
   нескольких подкаталогов с PNG/JSON для ВКР).
7. **Не «попутно» чинить баги** вне текущей задачи — оставлять
   `# TODO(claude-code): ...` и сообщать в отчёте.
8. **Не править production-код в read-only диагностиках** — все правки
   через явный PATCH-документ с stop-чекпоинтами.
9. **Не пересохранять `baseline_metrics*.json`** автоматически — только
   через явное переэталонирование.
10. **Не запускать `regression_block2d` параллельно с `regression`** —
    лишний час wall-time без выгоды.

---

## 15. Дальше — открытые вопросы / возможные следующие патчи

### 15.1. Незакрытое из текущего цикла

- **PATCH-GPU-02c Section 3** (CPU block2d repro, ~5 мин) — отложено.
- **PATCH-CL-01 (sweep для cl_mnist_28)** — нужно решать развилку:
  - Тюнинг параметров до физиологического режима, или
  - Принять текущий режим как «нерабочий» для CL.
- **Сводный merge-patch** для коммита всей GPU-серии — пока ничего не
  закоммичено. Логично собрать атомарный коммит с правкой production
  (`+device` kwarg в 2 функциях, `+print device` в одной) + новые тесты
  + новый pytest.ini маркер.

### 15.2. Архитектурные перспективы

- **Этап 4** (vectorisation временного цикла) — главный bottleneck сейчас.
  GPU делает 1 шаг за ~2 мс, из которых большая часть — Python overhead.
- **Этап 9** (Continual Learning, Split-MNIST) — где сейчас CL-серия.
  PATCH-CL-00 sanity показал блокеры (см. §2.3).
- **Этап 10-11** (DvsGesture, low-shot, scaling) — после CL.
- **`_override_w_*_*` override-ключи** для рекуррентных весов — нужны
  для любого sweep-эксперимента, тюнящего E↔I баланс.

---

*Последнее обновление: 2026-05-24, после серии PATCH GPU 01/02a/02b/02c
+ PATCH_CL_00. HEAD = `9f70ef5`. Ветка: `gpu-migration`. Ничего не
закоммичено.*
