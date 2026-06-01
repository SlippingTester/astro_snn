# TASK: Этап 1 — Device-агностичность, починка тестов, уборка .gitignore (v2, часть B)

**Стадия плана:** Этап 1, часть B (см. `План_внедрения_изменений-ACM-SNN (1).md`).
**Версия:** v2 — переписано после выполнения части A и анализа `REPORT_etap_1_recon.md`.
**Длительность:** ~3 часа активной работы + ~35 минут regression-прогонов.
**Ветка:** `gpu-migration` (продолжение работы после Этапа 0).
**Контекст:** см. `CLAUDE.md` в корне репозитория, `REPORT_etap_0.md`, `REPORT_etap_1_recon.md`.

---

## Что изменилось в v2 относительно исходного задания

После части A установлены следующие факты, потребовавшие правок:

1. **Категория D пуста, категория B содержит ровно одно место** —
   `astrocytes/astrocyte.py:150-152`. Все остальные тензоры в production-коде
   зарегистрированы корректно. Бюджет блока 1 сокращён.
2. **Жёстко зашитых device-переходов в коде нет вообще.** `model.to('cuda')`
   после фикса единственного B-места действительно перенесёт всю симуляцию.
3. **Решение по правке `astrocyte.py:150-152`:** ввести постоянный буфер
   `domain_input` через `register_buffer` в `__init__`, в `forward()`
   обнулять через in-place `zero_()`. Это даёт ноль аллокаций в hot-path
   (правильный паттерн для GPU). Альтернативы (`new_zeros`, `zeros_like`)
   отвергнуты как менее эффективные.
4. **Найдена скрытая инфраструктурная проблема в тестах.** Тесты вызывают
   `plt.show()` без `MPLBACKEND=Agg`, из-за чего на GUI-машине pytest
   зависает на 30+ минут. Решение: добавить `tests/conftest.py` с
   `matplotlib.use("Agg", force=True)` — это исполнится один раз при
   сборе тестов, без новых зависимостей.
5. **CUDA на dev-машине пользователя недоступна** (`torch.cuda.is_available() == False`,
   PyTorch CPU-only). `test_gpu_smoke` будет помечен `skipif` и пропустится
   автоматически. В `REPORT_etap_1.md` нужно явно зафиксировать «GPU smoke
   не валидирован в рантайме, проверка отложена до прогонов на машине с CUDA».
6. **Маркер `gpu` в `pytest.ini`:** добавляется в секцию `markers`, в `addopts`
   **не добавляется** исключение. Тест пропускается через `skipif`, не через `-m`.
7. **3 «реальных» теста — диагностика подтверждена.** Содержимое функций
   в части A прочитано полностью. Переписывание под двойную экспоненту
   AMPA/GABA остаётся в силе, формулировки в шаге 2.1 уточнены под
   реальные имена переменных (`x_rise`, `I_syn`).
8. **7 «инфраструктурных» провалов — единый паттерн** `plt.savefig('../results/...')`.
   Замена на `tmp_path` универсальна для всех 7 мест.
9. **Тесты `test_integration.py` и `test_integration2.py`** оба сохраняют
   PNG в одно и то же имя файла `test6_full_network.png`. После замены
   на `tmp_path` это перестанет быть проблемой.

---

## Цели части B

1. Решить единственное B-место в `astrocyte.py` через постоянный buffer.
2. Ввести единое место выбора устройства (`runtime.device` + `resolve_device`).
3. Пробросить `device` в `experiments/acm_vs_snn.py`.
4. Добавить `test_gpu_smoke` со `skipif` и маркером `gpu`.
5. Переписать 3 «реальных» теста под двойную экспоненту.
6. Починить 7 «инфраструктурных» провалов через `tmp_path` + `conftest.py`
   с `matplotlib.use("Agg")`.
7. Убрать `*.pdf` из `.gitignore`, добавить 4 PDF в индекс git.

---

## Порядок выполнения

Три блока в строго фиксированном порядке: device → тесты → уборка. Между
блоками — атомарные коммиты. Все коммиты на ветке `gpu-migration`,
`git push` не делаем.

---

### БЛОК 1 — Device-агностичность

#### Шаг 1.1 — Добавить `runtime.device` в `configs/baseline.yaml`

В корень файла добавить новый раздел:

```yaml
runtime:
  device: 'auto'   # 'auto' | 'cpu' | 'cuda' | 'cuda:0' и т. п.
```

Поместить после ключа `seed`, перед секцией `simulation`. Это естественное
место для runtime-настроек, не относящихся ни к нейронам, ни к синапсам.

#### Шаг 1.2 — Утилита `resolve_device`

Создать новый файл `utils/device.py`:

```python
"""Утилиты выбора вычислительного устройства."""
from __future__ import annotations

import torch


def resolve_device(spec: str) -> torch.device:
    """Преобразует строковую спецификацию в torch.device.

    Поддерживаемые значения:
        'auto' — cuda:0, если доступна, иначе cpu.
        'cpu'  — всегда cpu.
        'cuda' / 'cuda:N' — указанная GPU; ошибка, если CUDA недоступна.

    Args:
        spec: Строка из секции runtime.device конфига.

    Returns:
        torch.device для использования через model.to(device).

    Raises:
        ValueError: при некорректной спецификации.
        RuntimeError: при запросе cuda на машине без CUDA.
    """
    if not isinstance(spec, str):
        raise ValueError(
            f"runtime.device must be a string, got {type(spec).__name__}"
        )

    spec = spec.strip().lower()

    if spec == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    if spec == 'cpu':
        return torch.device('cpu')

    if spec.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{spec}' requested, but CUDA is not available. "
                f"Use 'auto' to fall back to CPU automatically."
            )
        return torch.device(spec)

    raise ValueError(f"Unsupported device spec: '{spec}'")
```

Создать `tests/test_device.py`:

```python
import pytest
import torch
from utils.device import resolve_device


def test_resolve_cpu():
    assert resolve_device('cpu') == torch.device('cpu')


def test_resolve_auto_falls_back_to_cpu_when_no_cuda():
    if not torch.cuda.is_available():
        assert resolve_device('auto') == torch.device('cpu')
    else:
        assert resolve_device('auto') == torch.device('cuda:0')


@pytest.mark.skipif(torch.cuda.is_available(), reason="requires no CUDA")
def test_resolve_cuda_raises_without_gpu():
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device('cuda')


def test_resolve_invalid_spec_raises():
    with pytest.raises(ValueError):
        resolve_device('mps')
    with pytest.raises(ValueError):
        resolve_device('')
```

#### Шаг 1.3 — Правка `astrocytes/astrocyte.py:150-152`

В `__init__` рядом с регистрацией `ca` (строка 87) добавить:

```python
# Постоянный буфер для аккумуляции спайков по доменам
# (используется в forward, обнуляется in-place каждый шаг).
# Полезен на GPU: исключает аллокацию в hot-path.
self.register_buffer(
    "domain_input",
    torch.zeros(self.n_astrocytes),
)
```

В `forward(spikes)` (строки 150–152) заменить:

```python
# БЫЛО:
domain_input = torch.zeros(self.n_astrocytes, device=spikes.device)
domain_input.scatter_add_(0, self.domain_map, spikes)

# СТАЛО:
self.domain_input.zero_()
self.domain_input.scatter_add_(0, self.domain_map, spikes)
```

Все последующие использования `domain_input` в этой функции заменить
на `self.domain_input`.

**Важно:** убедиться, что `self.domain_input` нигде не накапливает
состояние между шагами (после in-place операций он должен быть готов к
обнулению на следующем шаге). По логике forward — да, потому что результат
сразу складывается в `self.ca`, а `domain_input` — лишь промежуточная
сумма за один шаг.

#### Шаг 1.4 — Использование `device` в `experiments/acm_vs_snn.py`

В функции `run_canonical(seed)` после загрузки конфига:

```python
from utils.device import resolve_device

device = resolve_device(config.get('runtime', {}).get('device', 'auto'))
print(f"[INFO] Using device: {device}")
```

Перед каждым прогоном (ACM-SNN и SNN baseline):

```python
network = ACMSNNNetwork(cfg).to(device)
input_spikes = input_spikes.to(device)
```

Все тензоры, передаваемые в `network.run(...)`, должны быть на `device`.

Постобработка после `network.run(...)` (например, `torch.tensor(history["w_eff_mean"], dtype=torch.float64)`)
может оставаться на CPU — это пост-обработка, не симуляция.

#### Шаг 1.5 — GPU smoke-тест

В `tests/test_smoke.py` добавить третий тест:

```python
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_smoke():
    """Регрессия на GPU: детерминизм + близость к CPU.

    Проверяет:
    1. Что модель корректно работает на GPU без device mismatch errors.
    2. Что два прогона на GPU с одним seed дают идентичные результаты.
    3. Что результаты GPU близки к CPU в пределах 1e-5 (float32).
    4. Что спайки на GPU и CPU точно совпадают (целочисленные пороги).
    """
    config = load_config("configs/baseline.yaml")
    n_input = config["network"]["n_input"]

    # Детерминированный вход (тот же что в test_fast_smoke)
    input_spikes = torch.zeros(1000, n_input)
    input_spikes[::10, 0] = 1.0

    # Два прогона на GPU
    torch.manual_seed(42)
    net_gpu_1 = ACMSNNNetwork(config).to('cuda:0')
    history_gpu_1 = net_gpu_1.run(input_spikes.to('cuda:0'), learn=True)

    torch.manual_seed(42)
    net_gpu_2 = ACMSNNNetwork(config).to('cuda:0')
    history_gpu_2 = net_gpu_2.run(input_spikes.to('cuda:0'), learn=True)

    # Проверка детерминизма GPU
    v_diff = (
        history_gpu_1["exc_v"] - history_gpu_2["exc_v"]
    ).abs().max().item()
    assert v_diff < 1e-9, f"GPU non-deterministic: max v diff = {v_diff}"

    spikes_diff = (
        history_gpu_1["exc_spikes"] - history_gpu_2["exc_spikes"]
    ).abs().max().item()
    assert spikes_diff == 0, f"GPU non-deterministic spikes: diff = {spikes_diff}"

    # Сравнение с CPU
    torch.manual_seed(42)
    net_cpu = ACMSNNNetwork(config)
    history_cpu = net_cpu.run(input_spikes, learn=True)

    v_cpu_gpu_diff = (
        history_gpu_1["exc_v"].cpu() - history_cpu["exc_v"]
    ).abs().max().item()
    assert v_cpu_gpu_diff < 1e-5, (
        f"GPU diverges from CPU: max v diff = {v_cpu_gpu_diff}. "
        f"Expected < 1e-5 for float32."
    )

    # Спайки должны совпадать точно (целочисленные пороги)
    spikes_cpu_gpu_diff = (
        history_gpu_1["exc_spikes"].cpu() - history_cpu["exc_spikes"]
    ).abs().max().item()
    assert spikes_cpu_gpu_diff == 0, (
        f"Spike counts diverge between CPU and GPU: diff = {spikes_cpu_gpu_diff}. "
        f"This may indicate a bug in spike threshold logic on GPU."
    )
```

В `pytest.ini` добавить маркер `gpu` (НЕ добавлять `gpu` в `addopts`):

```ini
[pytest]
markers =
    smoke: fast regression tests, run on every commit (~5 sec)
    regression: full numerical regression, run before merging (~25 min)
    slow: long-running tests, excluded by default
    gpu: tests requiring CUDA, skipped on CPU-only machines via skipif

addopts = -m "not regression and not slow"

testpaths = tests

rootdir = .
```

#### Шаг 1.6 — Регрессия Этапа 0 на CPU (gating-критерий)

Перед коммитом блока 1:

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
pytest tests/test_smoke.py -m regression -v --tb=short
```

Оба теста должны пройти **без правки эталонов** в `EXPECTED_V_FIRST_10`,
`EXPECTED_TOTAL_SPIKES_E`, `EXPECTED_W_EFF_MEAN`, и без правки чисел в
`baseline_metrics.json`.

**Если эталоны сместились** — это означает, что правки device-агностичности
случайно изменили численное поведение на CPU. Это блокер. Остановиться,
сообщить пользователю.

#### Коммит блока 1

```
etap-1: make forward paths device-agnostic
```

В теле коммита (на английском):
- `astrocyte.py`: replace per-step zeros() with persistent buffer + zero_()
- add `utils/device.py` with `resolve_device()`
- add `runtime.device` to `configs/baseline.yaml`
- wire device into `experiments/acm_vs_snn.py`
- add GPU smoke test (skipped without CUDA)
- add `gpu` marker to `pytest.ini`

---

### БЛОК 2 — Починка тестов

#### Шаг 2.1 — `tests/conftest.py` с matplotlib Agg backend

Создать новый файл `tests/conftest.py` (если его ещё нет):

```python
"""Pytest fixtures and global setup for ACM-SNN tests.

Без этого файла тесты, использующие matplotlib, открывают GUI-окно через
`plt.show()` и блокируют прогон до закрытия (особенно болезненно в CI и
на машинах без переменной MPLBACKEND=Agg).

Использование `matplotlib.use("Agg", force=True)` до первого импорта
matplotlib.pyplot гарантирует, что графики строятся в неинтерактивный
backend, и `plt.show()` становится no-op.
"""
import matplotlib

matplotlib.use("Agg", force=True)
```

После этого `MPLBACKEND=Agg` в переменных окружения становится не нужен.

#### Шаг 2.2 — Переписать 3 «реальных» теста

##### `tests/test_synapse.py::test_synapse_forward`

Заменить на проверку формы кривой двойной экспоненты:

```python
def test_synapse_forward():
    """AMPA-кинетика: ток нарастает, достигает пика во временном окне,
    согласующемся с τ_rise=1мс и τ_decay=5мс, после пика затухает
    экспоненциально.

    Аналитический пик двойной экспоненты:
        t_peak = τ_rise * τ_decay / (τ_decay - τ_rise) * ln(τ_decay / τ_rise)
              ≈ 1 * 5 / 4 * ln(5) ≈ 2.01 мс ≈ 20 шагов при dt=0.1 мс.
    """
    syn = SynapseLayer(n_pre=2, n_post=3, connection_prob=1.0,
                       w_mean=0.5, w_std=0.0)

    # Один спайк только в момент t=0, дальше — тишина
    spike_at_zero = torch.tensor([1.0, 0.0])
    silence = torch.tensor([0.0, 0.0])

    # Запускаем на 200 шагов (20 мс)
    n_steps = 200
    currents = []
    for t in range(n_steps):
        if t == 0:
            current = syn.forward(spike_at_zero)
        else:
            current = syn.forward(silence)
        currents.append(current[0].item())

    currents = torch.tensor(currents)

    # 1. Ток неотрицателен и нарастает в начале
    assert currents[0] >= 0, f"Initial current must be ≥0, got {currents[0]}"
    assert currents[5] > currents[0], (
        f"Current must grow in rising phase: c[0]={currents[0]}, c[5]={currents[5]}"
    )

    # 2. Есть отчётливый пик
    peak_idx = currents.argmax().item()
    peak_value = currents.max().item()
    assert peak_value > 0.01, f"Peak must be substantial, got {peak_value}"

    # 3. Пик во временном окне 10–35 шагов (1–3.5 мс)
    assert 10 < peak_idx < 35, (
        f"Peak time mismatch: expected ~20 steps for τ_rise=1, τ_decay=5; "
        f"got peak at step {peak_idx}"
    )

    # 4. После пика — экспоненциальное затухание с τ_decay=5 мс
    # На большом отрезке t >> t_peak: current ∝ exp(-t/τ_decay)
    # currents[100] / currents[150] ≈ exp(50*0.1/5) = exp(1) ≈ 2.72
    if currents[150] > 1e-6:
        ratio = currents[100].item() / currents[150].item()
        assert 2.0 < ratio < 3.5, (
            f"Decay ratio mismatch: expected ~2.72 (e^1), got {ratio}"
        )

    # 5. Все три постсинаптических получают одинаковый ток (одна связь, w_std=0)
    final_currents = syn.forward(silence)
    assert torch.allclose(final_currents, final_currents[0].expand_as(final_currents)), (
        "All post-synaptic neurons receive identical current with uniform weights"
    )
```

Удалить TODO-комментарий в начале функции.

##### `tests/test_synapse.py::test_synapse_mask`

```python
def test_synapse_mask():
    """Маска связности: связи с нулевой маской дают ноль тока в любой
    момент, остальные следуют форме двойной экспоненты."""
    syn = SynapseLayer(n_pre=2, n_post=2, connection_prob=1.0,
                       w_mean=1.0, w_std=0.0)

    # Вручную убираем связь [0, 1]
    syn.mask[0, 1] = 0.0

    spike = torch.tensor([1.0, 0.0])
    silence = torch.tensor([0.0, 0.0])

    # Прогоняем 200 шагов
    n_steps = 200
    currents_post0 = []
    currents_post1 = []
    for t in range(n_steps):
        if t == 0:
            current = syn.forward(spike)
        else:
            current = syn.forward(silence)
        currents_post0.append(current[0].item())
        currents_post1.append(current[1].item())

    # Постсинаптический 1 не должен получить тока никогда (маска=0)
    max_current_post1 = max(currents_post1)
    assert max_current_post1 == 0.0, (
        f"Post-synaptic 1 has masked connection, must receive 0 current, "
        f"got max={max_current_post1}"
    )

    # Постсинаптический 0 должен получить ток с формой двойной экспоненты
    max_current_post0 = max(currents_post0)
    assert max_current_post0 > 0.01, (
        f"Post-synaptic 0 must receive substantial current, got max={max_current_post0}"
    )

    # Проверка пика во временном окне (см. test_synapse_forward)
    peak_idx = torch.tensor(currents_post0).argmax().item()
    assert 10 < peak_idx < 35, (
        f"Peak time mismatch: expected ~20 steps, got {peak_idx}"
    )
```

Удалить TODO-комментарий в начале функции.

##### `tests/test_astrocyte.py::test_modulation_with_synapse`

Этот тест более сложный. Стратегия: вместо сравнения двух последовательных
вызовов `syn.forward()` (где сравнение портится переходным процессом),
прогнать сеть до **установившегося режима** и сравнить установившиеся
`I_syn` для двух конфигураций — с активным астроцитом и без.

```python
def test_modulation_with_synapse():
    """Астроцит усиливает установившийся синаптический ток в своём домене.

    Стратегия: прогоняем синапс с регулярной стимуляцией до установившегося
    режима (~500 шагов), затем сравниваем средние установившиеся I_syn для
    двух конфигураций: с активным астроцитом (a=1) и без (a=0).
    Установившееся отношение токов должно совпадать с (1 + γ * a) = 3.
    """
    n_neurons = 32
    n_post = 16
    syn = SynapseLayer(n_pre=n_neurons, n_post=n_post,
                       connection_prob=1.0, w_mean=0.5, w_std=0.0)

    # Регулярный вход: каждый шаг спайкуют первые 16 нейронов (домен A0)
    spikes = torch.zeros(n_neurons)
    spikes[:16] = 1.0

    # Прогон БЕЗ модуляции — сначала сбросить состояние
    syn.x_rise.zero_()
    syn.I_syn.zero_()
    # w_eff = w_base (без модуляции)
    syn.w_eff.copy_(syn.w_base)

    # Прогон до установившегося режима (500 шагов = 50 мс)
    n_warmup = 500
    n_average = 100
    for t in range(n_warmup):
        syn.forward(spikes)

    # Усреднение установившегося тока на следующих 100 шагах
    i_steady_baseline = []
    for t in range(n_average):
        current = syn.forward(spikes)
        i_steady_baseline.append(current[0].item())
    i_baseline = sum(i_steady_baseline) / len(i_steady_baseline)

    # Прогон С модуляцией — снова сброс
    syn.x_rise.zero_()
    syn.I_syn.zero_()
    # w_eff = w_base * (1 + γ * a) = w_base * 3 (γ=2, a=1)
    gamma = 2.0
    a = 1.0
    syn.w_eff.copy_(syn.w_base * (1.0 + gamma * a))

    for t in range(n_warmup):
        syn.forward(spikes)

    i_steady_modulated = []
    for t in range(n_average):
        current = syn.forward(spikes)
        i_steady_modulated.append(current[0].item())
    i_modulated = sum(i_steady_modulated) / len(i_steady_modulated)

    # Установившееся отношение должно совпасть с теоретическим (1 + γ*a) = 3
    ratio = i_modulated / i_baseline
    expected_ratio = 1.0 + gamma * a  # = 3.0
    assert abs(ratio - expected_ratio) < 0.05, (
        f"Steady-state modulation ratio mismatch: "
        f"expected {expected_ratio:.2f}, got {ratio:.3f}"
    )

    # И сам baseline должен быть ненулевым
    assert i_baseline > 0.01, (
        f"Baseline steady current must be substantial, got {i_baseline}"
    )
```

Удалить TODO-комментарий в начале функции.

#### Шаг 2.3 — Починить 7 «инфраструктурных» провалов

Заменить во всех 7 местах `plt.savefig('../results/...', dpi=150)` на
использование `tmp_path`. Список мест из части A:

| Файл | Строка | Целевой путь |
|------|--------|--------------|
| `tests/test_visualization.py` | 46 | `'../results/test1_single_neuron_vt.png'` |
| `tests/test_visualization.py` | 86 | `'../results/test2_raster_plot.png'` |
| `tests/test_visualization.py` | 138 | `'../results/test3_synapse_chain.png'` |
| `tests/test_astrocyte.py` | 47 | `'../results/test4_calcium_dynamics.png'` |
| `tests/test_astrocyte.py` | 96 | `'../results/test5_gap_junctions.png'` |
| `tests/test_integration.py` | 119 | `'../results/test6_full_network.png'` |
| `tests/test_integration2.py` | 128 | `'../results/test6_full_network.png'` |

Шаблон правки:

```python
# БЫЛО:
def test_single_neuron_vt():
    # ... вычисления, fig = plt.figure()...
    plt.savefig('../results/test1_single_neuron_vt.png', dpi=150)
    plt.show()

# СТАЛО:
def test_single_neuron_vt(tmp_path):
    # ... вычисления, fig = plt.figure()...
    fig.savefig(tmp_path / "test1_single_neuron_vt.png", dpi=150)
    plt.close(fig)
```

`tmp_path` — стандартная фикстура pytest, она создаёт уникальную
временную директорию и автоматически удаляет её после прогона.
`plt.show()` заменяется на `plt.close(fig)` (или просто удаляется,
если в тесте нет других графиков).

В `tests/test_integration.py` и `tests/test_integration2.py` используется
одно и то же имя файла `test6_full_network.png` — после замены на
`tmp_path` это перестанет быть проблемой, потому что у каждого теста
будет своя директория.

#### Шаг 2.4 — Прогон всех тестов

```bash
pytest tests/ -v --tb=short
```

Ожидаемое: **все тесты проходят**. 0 failures. `test_gpu_smoke` помечен
`skipped` (CUDA нет).

```bash
# Smoke-проверка (должна пройти за < 5 сек)
pytest tests/test_smoke.py -m smoke -v
```

#### Коммит блока 2

```
etap-1: fix tests for double-exponential synapse and use tmp_path
```

В теле коммита:
- add `tests/conftest.py` with matplotlib Agg backend setup
- rewrite 3 synapse/modulation tests for double-exponential AMPA/GABA kinetics
- replace 7 `plt.savefig('../results/...')` with `tmp_path` fixture
- remove now-stale TODO(claude-code) comments

---

### БЛОК 3 — Уборка `.gitignore`

#### Шаг 3.1 — Убрать `*.pdf` из `.gitignore`

Удалить строку `*.pdf` из файла. Остальные правила (`__pycache__`,
`results/`, `*.png`, `*.h5` и др.) оставить.

#### Шаг 3.2 — Добавить PDF в индекс

```bash
git add documents/
git status
```

Должны появиться 4 новых файла:
- `documents/Отчёт_НИР_Кудрин_5130901_20103.pdf`
- `documents/ККР_Кудрин_5130901_20103.pdf`
- `documents/NIR_LOGS_2.pdf`
- `documents/Задание_ВКР_Кудрин_ФГ.pdf`

(Точные имена — те, что лежат в `documents/`. Если каких-то имён нет —
зафиксировать в отчёте.)

#### Шаг 3.3 — Финальный smoke-прогон

```bash
pytest tests/test_smoke.py -m smoke -v
```

Должно пройти за < 5 секунд.

#### Коммит блока 3

```
chore: track project PDF documents in git
```

В теле коммита: список добавленных PDF.

---

### Шаг финальный — `REPORT_etap_1.md`

Положить в корень репозитория `REPORT_etap_1.md` на русском по структуре:

```markdown
# Отчёт по выполнению Этапа 1

## Что сделано
<пункты с галочками по всем трём блокам>

## Блок 1 — Device-агностичность

- Добавлен `runtime.device` в `configs/baseline.yaml`
- Создан `utils/device.py` с функцией `resolve_device`
- Создан `tests/test_device.py` с 4 unit-тестами
- Поправлен `astrocytes/astrocyte.py:150-152` (постоянный буфер `domain_input`)
- Подключён `device` в `experiments/acm_vs_snn.py`
- Добавлен `test_gpu_smoke` (помечен `skipif`, CUDA на dev-машине нет)
- Добавлен маркер `gpu` в `pytest.ini`

Smoke-тест после правок: PASS, эталоны не менялись.
Regression-тест после правок: PASS, время: ... сек.

GPU smoke: SKIPPED (CUDA не доступна на dev-машине). Тест включится
автоматически на машине с CUDA. Проверка GPU↔CPU численного совпадения
**в этом этапе не выполнена в рантайме**, отложена до прогонов на
машине с CUDA.

## Блок 2 — Починка тестов

| Тест | Что было | Что стало | Время |
|------|----------|-----------|-------|
| `test_synapse_forward` | Ожидание мгновенного синапса (`current==0.5`) | Проверка формы кривой двойной экспоненты | ... |
| `test_synapse_mask` | То же | То же | ... |
| `test_modulation_with_synapse` | `i_after / i_before == 3.0` через 1 шаг | Сравнение установившихся `I_syn` после 500 шагов | ... |
| `test_visualization.py` (3 теста) | `plt.savefig('../results/...')` | `fig.savefig(tmp_path / ...)` | ... |
| `test_astrocyte.py::test_calcium_dynamics`, `test_gap_junctions` | То же | То же | ... |
| `test_integration.py`, `test_integration2.py` | То же | То же | ... |

Также добавлен `tests/conftest.py` с `matplotlib.use("Agg", force=True)` —
устраняет блокировки прогона при `plt.show()` без переменной среды.

Финальный прогон `pytest tests/`: <X passed, 0 failed>, время: ... сек.

## Блок 3 — Уборка

- `*.pdf` убран из `.gitignore`
- 4 PDF добавлены в индекс git: ...

## Коммиты

```
<sha> chore: track project PDF documents in git
<sha> etap-1: fix tests for double-exponential synapse and use tmp_path
<sha> etap-1: make forward paths device-agnostic
```

Push не сделан.

## Найденные дефекты (TODO для следующих этапов)

<если что-то обнаружилось — таблица>

## Что НЕ сделано и почему

<если что-то пришлось пропустить — явно перечислить>

- GPU smoke-тест физически не валидирован в рантайме (CUDA отсутствует на dev-машине).
  Тест добавлен в кодовую базу для будущих прогонов.

## Готовность к Этапу 2

<да / нет / условно с пояснением>
```

---

## Что НЕ делать в части B

Категорически:

- не править численное поведение симуляции — никаких изменений в формулах
  LIF, AMPA/GABA, Ca²⁺-динамики, gap junctions, STDP;
- не убирать `.item()` из горячего пути в `acm_snn.py:283` (это Этап 2);
- не убирать `.clone()` из горячего пути в `acm_snn.py:275-282` (это Этап 2);
- не вводить батчи (это Этап 7);
- не добавлять зависимости вне списка из `CLAUDE.md`;
- не делать `git push`;
- не сливать в `main`;
- не менять эталоны в `test_fast_smoke` или числа в `baseline_metrics.json`
  — если они «не подходят» после правки, это означает, что изменилось
  CPU-поведение, и это блокер;
- не делать «попутных» оптимизаций в коде — только то, что описано в
  задании; всё остальное помечается `# TODO(claude-code)` и упоминается
  в отчёте;
- не трогать override-блоки в `network/acm_snn.py:138-161` (Parameter vs
  Buffer — известный технический долг, чинится в Этапе 4+);
- не трогать `experiments/` кроме `acm_vs_snn.py` (стенды НИР вне scope).

---

## Критерии приёмки

Часть B считается принятой, когда:

- [ ] `configs/baseline.yaml` содержит `runtime.device`;
- [ ] `utils/device.py` создан с функцией `resolve_device`;
- [ ] `tests/test_device.py` создан и все 4 теста проходят;
- [ ] `astrocytes/astrocyte.py:150-152` исправлен через постоянный буфер
      `domain_input` + in-place `zero_()`;
- [ ] `experiments/acm_vs_snn.py` использует `resolve_device` и пробрасывает
      device в network/inputs;
- [ ] `tests/test_smoke.py` обогащён `test_gpu_smoke` с `skipif` и маркером `gpu`;
- [ ] `pytest.ini` содержит маркер `gpu`, в `addopts` ничего не менялось;
- [ ] `tests/conftest.py` создан с `matplotlib.use("Agg", force=True)`;
- [ ] `pytest tests/test_smoke.py -m smoke` проходит за < 5 секунд;
- [ ] `pytest tests/test_smoke.py -m regression` проходит без правки эталонов
      и без правки `baseline_metrics.json`;
- [ ] `pytest tests/` показывает **0 failures** (skipped допустимы — `test_gpu_smoke`,
      возможно `test_resolve_cuda_raises_without_gpu` если CUDA);
- [ ] 3 «реальных» теста переписаны под двойную экспоненту, TODO-комментарии удалены;
- [ ] 7 «инфраструктурных» провалов починены через `tmp_path`;
- [ ] `*.pdf` убран из `.gitignore`;
- [ ] 4 PDF добавлены в индекс git;
- [ ] 3 атомарных коммита созданы согласно структуре блоков;
- [ ] `REPORT_etap_1.md` лежит в индексе git, на русском, по структуре;
- [ ] push не сделан.

---

## Если что-то пошло не так

Любая из ситуаций ниже — **повод остановиться и сообщить пользователю**:

- эталоны в `test_fast_smoke` смещаются после правок device-агностичности
  (это означает изменение CPU-поведения, блокер);
- regression-тест из Этапа 0 падает после правок;
- 3 «реальных» теста после переписывания дают непредсказуемые результаты
  (например, пик не во временном окне 10–35 шагов, или установившийся ratio
  не близок к 3);
- какая-то из 7 «инфраструктурных» правок ломает другую логику теста;
- `git add documents/` добавляет неожиданные файлы (не PDF) или ничего не
  добавляет (PDF исчезли);
- `tests/conftest.py` создаёт конфликт с другими импортами matplotlib;
- больше 6 рабочих часов потрачено и часть B не завершена;
- внутренние конфликты в задании.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения. Все
изменения требований идут через пользователя в чат.*
