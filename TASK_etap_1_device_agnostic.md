# TASK: Этап 1 — Device-агностичность, починка тестов, уборка .gitignore

**Стадия плана:** Этап 1 (см. `План_внедрения_изменений-ACM-SNN (1).md`).
**Длительность:** 1 рабочий день (~4–5 часов активной работы + ~17 минут regression-прогон).
**Ветка:** `gpu-migration` (продолжение работы после Этапа 0).
**Контекст:** см. `CLAUDE.md` в корне репозитория, `REPORT_etap_0.md` для текущего состояния.

---

## Зачем этот этап

После Этапа 0 у нас есть зафиксированный baseline и регрессионная инфраструктура.
Этап 1 решает три связанные задачи:

1. **Device-агностичность.** Привести код к виду, при котором `model.to('cuda')`
   действительно переносит всю симуляцию на GPU. Сейчас в нескольких местах
   тензоры создаются явно с `device=spikes.device` или без указания device
   вообще — это паттерны, ломающие переносимость.
2. **Починка тестов.** Привести `pytest tests/` к чистому зелёному состоянию.
   Сейчас 3 теста (`test_synapse_forward`, `test_synapse_mask`,
   `test_modulation_with_synapse`) проверяют поведение мгновенного синапса,
   тогда как реализация уже использует двойную экспоненту AMPA/GABA. Ещё
   7 тестов падают на `FileNotFoundError` из-за относительного пути
   `'../results/...'`. Все 10 надо починить.
3. **Уборка .gitignore.** Убрать строку `*.pdf` (она блокирует исходные
   PDF-документы в `documents/` от попадания в git). Добавить 4 PDF в индекс.

Все три задачи связаны: блок 1 трогает синаптические модули, блок 2 трогает
тесты для тех же синаптических модулей, блок 3 завершает уборку, начатую в Этапе 0.

**Принципиально:** на CPU численное поведение симуляции **не должно
измениться ни на бит**. Регрессионный smoke-тест из Этапа 0
(`tests/test_smoke.py::test_fast_smoke`) обязан проходить **до и после**
правок без изменения эталонов. Если значения смещаются — это сигнал, что
правка device-агностичности случайно изменила численное поведение.

---

## Структура работы — две части с жёстким чекпоинтом

Этап делится на две независимые сессии Claude Code (как в Этапе 0):

- **Часть A — Разведка.** Только чтение. Никаких правок. Результат —
  отчёт `/tmp/REPORT_etap_1_recon.md` плюс выжимка в чат.
- **Чекпоинт.** Сессия завершается. Пользователь возвращается к научному
  консультанту с отчётом, обсуждает находки, потом передаёт инструкцию
  на часть B (возможно, с правками).
- **Часть B — Исполнение.** Запускается **только** после явного «ок».

---

## Часть A — Разведка

### Цель

Собрать полную карту мест, требующих правки на этапе device-агностичности,
и обновлённое состояние тестов.

### Что прочитать и описать

**1. Места создания тензоров без явного контроля device.**

Запустить:

```bash
grep -rn -E 'torch\.(zeros|ones|empty|full|tensor|bernoulli|rand|randn|normal|eye|arange|linspace)\(' --include='*.py' . \
  | grep -v '\.py.test_' \
  | grep -v 'tests/'
```

Для каждого найденного места — указать файл, строку, контекст (1–2 строки кода),
и классифицировать:

- **A — безопасное** (вызывается в `__init__`, тензор сразу регистрируется
  как buffer через `register_buffer`, и переезд на device происходит автоматически
  при `model.to(...)`);
- **B — требует правки** (тензор создаётся в горячем пути `forward()` или `step()`
  без указания device, или с явным `device=...` от другого тензора);
- **C — особый случай** (например, `torch.tensor(seed)` в `experiments/`,
  где device не важен);
- **D — некорректное** (тензор создаётся в `forward()`, но без device — в
  таком случае на GPU будет device mismatch error).

**2. Места явного `.cpu()`, `.cuda()`, `.to('cpu')`, `.to('cuda')`.**

```bash
grep -rn -E '\.(cpu|cuda|to)\(' --include='*.py' . | grep -v 'tests/'
```

Для каждого места — указать, является ли это «жёстко зашитым» переходом на
конкретное устройство (плохо) или гибким переходом через переменную
(хорошо).

**3. `.item()`, `.tolist()`, `.numpy()` в горячем пути.**

```bash
grep -rn -E '\.(item|tolist|numpy)\(\)' --include='*.py' . \
  | grep -v 'tests/' \
  | grep -v 'experiments/'
```

Для каждого вызова — определить:
- лежит ли он в `forward()` или `step()` (это горячий путь — каждый вызов на
  GPU вызывает синхронизацию CUDA stream);
- лежит ли он в постобработке `run()` после цикла шагов (терпимо);
- лежит ли он в `__init__` или вспомогательных методах вне горячего пути
  (безопасно).

Места из горячего пути — отметить отдельно. **Чинить их на Этапе 1 не нужно**
(это Этап 2 по плану), но в отчёте они должны быть.

**4. Состояние тестов.**

Прогнать `pytest tests/ --tb=line -q` и привести в отчёт:

- общее количество тестов;
- сколько проходят;
- список провалов с одной строкой описания каждого (имя теста, файл, тип
  ошибки: `assert`/`FileNotFoundError`/`ImportError`/...).

Сравнить со списком из Этапа 0 (3 реальных + 7 инфраструктурных). Если
число изменилось — указать, какие тесты добавились в провалы или ушли.

**5. CUDA-доступность.**

Запустить:

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
print(f"Device name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
print(f"PyTorch CUDA version: {torch.version.cuda}")
```

Привести вывод в отчёт. Если CUDA недоступна — это нормально для разработки
на ноутбуке, GPU smoke-тест в части B будет помечен `@pytest.mark.skipif`
и автоматически пропустится. На CPU все остальные блоки проходятся как обычно.

**6. Содержимое 3 «реальных» провалов тестов.**

Открыть и привести в отчёте полный текст:

- `tests/test_synapse.py::test_synapse_forward` (тело функции);
- `tests/test_synapse.py::test_synapse_mask` (тело функции);
- `tests/test_astrocyte.py::test_modulation_with_synapse` (тело функции).

Это нужно, чтобы перед написанием новых проверок понимать, ЧТО именно
тест пытался проверить, и как переписать в духе двойной экспоненты.

**7. Содержимое 7 «инфраструктурных» провалов.**

Для каждого падающего теста с `FileNotFoundError` — найти строку, где
сохраняется PNG, и привести её в отчёт. Цель — понять единый ли это
паттерн (везде одно и то же `plt.savefig('../results/...')`) или разные.

### Что НЕ делать в части A

- не создавать никаких файлов в индексе git;
- не делать `git add`, `git commit`;
- не править существующие файлы;
- не запускать `acm_vs_snn.py` или другие долгие эксперименты;
- не устанавливать новые пакеты.

### Выходные артефакты части A

**1. Файл `/tmp/REPORT_etap_1_recon.md`** на русском, по структуре:

```markdown
# Отчёт по разведке Этапа 1

## 1. Места создания тензоров без device-контроля
<таблица: файл | строка | контекст | классификация (A/B/C/D)>

## 2. Явные .cpu/.cuda/.to
<таблица>

## 3. .item/.tolist/.numpy в горячем пути
<таблица + отметка «горячий путь» / «терпимо» / «безопасно»>

## 4. Состояние тестов
<вывод pytest, сравнение с Этапом 0>

## 5. CUDA-доступность
<вывод, фактическое устройство, версия CUDA>

## 6. Содержимое 3 «реальных» провалов тестов
<полный код функций с пояснением, что они пытаются проверить>

## 7. Содержимое 7 «инфраструктурных» провалов
<строки с plt.savefig и их единообразие>

## Выводы и риски
<3–5 пунктов: что готово к части B, что мешает, какие открытые вопросы>
```

**2. Краткая выжимка в чат пользователю** (не более 30 строк):

- одна строка про места категории D (если есть — это блокеры);
- одна строка про места категории B (количество требующих правки);
- одна строка про CUDA (доступна / нет);
- одна строка про тесты (сходится с Этапом 0 или есть новые);
- список из 1–5 пунктов «что нужно решить перед частью B».

### Конец части A

После написания отчёта и выжимки — **остановиться**. Не выполнять никаких
действий из части B. Дождаться явного подтверждения от пользователя.

---

## Часть B — Исполнение

### Предусловие

Часть B запускается **только** после того, как пользователь явно подтвердил,
что часть A принята и можно идти дальше.

### Порядок выполнения

Три блока в строго фиксированном порядке: device → тесты → уборка. Между
блоками — атомарные коммиты.

---

### БЛОК 1 — Device-агностичность

#### Шаг 1.1 — Добавить `device` в `configs/baseline.yaml`

В корень файла добавить новый раздел:

```yaml
runtime:
  device: 'auto'   # 'auto' | 'cpu' | 'cuda' | 'cuda:0' и т. п.
```

Поместить после `seed`, перед `simulation`. Это естественное место для
runtime-настроек, которые не относятся ни к нейронам, ни к синапсам.

#### Шаг 1.2 — Утилита `resolve_device`

В `utils/` создать новый файл `device.py`:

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
        raise ValueError(f"runtime.device must be a string, got {type(spec).__name__}")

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

И добавить тесты в `tests/test_device.py`:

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

#### Шаг 1.3 — Использование в `experiments/acm_vs_snn.py`

В функции `run_canonical(seed)` после загрузки конфига:

```python
from utils.device import resolve_device

device = resolve_device(config.get('runtime', {}).get('device', 'auto'))
```

Перед каждым прогоном (ACM-SNN и SNN baseline):

```python
network = ACMSNNNetwork(cfg).to(device)
input_spikes = input_spikes.to(device)
```

Все тензоры, передаваемые в `network.run(...)`, должны быть на `device`.

В выводе скрипта добавить одну строку:

```python
print(f"[INFO] Using device: {device}")
```

#### Шаг 1.4 — Правки модулей по списку из части A (категория B/D)

Для каждого места категории B или D из отчёта части A:

- **Если это `forward()` с `device=other_tensor.device`** — заменить на
  `_like` вариант или зарегистрированный buffer:
  ```python
  # БЫЛО:
  zero = torch.zeros(self.n, device=spikes.device)
  # СТАЛО:
  zero = torch.zeros_like(self.ca)  # или другой подходящий buffer
  ```
- **Если это создание состояния в `__init__` без device** и тензор
  регистрируется как buffer — оставить как есть; `register_buffer` сам
  переедет на device через `.to()`.
- **Если это создание состояния в `__init__` без `register_buffer`** —
  обернуть в `register_buffer`.

Конкретные места правок зависят от части A. Для каждой правки — отдельный
коммит **не обязателен**, всё ложится в один коммит «device-agnostic
forward paths» с подробным описанием в теле.

#### Шаг 1.5 — GPU smoke-тест

В `tests/test_smoke.py` добавить:

```python
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_smoke():
    """Регрессия на GPU: детерминизм + близость к CPU.

    Проверяет:
    1. Что модель корректно работает на GPU без device mismatch errors.
    2. Что два прогона на GPU с одним seed дают идентичные результаты.
    3. Что результаты GPU близки к CPU в пределах 1e-5 (float32).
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
    v_diff = (history_gpu_1["exc_v"] - history_gpu_2["exc_v"]).abs().max().item()
    assert v_diff < 1e-9, f"GPU non-deterministic: max v diff = {v_diff}"

    spikes_diff = (history_gpu_1["exc_spikes"] - history_gpu_2["exc_spikes"]).abs().max().item()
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

В `pytest.ini` добавить маркер:

```ini
markers =
    smoke: fast regression tests, run on every commit
    regression: full numerical regression, run before merging
    slow: long-running tests, excluded by default
    gpu: tests requiring CUDA, skipped on CPU-only machines
```

#### Шаг 1.6 — Регрессия Этапа 0 на CPU

Перед коммитом блока 1:

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
pytest tests/test_smoke.py -m regression -v --tb=short
```

Оба должны пройти без правки эталонов в `EXPECTED_*` константах.

**Если эталоны сместились** — это означает, что правки device-агностичности
случайно изменили численное поведение на CPU. Это блокер. Остановиться и
сообщить пользователю.

#### Коммит блока 1

```
etap-1: make forward paths device-agnostic
```

В теле коммита — список изменённых файлов и кратко по каждому.

---

### БЛОК 2 — Починка тестов

#### Шаг 2.1 — Переписать 3 «реальных» теста

**`test_synapse_forward`** — вместо проверки точного значения через 1 шаг,
проверять форму кривой двойной экспоненты:

```python
def test_synapse_forward():
    """Проверка двойной экспоненты AMPA: ток нарастает, достигает пика,
    спадает экспоненциально с τ_decay."""
    config = load_config("configs/baseline.yaml")
    n_pre, n_post = 10, 20
    syn_config = config["synapses"]["exc_exc"]
    syn = SynapseLayer(n_pre, n_post, syn_config)

    # Один спайк на нулевом пресинаптическом нейроне
    spike = torch.zeros(n_pre)
    spike[0] = 1.0

    # Запускаем на 200 шагов (20 мс) — достаточно для пика и затухания
    n_steps = 200
    currents = []
    for t in range(n_steps):
        if t == 0:
            current = syn(spike)
        else:
            current = syn(torch.zeros(n_pre))
        currents.append(current[0].item())

    currents = torch.tensor(currents)

    # 1. Ток нарастает от 0
    assert currents[0] >= 0, f"Initial current must be ≥0, got {currents[0]}"
    assert currents[5] > currents[0], "Current must be growing in the rising phase"

    # 2. Есть отчётливый пик
    peak_idx = currents.argmax().item()
    peak_value = currents.max().item()
    assert peak_value > 0.01, f"Peak must be substantial, got {peak_value}"

    # 3. Пик во временном окне, согласующемся с τ_rise=1мс, τ_decay=5мс
    # Аналитическое t_peak = τ_rise * τ_decay / (τ_decay - τ_rise) * ln(τ_decay/τ_rise)
    # = 1 * 5 / 4 * ln(5) ≈ 2.01 мс ≈ 20 шагов
    assert 10 < peak_idx < 35, (
        f"Peak time mismatch: expected ~20 steps for τ_rise=1, τ_decay=5; "
        f"got peak at step {peak_idx}"
    )

    # 4. После пика — экспоненциальное затухание
    # На большом отрезке t >> t_peak: current ∝ exp(-t/τ_decay)
    # currents[100] / currents[150] ≈ exp(50*0.1 / 5) = exp(1) ≈ 2.72
    if currents[150] > 1e-6:  # избегаем деления на ноль если затухло сильно
        ratio = currents[100].item() / currents[150].item()
        assert 2.0 < ratio < 3.5, (
            f"Decay ratio mismatch: expected ~2.72 (e^1), got {ratio}"
        )
```

**`test_synapse_mask`** — переписать аналогично, но с маской связности:
проверить, что синапсы с обнулённой маской дают 0, остальные — следуют форме
двойной экспоненты.

**`test_modulation_with_synapse`** — переписать:
вместо проверки `модуляция×3 → результат×3`, проверить:
- запустить две идентичные сети, одну с `gamma=0`, другую с `gamma=2`;
- подать один и тот же вход, прогнать достаточно долго (500 шагов = 50 мс)
  чтобы переходный процесс закончился;
- сравнить установившиеся `w_eff` — отношение должно быть `≈ (1 + γ * a_steady)`.

Точное значение `a_steady` берётся из `astrocyte.activation` после прогона.

#### Шаг 2.2 — Починить 7 «инфраструктурных» провалов

Заменить `plt.savefig('../results/...')` на использование фикстуры
`tmp_path` pytest:

```python
def test_with_plot(tmp_path):
    """Тест, сохраняющий график."""
    # ... вычисления ...
    fig.savefig(tmp_path / "plot.png")
    assert (tmp_path / "plot.png").exists()
```

`tmp_path` — стандартная фикстура pytest, которая создаёт уникальную
временную директорию для каждого теста и автоматически удаляет её после
прогона. Это правильный механизм для тестовых артефактов.

Если в тесте сохраняется график, но потом не используется (просто
визуальная проверка) — можно вообще убрать `savefig`, оставив `plt.close(fig)`.

#### Шаг 2.3 — Прогон всех тестов

```bash
pytest tests/ -v --tb=short
```

Ожидаемое: **все тесты проходят** (кроме `test_gpu_smoke` если CUDA нет —
он `skipped`, не failed). 0 failures.

#### Коммит блока 2

```
etap-1: fix tests for double-exponential synapse and use tmp_path
```

В теле коммита — перечислить починенные тесты и тип правки для каждого.

---

### БЛОК 3 — Уборка `.gitignore`

#### Шаг 3.1 — Убрать `*.pdf`

В `.gitignore` удалить строку:

```
*.pdf
```

(остальные правила оставить).

#### Шаг 3.2 — Добавить PDF в индекс

```bash
git add documents/
git status
```

Должны появиться 4 новых файла: `Отчёт_НИР_*.pdf`, `ККР_*.pdf`,
`NIR_LOGS_*.pdf`, `Задание_ВКР_*.pdf` (точные имена — из `documents/`).

#### Шаг 3.3 — Прогон smoke

Финальная проверка:

```bash
pytest tests/test_smoke.py -m smoke -v
```

Должно пройти за < 5 секунд.

#### Коммит блока 3

```
chore: track project PDF documents in git
```

---

### Шаг финальный — `REPORT_etap_1.md`

Положить в корень репозитория `REPORT_etap_1.md` на русском по структуре:

```markdown
# Отчёт по выполнению Этапа 1

## Что сделано
<пункты с галочками по всем трём блокам>

## Блок 1 — Device-агностичность
- Добавлен ключ `runtime.device` в `configs/baseline.yaml`
- Создан `utils/device.py` с функцией `resolve_device`
- Список изменённых файлов и кратко по каждому
- Smoke-тест проходит с теми же эталонами: ✓
- Regression-тест проходит: ✓ (время: ... сек)
- GPU smoke-тест: <PASS / SKIPPED — нет CUDA>

## Блок 2 — Починка тестов
| Тест | Тип правки | Время |
|------|-----------|-------|
| `test_synapse_forward` | Переписан под двойную экспоненту | ... |
| ... | ... | ... |

Финальный прогон `pytest tests/`: <X passed, 0 failed>

## Блок 3 — Уборка
- `*.pdf` убран из .gitignore
- 4 PDF добавлены в индекс git

## Коммиты
<3 коммита, sha + сообщение>

## Найденные дефекты (TODO для следующих этапов)
<если что-то обнаружилось — таблица>

## Что НЕ сделано и почему
<если что-то пришлось пропустить — явно перечислить>

## Готовность к Этапу 2
<да / нет / условно с пояснением>
```

---

## Что НЕ делать в части B

Категорически:

- не править численное поведение симуляции — никаких изменений
  в формулах LIF, AMPA/GABA, Ca²⁺-динамики, gap junctions, STDP;
- не убирать `.item()` из горячего пути (это Этап 2);
- не вводить батчи (это Этап 7);
- не добавлять зависимости вне списка из `CLAUDE.md`;
- не делать `git push`;
- не сливать в `main`;
- не менять эталоны в `test_fast_smoke` — если они «не подходят» после
  правки, это означает, что изменилось CPU-поведение, и это блокер;
- не делать «попутных» оптимизаций в коде — только то, что описано в
  задании; всё остальное помечается `# TODO(claude-code)` и
  упоминается в отчёте.

Допустимые правки в production-коде:

- замены `device=other.device` на `_like` варианты или buffer;
- добавление `register_buffer` для тензоров, которые им не были, но
  должны быть;
- использование `device` из `runtime.device` в `experiments/acm_vs_snn.py`;
- добавление `.to(device)` для тензоров, передаваемых в network.

---

## Критерии приёмки

Часть A считается принятой, когда:

- [ ] `REPORT_etap_1_recon.md` написан полностью по структуре;
- [ ] выжимка в чат не превышает 30 строк;
- [ ] все 7 разделов разведки заполнены;
- [ ] в репозитории нет никаких изменений (`git status` пустой);
- [ ] выявлены все места категории B и D (предположительно ≥ 3 в `astrocyte.py`,
      и/или `acm_snn.py`).

Часть B считается принятой, когда:

- [ ] `configs/baseline.yaml` содержит `runtime.device`;
- [ ] `utils/device.py` создан с функцией `resolve_device`;
- [ ] `tests/test_device.py` создан и проходит;
- [ ] все места категории B/D из части A исправлены;
- [ ] `tests/test_smoke.py` обогащён `test_gpu_smoke` с правильными маркерами;
- [ ] `pytest.ini` содержит маркер `gpu`;
- [ ] `pytest tests/test_smoke.py -m smoke` проходит за < 5 секунд;
- [ ] `pytest tests/test_smoke.py -m regression` проходит без правки
      эталонов в `EXPECTED_*`;
- [ ] `pytest tests/` показывает **0 failures** (skipped допустимы);
- [ ] 3 «реальных» теста переписаны под двойную экспоненту;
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
- на машине с CUDA `test_gpu_smoke` показывает расхождение CPU↔GPU > 1e-5;
- 3 «реальных» теста не получается переписать осмысленно (например,
  поведение синапса оказывается нестабильным во времени);
- какая-то из 7 «инфраструктурных» правок ломает другую логику теста;
- `git add documents/` добавляет неожиданные файлы (не PDF);
- больше 8 рабочих часов потрачено и часть B не завершена.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения.
Все изменения требований идут через пользователя в чат.*
