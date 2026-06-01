# TASK: Этап 1.5 — Система мониторинга, Волна 1

**Стадия плана:** Этап 1.5 (см. `План_внедрения_изменений-ACM-SNN (1).md`).
**Длительность:** ~6 часов активной работы + ~50 минут regression-прогон.
**Ветка:** `gpu-migration` (продолжение работы после Этапа 2).
**Контекст:** см. `CLAUDE.md`, `ТЗ_Мониторинг_Волна1.md`, `REPORT_etap_0.md`,
`REPORT_etap_1.md`, `REPORT_etap_2.md`.

---

## Зачем этот этап

После Этапов 0–2 у нас стабильная device-агностичная симуляция с защитой
от регрессий через smoke и regression тесты. Этап 1.5 строит инфраструктуру
мониторинга — модуль `monitoring/` для онлайн-накопления статистики и
аналитической визуализации. Без этого инфраструктурного слоя следующие
этапы (mGluR, dynamic gap, SNAN, split-MNIST, DvsGesture) не смогут
эффективно отслеживать поведение сети.

Реализация полностью описана в `ТЗ_Мониторинг_Волна1.md`, оно служит
**основным источником истины** по интерфейсам, форматам и алгоритмам.
Этот TASK — рабочая инструкция по тому, **как** реализовать ТЗ с учётом
текущего состояния кода (после Этапов 0–2) и принятых решений
(гранулярность коммитов, разведка перед реализацией, глубина тестов).

---

## Жёсткие границы скоупа

**Принцип 1 — нулевая инвазивность.** Существующий код экспериментов
(`experiments/*.py`) не переписывается. Мониторинг включается через
конфиг, по умолчанию `enabled: false`.

**Принцип 2 — побитовая идентичность CPU обязательна.** При
`monitoring.enabled=false` эталоны `test_fast_smoke` и числа в
`baseline_metrics.json` **не должны сдвинуться ни на бит**. Это
главный gating-критерий, см. шаг B6.

**Принцип 3 — мониторинг строго информационный.** Не модифицирует state
сети, не читает state в момент мутации, не делает `.clone()` /
`.item()` / `.cpu()` в hot-path.

**Принцип 4 — память важнее CPU.** RingBuffer pre-allocated, никаких
аллокаций в `push()`. Бюджет памяти на эксперимент — < 50 МБ.

**Принцип 5 — снапшоты переживают эксперимент.** HDF5-сериализация,
графики строятся **из снапшотов**, а не на лету.

**Скоуп — строго Волна 1.** Не делать ничего из Волны 2/3:
confusion matrix, ISI distribution, tuning curves, decoding accuracy,
BWT, FWT, RSA, ridgeplot, сравнительные heatmap, batch-режим,
TensorBoard. Если возникнет соблазн добавить «заодно» — отложить
в `# TODO(claude-code): wave-2` и упомянуть в отчёте.

---

## Структура работы — две части с жёстким чекпоинтом

- **Часть A — Разведка** (~20 минут). Только чтение, без правок.
  Цель — снять риски, специфичные для интеграции в текущий код.
- **Чекпоинт.** Сессия завершается. Пользователь возвращается к
  научному консультанту с отчётом и выжимкой.
- **Часть B — Исполнение** (~6 часов активной работы + 50 мин regression).
  Семь атомарных коммитов в строгом порядке.

---

## Часть A — Разведка

### Цель

Снять риски, специфичные для добавления нового модуля и интеграции в
текущий `acm_snn.py`.

### Что прочитать и описать

**1. Существование пакета `monitoring/` или конфликтов имён.**

```bash
ls -la monitoring/ 2>/dev/null
find . -name 'monitoring' -type d 2>/dev/null
grep -rn 'import monitoring\|from monitoring' --include='*.py' . 2>/dev/null
```

Привести в отчёт: существует ли директория, есть ли импорты. Если
существует — описать содержимое.

**2. Точная карта `acm_snn.py:step()` после Этапа 2.**

Привести в отчёте точные строки:
- где сейчас стоит `self.exc_spikes_prev.copy_(exc_spikes)`;
- где формируется и возвращается dict из `step()`;
- какие ключи возвращает `step()` сейчас (по факту).

Это нужно для шага B6 — точные якоря для вставки `monitor.update(...)`.

**3. Существование атрибутов `_step_counter`, `_current_phase`, `monitor`.**

```bash
grep -n '_step_counter\|_current_phase\|self\.monitor\b' network/acm_snn.py
```

Если хоть один из них уже существует в коде — это конфликт, требует
обсуждения. Привести в отчёт.

**4. Доступность h5py.**

```bash
python -c "import h5py; print(h5py.__version__)"
```

Должно вывести версию без ошибок. Если падает с `ImportError` —
блокер, сообщить.

**5. Базовое время прогона smoke-теста.**

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

Замерить время выполнения (по выводу pytest). Это baseline для
проверки overhead в шаге B6: после включения `monitoring.enabled=true`
прогон не должен быть медленнее более чем на 10%.

**6. Эталонные значения `test_fast_smoke` и `baseline_metrics.json`.**

Привести в отчёте текущие значения:

```
_SMOKE_EXPECTED_V_FIRST_10 = [...]  # из tests/test_smoke.py
_SMOKE_EXPECTED_TOTAL_SPIKES_E = ...
_SMOKE_EXPECTED_W_EFF_MEAN = ...
```

Из `baseline_metrics.json` — все 9 метрик `acm_snn` и 9 метрик
`snn_baseline`. Это эталон, с которым сравниваем после интеграции.

**7. Состояние ветки.**

```bash
git rev-parse --abbrev-ref HEAD
git log --oneline -15
git status --short
```

Должны быть видны коммиты Этапа 2 (`b3e1bd8` и другие). `git status`
чист, кроме известных untracked TASK-файлов.

### Что НЕ делать в части A

- не создавать никаких файлов в индексе git;
- не делать `git add`, `git commit`, `git checkout`;
- не править существующие файлы;
- не запускать regression-тест (только smoke);
- не устанавливать новые пакеты.

### Выходные артефакты части A

**1. Файл `/tmp/REPORT_etap_1_5_recon.md`** на русском, по структуре:

```markdown
# Отчёт по разведке Этапа 1.5

## 1. Состояние пакета monitoring/
<существует ли, конфликты>

## 2. Карта step() после Этапа 2
<точные номера строк для якорей>

## 3. Конфликты имён атрибутов
<список или «конфликтов нет»>

## 4. Доступность h5py
<версия, или ошибка импорта>

## 5. Базовое время smoke
<секунд>

## 6. Эталонные значения
<смок-эталоны + 18 чисел из baseline_metrics.json>

## 7. Состояние ветки
<git log + status>

## Выводы и риски
<3–5 пунктов>
```

**2. Краткая выжимка в чат пользователю** (≤ 25 строк).

### Конец части A

После написания отчёта — **остановиться**. Не выполнять ничего из
части B. Дождаться явного «ок» от пользователя.

---

## Часть B — Исполнение

### Предусловие

Часть B запускается только после явного «ок» от пользователя.
Семь атомарных коммитов в строгом порядке. После каждого коммита —
прогон соответствующих тестов. Если что-то упало — стоп, отчёт.

---

### Шаг B1 — `WelfordAccumulator` + тесты

**Файлы:** `monitoring/__init__.py`, `monitoring/welford.py`,
`tests/test_welford.py`.

**Реализация по `ТЗ_Мониторинг_Волна1.md` секция «Модуль 1».** Алгоритм
классический:

```
update(x):
    self.n += 1
    delta = x - self.mean
    self.mean += delta / self.n
    delta2 = x - self.mean      # после обновления mean
    self.M2 += delta * delta2
```

**Интерфейс**: `__init__(shape, device)`, `update(x)`, `update_batch(x)`
(заглушка для Волны 2 — подсчитать как `n` отдельных `update`),
`variance`, `std`, `reset()`, `to_dict()`, `from_dict()`.

**Тесты**:
- сравнение с numpy для случайной последовательности из 1000 чисел
  (mean и `std(ddof=1)`) в пределах `1e-10`;
- корректность для тензоров формы `(256,)` и `(256, 256)`;
- round-trip `from_dict(acc.to_dict())`;
- `variance` возвращает нулевой тензор при `n < 2`;
- `reset()` действительно сбрасывает все накопители.

**Прогон тестов:**

```bash
pytest tests/test_welford.py -v --tb=short
```

Все тесты проходят.

**Коммит B1:**

```
monitoring: add Welford online statistics accumulator
```

В теле коммита: ссылка на ТЗ секцию «Модуль 1», список тестов.

---

### Шаг B2 — `RingBuffer` + тесты

**Файлы:** `monitoring/ring_buffer.py`, `tests/test_ring_buffer.py`.

**Реализация по ТЗ секция «Модуль 2».** Pre-allocated тензор формы
`(capacity, *item_shape)` + `write_pointer` + `is_full_flag`. Никаких
списков, никаких аллокаций в `push()`.

**Интерфейс**: `__init__(capacity, item_shape, dtype, device)`,
`push(x)`, `get_ordered()`, `is_full()`, `reset()`.

**`get_ordered()` логика:**
- если `is_full=False`: вернуть `self._buffer[:write_pointer]`;
- если `is_full=True`: вернуть `torch.cat([self._buffer[write_pointer:], self._buffer[:write_pointer]])`.

**Тесты**:
- после `capacity` вызовов `push()` буфер заполнен, `get_ordered()` в
  правильном порядке;
- после `capacity * 2` вызовов `push()` буфер содержит последние
  `capacity` значений в правильном порядке;
- `push()` не выделяет новой памяти — проверка через `tracemalloc`
  (выделение после первого вызова — не более чем на 1 KB суммарно
  за следующие 100 вызовов);
- `reset()` действительно сбрасывает.

**Замечание про `tracemalloc`-тест.** Проверка должна быть **прагматичной**:
небольшая аллокация при сравнении тензоров или индексации возможна,
жёсткий ноль не требуется. Цель — поймать **регрессию** (если кто-то
случайно вставит `torch.zeros(...)` в `push()`), не доказать
теоретическую zero-allocation.

**Прогон тестов:**

```bash
pytest tests/test_ring_buffer.py -v --tb=short
```

**Коммит B2:**

```
monitoring: add fixed-capacity ring buffer
```

---

### Шаг B3 — `NetworkMonitor` + тесты

**Файлы:** `monitoring/monitor.py`, `tests/test_monitor.py`.

**Реализация по ТЗ секция «Модуль 3».** Класс координирует Welford и
RingBuffer'ы. Хранит:

- `spike_counts_exc`, `spike_counts_inh` — `torch.Tensor`;
- `voltage_stats`, `calcium_stats` — `WelfordAccumulator`;
- `weff_mean_history` — `RingBuffer` для скаляра;
- `last_spike_time_exc`, `isi_sum_exc`, `isi_count_exc` — `torch.Tensor`;
- `events` — `list[(str, int)]`;
- `spike_buffer_exc`, `voltage_buffer`, `ca_buffer` — RingBuffer'ы;
- `phase_buffer` — RingBuffer для строк (использовать numpy object dtype
  или отдельный list, в HDF5 сериализуется как vlen string);
- `total_steps` — `int`.

**Интерфейс**: `__init__(config)`, `update(state)`, `mark_event(name, step)`,
`get_summary()`, `save_snapshot(path)` (заглушка — реализуется в B4),
`load_snapshot(path)` (classmethod, заглушка), `reset()`.

**Критичный момент — `update()` при `enabled=false`.**

```python
def update(self, state: dict) -> None:
    if not self._enabled:
        return  # никаких операций, ноль overhead
    # ... основная логика
```

**Критичный момент — никаких клонов в hot-path.**

При `enabled=true` метод `update()` использует `RingBuffer.push()`,
который делает in-place копию в pre-allocated буфер. **Не вызывать**
`tensor.clone()`, `tensor.detach()`, `tensor.cpu()`, `tensor.numpy()`,
`tensor.item()` в `update()`.

**Тесты**:
- `enabled=false`: `update()` не меняет ни одного накопителя;
- `enabled=true`: один вызов `update()` обновляет `voltage_stats` и
  `calcium_stats` корректно (сравнить с numpy);
- спайк-счётчики: после серии `update()` со спайками `[1, 0, 1, ...]`
  и `[0, 1, 1, ...]` `spike_counts_exc` корректен;
- ISI: после двух спайков на нейроне 0 на шагах 5 и 15 — `isi_sum=10`,
  `isi_count=1`;
- `mark_event()` добавляет событие в `events`;
- `get_summary()` возвращает dict с ключами без падения;
- `reset()` сбрасывает всё в исходное состояние.

**Прогон тестов:**

```bash
pytest tests/test_monitor.py -v --tb=short
```

**Коммит B3:**

```
monitoring: add NetworkMonitor coordinator class
```

---

### Шаг B4 — `SnapshotWriter` / `SnapshotReader` + тесты

**Файлы:** `monitoring/snapshot.py`, `tests/test_snapshot.py`.

**Реализация по ТЗ секция «Модуль 4».** HDF5-сериализация со структурой:

```
experiment.h5
├── /metadata (attrs: timestamp, config_hash, total_steps, git_commit)
├── /accumulators
│   ├── voltage/ (n, mean, M2)
│   ├── calcium/ (n, mean, M2)
│   ├── spike_counts_exc
│   └── spike_counts_inh
├── /isi (sum, count, last_time)
├── /buffers (spikes_exc, voltage, ca, weff_mean, phase)
└── /events (names, steps)
```

**Интерфейс**:

```python
class SnapshotWriter:
    @staticmethod
    def write(monitor: NetworkMonitor, path: str) -> None: ...

class SnapshotReader:
    @staticmethod
    def read(path: str) -> NetworkMonitor: ...

    @staticmethod
    def read_summary(path: str) -> dict: ...
```

**После реализации Snapshot** — закрыть заглушки `save_snapshot()` и
`load_snapshot()` в `NetworkMonitor` (шаг B3 оставил их заглушками):
теперь они вызывают `SnapshotWriter.write` и `SnapshotReader.read`.

**Тесты**:
- round-trip: создать `NetworkMonitor`, обновить серией состояний,
  записать в `tmp_path / 'test.h5'`, прочитать в новый монитор, сравнить
  все накопители — точное совпадение;
- `read_summary()` возвращает только метаданные без буферов;
- размер файла для типичного эксперимента (1000 buffer steps,
  n_exc=256) — не более 5 МБ.

**Замечание про `phase_buffer`.** Строки переменной длины в HDF5
сохраняются через `h5py.special_dtype(vlen=str)` или `h5py.string_dtype()`.
Использовать актуальный API h5py (зависит от версии — посмотреть в части A).

**Прогон тестов:**

```bash
pytest tests/test_snapshot.py -v --tb=short
```

**Коммит B4:**

```
monitoring: add HDF5 snapshot serialisation
```

---

### Шаг B5 — L2-метрика + три графика + тесты

**Файлы:**
- `monitoring/metrics/__init__.py`, `monitoring/metrics/l2_distance.py`;
- `monitoring/plots/__init__.py`,
  `monitoring/plots/reordered_raster.py`,
  `monitoring/plots/phase_portrait.py`,
  `monitoring/plots/psth.py`;
- `tests/test_metrics.py`, `tests/test_plots.py`.

**Если суммарный объём шага B5 превышает 300 строк добавлений** — разбить
на B5a (`L2 + tests`) и B5b (`графики + tests`) с двумя коммитами.
Это эвристика для удобства ревью; при <300 строк делать одним коммитом.

**L2-метрика** — по ТЗ секция «Модуль 5». Функция
`l2_state_distance(snapshot_a, snapshot_b, components=None) -> dict`.
Норма Фробениуса нормализованная на квадратный корень из размера тензора.

**Тесты L2**:
- идентичные снимки → нулевые расстояния;
- сдвинутые на 1.0 → расстояние = 1.0 (через нормализацию);
- разные компоненты возвращаются с правильными ключами.

**Графики** — по ТЗ секция «Модуль 6». Три функции:
`plot_reordered_raster`, `plot_phase_portrait`, `plot_psth`. Каждая
читает snapshot из файла (не из памяти — это требование ТЗ
«графики строятся из снапшотов»).

**Использование Agg backend.** Все три функции вызываются в средах
без GUI. Использовать `matplotlib.use("Agg")` либо положиться на
`tests/conftest.py` (он уже это делает после Этапа 1). Внутри функций
графиков — **не делать** `plt.show()`. Возвращать `Figure`-объект.

**Тесты графиков** — полный round-trip через `tmp_path`:

```python
def test_plot_reordered_raster_roundtrip(tmp_path):
    # 1. Создать минимальный синтетический NetworkMonitor
    monitor = NetworkMonitor(minimal_config)
    for step in range(100):
        monitor.update(synthetic_state(step))

    # 2. Сохранить snapshot
    snap_path = tmp_path / "test.h5"
    SnapshotWriter.write(monitor, str(snap_path))

    # 3. Построить график
    fig = plot_reordered_raster(str(snap_path), domain_map)

    # 4. Проверить, что вернулся Figure
    import matplotlib.figure
    assert isinstance(fig, matplotlib.figure.Figure)

    # 5. Проверить, что Figure можно сохранить
    out_path = tmp_path / "raster.png"
    fig.savefig(out_path)
    assert out_path.exists()
    plt.close(fig)
```

Аналогично для `plot_phase_portrait` и `plot_psth`.

**Прогон тестов:**

```bash
pytest tests/test_metrics.py tests/test_plots.py -v --tb=short
```

**Коммит B5** (если не разбиваем):

```
monitoring: add L2 distance metric and three analytic plots
```

Или, если разбили:

```
monitoring: add L2 state distance metric
monitoring: add reordered raster, phase portrait, PSTH plots
```

---

### Шаг B6 — Интеграция + регрессия (главный gating-шаг)

Самый рисковый шаг. Реализуется поэтапно с прогоном smoke после каждого
подшага, чтобы при сдвиге эталонов сразу видеть виновника.

#### B6.1 — Добавить `_step_counter` и `_current_phase` в `ACMSNNNetwork`

В `network/acm_snn.py`:

В `__init__`:
```python
self.register_buffer("_step_counter", torch.zeros(1, dtype=torch.long))
self._current_phase: str = "unknown"
```

В `step()` в **самом начале** метода:
```python
self._step_counter += 1
```

В `reset()` (или `reset_state()` — название по факту в коде):
```python
self._step_counter.zero_()
self._current_phase = "unknown"
```

Добавить метод `set_phase(name)`:
```python
def set_phase(self, name: str) -> None:
    """Пометить начало новой фазы эксперимента."""
    self._current_phase = name
    if hasattr(self, "monitor"):
        self.monitor.mark_event(f"phase_start:{name}", int(self._step_counter.item()))
```

**Прогон smoke:**

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

**Эталоны не должны сдвинуться.** Если сдвинулись — стоп, причина в
том, что `_step_counter` каким-то образом влияет на численный путь.
Возможные источники: изменение порядка инициализации buffer'ов
(меняет seed-зависимые операции). Разобраться, обсудить.

#### B6.2 — Добавить `self.monitor` (но **не** вызывать `update`)

В `__init__`:
```python
from monitoring.monitor import NetworkMonitor
self.monitor = NetworkMonitor(config)
```

**Прогон smoke** — эталоны не сдвинулись.

Если сдвинулись — `NetworkMonitor.__init__` создаёт что-то, что меняет
порядок RNG. Разобраться.

#### B6.3 — Добавить раздел `monitoring:` в конфиги

В `configs/baseline.yaml` и `configs/default_config2.yaml`:

```yaml
monitoring:
  enabled: false           # выключено по умолчанию
  buffer_size: 1000        # последние 1000 шагов
  record_voltage: true
  record_isi: true
  snapshot_path: null      # автогенерация по имени эксперимента
```

**Прогон smoke** — эталоны не сдвинулись.

#### B6.4 — Вызвать `monitor.update(...)` в `step()`

В `network/acm_snn.py:step()` **в конце метода**, после `self.exc_spikes_prev.copy_(...)`
и `self.inh_spikes_prev.copy_(...)`, **до** возврата dict:

```python
self.monitor.update({
    'exc_spikes': exc_spikes,
    'inh_spikes': inh_spikes,
    'exc_v': self.exc_neurons.v,
    'ca': self.astrocytes.ca,
    'a_astro': self.astrocytes.a_astro,
    'w_eff': self.syn_exc_exc.w_eff,
    'w_base': self.syn_exc_exc.w_base,
    'step': int(self._step_counter.item()),
    'phase': self._current_phase,
})
```

**Замечание про `int(self._step_counter.item())`.** Это **синхронизация**
на GPU. Это допустимо здесь только потому, что:
1. `_step_counter` — `torch.long` shape `(1,)`, `.item()` дешёвый;
2. вызов внутри `monitor.update()` гейтится через `if not self._enabled: return`,
   при выключенном мониторинге `.item()` не вызывается.

Альтернатива — передавать `_step_counter` как тензор, конвертация в
int только внутри `update()` после `enabled` check. **Использовать
эту альтернативу:**

```python
self.monitor.update({
    ...,
    'step_tensor': self._step_counter,  # тензор, не int
    'phase': self._current_phase,
})
```

И в `NetworkMonitor.update()`:
```python
def update(self, state: dict) -> None:
    if not self._enabled:
        return
    step = int(state['step_tensor'].item())  # синхронизация только при enabled=true
    # ...
```

**Прогон smoke с `monitoring.enabled=false`** (как в `baseline.yaml`):
```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

**Эталоны не должны сдвинуться** — мониторинг выключен, `update()`
делает ранний return. Если сдвинулись — где-то в `update()` есть
операция вне `if not enabled` гейта. Разобраться.

#### B6.5 — Замер overhead с `monitoring.enabled=true`

Создать временный конфиг `/tmp/baseline_with_monitoring.yaml` —
копия `baseline.yaml` с `monitoring.enabled=true`. Запустить
smoke-тест дважды (с выключенным и включённым мониторингом):

```bash
# Замер baseline
time pytest tests/test_smoke.py -m smoke -v
# Замер с мониторингом
MONITORING_CONFIG=/tmp/baseline_with_monitoring.yaml \
    time pytest tests/test_smoke.py -m smoke -v
```

**Замечание.** `test_fast_smoke` сейчас читает `configs/baseline.yaml`.
Чтобы запустить его с включённым мониторингом без правки теста —
проще всего временно заменить `enabled: false` на `enabled: true` в
`configs/baseline.yaml`, запустить smoke, замерить, **вернуть на
`false`**.

**Альтернатива (предпочтительная)** — не трогать конфиг, а написать
маленький скрипт `scripts/measure_monitoring_overhead.py`:

```python
import time, torch
from utils.config import load_config
from network.acm_snn import ACMSNNNetwork

config = load_config("configs/baseline.yaml")
config["monitoring"]["enabled"] = False

n_runs = 3
times_off = []
for _ in range(n_runs):
    torch.manual_seed(42)
    net = ACMSNNNetwork(config)
    inp = torch.zeros(1000, config["network"]["n_input"])
    inp[::10, 0] = 1.0
    t0 = time.time()
    net.run(inp, learn=True)
    times_off.append(time.time() - t0)

config["monitoring"]["enabled"] = True
times_on = []
for _ in range(n_runs):
    torch.manual_seed(42)
    net = ACMSNNNetwork(config)
    inp = torch.zeros(1000, config["network"]["n_input"])
    inp[::10, 0] = 1.0
    t0 = time.time()
    net.run(inp, learn=True)
    times_on.append(time.time() - t0)

t_off = sum(times_off) / n_runs
t_on = sum(times_on) / n_runs
overhead_pct = (t_on - t_off) / t_off * 100
print(f"Off: {t_off:.3f}s, On: {t_on:.3f}s, Overhead: {overhead_pct:.1f}%")
assert overhead_pct < 10, f"Overhead {overhead_pct:.1f}% exceeds 10% target"
```

Сохранить результат в `REPORT_etap_1_5.md`. Если overhead >10% —
не блокер, но повод для обсуждения. Скрипт скоммитить вместе с
интеграцией.

#### B6.6 — Финальная регрессия

```bash
pytest tests/test_smoke.py -m regression -v --tb=short
```

**`baseline_metrics.json` не должен сдвинуться.** Все 18 чисел совпадают
с эталоном с точностью `1e-6`.

#### B6.7 — Полный прогон pytest

```bash
pytest tests/ -v --tb=short
```

Должно быть 0 failures (skipped допустимы — `test_gpu_smoke`,
deselected — regression).

#### Коммит B6

```
monitoring: integrate NetworkMonitor into ACMSNNNetwork
```

В теле коммита:
- `network/acm_snn.py`: add `_step_counter` register_buffer,
  `_current_phase` attribute, `set_phase()` method, monitor instance
  in `__init__`, `monitor.update(...)` call at end of `step()`
- `configs/baseline.yaml`, `configs/default_config2.yaml`: add
  `monitoring:` section, `enabled: false` by default
- `scripts/measure_monitoring_overhead.py`: overhead measurement script
- Smoke and regression pass without baseline drift; overhead at
  `enabled=true` measured at X.X%

---

### Шаг B7 — README + отчёт

**Файлы:** `monitoring/README.md`, `REPORT_etap_1_5.md`.

**`monitoring/README.md`** — короткий справочник для пользователя
(2–3 страницы):

```markdown
# Monitoring module — Wave 1

## Overview
Краткое описание назначения модуля.

## Quick start
```python
from network.acm_snn import ACMSNNNetwork
from utils.config import load_config

config = load_config("configs/baseline.yaml")
config["monitoring"]["enabled"] = True

net = ACMSNNNetwork(config)
net.set_phase("pattern_A")
# ... прогон ...
net.monitor.save_snapshot("results/exp.h5")
```

## Snapshot analysis
```python
from monitoring.plots.reordered_raster import plot_reordered_raster
fig = plot_reordered_raster("results/exp.h5", domain_map=...)
fig.savefig("raster.png")
```

## Module map
- `welford.py` — online mean/variance
- `ring_buffer.py` — fixed-capacity buffer
- `monitor.py` — NetworkMonitor coordinator
- `snapshot.py` — HDF5 read/write
- `metrics/l2_distance.py` — state comparison
- `plots/` — three analytic plots

## What's NOT in Wave 1
Confusion matrix, ISI distribution, decoding accuracy, BWT/FWT —
all deferred to Wave 2 (see ТЗ Wave 2 when written).
```

**`REPORT_etap_1_5.md`** на русском по структуре:

```markdown
# Отчёт по выполнению Этапа 1.5

## Что сделано
<пункты с галочками по 7 шагам>

## Структура модуля monitoring/
<дерево файлов>

## Тесты
| Файл тестов | Тестов | Время | Результат |
|---|---|---|---|
| test_welford.py | N | ... | PASS |
| test_ring_buffer.py | N | ... | PASS |
| test_monitor.py | N | ... | PASS |
| test_snapshot.py | N | ... | PASS |
| test_metrics.py | N | ... | PASS |
| test_plots.py | N | ... | PASS |
| test_smoke.py (smoke) | 1 | ... | PASS, эталоны без сдвига |
| test_smoke.py (regression) | 1 | ... | PASS, baseline без сдвига |

## Замер overhead
- `enabled=false`: <X> сек (3 прогона, среднее)
- `enabled=true`: <Y> сек
- Overhead: <Z>% (target < 10%)

## Coverage модуля monitoring/
<если запустили pytest-cov, привести; иначе — пропустить>

## Найденные дефекты (TODO для следующих этапов)

| Файл, строка | Проблема | Этап |
|---|---|---|

## Что НЕ сделано и почему
- Волна 2 (confusion matrix, ISI dist, decoding, BWT, FWT) —
  отложена в `ТЗ_Мониторинг_Волна2.md`, когда будет написан.
- TensorBoard-интеграция — опционально в Волне 3.
- Batch-режим в Welford/RingBuffer — заглушка `update_batch()`,
  полная реализация в Волне 2 после этапа 7 (батчирование).

## Готовность к Этапу 5 (mGluR)
<да / нет / условно>
```

**Коммит B7:**

```
docs: add monitoring README and etap-1.5 completion report
```

---

## Что НЕ делать в части B

Категорически:

- не реализовывать ничего из Волны 2/3 (см. секцию «Чего ТЗ не покрывает»);
- не менять формулы LIF, AMPA/GABA, Ca²⁺, gap junctions, STDP;
- не менять эталоны `_SMOKE_EXPECTED_*` или числа в `baseline_metrics.json`;
- не делать `git push`;
- не сливать в `main`;
- не добавлять зависимости вне списка из `CLAUDE.md`;
- не переписывать `experiments/*.py` (стенды НИР);
- не вызывать `tensor.clone()`, `tensor.item()`, `tensor.cpu()`,
  `tensor.numpy()` внутри `NetworkMonitor.update()` при `enabled=true`
  (только in-place операции через RingBuffer);
- не делать «попутных» оптимизаций.

Допустимые правки:

- создание нового пакета `monitoring/`;
- создание новых тестовых файлов в `tests/`;
- добавление `_step_counter`, `_current_phase`, `set_phase()`,
  `self.monitor` в `ACMSNNNetwork`;
- добавление вызова `self.monitor.update(...)` в `step()` после
  copy-блока spikes_prev;
- добавление раздела `monitoring:` в конфиги;
- скрипт измерения overhead в `scripts/`.

---

## Критерии приёмки

Часть A считается принятой, когда:

- [ ] `REPORT_etap_1_5_recon.md` написан полностью по структуре;
- [ ] выжимка в чат не превышает 25 строк;
- [ ] подтверждено отсутствие конфликтов имён (`monitoring/`, атрибуты);
- [ ] подтверждена доступность h5py;
- [ ] базовое время smoke зафиксировано;
- [ ] эталоны зафиксированы;
- [ ] `git status` чист (только TASK-файлы untracked).

Часть B считается принятой, когда:

- [ ] Пакет `monitoring/` создан со всей структурой по ТЗ;
- [ ] 6 файлов тестов созданы и все проходят;
- [ ] `pytest tests/test_welford.py` — все тесты passed, Welford
      совпадает с numpy в пределах `1e-10`;
- [ ] `pytest tests/test_ring_buffer.py` — все тесты passed;
- [ ] `pytest tests/test_monitor.py` — все тесты passed;
- [ ] `pytest tests/test_snapshot.py` — round-trip работает;
- [ ] `pytest tests/test_metrics.py` — L2 работает корректно;
- [ ] `pytest tests/test_plots.py` — три графика строятся через round-trip;
- [ ] `ACMSNNNetwork` имеет `_step_counter`, `_current_phase`,
      `set_phase()`, `self.monitor`;
- [ ] `monitor.update(...)` вызывается в конце `step()`;
- [ ] Раздел `monitoring:` добавлен в `baseline.yaml` И `default_config2.yaml`;
- [ ] `pytest tests/test_smoke.py -m smoke` проходит после каждого
      подшага B6 без правки эталонов;
- [ ] `pytest tests/test_smoke.py -m regression` проходит без правки
      `baseline_metrics.json`;
- [ ] `pytest tests/` показывает 0 failures;
- [ ] Overhead `enabled=true` измерен и зафиксирован в отчёте;
- [ ] 7 атомарных коммитов созданы (или 8 если B5 разбит);
- [ ] `monitoring/README.md` создан;
- [ ] `REPORT_etap_1_5.md` создан, на русском, по структуре;
- [ ] push не сделан.

---

## Если что-то пошло не так

Любая из ситуаций ниже — **повод остановиться и сообщить пользователю**:

- эталоны `_SMOKE_EXPECTED_*` смещаются на любом подшаге B6;
- `baseline_metrics.json` сдвигается после B6.6;
- h5py не импортируется в окружении (часть A);
- `phase_buffer` (vlen string) не сериализуется/десериализуется
  корректно — нужно решение по альтернативному формату;
- overhead `enabled=true` превышает 10% — не блокер, но повод
  обсудить, нет ли лишних операций в `update()`;
- какой-то тест из `tests/test_*.py` (не из smoke/regression)
  падает — разбираться;
- Welford расходится с numpy больше чем на `1e-10` — численная
  ошибка в реализации, разбираться;
- больше 8 рабочих часов потрачено на часть B без regression —
  возможен скрытый блок, обсудить;
- внутренние конфликты в задании или ТЗ.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения.
Все изменения требований идут через пользователя в чат.*
