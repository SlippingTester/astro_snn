# TASK: Этап 1.5 — Система мониторинга, Волна 1 (v2, часть B)

**Стадия плана:** Этап 1.5, часть B (см. `План_внедрения_изменений-ACM-SNN (1).md`).
**Версия:** v2 — переписано после выполнения части A и анализа `REPORT_etap_1_5_recon.md`.
**Длительность:** ~6 часов активной работы + ~50 минут regression-прогон.
**Ветка:** `gpu-migration` (продолжение работы после Этапа 2).
**Контекст:** см. `CLAUDE.md`, `ТЗ_Мониторинг_Волна1.md` (источник истины
по интерфейсам), `REPORT_etap_0.md`, `REPORT_etap_1.md`,
`REPORT_etap_2.md`, `REPORT_etap_1_5_recon.md`.

---

## Что изменилось в v2 относительно исходного задания

После части A установлены факты, потребовавшие правок:

1. **`phase_buffer` НЕ реализуется как RingBuffer.** Фазы эксперимента
   меняются редко (несколько раз за прогон), хранить их как буфер
   фиксированной длины со строками — избыточно. Вместо этого фазы
   живут в `events` (event log), который уже есть в архитектуре.
   Функция-помощник `get_phase_at_step(step, events) -> str` восстанавливает
   фазу для любого шага через interval lookup. Это упрощает `RingBuffer`
   (он остаётся строго про `torch.Tensor`) и устраняет проблему сериализации
   строк переменной длины как буфера.

2. **`NetworkMonitor` имеет fail-safe дефолты.** Если в `config` нет ключа
   `monitoring`, монитор использует встроенные дефолты
   `{enabled: false, buffer_size: 1000, record_voltage: true,
   record_isi: true, snapshot_path: null}`. Это защита от старых конфигов
   без секции (например, минимальные YAML экспериментов). Параллельно
   секция `monitoring:` явно добавляется в `configs/baseline.yaml` и
   `configs/default_config2.yaml` для прозрачности.

3. **Якоря для интеграции уточнены.** Точка вставки `monitor.update(...)`
   в `step()` — строка 279 (между `inh_spikes_prev.copy_(inh_spikes)`
   на L278 и `return {` на L280). Метод сброса в `ACMSNNNetwork` называется
   `reset` (не `reset_state`). Все нужные атрибуты — `astrocytes.a_astro`,
   `astrocytes.n_astrocytes`, `syn_exc_exc.w_eff`, `syn_exc_exc.w_base` —
   доступны.

4. **`step` в `update()` передаётся как тензор.** Для сохранения
   принципа Этапа 2 «никаких `.item()` в hot-path при нормальном
   использовании», `_step_counter` передаётся как тензор; конвертация
   в Python-int делается **внутри** `update()` после `if not enabled: return`.

5. **Конфликтов имён нет** — `_step_counter`, `_current_phase`, `monitor`,
   `set_phase` свободны. h5py 3.16 доступен, `string_dtype()` работает
   (но для фаз через events это уже не критично).

6. **Бaseline время smoke = 4.54 сек.** Это контрольная точка для проверки
   overhead в шаге B6.5: цель — рост не более 10% (≤ 5.0 сек).

---

## Цели части B

1. Создать пакет `monitoring/` со всей структурой по `ТЗ_Мониторинг_Волна1.md`.
2. Реализовать 6 модулей: Welford, RingBuffer, NetworkMonitor, Snapshot,
   L2-метрика, три графика. Покрыть тестами.
3. Интегрировать `NetworkMonitor` в `ACMSNNNetwork` без сдвига эталонов.
4. Замерить overhead с `enabled=true` и убедиться, что < 10%.
5. Зафиксировать результат в `REPORT_etap_1_5.md`.

---

## Жёсткие границы скоупа

- **Побитовая идентичность CPU обязательна** при `enabled=false`.
  Эталоны `_SMOKE_EXPECTED_*` и числа в `baseline_metrics.json` не сдвигаются.
- **Никаких клонов/синхронизаций в `update()` при `enabled=true`.**
  `RingBuffer.push()` использует in-place `copy_()` в pre-allocated
  буфер. Не вызывать `tensor.clone()`, `tensor.item()`, `tensor.cpu()`,
  `tensor.numpy()` внутри `update()`.
- **Скоуп строго Волна 1.** Не делать ничего из Волны 2/3:
  confusion matrix, ISI distribution, decoding accuracy, BWT, FWT, RSA,
  ridgeplot, batch-режим, TensorBoard. При искушении — `# TODO(claude-code): wave-2`.
- **`experiments/*.py` не трогать** (стенды НИР). Они должны продолжить
  работать с дефолтами в `NetworkMonitor`.

---

## Структура работы — 7 атомарных коммитов

| Шаг | Коммит | Что включает |
|-----|--------|--------------|
| B1 | `monitoring: add Welford online statistics accumulator` | `monitoring/__init__.py`, `monitoring/welford.py`, `tests/test_welford.py` |
| B2 | `monitoring: add fixed-capacity ring buffer` | `monitoring/ring_buffer.py`, `tests/test_ring_buffer.py` |
| B3 | `monitoring: add NetworkMonitor coordinator class` | `monitoring/monitor.py`, `tests/test_monitor.py` |
| B4 | `monitoring: add HDF5 snapshot serialisation` | `monitoring/snapshot.py`, `tests/test_snapshot.py` |
| B5 | `monitoring: add L2 distance metric and three analytic plots` | `monitoring/metrics/`, `monitoring/plots/`, `tests/test_metrics.py`, `tests/test_plots.py` |
| B6 | `monitoring: integrate NetworkMonitor into ACMSNNNetwork` | `network/acm_snn.py`, `configs/baseline.yaml`, `configs/default_config2.yaml`, `scripts/measure_monitoring_overhead.py` |
| B7 | `docs: add monitoring README and etap-1.5 completion report` | `monitoring/README.md`, `REPORT_etap_1_5.md` |

После каждого коммита — соответствующие тесты должны проходить.
В конце B6 — полный regression-прогон.

Если суммарный объём шага B5 превышает 300 строк добавлений — разбить
на B5a (`monitoring: add L2 state distance metric`) и B5b (`monitoring:
add reordered raster, phase portrait, PSTH plots`). Это эвристика для
удобства ревью.

---

## Шаг B1 — `WelfordAccumulator`

**Файлы:** `monitoring/__init__.py` (пустой или с экспортами),
`monitoring/welford.py`, `tests/test_welford.py`.

**Реализация по `ТЗ_Мониторинг_Волна1.md` секция «Модуль 1».** Алгоритм:

```
update(x):
    self.n += 1
    delta = x - self.mean
    self.mean += delta / self.n
    delta2 = x - self.mean      # после обновления mean
    self.M2 += delta * delta2
```

**Интерфейс:** `__init__(shape, device)`, `update(x)`, `update_batch(x)`
(заглушка для Волны 2 — внутри последовательно вызывает `update` для
каждого элемента батча), `variance` (несмещённая, `M2/(n-1)`),
`std`, `reset()`, `to_dict()`, `from_dict()`.

**`update_batch(x)` для Волны 1.** Поскольку батч-режим в полной
реализации — это Волна 2, здесь — простая заглушка-обёртка:

```python
def update_batch(self, x: torch.Tensor) -> None:
    """Заглушка для Волны 2. Сейчас — последовательные update()."""
    for i in range(x.shape[0]):
        self.update(x[i])
```

В докстринге явно отметить «# TODO(claude-code): wave-2 — proper batched Welford».

**Тесты (`tests/test_welford.py`):**

- `test_welford_matches_numpy_scalar`: 1000 случайных скаляров,
  сравнить `acc.mean` с `np.mean`, `acc.std` с `np.std(ddof=1)` —
  оба в пределах `1e-10`;
- `test_welford_matches_numpy_vector`: 1000 случайных тензоров формы
  `(256,)`, сравнить с numpy по элементам в пределах `1e-10`;
- `test_welford_matrix_shape`: тензоры `(256, 256)`, проверка корректности;
- `test_welford_serialization_roundtrip`: `from_dict(acc.to_dict())` —
  все поля совпадают с исходным;
- `test_welford_variance_when_n_lt_2`: при `n=0` и `n=1` `variance`
  возвращает нулевой тензор той же формы;
- `test_welford_reset`: после `reset()` все поля как в свежесозданном
  объекте.

**Прогон:**

```bash
pytest tests/test_welford.py -v --tb=short
```

Все тесты passed.

---

## Шаг B2 — `RingBuffer`

**Файлы:** `monitoring/ring_buffer.py`, `tests/test_ring_buffer.py`.

**Реализация по ТЗ секция «Модуль 2».** Pre-allocated тензор формы
`(capacity, *item_shape)` + `_write_pointer: int` + `_is_full: bool`.

**Интерфейс:** `__init__(capacity, item_shape, dtype, device)`,
`push(x)`, `get_ordered()`, `is_full()`, `reset()`.

**Реализация `push(x)`:**

```python
def push(self, x: torch.Tensor) -> None:
    self._buffer[self._write_pointer].copy_(x)  # in-place, без аллокации
    self._write_pointer = (self._write_pointer + 1) % self._capacity
    if self._write_pointer == 0:
        self._is_full = True
```

**Реализация `get_ordered()`:**

```python
def get_ordered(self) -> torch.Tensor:
    if not self._is_full:
        return self._buffer[:self._write_pointer]
    # Циклически: сначала "старая" часть от write_pointer до конца,
    # потом "новая" часть от начала до write_pointer
    return torch.cat([
        self._buffer[self._write_pointer:],
        self._buffer[:self._write_pointer],
    ])
```

**Тесты (`tests/test_ring_buffer.py`):**

- `test_ring_buffer_partial_fill`: после 3 `push()` в буфер capacity=10,
  `get_ordered()` возвращает 3 значения в правильном порядке;
- `test_ring_buffer_full_fill`: после 10 `push()` в буфер capacity=10,
  `is_full()=True`, `get_ordered()` возвращает 10 значений;
- `test_ring_buffer_overflow`: после 25 `push()` в буфер capacity=10,
  `get_ordered()` возвращает последние 10 значений в правильном порядке
  (например, `tensor([15, 16, 17, ..., 24])`);
- `test_ring_buffer_reset`: после `reset()` `is_full()=False`,
  `get_ordered()` возвращает пустой тензор;
- `test_ring_buffer_no_alloc_in_push`: тест через `tracemalloc` —
  вызвать `push()` 100 раз после прогрева, **прирост памяти** не более
  1 KB (прагматичный порог; не доказываем zero-alloc, ловим регрессию):

```python
def test_ring_buffer_no_alloc_in_push():
    rb = RingBuffer(capacity=100, item_shape=(64,))
    x = torch.randn(64)
    # Прогрев — первые вызовы могут аллоцировать (cache lines, и т. д.)
    for _ in range(10):
        rb.push(x)

    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    for _ in range(100):
        rb.push(x)
    snap2 = tracemalloc.take_snapshot()
    tracemalloc.stop()

    diff = sum(s.size for s in snap2.compare_to(snap1, 'lineno'))
    assert diff < 1024, f"push() allocated {diff} bytes over 100 calls"
```

**Прогон:**

```bash
pytest tests/test_ring_buffer.py -v --tb=short
```

---

## Шаг B3 — `NetworkMonitor`

**Файлы:** `monitoring/monitor.py`, `tests/test_monitor.py`.

**Реализация по ТЗ секция «Модуль 3»** с двумя правками v2:

### Правка 3.1 — Fail-safe дефолты

```python
_DEFAULT_MONITORING_CONFIG = {
    "enabled": False,
    "buffer_size": 1000,
    "record_voltage": True,
    "record_isi": True,
    "snapshot_path": None,
}

class NetworkMonitor:
    def __init__(self, config: dict):
        # Извлекаем секцию monitoring с fail-safe дефолтами
        mon_cfg = {**_DEFAULT_MONITORING_CONFIG, **config.get("monitoring", {})}

        self._enabled = mon_cfg["enabled"]
        self._buffer_size = mon_cfg["buffer_size"]
        self._record_voltage = mon_cfg["record_voltage"]
        self._record_isi = mon_cfg["record_isi"]
        self._snapshot_path = mon_cfg["snapshot_path"]

        # Размеры из основной конфигурации
        n_exc = config["network"]["n_excitatory"]
        n_inh = config["network"]["n_inhibitory"]
        # n_astrocytes вычисляется из домена
        domain_size = config["astrocytes"]["domain_size"]
        n_astro = (n_exc // domain_size**2)  # квадратная решётка

        # Накопители
        self.spike_counts_exc = torch.zeros(n_exc, dtype=torch.long)
        self.spike_counts_inh = torch.zeros(n_inh, dtype=torch.long)
        self.voltage_stats = WelfordAccumulator(shape=(n_exc,))
        self.calcium_stats = WelfordAccumulator(shape=(n_astro,))
        self.weff_mean_history = RingBuffer(self._buffer_size, item_shape=())
        self.last_spike_time_exc = torch.full((n_exc,), -1, dtype=torch.long)
        self.isi_sum_exc = torch.zeros(n_exc, dtype=torch.float32)
        self.isi_count_exc = torch.zeros(n_exc, dtype=torch.long)

        # События — фазы хранятся здесь (правка v2: phase_buffer убран)
        self.events: list[tuple[str, int]] = []

        # Кольцевые буферы для последних N шагов
        self.spike_buffer_exc = RingBuffer(self._buffer_size, item_shape=(n_exc,))
        self.voltage_buffer = RingBuffer(self._buffer_size, item_shape=(n_exc,))
        self.ca_buffer = RingBuffer(self._buffer_size, item_shape=(n_astro,))

        self.total_steps = 0
```

### Правка 3.2 — Фазы через events, без `phase_buffer`

В отчёте разведки решено: фазы меняются редко, хранить их каждый шаг
избыточно. Вместо `phase_buffer` (которого больше нет) есть два механизма:

1. `events` — list событий, в том числе `("phase_start:pattern_A", 100)`.
2. Функция-помощник `get_phase_at_step(step, events) -> str` — восстановить
   активную фазу для любого шага через interval lookup.

```python
def get_phase_at_step(step: int, events: list[tuple[str, int]]) -> str:
    """Восстановить активную фазу на момент шага step.

    Алгоритм: найти последнее событие 'phase_start:X' с шагом ≤ step.
    Возвращает 'unknown' если ни одного phase_start не было до step.
    """
    active = "unknown"
    for name, ev_step in events:
        if not name.startswith("phase_start:"):
            continue
        if ev_step > step:
            break
        active = name[len("phase_start:"):]
    return active
```

Эта функция — top-level в `monitoring/monitor.py`, не метод класса.
Используется в графиках для аннотирования траектории.

### Правка 3.3 — `update()` с тензорным `step`

```python
def update(self, state: dict) -> None:
    """Обновить статистики и буферы.

    Ожидаемые ключи в state:
        'exc_spikes', 'inh_spikes', 'exc_v', 'ca', 'a_astro',
        'w_eff', 'w_base', 'step_tensor' (torch.long, shape (1,)),
        'phase' (str)

    При enabled=False — ранний return без операций.
    """
    if not self._enabled:
        return

    # Конвертация step только при enabled=true (одна синхронизация на шаг)
    step = int(state["step_tensor"].item())
    self.total_steps = step

    # ... основная логика обновления накопителей ...
```

**Интерфейс полностью:** `__init__(config)`, `update(state)`,
`mark_event(name, step)`, `get_summary()`, `save_snapshot(path=None)`
(заглушка до B4 — `raise NotImplementedError("Implemented in B4")`),
`load_snapshot(path)` (classmethod, заглушка), `reset()`.

**Тесты (`tests/test_monitor.py`):**

- `test_monitor_init_with_config`: монитор создаётся, накопители имеют
  правильные формы;
- `test_monitor_init_without_monitoring_section`: создаётся даже без
  ключа `monitoring` в конфиге, использует дефолты, `_enabled=False`;
- `test_monitor_update_disabled_is_noop`: при `enabled=False` после
  `update()` все счётчики и буферы как при инициализации;
- `test_monitor_update_enabled_updates_stats`: при `enabled=True` после
  серии `update()` `voltage_stats.mean` совпадает с numpy;
- `test_monitor_spike_counts`: после серии `update()` со спайками
  `[1, 0, 1, ...]` `spike_counts_exc[0]` корректен;
- `test_monitor_isi`: два спайка на нейроне 0 на шагах 5 и 15 →
  `isi_sum_exc[0]=10`, `isi_count_exc[0]=1`;
- `test_monitor_mark_event`: `mark_event("phase_start:A", 100)` добавляет
  кортеж в `events`;
- `test_monitor_reset`: после `reset()` всё в исходном состоянии;
- `test_get_phase_at_step`: события
  `[("phase_start:A", 100), ("phase_start:B", 500), ("phase_start:A", 1000)]`
  → для step=50 возвращает "unknown", для step=200 — "A", для step=600 — "B",
  для step=1500 — "A".

**Прогон:**

```bash
pytest tests/test_monitor.py -v --tb=short
```

---

## Шаг B4 — Snapshot (HDF5)

**Файлы:** `monitoring/snapshot.py`, `tests/test_snapshot.py`.

**Реализация по ТЗ секция «Модуль 4»** с правкой v2 — в `/buffers`
**нет** `phase`-ветки. Структура HDF5:

```
experiment.h5
├── /metadata (attrs: timestamp, config_hash, total_steps, git_commit)
├── /accumulators
│   ├── voltage/ (n, mean, M2)
│   ├── calcium/ (n, mean, M2)
│   ├── spike_counts_exc
│   └── spike_counts_inh
├── /isi (sum, count, last_time)
├── /buffers
│   ├── spikes_exc (capacity, n_exc)
│   ├── voltage (capacity, n_exc)
│   ├── ca (capacity, n_astro)
│   └── weff_mean (capacity,)
└── /events
    ├── names (n_events,)  # vlen string через h5py.string_dtype()
    └── steps (n_events,)  # int64
```

**Интерфейс:**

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

**После реализации Snapshot** — заглушки `save_snapshot()` и
`load_snapshot()` в `NetworkMonitor` (из B3) **закрыть**:

```python
def save_snapshot(self, path: str | None = None) -> str:
    final_path = path or self._snapshot_path
    if final_path is None:
        raise ValueError("snapshot_path not configured and no path argument given")
    SnapshotWriter.write(self, final_path)
    return final_path

@classmethod
def load_snapshot(cls, path: str) -> 'NetworkMonitor':
    return SnapshotReader.read(path)
```

**Сериализация vlen strings:**

```python
import h5py
str_dtype = h5py.string_dtype(encoding='utf-8')
events_group = f.create_group("events")
names = [name for name, _ in monitor.events]
steps = [step for _, step in monitor.events]
events_group.create_dataset("names", data=names, dtype=str_dtype)
events_group.create_dataset("steps", data=steps, dtype='int64')
```

**Тесты (`tests/test_snapshot.py`):**

- `test_snapshot_roundtrip`: создать `NetworkMonitor`, обновить серией
  состояний (минимум 100 шагов), записать в `tmp_path / "test.h5"`,
  прочитать в новый монитор через `SnapshotReader.read()`, сравнить:
  - `voltage_stats.mean` побитово совпадает;
  - `calcium_stats.mean` побитово совпадает;
  - `spike_counts_exc` совпадает;
  - `events` совпадает (список кортежей);
  - буферы совпадают;
- `test_snapshot_read_summary`: `read_summary()` возвращает только
  метаданные без буферов;
- `test_snapshot_size`: для типичного эксперимента (1000 buffer steps,
  n_exc=256, n_astro=16) размер файла < 5 МБ;
- `test_snapshot_with_events`: события с строками и int'ами
  сериализуются и десериализуются корректно (включая UTF-8 строки).

**Прогон:**

```bash
pytest tests/test_snapshot.py -v --tb=short
```

---

## Шаг B5 — L2-метрика и три графика

**Файлы:**
- `monitoring/metrics/__init__.py`, `monitoring/metrics/l2_distance.py`;
- `monitoring/plots/__init__.py`,
  `monitoring/plots/reordered_raster.py`,
  `monitoring/plots/phase_portrait.py`,
  `monitoring/plots/psth.py`;
- `tests/test_metrics.py`, `tests/test_plots.py`.

**Если суммарный объём > 300 строк добавлений** — разбить на B5a (метрика +
тесты) и B5b (графики + тесты), два коммита.

### L2-метрика (по ТЗ секция «Модуль 5»)

```python
def l2_state_distance(
    snapshot_a: dict,
    snapshot_b: dict,
    components: list[str] | None = None,
) -> dict[str, float]:
    """L2-расстояние между двумя состояниями.

    Нормализация: ‖a - b‖ / sqrt(размер тензора), чтобы сравнивать
    компоненты разной размерности.
    """
    if components is None:
        components = ['w_base', 'w_eff', 'ca', 'voltage_mean']

    result = {}
    for c in components:
        a = snapshot_a[c]
        b = snapshot_b[c]
        diff = (a - b).flatten()
        result[c] = (torch.norm(diff) / (diff.numel() ** 0.5)).item()
    return result
```

**Тесты L2 (`tests/test_metrics.py`):**

- `test_l2_identical_zero`: идентичные снимки → все расстояния 0;
- `test_l2_constant_shift`: сдвиг всех значений на 1.0 → расстояние 1.0;
- `test_l2_components_filter`: указанные компоненты возвращаются с
  правильными ключами;
- `test_l2_default_components`: при `components=None` используются дефолты.

### Графики (по ТЗ секция «Модуль 6»)

Три функции, каждая читает snapshot из файла. Внутри **не** делать
`plt.show()`. Возвращать `Figure`-объект.

В графиках, использующих фазы (phase_portrait, psth), применять
`get_phase_at_step()` из `monitor.py` для аннотирования.

**Тесты графиков (`tests/test_plots.py`)** — полный round-trip через
`tmp_path`:

```python
def _make_synthetic_snapshot(tmp_path: Path) -> str:
    """Помощник: создаёт минимальный snapshot для тестирования графиков."""
    config = {
        "network": {"n_excitatory": 64, "n_inhibitory": 16, "n_input": 16},
        "astrocytes": {"domain_size": 4},
        "monitoring": {"enabled": True, "buffer_size": 100},
    }
    monitor = NetworkMonitor(config)
    monitor.mark_event("phase_start:pattern_A", 0)

    n_exc, n_astro = 64, 4
    for step in range(50):
        spikes = torch.bernoulli(torch.full((n_exc,), 0.1))
        monitor.update({
            'exc_spikes': spikes,
            'inh_spikes': torch.bernoulli(torch.full((16,), 0.1)),
            'exc_v': torch.randn(n_exc) * 5 - 65,
            'ca': torch.rand(n_astro) * 0.5,
            'a_astro': torch.zeros(n_astro),
            'w_eff': torch.full((n_exc, n_exc), 0.5),
            'w_base': torch.full((n_exc, n_exc), 0.5),
            'step_tensor': torch.tensor([step]),
            'phase': "pattern_A",
        })

    monitor.mark_event("phase_start:pattern_B", 25)

    snap_path = tmp_path / "synthetic.h5"
    monitor.save_snapshot(str(snap_path))
    return str(snap_path)


def test_plot_reordered_raster_roundtrip(tmp_path):
    snap_path = _make_synthetic_snapshot(tmp_path)
    domain_map = torch.arange(64) // 4  # 16 нейронов на 4 домена
    fig = plot_reordered_raster(snap_path, domain_map)

    import matplotlib.figure
    assert isinstance(fig, matplotlib.figure.Figure)

    out_path = tmp_path / "raster.png"
    fig.savefig(out_path)
    assert out_path.exists()
    plt.close(fig)


def test_plot_phase_portrait_roundtrip(tmp_path):
    snap_path = _make_synthetic_snapshot(tmp_path)
    fig = plot_phase_portrait(snap_path, x_var="ca", y_var="weff_mean")
    assert isinstance(fig, matplotlib.figure.Figure)
    fig.savefig(tmp_path / "phase.png")
    plt.close(fig)


def test_plot_psth_roundtrip(tmp_path):
    snap_path = _make_synthetic_snapshot(tmp_path)
    fig = plot_psth(snap_path, event_name="phase_start:pattern_B",
                     window_pre_ms=50, window_post_ms=100, bin_size_ms=10)
    assert isinstance(fig, matplotlib.figure.Figure)
    fig.savefig(tmp_path / "psth.png")
    plt.close(fig)
```

**Прогон:**

```bash
pytest tests/test_metrics.py tests/test_plots.py -v --tb=short
```

---

## Шаг B6 — Интеграция (главный gating-шаг)

Реализуется поэтапно с прогоном smoke после каждого подшага.

### B6.1 — Добавить `_step_counter`, `_current_phase`, `set_phase()`

В `network/acm_snn.py:__init__`:

```python
self.register_buffer("_step_counter", torch.zeros(1, dtype=torch.long))
self._current_phase: str = "unknown"
```

В `step()` в **самом начале** метода:

```python
self._step_counter += 1
```

В `reset()` (точное имя метода — `reset`, не `reset_state`):

```python
self._step_counter.zero_()
self._current_phase = "unknown"
```

Добавить метод (поместить рядом с `reset()`):

```python
def set_phase(self, name: str) -> None:
    """Пометить начало новой фазы эксперимента."""
    self._current_phase = name
    if hasattr(self, "monitor"):
        self.monitor.mark_event(
            f"phase_start:{name}",
            int(self._step_counter.item()),
        )
```

**Прогон smoke:**

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

Эталоны `_SMOKE_EXPECTED_*` не сдвигаются. Если сдвинулись — стоп.

### B6.2 — Добавить `self.monitor` (без `update()`)

В `__init__` после создания всех нейронов/синапсов/астроцитов/STDP:

```python
from monitoring.monitor import NetworkMonitor
self.monitor = NetworkMonitor(config)
```

**Прогон smoke** — эталоны не сдвинулись.

### B6.3 — Добавить раздел `monitoring:` в оба конфига

В `configs/baseline.yaml` И `configs/default_config2.yaml`:

```yaml
# Раздел системы мониторинга (Этап 1.5).
# По умолчанию выключено — нулевой overhead для baseline и стендов НИР.
monitoring:
  enabled: false
  buffer_size: 1000
  record_voltage: true
  record_isi: true
  snapshot_path: null
```

Поместить в естественное место (например, после `runtime:` в `baseline.yaml`).

**Прогон smoke** — эталоны не сдвигаются (даже без правок кода — секция
просто игнорируется до B6.4).

### B6.4 — Вызвать `monitor.update(...)` в `step()`

**Якорь — строка 279** (между `inh_spikes_prev.copy_()` на L278 и
`return {` на L280). Вставить:

```python
# Этап 1.5 — мониторинг. При enabled=False метод делает ранний return,
# нулевой overhead.
self.monitor.update({
    'exc_spikes': exc_spikes,
    'inh_spikes': inh_spikes,
    'exc_v': self.exc_neurons.v,
    'ca': self.astrocytes.ca,
    'a_astro': self.astrocytes.a_astro,
    'w_eff': self.syn_exc_exc.w_eff,
    'w_base': self.syn_exc_exc.w_base,
    'step_tensor': self._step_counter,  # тензор, не int — sync только при enabled=true
    'phase': self._current_phase,
})
```

**Прогон smoke с `monitoring.enabled=false`** (как в `baseline.yaml`):

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

Эталоны не сдвигаются — мониторинг выключен, `update()` делает ранний
return. Если сдвинулись — где-то операция вне `if not enabled` гейта.

### B6.5 — Замер overhead с `enabled=true`

**Файл:** `scripts/measure_monitoring_overhead.py`.

```python
"""Замер overhead мониторинга при enabled=true.

Запускает прогон acm_snn.run() на 1000 шагов с monitoring.enabled
поочерёдно False и True. Сравнивает время. Cel — overhead < 10%.
"""
import time
import sys
from pathlib import Path

import torch

# Добавляем корень репо в sys.path, чтобы скрипт работал из любого CWD
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import load_config
from network.acm_snn import ACMSNNNetwork


def measure(enabled: bool, n_runs: int = 3) -> float:
    config = load_config("configs/baseline.yaml")
    config["monitoring"]["enabled"] = enabled

    n_input = config["network"]["n_input"]
    inp = torch.zeros(1000, n_input)
    inp[::10, 0] = 1.0

    times = []
    for _ in range(n_runs):
        torch.manual_seed(42)
        net = ACMSNNNetwork(config)
        t0 = time.time()
        net.run(inp, learn=True)
        times.append(time.time() - t0)
    return sum(times) / n_runs


def main() -> int:
    t_off = measure(enabled=False)
    t_on = measure(enabled=True)
    overhead_pct = (t_on - t_off) / t_off * 100
    print(f"Off: {t_off:.3f}s  On: {t_on:.3f}s  Overhead: {overhead_pct:.1f}%")

    if overhead_pct < 10:
        print("PASS: overhead within 10% target")
        return 0
    else:
        print("WARN: overhead exceeds 10% target — investigate")
        return 1


if __name__ == "__main__":
    sys.exit(main())
```

**Запуск:**

```bash
python scripts/measure_monitoring_overhead.py
```

Зафиксировать результат в `REPORT_etap_1_5.md`. Если overhead > 10% —
не блокер, но повод для обсуждения.

### B6.6 — Финальная регрессия

```bash
pytest tests/test_smoke.py -m regression -v --tb=short
```

`baseline_metrics.json` не сдвигается. Все 18 чисел совпадают с эталоном
с точностью `1e-6`.

### B6.7 — Полный pytest

```bash
pytest tests/ -v --tb=short
```

0 failures. `test_gpu_smoke` skipped (CUDA нет), regression deselected
(не помечен `-m regression`).

### Коммит B6

```
monitoring: integrate NetworkMonitor into ACMSNNNetwork
```

Тело коммита:
- `network/acm_snn.py`: add `_step_counter` register_buffer,
  `_current_phase` attribute, `set_phase()` method, `self.monitor`
  in `__init__`, `monitor.update(...)` call before return in `step()`.
- `configs/baseline.yaml`, `configs/default_config2.yaml`: add
  `monitoring:` section, `enabled: false` by default.
- `scripts/measure_monitoring_overhead.py`: overhead measurement.
- Smoke and regression pass without baseline drift; overhead at
  `enabled=true` measured at X.X%.

---

## Шаг B7 — README + отчёт

### `monitoring/README.md`

Короткий справочник (2–3 страницы) с:
- кратким описанием назначения модуля;
- quick-start примером (включить мониторинг, запустить, сохранить snapshot);
- snapshot-analysis примером (загрузить snapshot, построить график);
- картой модулей;
- секцией «What's NOT in Wave 1» с явным перечислением Волны 2/3;
- **архитектурное замечание про фазы:** «фазы хранятся в `events`, не в
  `phase_buffer`; функция `get_phase_at_step()` восстанавливает активную
  фазу для любого шага».

### `REPORT_etap_1_5.md`

```markdown
# Отчёт по выполнению Этапа 1.5

## Что сделано
- [x] B1: WelfordAccumulator (коммит <sha>)
- [x] B2: RingBuffer (коммит <sha>)
- [x] B3: NetworkMonitor с fail-safe дефолтами и фазами через events (коммит <sha>)
- [x] B4: Snapshot HDF5 (коммит <sha>)
- [x] B5: L2-метрика + 3 графика (коммит <sha>)
- [x] B6: интеграция в ACMSNNNetwork (коммит <sha>)
- [x] B7: README + отчёт (коммит <sha>)

## Структура модуля monitoring/
<дерево файлов>

## Архитектурные решения

**Фазы через events log.** В отличие от исходного ТЗ (Волна 1), где
предполагался отдельный `phase_buffer` как RingBuffer для строк,
реализация хранит фазы в общем `events` списке. Причины: фазы меняются
редко (несколько раз за прогон), хранить их каждый шаг избыточно;
RingBuffer остаётся строго про `torch.Tensor`. Восстановление активной
фазы для произвольного шага — через функцию `get_phase_at_step(step, events)`
(interval lookup в event log).

**Fail-safe дефолты в `NetworkMonitor`.** Если в config нет ключа
`monitoring`, монитор использует встроенные дефолты (enabled=false и др.).
Это защищает старые конфиги экспериментов от падения при инициализации.

## Тесты

| Файл | Тестов | Время | Результат |
|------|-------:|------:|:---------:|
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

## Найденные дефекты (TODO для следующих этапов)

| Файл, строка | Проблема | Этап |
|---|---|---|

## Что НЕ сделано и почему

- Волна 2 (confusion matrix, ISI dist, decoding accuracy, BWT, FWT) —
  отложена до соответствующего ТЗ Волны 2 (Этап 6.5 миграционного плана).
- TensorBoard-интеграция — Волна 3.
- Полная батч-реализация Welford/RingBuffer — Волна 2 после Этапа 7
  (батчирование). Сейчас в `WelfordAccumulator.update_batch()` —
  заглушка (последовательные `update()`).
- GPU-валидация мониторинга не выполнена — CUDA на dev-машине нет.

## Готовность к Этапу 5 (mGluR)
<да / нет / условно>
```

### Коммит B7

```
docs: add monitoring README and etap-1.5 completion report
```

---

## Что НЕ делать в части B

Категорически:

- не реализовывать ничего из Волны 2/3 (см. секцию «Чего ТЗ намеренно
  не покрывает» в `ТЗ_Мониторинг_Волна1.md`);
- не менять формулы LIF, AMPA/GABA, Ca²⁺, gap junctions, STDP;
- не менять эталоны `_SMOKE_EXPECTED_*` или числа в `baseline_metrics.json`;
- не делать `git push`;
- не сливать в `main`;
- не добавлять зависимости вне списка из `CLAUDE.md`;
- не переписывать `experiments/*.py` (стенды НИР);
- не вызывать `tensor.clone()`, `tensor.item()`, `tensor.cpu()`,
  `tensor.numpy()` внутри `NetworkMonitor.update()` при `enabled=true`
  (исключение — единственный `state["step_tensor"].item()` в `update()`,
  который защищён `if not self._enabled: return` гейтом);
- не делать «попутных» оптимизаций.

Допустимые правки:

- создание нового пакета `monitoring/`;
- создание новых тестовых файлов в `tests/`;
- создание `scripts/measure_monitoring_overhead.py`;
- добавление `_step_counter`, `_current_phase`, `set_phase()`,
  `self.monitor` в `ACMSNNNetwork`;
- добавление вызова `self.monitor.update(...)` в `step()` после
  `*_spikes_prev.copy_(...)` блока;
- добавление раздела `monitoring:` в оба конфига.

---

## Критерии приёмки

Часть B считается принятой, когда:

- [ ] Пакет `monitoring/` создан со всей структурой
      (welford.py, ring_buffer.py, monitor.py, snapshot.py,
      metrics/l2_distance.py, plots/*.py);
- [ ] Все 6 файлов тестов созданы и проходят:
      `test_welford.py`, `test_ring_buffer.py`, `test_monitor.py`,
      `test_snapshot.py`, `test_metrics.py`, `test_plots.py`;
- [ ] Welford совпадает с numpy в пределах `1e-10`;
- [ ] RingBuffer не аллоцирует в `push()` (после прогрева, < 1 KB
      за 100 вызовов);
- [ ] `NetworkMonitor` имеет fail-safe дефолты и тест на это;
- [ ] Фазы хранятся в `events`, есть функция `get_phase_at_step()`
      и тест на неё;
- [ ] Snapshot round-trip работает с точностью бит-в-бит;
- [ ] Три графика строятся через round-trip из synthetic snapshot;
- [ ] `ACMSNNNetwork` имеет `_step_counter`, `_current_phase`,
      `set_phase()`, `self.monitor`;
- [ ] `monitor.update(...)` вызывается в `step()` перед `return {`;
- [ ] Раздел `monitoring:` добавлен в `baseline.yaml` И `default_config2.yaml`;
- [ ] `pytest tests/test_smoke.py -m smoke` проходит после каждого
      подшага B6 (B6.1, B6.2, B6.3, B6.4) без правки эталонов;
- [ ] `pytest tests/test_smoke.py -m regression` проходит без правки
      `baseline_metrics.json`;
- [ ] `pytest tests/` показывает 0 failures;
- [ ] Overhead `enabled=true` измерен через `scripts/measure_monitoring_overhead.py`
      и зафиксирован в отчёте;
- [ ] 7 атомарных коммитов созданы (или 8 если B5 разбит);
- [ ] `monitoring/README.md` создан;
- [ ] `REPORT_etap_1_5.md` создан, на русском, по структуре;
- [ ] push не сделан.

---

## Если что-то пошло не так

Любая из ситуаций ниже — **повод остановиться и сообщить пользователю**:

- эталоны `_SMOKE_EXPECTED_*` смещаются на любом подшаге B6;
- `baseline_metrics.json` сдвигается после B6.6;
- какой-то тест из `tests/test_*.py` падает после реализации;
- Welford расходится с numpy больше чем на `1e-10` — численная ошибка
  в реализации, разбираться;
- Snapshot round-trip даёт расхождение по любому полю — разбираться;
- overhead `enabled=true` превышает 10% — не блокер, но повод обсудить,
  нет ли лишних операций в `update()`;
- vlen string в HDF5 не сохраняется/читается — разобрать API h5py 3.16
  актуальный (`h5py.string_dtype()`);
- больше 8 рабочих часов потрачено на часть B без regression-прогона —
  возможен скрытый блок, обсудить;
- внутренние конфликты в задании или ТЗ.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения.
Все изменения требований идут через пользователя в чат.*
