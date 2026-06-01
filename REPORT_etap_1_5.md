# Отчёт по выполнению Этапа 1.5

**Этап:** 1.5 — Система мониторинга, Волна 1.
**Версия задания:** `TASK_etap_1_5_monitoring_wave1_v2.md` (часть B);
часть A (разведка) принята до старта части B.
**Источник истины по интерфейсам:** `ТЗ_Мониторинг_Волна1.md`.
**Ветка:** `gpu-migration`.
**Дата:** 2026-05-09.

## Что сделано

- [x] B1: `WelfordAccumulator` (коммит `55605fc`).
- [x] B2: `RingBuffer` (коммит `4178f82`).
- [x] B3: `NetworkMonitor` с fail-safe дефолтами и фазами через
      `events` (коммит `d4b5710`).
- [x] B4: HDF5 snapshot через `SnapshotWriter`/`SnapshotReader` (коммит
      `10839cf`).
- [x] B5: разбит на B5a и B5b — L2-метрика (`55dda18`), три графика
      (`ddb87e0`).
- [x] B6: интеграция в `ACMSNNNetwork` + замер overhead (коммит `c55f761`).
- [x] B7: README + отчёт (текущий коммит).

Итого 8 атомарных коммитов вместо 7 (B5 раздроблен на 5a/5b ради
удобства ревью, как разрешает TASK §B5).

## Структура модуля `monitoring/`

```
monitoring/
├── __init__.py
├── README.md
├── monitor.py              # NetworkMonitor + get_phase_at_step()
├── ring_buffer.py          # RingBuffer
├── welford.py              # WelfordAccumulator
├── snapshot.py             # SnapshotWriter / SnapshotReader (HDF5)
├── metrics/
│   ├── __init__.py
│   └── l2_distance.py
└── plots/
    ├── __init__.py
    ├── phase_portrait.py
    ├── psth.py
    └── reordered_raster.py
```

Тесты: `tests/test_{welford,ring_buffer,monitor,snapshot,metrics,plots}.py`.

## Архитектурные решения

### Фазы через events log (отличие от исходного ТЗ)

ТЗ предполагало отдельный `phase_buffer` как `RingBuffer` для строк
переменной длины. В части A установлено: фазы меняются редко (несколько
раз за прогон), хранить их per-step избыточно; vlen-string в `RingBuffer`
ломает строгий контракт «`torch.Tensor` фиксированного `dtype`».
В v2 решено хранить фазы в общем `events` списке как
`("phase_start:<name>", step)`. Восстановление активной фазы для
произвольного шага — через top-level функцию
`monitoring.monitor.get_phase_at_step(step, events)` (interval lookup).
Снапшот не содержит `/buffers/phase`; UTF-8 строки сериализуются только
в `/events/names` через `h5py.string_dtype()`.

### Fail-safe дефолты в `NetworkMonitor`

Если в `config` нет ключа `monitoring` — используются встроенные дефолты
(`enabled=False`, `buffer_size=1000`, `record_voltage=True`,
`record_isi=True`, `snapshot_path=None`). Это защищает старые YAML-конфиги
экспериментов от падения при инициализации `NetworkMonitor` и упрощает
постепенное распространение мониторинга на стенды НИР без правки их
конфигов.

### Схема конфига — `architecture.*`, не `network.*`

TASK v2 в нескольких местах описывал config как
`config["network"]["n_excitatory"]`. Реальная схема репозитория после
Этапов 0–2 — `config["architecture"]["n_excitatory"]` (используется в
`ACMSNNNetwork.__init__` и тестах). Реализация следует **реальной**
схеме; иначе `NetworkMonitor.__init__` упал бы с `KeyError` при
интеграции на B6.2. Несоответствие задокументировано здесь как
расхождение с TASK, не с ТЗ.

### `step` передаётся как тензор

`_step_counter` — `register_buffer((1,), dtype=long)`, инкрементируется
in-place в начале `step()` без `.item()`. В `monitor.update()` единственная
синхронизация (`int(state["step_tensor"].item())`) защищена ранним
`if not self._enabled: return`. При `enabled=False` принцип Этапа 2
«никаких `.item()` в hot path» сохраняется побитово.

## Тесты

| Файл | Тестов | Время | Результат |
|------|-------:|------:|:---------:|
| `test_welford.py` | 7 | ~3 с | PASS |
| `test_ring_buffer.py` | 8 | ~3 с | PASS |
| `test_monitor.py` | 13 | ~3 с | PASS |
| `test_snapshot.py` | 6 | ~4 с | PASS |
| `test_metrics.py` | 6 | ~3 с | PASS |
| `test_plots.py` | 6 | ~12 с | PASS |
| `test_smoke.py` (smoke) | 1 | 4.13 с | PASS, эталоны без сдвига |
| `test_smoke.py` (regression) | 1 | 1296 с (~22 мин) | PASS, baseline без сдвига |
| `pytest tests/` (без regression) | 63 | 743 с (~12 мин) | 0 failures |

Smoke прогонялся **после каждого подшага B6** (B6.1, B6.2, B6.3, B6.4) —
ни на одном эталоны не сдвигались.

## Замер overhead

`scripts/measure_monitoring_overhead.py`, 1000 шагов, 3 прогона на CPU:

* `enabled=false`: 1.613 с (среднее).
* `enabled=true`: 1.903 с.
* Overhead: **+18.0 %**.

Цель < 10 % не достигнута. По TASK это не блокер («повод для
обсуждения»). Основные источники overhead:

* `WelfordAccumulator.update()` — два rebind'а (`self.mean = self.mean + delta/n`)
  и две alloc'и delta-тензоров на шаг, на двух накопителях
  (`voltage_stats` для `n_exc=256` и `calcium_stats` для `n_astro=16`).
* ISI-блок — несколько alloc'ов под `spike_mask`, `prev_active`, `both`,
  `isi_delta` через `torch.where`.
* `state["w_eff"].mean()` — reduction-alloc на каждом шаге.

Снижение — задача Этапа 4 (pre-allocated history снимет clone'ы и часть
аллокаций) и Волны 2 (батч-Welford с `addcmul_`/`out=` варианты). При
`enabled=False` overhead неотличим от шума (smoke 4.13 с до ↔ 4.05 с
после интеграции).

## Найденные дефекты (TODO для следующих этапов)

| Файл, строка | Проблема | Этап |
|---|---|---|
| `monitoring/welford.py:update` | rebind `self.mean = self.mean + delta/n` вместо in-place — сборщик аллоцирует на шаге | 4 / Волна 2 |
| `monitoring/welford.py:update_batch` | заглушка (последовательные `update`); полный батч — Чан / параллельный Welford | Волна 2, после Этапа 7 |
| `monitoring/monitor.py:update` ISI-блок | несколько `torch.where` + аллокации; пере-форматировать с workspace-буферами при необходимости | 4 / Волна 2 |
| `monitoring/snapshot.py:_infer_domain_size` | подбор `domain_size` перебором; можно хранить явно в metadata | по необходимости |
| `monitoring/plots/psth.py` | `dt_ms` — параметр, не читается из metadata снапшота | низкий приоритет |
| `network/acm_snn.py:138-161` (override-блоки) | `Parameter` вместо `Buffer` — техдолг с Этапа 2 | 4+ |

## Что НЕ сделано и почему

* **Волна 2** (confusion matrix, ISI distribution, decoding accuracy,
  BWT/FWT, RSA, batch-Welford) — отложена до соответствующего ТЗ Волны 2
  (Этап 6.5 миграционного плана).
* **TensorBoard-интеграция** — Волна 3.
* **`phase_buffer` как RingBuffer для строк** — намеренно не реализован,
  заменён на `events` + `get_phase_at_step()` (см. «Архитектурные решения»).
* **GPU-валидация мониторинга не выполнена** — на dev-машине
  `torch.cuda.is_available()` → `False` (PyTorch 2.10.0+cpu). Численная
  корректность сохранена бит-в-бит, миграция на GPU безопасна с точки
  зрения этих изменений; реальный overhead на GPU нужно будет замерить
  отдельно (он там может вести себя иначе из-за `.item()`-sync'ов).
* **Overhead < 10 %** — фактический 18 %, не блокер по TASK.

## Готовность к Этапу 5 (mGluR)

**Да.** Базовая инфраструктура мониторинга на месте, по умолчанию
выключена и не влияет на baseline и regression. При включении на любом
эксперименте автоматически копится статистика и пишется HDF5-снапшот;
все три графика и L2-метрика работают через round-trip без зависимости
от живого монитора. Интерфейсы `set_phase()` / `monitor.mark_event()`
готовы для маркировки фаз mGluR-эксперимента.

---

*Отчёт зафиксирован: 2026-05-09. Не модифицировать после коммита.*
