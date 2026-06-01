# Monitoring module — Wave 1

Базовая инфраструктура онлайн-накопления статистики и аналитической
визуализации поверх ACM-SNN. Подключается к симуляции через
`NetworkMonitor` и единственный вызов в `ACMSNNNetwork.step()`. По
умолчанию выключена — нулевой overhead для baseline и стендов НИР.

## Quick start

```python
from network.acm_snn import ACMSNNNetwork
from utils.config import load_config

config = load_config("configs/baseline.yaml")
config["monitoring"]["enabled"] = True
config["monitoring"]["snapshot_path"] = "results/exp_1.h5"

net = ACMSNNNetwork(config)
net.set_phase("pattern_A")     # помечает событие "phase_start:pattern_A"
# ... net.run(input_spikes, learn=True) ...
net.set_phase("pattern_B")
# ... ещё прогон ...
net.monitor.save_snapshot()
```

`set_phase()` — единственная синхронизация на смену фазы (фазы меняются
редко). На каждом шаге `monitor.update()` либо делает ранний return
(`enabled=False`), либо вычисляет накопители без `.clone()` /
`.cpu()` / `.numpy()`.

## Snapshot analysis

Графики и метрики читают данные **из снапшота**, не из памяти живого
монитора. Это позволяет переанализировать старые эксперименты без
повторного прогона:

```python
from monitoring.plots.reordered_raster import plot_reordered_raster
from monitoring.plots.phase_portrait import plot_phase_portrait
from monitoring.plots.psth import plot_psth
from monitoring.metrics.l2_distance import l2_state_distance
import torch

domain_map = torch.arange(256) // 16   # 16 нейронов на астроцит → 16 доменов

fig = plot_reordered_raster("results/exp_1.h5", domain_map, sort_by="domain_then_rate")
fig.savefig("raster.png")

fig = plot_phase_portrait("results/exp_1.h5", x_var="ca", y_var="weff_mean")
fig.savefig("phase.png")

fig = plot_psth("results/exp_1.h5", event_name="phase_start:pattern_A")
fig.savefig("psth.png")
```

Для сравнения двух снапшотов покомпонентно:

```python
from monitoring.snapshot import SnapshotReader

a = SnapshotReader.read("results/before_training.h5")
b = SnapshotReader.read("results/after_training.h5")

# Подготовить «срез состояния» — обычно делает скрипт-обёртка.
state_a = {"w_base": a.spike_buffer_exc.get_ordered().mean(0), ...}
distances = l2_state_distance(state_a, state_b)
```

## Module map

| Файл | Назначение |
|------|-----------|
| `welford.py` | Онлайн-аккумулятор среднего и несмещённой дисперсии |
| `ring_buffer.py` | Кольцевой буфер с pre-allocated тензором, in-place push |
| `monitor.py` | `NetworkMonitor` + `get_phase_at_step()` (восстановление фазы из event log) |
| `snapshot.py` | HDF5 read/write через `SnapshotWriter` / `SnapshotReader` |
| `metrics/l2_distance.py` | Нормализованное L2-расстояние между состояниями |
| `plots/reordered_raster.py` | Raster plot последних N шагов с сортировкой |
| `plots/phase_portrait.py` | Траектория системы в плоскости (x, y) |
| `plots/psth.py` | Peri-Stimulus Time Histogram, выровненный по событию |

## Архитектурное замечание про фазы

В исходном ТЗ Волны 1 предполагался отдельный `phase_buffer` — RingBuffer
для строк, который записывал бы текущую фазу на каждом шаге. После
разведки части A это решение пересмотрено:

* Фазы меняются редко (несколько раз за прогон), хранить их каждый шаг
  избыточно.
* `RingBuffer` остаётся строго про `torch.Tensor` фиксированного `dtype` —
  сериализация vlen-string в HDF5 не нужна.
* Активная фаза для произвольного шага восстанавливается функцией
  `monitoring.monitor.get_phase_at_step(step, events)` через interval
  lookup в общем `events` логе (события вида
  `("phase_start:<name>", step)`).

Графики, использующие фазы (`plot_phase_portrait` с `color_by="phase"`,
будущий `plot_psth_by_phase` в Волне 2), берут эту функцию как утилиту.

## What's NOT in Wave 1

Намеренно **не реализовано** в Волне 1; будет добавлено в следующих волнах:

* Волна 2: confusion matrix, ISI distribution, tuning curves, decoding
  accuracy, BWT/FWT, RSA, batch-режим в `WelfordAccumulator.update_batch()`.
* Волна 3: ridgeplot, сравнительные heatmap, TensorBoard-интеграция.

`WelfordAccumulator.update_batch()` сейчас — заглушка (последовательные
`update()`); полная векторизация Чана / параллельный Welford — Волна 2
после Этапа 7 миграционного плана (батчирование).

## Бюджет памяти

Оценка для типичного канонического эксперимента
(`n_exc=256`, `n_astro=16`, `buffer_size=1000`):

* `spike_counts_*`: 320 long ≈ 3 KB
* `voltage_stats` + `calcium_stats`: 2 × (mean + M2) ≈ 3 KB
* ISI (`sum`/`count`/`last_time`): ≈ 3 KB
* RingBuffer'ы: `1000 × (256 + 256 + 16 + 1) × 4` байт ≈ 2.1 MB
* События: десятки строк, ≈ 1 KB

Итого < 3 MB на эксперимент. HDF5-snapshot для 1000 buffer steps —
менее 5 МБ (тестовый порог).

## Overhead

Замер `scripts/measure_monitoring_overhead.py` на dev-машине (CPU,
PyTorch 2.10.0+cpu, 1000 шагов):

* `enabled=false`: ≈ 1.6 с (3 прогона, среднее).
* `enabled=true`: ≈ 1.9 с.
* Overhead: ≈ 18 %.

Целевой порог 10 % сейчас не достигнут; основной вклад — выделения
тензоров в `WelfordAccumulator.update()` и в ISI-блоке. Снижение —
тема Этапа 4 миграционного плана (pre-allocated history) и Волны 2
(батч-Welford). На GPU поведение может отличаться: `.item()` стоит
дороже, но per-step alloc'и амортизируются.
