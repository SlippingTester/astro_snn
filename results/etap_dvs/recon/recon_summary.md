# PATCH-DVS-00 — Сводка разведки

**Дата:** 2026-05-29  
**HEAD на старте:** `ebe464a` (ветка `gpu-migration`)  
**Аппарат:** RTX 5060 Ti, 7.35 / 8.55 GB VRAM free; D: 3823 GB free  
**Окружение:** torch 2.11.0+cu128, Python 3.11, numpy 1.26.4 (↓ от 2.4.6 при установке tonic 1.6.0)

---

## 1. Pre-flight ✓

- Ветка `gpu-migration`, дерево чистое
- HEAD на старте: `ebe464a`
- Папки `results/etap_dvs/recon/`, `experiments/dvs/`, `data/dvs_npz/` созданы
- Production-код не тронут

## 2. Окружение ✓ (Часть 2)

- VRAM free: **7.35 GB / 8.55 GB** — Stop-A пройден
- Disk D:/ free: **3823 GB** — запас огромный

## 3. Данные ✓ (Часть 3) — нестандартный путь

Tonic 1.6.0 для DVSGesture **не подходит**: ожидает предобработанные `.npy`
с figshare-зеркала (которое сейчас отдаёт 0 байт). У нас raw `.aedat3` из IBM.

Решение:
1. Студент скачал raw данные в `data/DvsGesture/DvsGesture/DvsGesture/`
   (122 `.aedat` файла + labels.csv + train/test splits, 5 GB).
2. Реализован собственный лёгкий парсер AEDAT 3.1:
   `experiments/dvs/aedat_reader.py` — 23M events/sec, ~50 строк.
3. Реализован конвертер: `experiments/dvs/convert_to_npz.py` —
   парсинг + сегментация по labels.csv + train/test split.

Результат конвертации (`data/dvs_npz/`):

| Метрика | Значение |
|---|---|
| Train gestures | 1176 |
| Test gestures | 288 |
| Всего | **1464 жеста** |
| Размер на диске | 5.6 GB (.npz, без сжатия) |
| Wall-time конвертации | 1.3 мин |
| Время загрузки одного жеста | ~6.2 мс |

**Распределение классов:** ~98 train + 24 test на каждый класс
(кроме class 8 — arm_roll — имеет 196+48, т.к. два action маппятся на один label).

**Длительности жестов:** mean = **6852 ms**, median = 6364 ms,
min 1750 ms, max 18457 ms.

**События/жест:** mean = 362k, median = 311k, max = 1.6M.

**Tonic больше не нужен.** Можно вернуть `numpy 2.4.6` (опционально):
```
.venv/Scripts/pip.exe uninstall tonic expelliarmus -y
.venv/Scripts/pip.exe install "numpy>=2.4"
```

## 4. Энкодинг ✓ (Часть 4)

Замеры на первых 10 train жестах, `experiments/dvs/recon_encoding.py`.

### 4.1. Плотности входа

| res | bin_ms | T_bins | d_mean(1p) | d_max(1p) | d_mean(2p) | d_max(2p) | size 2p (MB/жест) |
|---|---|---|---|---|---|---|---|
| 32 | 5 | 1371 | 10.3% | 17.7% | 7.1% | — | 11.2 |
| 32 | 20 | 343 | 22.5% | 33.8% | 16.9% | — | 2.8 |
| 32 | 50 | 138 | 33.4% | 49.0% | 26.9% | — | 1.1 |
| **64** | **20** | **343** | **10.1%** | **15.1%** | **7.0%** | — | **11.2** |
| 64 | 5 | 1371 | 4.1% | 6.7% | 2.6% | — | 44.9 |
| 64 | 50 | 138 | 16.7% | 25.6% | 12.5% | — | 4.5 |
| 128 | 20 | 343 | 4.4% | 6.9% | 2.9% | — | 45.0 |
| 128 | 50 | 138 | 8.1% | 12.6% | 5.7% | — | 18.0 |

**Архитектурное соответствие**: при **res=64, bin=20ms**, 1-канал плотность 10.1%
эквивалентна CL sweet point (K_dom=73/196 ≈ 37% активных доменов при amp=18).
То есть DVS режим попадает в уже валидированный operating point ACM-SNN.

### 4.2. Временны́е мосты (для среднего жеста 6852 мс)

| Мост | dt (мс) | sim-шагов/жест | wall/жест B=1 | wall/жест B=8 | Полный train+test (1464) |
|---|---|---|---|---|---|
| **M3** (dt=1.0) | 1.0 | 6852 | ~49 сек\* | ~31 сек\* | **~12.6 ч (B=8)** ← оптимум |
| M2 (bin=20, hold=200) | 0.1 | 68 520 | 487 сек | 309 сек | >5 суток — нереально |
| M1 (bin=sim-step) | 0.1 | 343 | 2.4 сек | 1.5 сек | **~37 мин**, но Ca не разгорается |

\* экстраполяция: M3 не замерен; sps при dt=1.0 предполагается равным sps при dt=0.1
(compute одинаковый, разница только в физических параметрах).

**Вывод:** **M3 — единственный реалистичный мост**. M1 ломает физиологию
(сим-время = 34 мс < τ_Ca/30 → Ca не разгорится). M2 даёт точную кинетику,
но требует >5 суток wall-time.

## 5. Память и wall-time ✓ (Часть 5)

`experiments/dvs/recon_memory.py` через subprocess-изоляцию (каждый замер
в отдельном процессе, чтобы OOM не загрязнял CUDA для последующих).

### 5.1. Полная таблица

| Под-свип | res | n_input | n_exc | B | status | mem_build (GB) | peak (GB) | sps |
|---|---|---|---|---|---|---|---|---|
| R | 32 | 1024 | 4096 | 8 | OK | 0.39 | 3.01 | 28.3 |
| **R** | **64** | **4096** | **4096** | **8** | **OK** | **1.14** | **3.77** | **27.7** ✓ |
| R-extra | 128 | 16384 | 16384 | 1 | OOM | 18.26 | — | — |
| **N** | **64** | **4096** | **4096** | **1** | **OK** | **1.14** | **1.42** | **141.3** ✓ |
| N | 64 | 4096 | 4096 | 32 | OK | 1.14 | 11.83 | 0.9 ← непрактично |
| N | 64 | 4096 | 16384 | 1 | OK | 6.18 | 10.48 | 2.5 |
| N | 64 | 4096 | 16384 | 8 | OOM | 6.18 | — | — |
| N | 64 | 4096 | 16384 | 32 | OOM | 6.18 | — | — |

### 5.2. Главные находки

- **res=128 (нативный DVS) НЕ влезает** даже B=1: только `mem_after_build` = 18 GB.
  Причина: `syn_exc_exc.{w_base, w_eff, mask}` + `_dp_mask_{exc, inh}` —
  каждая `16384²×4B` = 1 GB. Пять буферов = 5 GB до forward.
- **n_exc=16384** критичен и при `res=64` (mem_build = 6.2 GB).
- **B=32** практически непригоден (0.9 sps) — `w_eff_batched (32, 4096, 4096)`
  = 2 GB compute-bottleneck.

### 5.3. Sweet spot для DVS

| Метрика | B=1 | **B=8 (рекомендация)** |
|---|---|---|
| Configuration | res=64, n_exc=4096 | res=64, n_exc=4096 |
| Peak VRAM | 1.4 GB | **3.8 GB** |
| Throughput | 141 sps | **27.7 sps × 8 = 222 eff** |
| Wall на жест (M3) | 49 сек | **31 сек** |
| Wall полный CL (1464 жеста) | 20 ч | **12.6 ч** |

---

## 6. Открытые архитектурные вопросы

### 6.1. Полярности ON/OFF (1-канал vs 2-канал)

Direct_poisson требует **квадратный n_input**. У DVS128: при 2-канале
n_input = 2·res² — не квадрат.

| Вариант | Pro | Con |
|---|---|---|
| **1-канал** (объединение) | Простая интеграция, n_input = res² | Теряем направление яркости |
| 2-канала последовательно | Сохраняет полярности | T_bins × 2 → wall × 2 |
| 2-канала через правку direct_poisson | Полная информация | 3–4 дня production work |

**Рекомендация:** начать с 1-канального для sanity. Если accuracy низкая —
рассмотреть 2-канал.

### 6.2. Native res=128 (sparse synapses)

| Уровень оптимизации | Что | Экономия | Время реализации | Риск |
|---|---|---|---|---|
| (A) sparse `_dp_mask_*` | Топографические маски только diagonal | ~2 GB | 1–2 дня | Низкий |
| (B) sparse `syn_exc_exc` (conn_prob=0.2) | 5× на 3 буферах | ~2.4 GB | 4–5 дней | Средний (STDP на sparse) |
| (C) batched w_eff sparse | B>1 на res=128 | + B·0.8 GB | 5–7 дней | Высокий |

**Рекомендация:** для ВКР (дедлайн 22.06.2026) **не делать**.
Зафиксировать как future work. Использовать res=64 sweet spot.

### 6.3. Мост M3 (dt=1.0 мс) требует валидации

Изменение dt с 0.1 на 1.0 меняет численное интегрирование:
- AMPA τ_rise=1, τ_decay=5 → dt/τ = 1.0/1 = **1.0** (предельная стабильность)
- GABA τ_decay=10 → dt/τ = 0.1 (стабильно)
- LIF τ_m=20 (exc), 10 (inh) → dt/τ = 0.05 / 0.1 (стабильно)
- τ_Ca = 3000 → dt/τ = 3.3e-4 (стабильно)
- mGluR τ_rise=500, τ_decay=2000 → стабильно

**Проблемный момент:** AMPA τ_rise=1мс не стабилен при dt=1мс (Эйлер ломается).
Нужно поднять AMPA τ_rise хотя бы до 2 мс или применить implicit integration.

Это блокирующее ограничение M3 — требует выбора:
- (a) поднять AMPA τ_rise до 5 мс (отклонение от baseline, нужна ре-валидация
  CL sweet point)
- (b) реализовать implicit Euler для AMPA (~2 дня production work)
- (c) использовать промежуточный dt (например 0.5 мс) — wall × 2 (~24 ч)

---

## 7. Рекомендация для sanity-эксперимента

### Базовая конфигурация

```yaml
# DVS sanity config (рекомендуется)
architecture:
  n_input: 4096                  # 64² (1-канал ON+OFF объединение)
  n_excitatory: 4096             # 64²
  n_inhibitory: 4096             # 64² (1:1 с input)
  astrocyte_domain_size: 4
  connection_prob: 0.2
simulation:
  dt: 0.5                        # компромисс (M3-вариант c)
_input_mode: direct_poisson
_direct_poisson_amp: 18.0        # как CL sweet point
_domain_layout: block2d
mgluR:
  use_mgluR: true
astrocytes:
  gamma: 1.0
runtime: {batch_size: 8}         # batched режим

# Энкодинг
encoding:
  res: 64
  bin_ms: 20
  polarity_mode: "combined_1ch"  # ON+OFF в одно поле
```

### Ожидаемый бюджет

| Метрика | Значение |
|---|---|
| VRAM peak | ~4 GB |
| Wall-time train (1176 жестов) | ~10 ч |
| Wall-time test (288 жестов) | ~2.5 ч |
| **Полный CL прогон** | **~13 ч** |

### Чек-лист на старт sanity

- [ ] Реализован data loader (читает `data/dvs_npz/`)
- [ ] Реализован encoder (`.npz events → step()-compatible spike-frames`)
- [ ] Выбран временной мост (рекомендуется dt=0.5)
- [ ] Решён вопрос 1ch vs 2ch (рекомендуется 1ch для sanity)
- [ ] Baseline проверка: классификация без CL routing (verхняя граница accuracy)
- [ ] Затем CL routing на dCa/dt (как в CL-09)

---

## 8. Файлы recon

| Файл | Содержание |
|---|---|
| `orientation.md` | Часть 1 — инварианты архитектуры direct_poisson |
| `env.json` | Часть 2 — окружение |
| `data_report.md` | Часть 3 — попытка tonic (failed) |
| `data_summary.json` | (не создан, tonic failed) |
| `convert_stdout.txt` | Часть 3 — лог конвертации aedat → npz |
| `encoding_report.json` | Часть 4 — плотности и временные мосты |
| `memory_report.json` | Часть 5 — VRAM/sps сетка |
| `recon_summary.md` | Этот документ |
| `data/dvs_npz/metadata.json` | Индекс всех 1464 жестов |
| `experiments/dvs/aedat_reader.py` | Парсер AEDAT 3.1 (50 строк) |
| `experiments/dvs/convert_to_npz.py` | Конвертер |
| `experiments/dvs/recon_*.py` | Recon-скрипты |

## 9. Чек-лист исполнения

- [x] Pre-flight
- [x] Часть 1 (orientation)
- [x] Часть 2 (env)
- [x] Часть 3 (data) — через свой парсер, tonic dropped
- [x] Часть 4 (encoding)
- [x] Часть 5 (memory)
- [x] Часть 6 (summary)
- [x] Production-код не тронут
