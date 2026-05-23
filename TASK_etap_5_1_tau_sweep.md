# TASK Этапа 5.1 — Параметрический sweep τ_decay для mGluR-кинетики

**Студент:** Кудрин Ф. Г., группа 5130901/20103.
**Ветка:** `gpu-migration`.
**Зависит от:** Этап 5 (A_test эксперимент), Этап 6 (для устойчивости результатов
к выбору gap_form).
**Окружение:** локально, CPU. GPU не нужен.

---

## Контекст

В Этапе 5 (REPORT_etap_5.md) было получено количественное подтверждение
mGluR-кинетики:
- из отношения наблюдаемых точек `obs(6s)/obs(3s)` восстановлено τ_decay = 2025 мс;
- из `obs(10s)/obs(6s)` — τ_decay = 1999 мс;
- заданное значение τ_decay = 2000 мс воспроизведено в пределах 1.3 %.

**Это результат для одной точки.** Этап 5.1 углубляет его параметрическим
исследованием: при варьировании τ_decay по пяти значениям проверить, что
- (а) эмпирически восстановленная τ_decay воспроизводит заданное значение
  в каждой точке;
- (б) функциональная метрика «глубина памяти» (восстановление отклика
  после паузы) масштабируется по аналитической кривой `exp(-Δt/τ_decay)`;
- (в) существует двусторонний trade-off: слишком короткий τ_decay даёт
  слабую память, слишком длинный — интерференцию между паттернами.

**Это завершает биофизическую часть Этапа 5 для главы 4 ВКР.**

---

## Скоуп Этапа 5.1

### Что делаем

- расширяем `scripts/etap_5_a_test.py` для параметризации τ_decay через
  CLI-аргумент (`--tau-decay-ms`);
- добавляем скрипт `scripts/etap_5_1_tau_sweep.py`, который запускает
  5 точек × 4 прогона (1 canonical + 3 A_test) = 20 прогонов;
- собираем 4 новые метрики, в том числе **`interference_A_to_B`** —
  цена длинной памяти;
- строим 3 главных графика для главы 4 ВКР.

### Что НЕ делаем

- **никаких правок кода в `astrocytes/`, `network/`, `synapses/`,
  `neurons/`** — sweep работает на готовой реализации mGluR из Этапа 5;
- **`baseline.yaml` не меняется** — `τ_decay = 2000` остаётся каноническим;
- **regression не запускается** (нет правок hot-path);
- **новые unit-тесты не пишутся** (новых интерфейсов нет);
- **множественные seed'ы не запускаются** — все прогоны на `seed=42`,
  статистическая часть отложена на Этап 7+ (после батчирования). Это
  явно зафиксировано как ограничение в отчёте;
- **`τ_rise` не свипуется** — фиксируется на 500 мс. Свип по двум
  таймскейлам (5×5=25 точек × 4 сценария = 100 прогонов) не укладывается
  в бюджет CPU.

### Контрольные переменные (фиксируем для всех прогонов)

| Параметр | Значение | Источник |
|---|---|---|
| `τ_rise` | 500 мс | baseline.yaml |
| `seed` | 42 | baseline.yaml |
| `dt` | 0.1 мс | baseline.yaml |
| `α` (modulation strength) | 10 | baseline.yaml |
| `γ` (mGluR gain в `w_eff`) | 2.0 | baseline.yaml |
| `gap_form` | `"linear_denom"` | baseline.yaml |
| `use_mgluR` | `true` для свипа | baseline.yaml |

### Точки свипа

`τ_decay ∈ {500, 1000, 2000, 4000, 8000}` мс.

Обоснование диапазона:
- **500 мс** — нижняя граница, ниже которой mGluR-кинетика сливается с
  быстрой Ca²⁺-динамикой (τ_ca = 3000 мс). Имитирует «короткую память».
- **1000 мс** — пограничный режим.
- **2000 мс** — каноническое значение из Этапа 5 (контрольная точка).
- **4000 мс** — расширенная память, длиннее, чем τ_ca.
- **8000 мс** — верхняя граница, на которой остаточная активация должна
  явно загрязнять следующий паттерн.

---

## Часть B — исполнение

Разведки нет: это узкая параметрическая задача на готовом коде Этапа 5,
все механизмы понятны.

### B1. Параметризация τ_decay в существующих скриптах

**Файлы:** `scripts/etap_5_a_test.py`, `scripts/etap_5_mgluR_analysis.py`.

**Атомарный коммит:** `etap-5.1: parametrise tau_decay via CLI in mGluR scripts`.

#### B1.1. `etap_5_a_test.py`

Текущая ситуация: скрипт читает `configs/baseline.yaml`, в котором
`τ_decay = 2000` зафиксировано. Свипить нужно через прямую инъекцию в
YAML-словарь после загрузки или через CLI-параметр.

**Реализация:**

```python
parser.add_argument(
    "--tau-decay-ms",
    type=float,
    default=None,
    help="Override mGluR tau_decay (ms). If None, use value from YAML.",
)
parser.add_argument(
    "--output-suffix",
    type=str,
    default="",
    help="Suffix for output JSON filename (for distinguishing sweep runs).",
)
```

После загрузки YAML:

```python
if args.tau_decay_ms is not None:
    cfg["astrocytes"]["mgluR"]["tau_decay_ms"] = args.tau_decay_ms
```

При сохранении JSON:

```python
suffix = f"_{args.output_suffix}" if args.output_suffix else ""
output_path = f"results/etap_5_mgluR/a_test_results{suffix}.json"
```

В сам JSON добавить запись `"tau_decay_ms": cfg["astrocytes"]["mgluR"]["tau_decay_ms"]`.

#### B1.2. `etap_5_mgluR_analysis.py` (canonical-скрипт)

Аналогично — `--tau-decay-ms` и `--output-suffix`. Главное: должно
сохраняться поле `tau_decay_ms` в выходном JSON для последующего
сопоставления.

**Sanity-проверка после B1:**

```bash
python -m scripts.etap_5_a_test --tau-decay-ms 2000 --output-suffix tau2000
```

JSON-результат должен **бит-в-бит совпадать** с историческим
`a_test_results.json` Этапа 5 (тот же seed, та же τ_decay, тот же gap_form).
Если расходится — что-то поменялось в коде, остановиться.

**Gating-критерий B1:** sanity-прогон совпадает с Этапом 5, новые
CLI-флаги работают.

---

### B2. Скрипт sweep

**Файл:** `scripts/etap_5_1_tau_sweep.py`.

**Атомарный коммит:** `etap-5.1: tau_decay parameter sweep script`.

#### B2.1. Структура

```python
TAU_VALUES = [500, 1000, 2000, 4000, 8000]
SILENCE_DURATIONS = [3, 6, 10]  # секунды для A_test

for tau in TAU_VALUES:
    # 1. Canonical 40 сек с этим τ_decay
    run_canonical(tau_decay_ms=tau, output_suffix=f"canonical_tau{tau}")

    # 2. Три A_test прогона с паузами 3/6/10 с
    for silence in SILENCE_DURATIONS:
        run_a_test(
            tau_decay_ms=tau,
            silence_duration_s=silence,
            output_suffix=f"a_test_tau{tau}_silence{silence}",
        )
```

Реализация: запускать через `subprocess.run` или прямой импорт функций из
`etap_5_a_test.py` (на усмотрение Claude Code, ориентир — что проще
поддерживать). При выборе subprocess — каждый прогон видится как
отдельный JSON в `results/etap_5_mgluR/sweep_outputs/`.

#### B2.2. Метрики (новое для Этапа 5.1)

Помимо стандартных метрик A_test, для каждой точки τ_decay рассчитать:

**1. `tau_decay_empirical_ms`** — из отношения соседних A_test-точек:

```python
# obs(silence) = a_astro_at_onset_phase3 для данной паузы
# obs(6) / obs(3) ≈ exp(-(6-3)/tau_decay) → tau_decay_emp_36 = -3000 / ln(obs6/obs3)
# obs(10) / obs(6) ≈ exp(-(10-6)/tau_decay) → tau_decay_emp_610 = -4000 / ln(obs10/obs6)
tau_decay_emp_36 = -3000.0 / math.log(obs6 / obs3)
tau_decay_emp_610 = -4000.0 / math.log(obs10 / obs6)
tau_decay_emp_mean = 0.5 * (tau_decay_emp_36 + tau_decay_emp_610)
relative_error = (tau_decay_emp_mean - tau) / tau
```

**2. `recovery_ratio_at_silence[s]`** — для каждого s ∈ {3, 6, 10}:
`e_rate_phase3 / e_rate_phase1` (главная функциональная метрика
«глубины памяти»).

**3. `interference_A_to_B`** (**новая метрика**) — из canonical-прогона:
`a_astro_mean` в первые 2 секунды phase B (`10.0 ≤ t < 12.0` с).

Биологический смысл: насколько остаточный `a_astro` от phase A
«загрязняет» phase B. При τ_decay = 500 мс должно быть ~0, при τ_decay
= 8000 мс — заметная величина. **Это прямое измерение цены длинной
памяти.**

```python
phase_b_start_idx = int(10000 / dt_ms)  # 10 сек / 0.1 мс
phase_b_window_end_idx = int(12000 / dt_ms)
interference_A_to_B = a_astro_history[
    phase_b_start_idx:phase_b_window_end_idx, :
].mean().item()
```

**4. `time_to_90pct_weff_phase3_ms`** — время от начала phase 3 (re-онтогенез
паттерна A после паузы) до достижения 90% от установившегося `w_eff_max`.
Это уже считается в A_test Этапа 5 — переиспользовать ту же формулу.

#### B2.3. Объединённый JSON

`results/etap_5_mgluR/tau_sweep.json`:

```json
{
  "metadata": {
    "task": "etap_5.1_tau_sweep",
    "seed": 42,
    "tau_rise_ms": 500,
    "tau_values_ms": [500, 1000, 2000, 4000, 8000],
    "silence_durations_s": [3, 6, 10],
    "gap_form": "linear_denom",
    "n_runs_total": 20
  },
  "results": [
    {
      "tau_decay_ms": 500,
      "canonical": {
        "e_rate_hz": ...,
        "i_rate_hz": ...,
        "ca_max": ...,
        "a_astro_mean_steady": ...,
        "w_eff_max": ...,
        "interference_A_to_B": ...
      },
      "a_test": {
        "silence_3s": {"recovery_ratio": ..., "time_to_90pct_weff_ms": ..., "a_astro_at_onset_phase3": ...},
        "silence_6s": {...},
        "silence_10s": {...}
      },
      "derived": {
        "tau_decay_emp_36_ms": ...,
        "tau_decay_emp_610_ms": ...,
        "tau_decay_emp_mean_ms": ...,
        "relative_error_pct": ...
      }
    },
    {"tau_decay_ms": 1000, ...},
    ...
  ]
}
```

#### Ожидаемые порядки величин

Для контрольной точки τ_decay = 2000 мс должно воспроизвестись Этап 5:
- `recovery_ratio_at_silence[3s]` ≈ 1.257;
- `recovery_ratio_at_silence[6s]` ≈ 1.064;
- `recovery_ratio_at_silence[10s]` ≈ 1.020;
- `tau_decay_emp_mean` ≈ 2010 мс (±1.5 %).

Для остальных точек — следующие порядки:

| τ_decay | `a_residual(3s)` теор. | `a_residual(10s)` теор. | Ожидание recovery@3s | Ожидание recovery@10s |
|---|---|---|---|---|
| 500 | 0.0025 | ~0 | близко к Heaviside (~1.01) | Heaviside (~1.01) |
| 1000 | 0.05 | ~0 | 1.05–1.10 | ~1.02 |
| 2000 | 0.22 | 0.007 | **1.26** (контроль) | **1.02** |
| 4000 | 0.47 | 0.08 | 1.40–1.55 | 1.10–1.15 |
| 8000 | 0.69 | 0.29 | 1.50–1.65 | 1.20–1.30 |

Для `interference_A_to_B`:

| τ_decay | Ожидание `interference_A_to_B` |
|---|---|
| 500 | ~0.001–0.01 |
| 1000 | ~0.01–0.05 |
| 2000 | ~0.05–0.15 |
| 4000 | ~0.20–0.35 |
| 8000 | ~0.45–0.65 |

Если порядки сильно расходятся (>3×) от ожидания — остановиться,
разобраться до коммита B3.

#### Sanity-блок в скрипте

После завершения всех прогонов перед записью итогового JSON:

```python
# Контрольная сверка: tau=2000 → результаты должны совпасть с Этапом 5
control = next(r for r in results if r["tau_decay_ms"] == 2000)
ratio_3s = control["a_test"]["silence_3s"]["recovery_ratio"]
assert abs(ratio_3s - 1.257) < 0.005, f"Etap 5 reproduction failed: got {ratio_3s}"
```

**Бюджет:** 5 × 16 мин (canonical) + 5 × 3 × ~8 мин (A_test) ≈ **200 мин ≈ 3.3 ч CPU**.

**Gating-критерий B2:** все 20 прогонов завершены, JSON содержит все
метрики, контрольная точка τ=2000 воспроизводит Этап 5 в пределах 0.5 %,
ожидаемые порядки выдержаны.

---

### B3. Графики

**Файл:** `scripts/etap_5_1_tau_sweep_plots.py` (или интегрировать в B2).

**Атомарный коммит:** объединить с B2 или отдельным
`etap-5.1: visualisation of tau_decay sweep`.

#### Три главных графика для главы 4 ВКР

**1. `tau_sweep_recovery_curves.png`** — экспериментальное подтверждение
аналитической кривой `exp(-Δt/τ_decay)`.

- ось X — silence duration ∈ {3, 6, 10} с;
- ось Y — `recovery_ratio_at_silence` (полезность памяти);
- 5 точечных кривых (по одной на τ_decay) разными цветами;
- 5 пунктирных аналитических кривых `1 + κ·exp(-Δt/τ_decay)` (где κ —
  калибровочный коэффициент, фитированный по данным для каждой τ_decay);
- ось X в линейной шкале, Y в линейной;
- легенда с τ_decay в подписях.

**Это эталонный «биофизический» график для главы 4 ВКР.**

**2. `tau_sweep_tradeoff.png`** — двусторонний trade-off памяти.

- ось X — `τ_decay` (логарифмическая, точки 500/1000/2000/4000/8000);
- основная ось Y (левая) — `recovery_ratio_at_silence[3s]` (полезность);
- дополнительная ось Y (правая) — `interference_A_to_B` (цена);
- две кривые с маркерами на одной фигуре;
- если ясно наблюдается оптимум — выделить его аннотацией;
- заголовок: «Trade-off: useful memory vs interference».

**Это главный график для тезиса «существует оптимум τ_decay».**

**3. `tau_sweep_empirical_validation.png`** — точность параметризации.

- ось X — заданное `τ_decay` (логарифмическая, 5 точек);
- ось Y — восстановленное `tau_decay_emp_mean` (линейная);
- точки + диагональ y=x;
- error-bars по `|tau_decay_emp_36 - tau_decay_emp_610| / 2`;
- аннотация: средняя относительная ошибка по 5 точкам.

**Это валидирует утверждение «τ_decay имеет прямое физическое прочтение».**

#### Опциональный четвёртый график

**4. `tau_sweep_canonical_metrics.png`** (если время позволяет) —
3 субграфика:
- `e_rate_hz` vs `τ_decay`;
- `interference_A_to_B` vs `τ_decay`;
- `a_astro_mean_steady` vs `τ_decay`.

Для иллюстрации того, что **canonical-метрики устойчивы к выбору τ_decay**
(ожидание: `e_rate_hz` варьирует в пределах ±5 %), а **специализированная
метрика интерференции — резко растёт**.

**Gating-критерий B3:** три PNG созданы, открываются, визуально читаемы,
содержат все 5 точек τ_decay.

---

### B4. Отчёт

**Файл:** `REPORT_etap_5_1.md`.

**Атомарный коммит:** `docs: add etap-5.1 completion report`.

**Структура:**

```
1. Что сделано (чек-лист B1–B3)

2. Постановка
   - что свипуем (τ_decay), что фиксируем (τ_rise, seed, ...)
   - 5 точек × 4 сценария = 20 прогонов
   - 1 seed как ограничение

3. Реализация
   3.1 Параметризация CLI (B1)
   3.2 Структура sweep-скрипта (B2)
   3.3 Метрики, в том числе interference_A_to_B (новая)

4. Контрольная сверка с Этапом 5
   - точка τ=2000 воспроизводит Этап 5 в пределах X %
   - подтверждение детерминированности

5. Главный результат: масштабирование по τ_decay
   - таблица recovery_ratio × silence × τ_decay
   - график tau_sweep_recovery_curves.png
   - физическая интерпретация: «τ_decay — параметр окна памяти»

6. Эмпирическая валидация
   - таблица заданных vs восстановленных τ_decay
   - график tau_sweep_empirical_validation.png
   - относительная ошибка по 5 точкам

7. Trade-off памяти
   - график tau_sweep_tradeoff.png
   - таблица interference_A_to_B
   - есть ли оптимум, и в каком диапазоне

8. Устойчивость canonical-метрик
   - таблица e_rate_hz, ca_max, w_eff_max × τ_decay
   - вывод: sub-5% вариация, mGluR-кинетика не ломает базовую динамику

9. Связь с гипотезой ВКР (для главы 4)
   - параметр τ_decay имеет прямое физическое прочтение
   - выбор τ_decay = 2000 мс обоснован: близко к оптимуму trade-off
   - открытый вопрос: как τ_decay должен варьироваться в SNAN-режиме (Этап 8)

10. Ограничения
   - 1 seed → нет статистической значимости
   - τ_rise фиксирован
   - canonical-сценарий A→B→A→silence, в более сложных сценариях
     trade-off может выглядеть иначе

11. Что НЕ сделано и почему

12. Готовность к Этапу 7
```

---

## Регрессионная защита

После каждого коммита:
- **Smoke** (`pytest -m smoke`, ~10 сек) — должен пройти без правки эталонов;
- **`pytest tests/`** (~12 мин) — 0 failures.

Перед B4:
- **Regression** — **НЕ запускать.** Этап 5.1 не меняет hot-path: только
  CLI-обёртки и новый скрипт. Никаких правок `astrocytes/`, `network/`,
  `synapses/`, `neurons/`. Если CLI-параметры не пробрасываются — это
  падение smoke-теста, regression излишен.

`baseline_metrics.json` не сдвигается.

---

## Атомарные коммиты Этапа 5.1

1. `etap-5.1: parametrise tau_decay via CLI in mGluR scripts`
2. `etap-5.1: tau_decay parameter sweep script`
3. `etap-5.1: visualisation of tau_decay sweep` (или объединено с #2)
4. `docs: add etap-5.1 completion report`

Push не делается. Merge в `main` не делается.

---

## Бюджет

| Подэтап | Время Claude Code | CPU |
|---|---|---|
| B1 — CLI-параметризация | ~1 ч | ~3 мин (sanity sweep) |
| B2 — sweep (5 × 4 = 20 прогонов) | ~2 ч | **~200 мин (3.3 ч)** |
| B3 — графики (3 шт.) | ~1.5 ч | минимум |
| B4 — отчёт | ~1.5 ч | минимум |
| **Итого** | **~6 ч** | **~3.5 ч CPU** |

**Длительность по календарю:** 1.5 дня (с учётом ночного прогона B2).

---

## Что меняется в проекте после Этапа 5.1

- `scripts/etap_5_a_test.py` — +CLI флаги, +поле в JSON;
- `scripts/etap_5_mgluR_analysis.py` — +CLI флаги, +поле в JSON;
- `scripts/etap_5_1_tau_sweep.py` — новый;
- `scripts/etap_5_1_tau_sweep_plots.py` — новый (или объединён);
- `results/etap_5_mgluR/sweep_outputs/` — 20 промежуточных JSON;
- `results/etap_5_mgluR/tau_sweep.json` — итоговый;
- `results/etap_5_mgluR/tau_sweep_*.png` — 3 (или 4) PNG;
- `REPORT_etap_5_1.md` — отчёт;
- `baseline.yaml`, `baseline_metrics.json`, hot-path код — **не меняются**.

---

## Чекпоинт перед B4

После B3 (графики) — промежуточный статус мне:
- какие из ожидаемых паттернов подтвердились / расходятся;
- наблюдается ли trade-off (есть оптимум или монотонные тренды?);
- есть ли неожиданности (например, если контрольная τ=2000 расходится с
  Этапом 5 — сразу остановиться, не писать отчёт).

Это нужно, чтобы я мог дать direction для секции 7 («Trade-off памяти»)
и 9 («Связь с гипотезой ВКР»).

---

*TASK создан Claude (научный консультант) для передачи Claude Code через пользователя.
Этап 5.1 — параметрическое расширение Этапа 5 для главы 4 ВКР.
Без разведки части A (узкая задача на готовом коде).*
