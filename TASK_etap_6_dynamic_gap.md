# TASK Этапа 6 — Динамические gap junctions

**Студент:** Кудрин Ф. Г., группа 5130901/20103.
**Ветка:** `gpu-migration`.
**Зависит от:** Этапы 0, 1, 1.5, 2, 5 (готовая инфраструктура + mGluR-кинетика).
**Окружение:** локально, CPU. GPU не нужен.

---

## Контекст

`dynamic_gap=true` уже активен в `configs/baseline.yaml` со Этапа 0. Регрессия проходит, smoke не сдвинут. Формула проводимости в `astrocytes/astrocyte.py:281`:

```python
g_eff = self.g_max / (1.0 + (self.ca ** 2) / self.k_half)
```

Парная проводимость симметрична: `g_ij = 0.5 · (g_eff_i + g_eff_j)`. Ток:

```python
diff = self.ca.unsqueeze(0) - self.ca.unsqueeze(1)   # diff[i, j] = Ca_j − Ca_i
current = (self.adj * g_matrix * diff).sum(dim=1)
```

При `g_max = 0.05`, `k_half = 0.1`:
- `Ca = 0`  → `g_eff = 0.05` (максимум, равен статической);
- `Ca ≈ 0.316 = √k_half` → `g_eff = 0.025` (половина максимума);
- `Ca → ∞` → `g_eff → 0`.

**Формула — авторское решение Кудрина Ф.Г. из НИР** (эксп. 5.4, Заметка 3). В литературе проекта (Peracchia 2004, Gong 2024, Gordleeva 2025, Giaume 2010) точная функциональная форма для gap junction `g_eff(Ca²⁺)` не дана: Peracchia 2004 описывает только качественную зависимость, Gong/Gordleeva используют упрощение `J_gap = d_ca · ΔCa` без зависимости от Ca²⁺. Этот выбор формы остаётся в коде Этапа 6, обоснование заносим в отчёт.

**Что Этап 6 НЕ делает:**
- не меняет формулу `g_eff`;
- не меняет статические параметры (`g_max`, `k_half`);
- не меняет baseline (smoke и regression эталоны должны остаться побитово);
- не правит «попутно» override-блоки `network/acm_snn.py:138–161` (техдолг Этапа 4+).

**Что Этап 6 ДЕЛАЕТ:**
- даёт численную валидацию текущей реализации (тесты);
- даёт содержательное сравнение `dynamic_gap=true` vs `dynamic_gap=false` на canonical 40 сек;
- даёт графический анализ через скрипт (как Этап 5, без расширения мониторинга);
- (опционально) sweep по `k_half` для параметрической чувствительности.

---

## Часть A — разведка

**Цель:** собрать факты о текущем состоянии и поведении dynamic gap junctions перед написанием тестов и аналитического скрипта. Никаких правок production-кода в части A.

### A1. Карта текущего состояния

Считать и описать:

1. **`astrocytes/astrocyte.py`:**
   - точный код `_gap_junction_current()` (строки 269–290);
   - где читаются `dynamic_gap`, `g_max`, `k_half`, `g_gap`;
   - чем отличается путь `dynamic_gap=True` от `dynamic_gap=False` строка-к-строке.

2. **`network/acm_snn.py:178–181`:**
   - как `dynamic_gap`, `g_max`, `k_half` читаются из YAML и передаются в `AstrocyteLayer`;
   - подтвердить, что fail-safe дефолты соответствуют статической ветке.

3. **`configs/baseline.yaml` и `configs/default_config2.yaml`:**
   - в каком статусе `dynamic_gap` в каждом конфиге;
   - значения `g_gap`, `g_max`, `k_half`.

4. **Тесты:**
   - перечислить все тесты, упоминающие `gap_junction`, `g_gap`, `gap_current`, `dynamic_gap` в `tests/`;
   - указать, что они проверяют (статическая ветка / динамическая / обе).

5. **Эксперименты НИР:**
   - найти в `experiments/` стенды, использующие gap junctions явно (`overlap_domains.py`, `param_sweep.py` и т. д.);
   - проверить, есть ли в них прямые обращения к `g_gap` или `g_eff`, которые могут сломаться при включённом `dynamic_gap`.

### A2. Sanity-проверка формулы в Python-консоли

Запустить точечно (изолированно от полной сети, через REPL или `scripts/etap_6_recon.py`):

```python
import torch
from astrocytes.astrocyte import AstrocyteLayer

# Минимальная пара: 4 астроцита (сетка 2×2), все параметры по умолчанию baseline
astro = AstrocyteLayer(
    n_excitatory=64, domain_size=4,
    g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
    dt=0.1,
)

# Прогон 1: оба активны
astro.reset_state()
astro.ca[0] = 0.5
astro.ca[1] = 0.5
current = astro._gap_junction_current()
print("ca_eq:", current)  # ожидается ≈ 0 (нет градиента)

# Прогон 2: градиент
astro.reset_state()
astro.ca[0] = 0.5
astro.ca[1] = 0.05
current = astro._gap_junction_current()
print("ca_grad:", current)  # current[0] < 0 (Ca течёт от 0 к 1), current[1] > 0

# Прогон 3: насыщение
for ca_val in [0.0, 0.1, 0.316, 0.5, 1.0, 10.0]:
    astro.ca.fill_(ca_val)
    g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    print(f"Ca={ca_val:6.3f}, g_eff={g_eff[0].item():.6f}")
```

**Что фиксировать в отчёте разведки:**
- значения `current` в прогонах 1 и 2 (численно);
- таблица `g_eff(Ca)` для шести точек;
- любые несоответствия ожиданию (`g_eff(0) ≈ g_max`, `g_eff(Ca→∞) ≈ 0`, точка полунасыщения примерно `√k_half`).

### A3. Влияние `dynamic_gap` на canonical метрики

Прогнать canonical 40 сек **два раза**:

1. baseline.yaml как есть (`dynamic_gap: true`) — это `baseline_metrics.json` (уже есть);
2. копия baseline.yaml с `dynamic_gap: false` — назовём `baseline_static_gap_metrics.json`.

Сравнить все 18 метрик. Записать таблицу в отчёт разведки:
- какие метрики сдвинулись и насколько;
- ожидается, что `acm_snn.ca_max` (динамика изоляции при высоком Ca²⁺) и `acm_snn.ca_mean_steady` будут отличаться от статической ветки заметно;
- `snn_baseline.*` должны быть **очень близки** (gap junction даёт `J_gap = O(0.005)` при `α·S = O(7)` — соотношение ~1/1400, см. эксп. 5.4 НИР);
- никакие эталоны smoke/regression этим прогоном не меняются.

**Важно:** этот прогон — для понимания того, какие количественные эффекты ловить в части B, а не для пересчёта baseline. `baseline_metrics.json` остаётся как есть.

### A4. Ловушки и риски

Перечислить найденное:
- override-блоки в `network/acm_snn.py:138–161` (Parameter вместо Buffer) — техдолг, не трогать;
- любые места в `experiments/` или `tests/`, которые могут упасть при `dynamic_gap=true/false`;
- замеченные несоответствия между документацией (docstrings, комментарии) и реальным кодом по gap junctions.

### Артефакт части A

`/tmp/REPORT_etap_6_recon.md` (или `%TEMP%/REPORT_etap_6_recon.md` на Windows) со структурой:

```
1. Карта текущего состояния
   - astrocyte.py: точные строки и логика
   - acm_snn.py: распаковка YAML
   - configs/: значения параметров
   - тесты: список и покрытие
   - эксперименты НИР: упоминания
2. Sanity-проверка формулы
   - таблицы и значения из A2
   - все 3 прогона
3. Влияние dynamic_gap на canonical
   - таблица 18 метрик: dynamic vs static
   - комментарий по каждой различимой метрике
4. Ловушки и риски
5. Готовность к части B: да/нет, с пояснением
```

---

## ЧЕКПОИНТ

После части A:
1. Claude Code присылает `REPORT_etap_6_recon.md` пользователю.
2. Пользователь передаёт его мне в чате.
3. Я ревизую, пишу `TASK_etap_6_dynamic_gap_v2.md` с уточнениями и согласованным скоупом части B.
4. Только после v2 Claude Code приступает к части B.

**Без чекпоинта часть B не начинается.**

---

## Часть B — исполнение

### B1. Тесты валидации dynamic_gap

**Файл:** `tests/test_astrocyte.py` (добавить три новых теста, не править существующие).

**Атомарный коммит:** `etap-6: validation tests for dynamic gap junctions`.

#### B1.1. `test_dynamic_gap_response_curve`

Проверить, что `g_eff` действительно падает с ростом `Ca²⁺` по формуле `g_max / (1 + Ca²/k_half)`.

```python
def test_dynamic_gap_response_curve():
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        dt=0.1,
    )
    test_points = [0.0, 0.05, 0.1, 0.316, 0.5, 1.0]
    for ca_val in test_points:
        astro.ca.fill_(ca_val)
        # Извлечь g_eff через ту же формулу, что и в _gap_junction_current
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
        expected = 0.05 / (1.0 + ca_val**2 / 0.1)
        torch.testing.assert_close(
            g_eff[0], torch.tensor(expected),
            rtol=1e-6, atol=1e-6,
        )
    # Граничные условия
    astro.ca.fill_(0.0)
    g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    assert g_eff[0].item() == astro.g_max  # точно g_max при Ca=0

    astro.ca.fill_(100.0)
    g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    assert g_eff[0].item() < 1e-5  # практически 0 при Ca→∞
```

#### B1.2. `test_gap_current_sign_and_direction`

Проверить, что ток через gap junction направлен правильно: от высокого `Ca²⁺` к низкому.

```python
def test_gap_current_sign_and_direction():
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        dt=0.1,
    )
    astro.reset_state()
    # Двухмерная сетка 2x2 → астроцит 0 соседствует с 1 и 2
    astro.ca[0] = 0.5
    astro.ca[1] = 0.05
    astro.ca[2] = 0.05
    astro.ca[3] = 0.05
    current = astro._gap_junction_current()
    # У астроцита 0 — два соседа с меньшим Ca → ток отрицательный (отдаёт)
    assert current[0].item() < 0, f"current[0]={current[0]}"
    # У астроцитов 1 и 2 — один сосед с большим Ca → ток положительный (принимает)
    assert current[1].item() > 0, f"current[1]={current[1]}"
    assert current[2].item() > 0, f"current[2]={current[2]}"
    # Сохранение тока в сети: сумма = 0 (закрытая система)
    assert abs(current.sum().item()) < 1e-6
```

#### B1.3. `test_dynamic_vs_static_gap_at_equilibrium`

Когда все астроциты на одинаковом Ca²⁺, ток через gap junctions = 0 независимо от dynamic/static. Это инвариант, должен соблюдаться побитово.

```python
@pytest.mark.parametrize("dynamic", [True, False])
def test_gap_current_zero_at_equilibrium(dynamic):
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=dynamic, g_max=0.05, k_half=0.1,
        dt=0.1,
    )
    astro.reset_state()
    astro.ca.fill_(0.5)  # все одинаковые
    current = astro._gap_junction_current()
    # Все нули с машинной точностью
    assert current.abs().max().item() < 1e-7
```

**Gating-критерий B1:** `pytest tests/test_astrocyte.py -v` — все тесты файла проходят, в том числе 3 новых; smoke не сдвинут.

---

### B2. Скрипт сравнительного анализа

**Файл:** `scripts/etap_6_dyn_gap_analysis.py` (новый).

**Атомарный коммит:** `etap-6: analysis script for dynamic gap dynamics`.

#### Что делает скрипт

1. Загружает `configs/baseline.yaml` дважды:
   - `cfg_dyn` — как есть (`dynamic_gap: true`);
   - `cfg_stat` — копия с `cfg_stat["astrocytes"]["gap_junction"]["dynamic_gap"] = False`.

2. Для каждой конфигурации:
   - запускает canonical 40 сек (`A → B → A → silence`, `seed=42`) через `run_canonical` или явный цикл `step()`;
   - **собирает историю напрямую через `step()`-цикл** (без `NetworkMonitor`, как в Этапе 5), сохраняет в Python-тензоры:
     - `ca_history[step, n_astro]` — концентрация кальция;
     - `g_eff_history[step, n_astro]` — эффективная проводимость **только для dynamic**;
     - `j_gap_history[step, n_astro]` — ток через gap junctions;
     - `a_astro_history[step, n_astro]` — активация астроцита (для расчёта соотношения с `J_gap`);
     - `w_eff_mean_history[step]` — средний эффективный вес;
     - `spike_counts_history[step, n_astro]` — спайки по доменам (для `α · S`).

3. Сохраняет историю в `results/etap_6_dyn_gap/history_dyn.h5` и `history_stat.h5`.

4. Считает агрегаты:
   - `ca_max`, `ca_mean_steady` (как в `baseline_metrics`);
   - `ca_std_between_domains` — стандартное отклонение `Ca²⁺` между астроцитами в установившемся режиме (25–30 с) — **главная метрика «изоляции доменов»** (по эксп. 5.4 НИР, dynamic должен дать больше);
   - средний `g_eff` в установившемся режиме (только для dynamic) — сравнить со статической `g_gap = 0.05`;
   - `J_gap_mean_abs` — среднее по модулю значение тока gap junction в установившемся режиме;
   - `(α · a_astro_mean) / J_gap_mean_abs` — то самое соотношение из НИР (было ~1400).

#### Что НЕ делает скрипт

- Не создаёт snapshot через `NetworkMonitor`. Это технический долг для Волны 2.
- Не пересчитывает `baseline_metrics.json`. Все агрегаты — отдельный JSON в `results/etap_6_dyn_gap/aggregated_metrics.json`, не путать с регрессионным baseline.

#### Артефакты B2

- `scripts/etap_6_dyn_gap_analysis.py` — скрипт;
- `results/etap_6_dyn_gap/history_dyn.h5`, `history_stat.h5` — сырые истории (HDF5, не в git);
- `results/etap_6_dyn_gap/aggregated_metrics.json` — агрегированные числа (в git);
- `.gitignore` exception `!results/etap_6_dyn_gap/{*.png,*.json}` — как в Этапе 5.

**Gating-критерий B2:** скрипт запускается без ошибок, оба прогона завершаются, JSON содержит все агрегаты, числа физичны (см. ожидания ниже).

#### Ожидаемые порядки величин (для sanity)

Из эксп. 5.4 НИР (`alpha=7`, но у нас сейчас `alpha=10`):

| Метрика | Static | Dynamic | Ожидание |
|---|---|---|---|
| `ca_max` | ~0.526 | ~0.610 | dynamic > static на ~10–20 % |
| `ca_std_between_domains` (steady) | ниже | выше | dynamic создаёт контраст |
| `(α · a_astro_mean) / J_gap_mean_abs` | — | ~1000–1500 | НИР: 1400 |
| средний `g_eff` (dynamic) | n/a | ~0.015–0.025 | при steady Ca ≈ 0.3–0.5 |

Если порядки сильно расходятся (разница в 10× и больше) — остановиться, разобраться, **до коммита**.

---

### B3. Графический анализ

**Файл:** `scripts/etap_6_dyn_gap_plots.py` (новый) или продолжение `etap_6_dyn_gap_analysis.py` (на усмотрение Claude Code, лишь бы код был читаем).

**Атомарный коммит:** объединить с B2 в `etap-6: analysis script for dynamic gap dynamics`, либо отдельным `etap-6: visualisation of dynamic gap dynamics` — на выбор.

#### Графики

Все четыре — PNG в `results/etap_6_dyn_gap/`, 150 dpi, размер ~10×6 дюймов:

1. **`phase_portrait_ca_geff.png`** — фазовый портрет `(Ca²⁺, g_eff)` для усреднённого по всем астроцитам сигнала, 40 сек, цвет — время.
   - Источник: `ca_history.mean(dim=1)` × `g_eff_history.mean(dim=1)`.
   - Ожидание: монотонная гиперболическая кривая, без гистерезиса (формула безпамятная).
   - Подписать на графике точку полунасыщения `Ca = √k_half ≈ 0.316`.

2. **`ca_std_timeseries.png`** — временной ряд `ca_std_between_domains` для dynamic и static на одной фигуре.
   - Источник: `ca_history.std(dim=1)` для каждого шага.
   - Ожидание: dynamic > static в фазах активного паттерна.

3. **`alpha_vs_jgap_bar.png`** — сравнительный bar chart `α · ⟨a_astro⟩` vs `⟨|J_gap|⟩` для dynamic и static в установившемся режиме (25–30 с).
   - Числа в подписи: соотношения для обеих веток.
   - Это **главная иллюстрация мотивации Этапа 6** в связке с mGluR.

4. **`ca_per_domain_timeseries.png`** — `ca_history[:, i]` для всех 16 астроцитов, две панели (dynamic / static), цвет — индекс домена.
   - Ожидание: dynamic ветвь — более выраженные «частоколы» (каждый домен на своём уровне Ca²⁺), static — более сглаженная.

#### Gating-критерий B3

Четыре PNG созданы, открываются, визуально различимы между dynamic и static.

---

### B4. (Опционально) Sweep `k_half`

**Условие включения:** к концу B3 остаётся ≥ 1 день таймбокса И отчёт разведки не выявил структурных проблем.

**Файл:** `scripts/etap_6_k_half_sweep.py`.

**Атомарный коммит:** `etap-6: k_half parameter sweep`.

#### Что делает

Прогоняет canonical 40 сек × 5 значений `k_half ∈ {0.01, 0.05, 0.1, 0.5, 1.0}` для `dynamic_gap=True`, плюс одна референсная точка `dynamic_gap=False`.

Метрики (как в B2):
- `ca_max`, `ca_mean_steady`;
- `ca_std_between_domains` (steady);
- `(α · a_astro_mean) / J_gap_mean_abs`;
- `e_rate_hz`, `i_rate_hz`.

#### Артефакты

- `results/etap_6_dyn_gap/k_half_sweep.json` — 6 точек с метриками;
- `results/etap_6_dyn_gap/k_half_sweep_plot.png` — три панели:
  - метрики vs `k_half` (логарифмическая ось x);
  - `(α · a) / J_gap` соотношение vs `k_half`;
  - `e_rate_hz` vs `k_half`.

**Бюджет CPU:** 6 прогонов × ~25 мин = ~2.5 часа.

**Gating-критерий B4:** sweep завершён, JSON и PNG созданы. Если какой-то прогон расходится (NaN, бесконечности) — фиксировать в отчёте, не блокер.

---

### B5. Отчёт REPORT_etap_6.md

**Атомарный коммит:** `docs: add etap-6 completion report`.

**Структура:**

```
1. Что сделано (чек-лист по B1–B4)
2. Реализация
   - текущее состояние формулы (с цитатой кода)
   - явная фиксация: формула — авторская из НИР, литература даёт качественное обоснование
3. Тесты B1 — что проверено, как, результаты
4. Анализ B2: dynamic vs static
   - таблица 6 агрегатов
   - физическая интерпретация различий
   - соотношение α·a / J_gap (главный результат, в связке с mGluR)
5. Графики B3
6. (Опц.) Sweep B4 — таблица и интерпретация
7. Связь с гипотезой ВКР
   - Consequence 1: динамические gap junctions усиливают изоляцию доменов;
   - вместе с mGluR создают двухступенчатый механизм контекстной памяти
8. Найденные дефекты (TODO)
9. Что НЕ сделано и почему
10. Готовность к Этапу 7 (батчирование)
```

---

## Регрессионная защита (на каждом подшаге B)

После каждого коммита (B1, B2, B3, B4):
1. **Smoke** (`pytest tests/test_smoke.py -m smoke`, ~10 сек) — должен пройти без правки эталонов.
2. **`pytest tests/`** (без regression, ~12 мин) — 0 failures.

Перед итоговым коммитом B5:
3. **Regression** (`pytest tests/test_smoke.py -m regression`, ~25–60 мин) — должен пройти на **существующем** `baseline_metrics.json` без правок. Если хоть одно число сдвинулось — это ошибка, остановиться, разобраться.

**Если эталоны сдвигаются на любом шаге** — это нарушение скоупа Этапа 6 (мы не меняем физику, только добавляем тесты и анализ). Остановиться, разобраться, согласовать с пользователем до коммита.

---

## Атомарные коммиты Этапа 6 (предварительный список)

1. `etap-6: validation tests for dynamic gap junctions`
2. `etap-6: analysis script for dynamic gap dynamics`
3. (опц.) `etap-6: k_half parameter sweep`
4. `docs: add etap-6 completion report`

Push не делается. Merge в `main` не делается.

---

## Бюджет

| Подэтап | Время Claude Code | CPU |
|---|---|---|
| A — разведка | ~1.5 ч | ~50 мин (canonical static-gap прогон) |
| B1 — тесты | ~1 ч | минимум |
| B2 — скрипт анализа | ~2 ч | ~50 мин (×2 canonical) |
| B3 — графики | ~1 ч | минимум |
| B4 — sweep (опц.) | ~1 ч | ~2.5 ч (6 canonical) |
| B5 — отчёт | ~1 ч | regression ~25–60 мин |
| **Итого без B4** | **~7 ч** | **~2.5 ч CPU** |
| **Итого с B4** | **~8 ч** | **~5 ч CPU** |

**Длительность по календарю:** 3 дня (без B4), 4 дня (с B4).

---

## Что меняется в `/mnt/project/` после Этапа 6

- `tests/test_astrocyte.py` — три новых теста;
- `scripts/etap_6_dyn_gap_analysis.py` — новый;
- (опц.) `scripts/etap_6_k_half_sweep.py` — новый;
- `results/etap_6_dyn_gap/` — JSON + PNG (HDF5 не в git);
- `.gitignore` — exception для `etap_6_dyn_gap`;
- `REPORT_etap_6.md` — отчёт;
- `baseline_metrics.json` — **не меняется**.

---

## Готовность к Этапу 7 после Этапа 6

После завершения Этапа 6 Этап 7 (батчирование) разблокирован. Этап 7 — самый инвазивный из CPU-этапов: batch-измерение во всех буферах, `torch.outer → torch.einsum`. Это фундамент для всех экспериментов SNAN, Split-MNIST, DvsGesture.

---

*TASK создан Claude (научный консультант) для передачи Claude Code через пользователя.
Этот документ — версия v1. После части A — обновление до v2 по итогам разведки.*
