# TASK Этапа 6 — Динамические gap junctions (v2)

**Студент:** Кудрин Ф. Г., группа 5130901/20103.
**Ветка:** `gpu-migration`.
**Зависит от:** Этапы 0, 1, 1.5, 2, 5 + часть A Этапа 6 (REPORT_etap_6_recon.md).
**Окружение:** локально, CPU. GPU не нужен.

---

## Что изменилось относительно v1

По итогам разведки (REPORT_etap_6_recon.md) скоуп расширен. Главное изменение — **формальное сравнение функциональных форм gap junction gating**:

- текущая форма `g_eff = g_max / (1 + Ca²/k_half)` (далее — `linear_denom`);
- альтернативная Hill-форма `g_eff = g_max / (1 + Ca²/k_half²)` (далее — `hill_n2`).

Обоснование расширения: текущая форма — авторское решение из НИР, литература (Peracchia 2004) даёт только качественное обоснование. Hill n=2 биохимически более обоснована (двухсайтовое связывание CaM на коннексинах). Сравнение двух форм в одной экспериментальной рамке превращает «эмпирическая формула без литературного обоснования» в **самостоятельный научный вопрос ВКР** для Главы 4.

**Что НЕ меняется в v2:**
- baseline.yaml остаётся с `linear_denom` по умолчанию;
- `baseline_metrics.json` не пересчитывается;
- smoke- и regression-эталоны не сдвигаются.

**Что добавлено в v2:**
- **Блок B0** — параметризация формулы через флаг `gap_form: "linear_denom" | "hill_n2"`, дефолт `"linear_denom"` обеспечивает бит-в-бит совместимость с текущим baseline;
- расширение B1 — тесты теперь покрывают обе формы;
- расширение B2 — анализ для обеих форм (`linear_dyn`, `linear_static`, `hill_dyn`);
- расширение B4 (теперь обязательно при включении) — sweep по `k_half` для обеих форм;
- A_test-replay (новый блок **B6**) — повторение эксперимента A_test (Этап 5) с формой `hill_n2`, чтобы проверить устойчивость mGluR-эффекта к форме gap gating.

---

## Замечания из части A, которые принимаем

1. **`ca_std_between_domains` в B2** — считать по всем 16 астроцитам (`ca_hist.std(dim=1).mean()`), как в `experiments/overlap_domains.py:54-58`.
2. **`g_max` остаётся привязан к `g_gap`** в YAML — не правим, sweep идёт только по `k_half`.
3. **B2 история** — Python-тензоры в памяти, JSON для агрегатов, HDF5 опциональный.
4. **Override-блоки `network/acm_snn.py:138-162`** — не трогаем (техдолг Этапов 4+).
5. **Мёртвый YAML-ключ `astrocytes.gap_junction.enabled`** — не трогаем (документационный долг).
6. **Docstring `AstrocyteLayer`** — можно поправить в B5 одним правкой, как документационный долг; **не критично**, на gating не влияет.

---

## Часть B — исполнение

### B0. Параметризация функциональной формы

**Файл:** `astrocytes/astrocyte.py`, `network/acm_snn.py`, `configs/baseline.yaml`, `configs/default_config2.yaml`.

**Атомарный коммит:** `etap-6: parametrise gap junction functional form via gap_form flag`.

#### B0.1. Изменения в `astrocytes/astrocyte.py`

**Что добавить:**
1. В `__init__` новый параметр `gap_form: str = "linear_denom"`. Допустимые значения: `"linear_denom"`, `"hill_n2"`. Любое другое → `ValueError` с понятным сообщением.
2. Сохранить `self.gap_form = gap_form`.
3. В `_gap_junction_current()` ветка `if self.dynamic_gap:` — расширить:

```python
def _gap_junction_current(self) -> torch.Tensor:
    if self.dynamic_gap:
        if self.gap_form == "linear_denom":
            # Текущая форма из НИР: точка полунасыщения Ca = √k_half
            g_eff = self.g_max / (1.0 + (self.ca ** 2) / self.k_half)
        elif self.gap_form == "hill_n2":
            # Hill-форма n=2: точка полунасыщения Ca = k_half
            g_eff = self.g_max / (1.0 + (self.ca ** 2) / (self.k_half ** 2))
        else:
            raise ValueError(f"Unknown gap_form: {self.gap_form}")
        g_matrix = 0.5 * (g_eff.unsqueeze(0) + g_eff.unsqueeze(1))
        diff = self.ca.unsqueeze(0) - self.ca.unsqueeze(1)
        current = (self.adj * g_matrix * diff).sum(dim=1)
        return current
    else:
        return self.g_gap * (self.adj @ self.ca - self.degree * self.ca)
```

**Что НЕ менять:**
- ничего в ветке `else:` (static-режим);
- никакой логики mGluR, динамики Ca²⁺, модуляции;
- никаких параметров (`g_max`, `k_half`, `g_gap` — остаются как есть).

#### B0.2. Изменения в `network/acm_snn.py`

В блоке распаковки YAML (около строк 178–181) добавить:

```python
gap_form=get_nested(astro_cfg, "gap_junction", "gap_form", default="linear_denom"),
```

Передать `gap_form=` в `AstrocyteLayer(...)`.

#### B0.3. Изменения в YAML-конфигах

**`configs/baseline.yaml`:** добавить ключ
```yaml
astrocytes:
  gap_junction:
    # ... существующие ключи ...
    gap_form: "linear_denom"   # обеспечивает бит-в-бит совместимость с baseline
```

**`configs/default_config2.yaml`:** добавить тот же ключ с тем же значением `"linear_denom"`.

#### B0.4. Регрессионная защита B0

**Главное требование B0:** после применения изменений `baseline_metrics.json` должен остаться **бит-в-бит** актуальным. Дефолт `"linear_denom"` гарантирует, что прежнее поведение сохраняется.

После коммита B0:
1. `pytest tests/test_smoke.py -m smoke` (~10 сек) — все эталоны проходят без правки.
2. `pytest tests/` (~12 мин) — 0 failures на всех существующих тестах.
3. **Опциональная сверка (если есть сомнения):** прогнать canonical 40 сек на baseline.yaml как есть, сравнить ключевые метрики с `baseline_metrics.json` — должны совпадать с машинной точностью.

Если **что-то сдвинулось** — это означает, что мы что-то поменяли в hot-path. Остановиться, разобраться, согласовать.

#### Артефакты B0

- `astrocytes/astrocyte.py` (+1 параметр, +5 строк в `_gap_junction_current`);
- `network/acm_snn.py` (+1 строка в распаковке YAML);
- `configs/baseline.yaml`, `configs/default_config2.yaml` (+1 ключ каждый).

**Gating-критерий B0:** smoke и все существующие тесты проходят, `baseline_metrics.json` не сдвинут.

---

### B1. Тесты валидации dynamic_gap (обновлено относительно v1)

**Файл:** `tests/test_astrocyte.py` (добавить тесты, не править существующие).

**Атомарный коммит:** `etap-6: validation tests for dynamic gap junctions (both functional forms)`.

#### B1.1. `test_dynamic_gap_response_curve_linear_denom`

```python
def test_dynamic_gap_response_curve_linear_denom():
    """Проверяет форму linear_denom: g_eff = g_max / (1 + Ca²/k_half)."""
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        gap_form="linear_denom", dt=0.1,
    )
    test_points = [0.0, 0.05, 0.1, 0.316, 0.5, 1.0]
    for ca_val in test_points:
        astro.ca.fill_(ca_val)
        expected = 0.05 / (1.0 + ca_val**2 / 0.1)
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
        torch.testing.assert_close(
            g_eff[0], torch.tensor(expected),
            rtol=1e-6, atol=1e-6,
        )
    # Точка полунасыщения: Ca = √k_half ≈ 0.316
    astro.ca.fill_(0.31623)  # √0.1
    g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    assert abs(g_eff[0].item() - astro.g_max / 2) < 1e-4
```

#### B1.2. `test_dynamic_gap_response_curve_hill_n2`

```python
def test_dynamic_gap_response_curve_hill_n2():
    """Проверяет форму hill_n2: g_eff = g_max / (1 + Ca²/k_half²)."""
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        gap_form="hill_n2", dt=0.1,
    )
    test_points = [0.0, 0.05, 0.1, 0.316, 0.5, 1.0]
    for ca_val in test_points:
        astro.ca.fill_(ca_val)
        expected = 0.05 / (1.0 + ca_val**2 / 0.1**2)
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
        torch.testing.assert_close(
            g_eff[0], torch.tensor(expected),
            rtol=1e-6, atol=1e-6,
        )
    # Точка полунасыщения: Ca = k_half = 0.1
    astro.ca.fill_(0.1)
    g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
    assert abs(g_eff[0].item() - astro.g_max / 2) < 1e-4
```

#### B1.3. `test_gap_form_extreme_values`

```python
@pytest.mark.parametrize("form", ["linear_denom", "hill_n2"])
def test_gap_form_extreme_values(form):
    """Граничные условия для обеих форм."""
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        gap_form=form, dt=0.1,
    )
    # Ca=0 → g_eff = g_max
    astro.ca.fill_(0.0)
    if form == "linear_denom":
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    else:
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
    assert g_eff[0].item() == astro.g_max

    # Ca=100 → g_eff → 0
    astro.ca.fill_(100.0)
    if form == "linear_denom":
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    else:
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
    assert g_eff[0].item() < 1e-5
```

#### B1.4. `test_gap_current_sign_and_direction`

(Тот же тест, что в TASK v1. Использует дефолтную форму `linear_denom`.)

```python
def test_gap_current_sign_and_direction():
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        gap_form="linear_denom", dt=0.1,
    )
    astro.reset_state()
    astro.ca[0] = 0.5
    astro.ca[1] = 0.05
    astro.ca[2] = 0.05
    astro.ca[3] = 0.05
    current = astro._gap_junction_current()
    assert current[0].item() < 0
    assert current[1].item() > 0
    assert current[2].item() > 0
    assert abs(current.sum().item()) < 1e-6
```

#### B1.5. `test_gap_current_zero_at_equilibrium_all_forms`

```python
@pytest.mark.parametrize("dynamic_form", [
    ("static", "linear_denom"),
    ("dynamic", "linear_denom"),
    ("dynamic", "hill_n2"),
])
def test_gap_current_zero_at_equilibrium_all_forms(dynamic_form):
    mode, form = dynamic_form
    is_dynamic = (mode == "dynamic")
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=is_dynamic, g_max=0.05, k_half=0.1,
        gap_form=form, dt=0.1,
    )
    astro.reset_state()
    astro.ca.fill_(0.5)
    current = astro._gap_junction_current()
    assert current.abs().max().item() < 1e-7
```

#### B1.6. `test_invalid_gap_form_raises`

```python
def test_invalid_gap_form_raises():
    with pytest.raises(ValueError, match="Unknown gap_form"):
        AstrocyteLayer(
            n_excitatory=64, domain_size=4,
            dynamic_gap=True, gap_form="some_garbage", dt=0.1,
        )
```

**Gating-критерий B1:** `pytest tests/test_astrocyte.py -v` — все тесты файла проходят, в том числе 6 новых; smoke не сдвинут.

---

### B2. Скрипт сравнительного анализа

**Файл:** `scripts/etap_6_dyn_gap_analysis.py` (новый).

**Атомарный коммит:** `etap-6: analysis script for dynamic gap dynamics (both forms)`.

#### Конфигурации (3 прогона)

1. **`linear_static`** — копия baseline.yaml с `dynamic_gap: false`. Базовая ветка (без динамики).
2. **`linear_dynamic`** — baseline.yaml как есть. `gap_form="linear_denom"`.
3. **`hill_dynamic`** — копия baseline.yaml с `gap_form: "hill_n2"`. Та же `k_half = 0.1`.

**Важно:** все три прогона на canonical 40 сек, `seed=42`, dt=0.1 мс. Прогон 2 (`linear_dynamic`) **должен бит-в-бит совпадать с результатом prepared `baseline_metrics.json`** — это дополнительная защита от регрессии.

#### Сбор истории

Для каждой конфигурации собирать в Python-тензоры (как Этап 5):
- `ca_history[step, n_astro]`;
- `g_eff_history[step, n_astro]` (только dynamic-прогоны);
- `j_gap_history[step, n_astro]`;
- `a_astro_history[step, n_astro]`;
- `w_eff_mean_history[step]`;
- `spike_counts_history[step, n_astro]` — спайки по доменам, для расчёта `α · S`.

Сохранять в `results/etap_6_dyn_gap/history_{linear_static,linear_dynamic,hill_dynamic}.h5`.

#### Агрегированные метрики

Для каждой конфигурации:
1. `e_rate_hz`, `i_rate_hz` — для сверки с baseline.
2. `ca_max` — максимум по всем шагам и астроцитам.
3. `ca_mean_steady` — среднее по астроцитам за 25–30 с (steady-state в фазе 3 паттерна A).
4. `ca_std_between_domains_steady` — `ca_history[25–30s, :].std(dim=1).mean()` — **главная метрика «изоляции доменов»**.
5. `g_eff_mean_steady` — среднее `g_eff` за 25–30 с (для dynamic-прогонов; для static = `g_gap = 0.05` константа).
6. `j_gap_mean_abs_steady` — среднее по модулю значение тока gap junction за 25–30 с.
7. `alpha_a_to_jgap_ratio` — `(α · a_astro_mean_steady) / j_gap_mean_abs_steady`. **Главная метрика мотивации** — было ~1400 в НИР.
8. `w_eff_max`, `w_eff_amplitude` — для сверки динамики STDP.

Сохранять в `results/etap_6_dyn_gap/aggregated_metrics.json`:

```json
{
  "linear_static": {"e_rate_hz": ..., "ca_max": ..., ...},
  "linear_dynamic": {"e_rate_hz": ..., "ca_max": ..., ...},
  "hill_dynamic": {"e_rate_hz": ..., "ca_max": ..., ...}
}
```

#### Ожидаемые порядки величин

По итогам разведки A3 (sub-1% эффект между `linear_static` и `linear_dynamic` на 18 канонических метриках) **главные различия ожидаются на специализированных метриках 4 и 7**:

| Метрика | `linear_static` | `linear_dynamic` | `hill_dynamic` |
|---|---|---|---|
| `ca_std_between_domains_steady` | низкая (баланс через постоянный gap) | выше | **существенно выше** (гейтинг резче) |
| `g_eff_mean_steady` | 0.05 (константа) | ~0.015–0.025 | **~0.0001–0.001** (отсечка) |
| `alpha_a_to_jgap_ratio` | n/a (J_gap другой механизм) | ~700–1500 | **~10000–50000** |
| `e_rate_hz` | ~21.08 | ~21.03 | возможно слегка выше |
| `ca_max` | ~0.572 | ~0.572 | возможно выше |

**Sanity:** если `hill_dynamic` даёт `g_eff_mean_steady > 0.005` — что-то не так, разобраться до коммита.

#### Артефакты B2

- `scripts/etap_6_dyn_gap_analysis.py`;
- `results/etap_6_dyn_gap/history_{linear_static,linear_dynamic,hill_dynamic}.h5` (HDF5, в `.gitignore`);
- `results/etap_6_dyn_gap/aggregated_metrics.json` (в git, exception в `.gitignore`).

**Бюджет:** ~16 мин × 3 прогона = ~48 мин CPU.

**Gating-критерий B2:** скрипт запускается без ошибок, JSON содержит метрики для трёх конфигураций, `linear_dynamic` совпадает с baseline (e_rate_hz, ca_max) с точностью до 1e-4.

---

### B3. Графический анализ

**Файл:** `scripts/etap_6_dyn_gap_plots.py` (или интегрировать в analysis.py).

**Атомарный коммит:** объединить с B2 или отдельным `etap-6: visualisation of dynamic gap dynamics`.

#### Графики

Все PNG в `results/etap_6_dyn_gap/`, 150 dpi, ~10×6 дюймов.

1. **`response_curves_comparison.png`** — две кривые `g_eff(Ca)` для `linear_denom` и `hill_n2` на одной фигуре в диапазоне Ca∈[0, 1.5].
   - На оси x — Ca²⁺;
   - на оси y — `g_eff / g_max`;
   - вертикальные пунктиры в точках полунасыщения: `Ca = √k_half = 0.316` для linear, `Ca = k_half = 0.1` для hill;
   - аннотации: «linear_denom: плавный переход», «hill_n2: резкий отсечной режим».
   - **Главный иллюстративный график для главы 4 ВКР**.

2. **`phase_portrait_ca_geff.png`** — фазовый портрет `(Ca²⁺, g_eff)` для `linear_dynamic` и `hill_dynamic` на двух подграфиках (или одном с разными цветами).
   - Усреднение по всем 16 астроцитам;
   - цвет — время (colormap viridis 0→40 сек).

3. **`ca_std_timeseries.png`** — временной ряд `ca_history.std(dim=1)` для всех трёх конфигураций на одной фигуре.
   - Три кривые разных цветов;
   - подписи фаз A→B→A→silence снизу.

4. **`alpha_vs_jgap_bar.png`** — bar chart `α · ⟨a_astro⟩` vs `⟨|J_gap|⟩` (steady 25–30 с) для трёх конфигураций.
   - По 2 бара на конфигурацию;
   - в подписи каждой конфигурации — соотношение `(α·a)/J_gap`.

5. **`ca_per_domain_timeseries.png`** — три подграфика (по одному на конфигурацию), на каждом 16 кривых `ca_history[:, i]`, цвет = индекс домена.

**Gating-критерий B3:** пять PNG созданы, открываются, визуально различимы.

---

### B4. Sweep `k_half` (теперь обязательный)

**Файл:** `scripts/etap_6_k_half_sweep.py`.

**Атомарный коммит:** `etap-6: k_half parameter sweep across both gap forms`.

#### Что делает

Прогоняет canonical 40 сек × 5 значений `k_half ∈ {0.01, 0.05, 0.1, 0.5, 1.0}` × 2 формы (`linear_denom`, `hill_n2`) + 1 референс (`linear_static`, `k_half` не используется) = **11 прогонов**.

Метрики — те же 8 из B2.

#### Артефакты

- `results/etap_6_dyn_gap/k_half_sweep.json`:
  ```json
  {
    "linear_static_ref": {...},
    "linear_denom": [{"k_half": 0.01, "metrics": {...}}, ...],
    "hill_n2":      [{"k_half": 0.01, "metrics": {...}}, ...]
  }
  ```
- `results/etap_6_dyn_gap/k_half_sweep_plot.png` — 4 панели:
  - `ca_std_between_domains_steady` vs `k_half` (логарифмическая ось x), две кривые (linear/hill);
  - `alpha_a_to_jgap_ratio` vs `k_half`, две кривые;
  - `e_rate_hz` vs `k_half`, две кривые;
  - `g_eff_mean_steady` vs `k_half`, две кривые.

**Бюджет:** 11 прогонов × 16 мин = **~3 часа CPU**.

**Gating-критерий B4:** sweep завершён, JSON и PNG созданы. Если какой-то прогон расходится (NaN, бесконечности) — фиксировать в отчёте.

---

### B5. A_test-replay с формой `hill_n2`

**Файл:** `scripts/etap_6_a_test_hill.py` (по образцу `etap_5_a_test_*.py`).

**Атомарный коммит:** `etap-6: A_test replay with hill_n2 gap form`.

#### Что делает

Повторяет ровно тот же экспериментальный протокол A_test, что прошёл в Этапе 5 (`warm-up 5 с → pattern_A 10 с → silence {3/6/10 с} → pattern_A_test 10 с`), но с `gap_form="hill_n2"` вместо `linear_denom`. **Только три прогона: mGluR+hill_n2 для silence ∈ {3, 6, 10} с.**

#### Что сравнивать

Из Этапа 5 уже есть данные:
- mGluR+linear_dynamic для silence ∈ {3, 6, 10} с;
- Heaviside+linear_dynamic для silence ∈ {3, 6, 10} с.

Добавляем третью ось — `hill_dynamic`. Получается матрица 2 (mGluR/Heaviside) × 2 (linear/hill) × 3 (silence). **Heaviside+hill** не запускаем (без mGluR-памяти `a_astro` обнуляется мгновенно — форма gap почти не должна влиять, проверка избыточна; но если время позволит — добавить).

#### Главная метрика

Та же, что в A_test: отношение `e_rate_phase3 / e_rate_phase1`. Восстановление отклика после паузы.

#### Артефакты

- `results/etap_6_dyn_gap/a_test_hill_results.json` — три точки для `mGluR+hill`;
- `results/etap_6_dyn_gap/a_test_form_comparison_plot.png` — на одной фигуре два графика (mGluR+linear и mGluR+hill) + Heaviside baseline; ось x — `silence_duration`, ось y — `e_rate_phase3 / e_rate_phase1`.

#### Ожидаемый результат

- Если форма gap junctions **не критична** для mGluR-эффекта — две кривые `mGluR+linear` и `mGluR+hill` сольются. Это означает, что mGluR-память работает преимущественно через `a_astro`, gap junctions играют вторичную роль. **Хороший результат: подтверждает робастность mGluR-эффекта.**
- Если форма gap junctions **влияет** — кривые разойдутся. В этом случае направление расхождения скажет, какая форма усиливает контекстную память. **Тоже хороший результат: указывает на нетривиальное взаимодействие mGluR ↔ gap_form.**

В любом исходе — содержательный результат для главы 3 ВКР.

**Бюджет:** 3 прогона × ~6.5 мин (A_test короче canonical) = **~20 мин CPU**.

**Gating-критерий B5:** три прогона завершены, JSON и PNG созданы, e_rate_phase1 для всех трёх прогонов одинаков с точностью до 0.01 Гц (проверка изоляции эксперимента, как в Этапе 5).

---

### B6. Отчёт REPORT_etap_6.md

**Атомарный коммит:** `docs: add etap-6 completion report`.

**Структура:**

```
1. Что сделано (чек-лист по B0–B5)

2. Реализация
   2.1 Параметризация формы (B0)
       - изменения в astrocyte.py, acm_snn.py, YAML
       - подтверждение бит-в-бит совместимости с baseline
   2.2 Анализ двух функциональных форм
       - формулы и их математические свойства
       - точки полунасыщения

3. Обоснование выбора формы (для главы 4 ВКР)
   - Peracchia 2004: качественный механизм (CaM-опосредованный gating)
   - текущая форма linear_denom: авторское решение из НИР
   - Hill n=2: биохимическая мотивация (двухсайтовое связывание)
   - сравнение через канонический эксперимент

4. Тесты B1 — результаты

5. Анализ B2/B3: linear_static vs linear_dynamic vs hill_dynamic
   - таблица 8 агрегатов × 3 конфигурации
   - физическая интерпретация различий
   - график response_curves (главный для главы 4)
   - таблица α·a / J_gap для всех конфигураций (главный результат мотивации)

6. Sweep B4 — параметрическая чувствительность
   - 11 точек, таблица + графики
   - обсуждение оптимума k_half для каждой формы

7. A_test-replay B5 — устойчивость mGluR-эффекта к форме gap
   - совпадают ли кривые e_rate_phase3/phase1?
   - что это значит для гипотезы ВКР

8. Связь с гипотезой ВКР
   - Consequence 1: динамические gap junctions усиливают изоляцию доменов;
     для какой формы эффект сильнее;
   - совместная работа mGluR + gap_form: двухступенчатый механизм памяти

9. Найденные дефекты (TODO в техдолг)
   - g_max привязан к g_gap;
   - мёртвый ключ enabled;
   - неполный docstring AstrocyteLayer (опц. правка в этом этапе);
   - override-блоки Parameter→Buffer (для Этапа 4+).

10. Что НЕ сделано и почему

11. Готовность к Этапу 7 (батчирование)
```

---

## Регрессионная защита (на каждом подшаге B0–B5)

После **каждого коммита**:
1. **Smoke** (`pytest tests/test_smoke.py -m smoke`, ~10 сек) — должен пройти без правки эталонов.
2. **`pytest tests/`** (без regression, ~12 мин) — 0 failures.

После B0 (критически):
3. Прогнать canonical 40 сек на baseline.yaml как есть, сверить с `baseline_metrics.json`. **Бит-в-бит совпадение обязательно.**

После всех B (перед B6):
4. **Regression** (`pytest tests/test_smoke.py -m regression`, ~25–60 мин) — должен пройти на существующем `baseline_metrics.json` без правок.

**Если эталоны сдвигаются на любом шаге** — это нарушение скоупа Этапа 6. Остановиться, разобраться, согласовать с пользователем до коммита.

---

## Атомарные коммиты Этапа 6

1. `etap-6: parametrise gap junction functional form via gap_form flag`
2. `etap-6: validation tests for dynamic gap junctions (both functional forms)`
3. `etap-6: analysis script for dynamic gap dynamics (both forms)`
4. `etap-6: k_half parameter sweep across both gap forms`
5. `etap-6: A_test replay with hill_n2 gap form`
6. `docs: add etap-6 completion report`

Push не делается. Merge в `main` не делается.

---

## Бюджет

| Подэтап | Время Claude Code | CPU |
|---|---|---|
| B0 — параметризация | ~1 ч | минимум (smoke + tests) |
| B1 — тесты (6 шт.) | ~1.5 ч | минимум |
| B2 — анализ (3 конфигурации) | ~2 ч | ~50 мин |
| B3 — графики (5 шт.) | ~1.5 ч | минимум |
| B4 — sweep (11 точек) | ~1.5 ч | ~3 ч |
| B5 — A_test-replay (3 точки) | ~1 ч | ~20 мин |
| B6 — отчёт | ~1.5 ч | regression ~25–60 мин |
| **Итого** | **~10 ч** | **~5 ч CPU** |

**Длительность по календарю:** 4 дня.

---

## Что меняется в проекте после Этапа 6

- `astrocytes/astrocyte.py` — +1 параметр, +5 строк в hot-path;
- `network/acm_snn.py` — +1 строка распаковки YAML;
- `configs/baseline.yaml`, `configs/default_config2.yaml` — +1 ключ `gap_form`;
- `tests/test_astrocyte.py` — 6 новых тестов;
- `scripts/etap_6_dyn_gap_analysis.py` — новый;
- `scripts/etap_6_dyn_gap_plots.py` — новый (или интегрирован);
- `scripts/etap_6_k_half_sweep.py` — новый;
- `scripts/etap_6_a_test_hill.py` — новый;
- `results/etap_6_dyn_gap/` — JSON, PNG, HDF5 (HDF5 не в git);
- `.gitignore` — exception для `etap_6_dyn_gap`;
- `REPORT_etap_6.md` — отчёт;
- `baseline_metrics.json` — **не меняется**.

---

*TASK v2 создан Claude (научный консультант) для передачи Claude Code через пользователя.
Расширен относительно v1 формальным сравнением функциональных форм (Вариант 2 по выбору пользователя).
Все вилки закрыты, готов к исполнению.*
