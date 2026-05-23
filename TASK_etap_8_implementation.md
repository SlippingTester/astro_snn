# TASK — Этап 8, часть B (Sustained-Stimulation Continual Memory)

**Студент:** Кудрин Ф. Г., группа 5130901/20103.
**Тема:** «Биологически правдоподобные нейронные сети с астроцитарной модуляцией» (ACM-SNN).
**Ветка:** `gpu-migration` (продолжение, без push в `main`).
**Дата:** 14 мая 2026.
**Зависит от:** завершённой части A разведки (REPORT_etap_8_recon.md, коммит финал A2.7).
**Согласовано с консультантом** (Бендерская Е. Н., 13 мая 2026): новый формат эксперимента одобрен.

---

## §1. Контекст и цели

### 1.1. Что показала часть A

Разведка установила:

1. **STDP** в нашей малой сети (256 exc) за реалистичное CPU-время (≤30 сек pretrain) даёт **пренебрежимый** прирост separability (`Δsep ≤ 0.04` под порогом 0.05).

2. **Астроциты** в формате коротких presentations (200 мс) **не активируются**: 200 мс несовместимы с биологически реалистичной кинетикой Ca²⁺ (`τ_ca = 3000 мс`, `τ_rise_mGluR = 500 мс`).

3. **Архитектурная селективность** (mask + initial weights) даёт `separability ≈ 0.28-0.36` без обучения и без астроцитов.

4. На длительной (≥ 2 сек) стимуляции при 95/10 Гц астроциты **активируются стабильно**: `a_astro_mean = 0.303`, `w_eff/w_base = 1.61`, положительная обратная связь γ × a_astro работает (A2.7 phase 1 v2).

### 1.2. Цель части B

**Проверить переформулированное следствие 1**: «Астроцитарная модуляция усиливает функциональную селективность сети **в режиме длительной стационарной стимуляции** (sustained), для biologically realistic temporal scales».

Главный эксперимент — **Sustained-Stimulation Continual Memory** на 7 паттернах × 4 уровня шума × 3 повторения, сравнение ACM-SNN (γ=2) vs SNN baseline (γ=0) на тех же `w_base`.

Дополнительный эксперимент — **Cued Negative Control**: повторение SNAN-формата Gordleeva (200 мс presentations) для демонстрации, что **временной масштаб стимуляции является критическим параметром**. Это методологический вклад работы.

### 1.3. Главная гипотеза части B (численная)

**H1 (sustained):** `Δsep(γ=2 vs γ=0) ≥ 0.05` в sustained-формате на чистых (noise=0) cue. Если это не выполнено — гипотеза не подтверждена, серьёзная дискуссия.

**H2 (robustness):** `corr(recall, target)` падает медленнее с шумом при γ=2, чем при γ=0. Конкретно: при noise=0.3 разрыв `corr(γ=2) − corr(γ=0) ≥ 0.10`.

**H3 (cued negative control):** в cued-формате `Δsep(γ=2 vs γ=0) < 0.05` — подтверждение разведочного результата.

H1 + H2 = **переформулированное следствие 1 подтверждено**.
H3 = **методологический вклад** (зафиксирован в ВКР как самостоятельный результат).

---

## §2. Зафиксированные методологические решения

| # | Параметр | Значение | Источник |
|---|---|---|---|
| 1 | Размер сети | 256 exc + 64 inh + 16 астро | A2.7 (на 576 астроциты тихие) |
| 2 | Режим входа | active=95 Гц, inactive=10 Гц | A2.7 phase 1 v2 |
| 3 | Pretrain | γ=0, STDP on, 30 сек per pattern | P.3 S2 на 256 (Δsep=+0.037) |
| 4 | Число паттернов | **7** из {K, X, U, E, A, 0, 1, 2, 4, 7} | Gordleeva initial pool size |
| 5 | Конкретный набор | K, X, U, E, A, 0, 1, 2 → **первые 7** (K..2) или равномерно 7 | решение в §3.2 |
| 6 | Sustained testing | 2 сек stim, окно [700, 2000] мс | A2.7: 700 мс на Ca²⁺ выход на стационар |
| 7 | Cued testing | 200 мс stim, окно [50, 200] мс | формат Gordleeva |
| 8 | γ для testing | 2.0 (ACM-SNN) vs 0.0 (SNN baseline) | стандарт ВКР |
| 9 | STDP в testing | off (`learning_enabled=False`) | стандарт |
| 10 | Warm-up перед cue | 6 сек @ 10 Гц на всех 64 входах | A2.7 v2 (×2 от исходного) |
| 11 | Pause между cue | 1000 мс silence | A2.7 |
| 12 | Noise levels | {0.0, 0.1, 0.2, 0.3} | Gordleeva-стиль |
| 13 | Reps per condition | 3 (разные Poisson seeds на cue) | для error bars |
| 14 | Global seed | 42 | canonical |
| 15 | dt | 0.1 мс | canonical |

### 2.1. Выбор 7 паттернов

A1 показал минимальную Hamming distance 12 на паре (K, 7). Для 7-паттерного pool **выбрать 7 паттернов с попарным Hamming ≥ 14** — это уберёт самую близкую пару K-7. Кандидаты для исключения: 7 (близок к K) или одна из похожих пар.

**Финальный выбор делается в фазе разведки В.1** (см. §5.1) — Claude Code рассчитает топ-7 по min-Hamming и сохранит в JSON. Студент/консультант (Claude) одобрит на чекпоинте 1.

### 2.2. Метод `ACMSNNNetwork.set_gamma()`

**Минимальная правка `acm_snn.py`:**

```python
def set_gamma(self, value: float) -> None:
    """Set astrocyte modulation strength. Default-pathway unchanged."""
    self.astrocytes.gamma.fill_(float(value))
```

**Бит-в-бит проверка:** регрессия проходит, если метод **не вызывается** в default-pathway (canonical). Для SNAN экспериментов вызывается явно из `experiments/snan/`.

---

## §3. Что НЕ ломать

**Жёсткие требования:**

1. `pytest -m regression` (canonical 400 000-шаговый прогон) проходит **бит-в-бит** на `baseline_metrics.json`.
2. Все существующие `pytest tests/` проходят (105 тестов + новые).
3. После добавления `set_gamma` — отдельная регрессионная проверка перед началом основного эксперимента.

**Что разрешено добавлять:**
- Новые модули в `experiments/snan/`: `protocol.py`, `metrics.py`, `run_part_b.py`.
- Новый конфиг `configs/snan_part_b.yaml` (наследует параметры из baseline в Python-коде, не через YAML extends).
- Новые тесты `tests/test_snan_protocol.py`, `tests/test_snan_metrics.py`, `tests/test_acm_snn_set_gamma.py`.
- Новые plots, JSON, REPORT в `results/etap_8_impl/`.

**Что разрешено править в production:**
- **Только** добавление `set_gamma()` в `acm_snn.py` (минимальная правка, ~3 строки).
- Никаких других правок production-pathway.

---

## §4. Модули для имплементации

### 4.1. experiments/snan/protocol.py

Основной модуль протокола. Экспортирует:

```python
@dataclass
class PretrainConfig:
    n_patterns: int
    presentations_per_pattern: int  # 150 (= 30 сек × 5 Hz period)
    presentation_duration_ms: int   # 200
    inter_pattern_pause_ms: int      # 50
    active_rate_hz: float            # 95
    inactive_rate_hz: float          # 10
    gamma: float                     # 0.0
    stdp_enabled: bool               # True
    seed: int                        # 42

@dataclass
class TestingConfig:
    cue_duration_ms: int              # 2000 (sustained) or 200 (cued)
    warmup_duration_ms: int           # 6000
    pause_after_cue_ms: int           # 1000
    measurement_window_ms: tuple[int, int]  # (700, 2000) or (50, 200)
    active_rate_hz: float             # 95
    inactive_rate_hz: float           # 10
    noise_levels: list[float]         # [0.0, 0.1, 0.2, 0.3]
    n_reps_per_condition: int         # 3
    gamma: float                      # 2.0 or 0.0
    stdp_enabled: bool                # False

def run_pretrain(net, patterns, config) -> tuple[Tensor, dict]:
    """Returns (w_base_after, imprints_dict, telemetry).
    
    imprints_dict[pattern_name] = (n_exc,) tensor of mean firing rate during
    measurement window of LAST presentation of this pattern in pretrain.
    """

def run_sustained_testing(net, patterns, imprints, config) -> dict:
    """Returns nested dict: results[pattern][noise_level][rep] -> {
        'recall_vector': (n_exc,) tensor,
        'corr_with_target_imprint': float,
        'corr_with_other_imprints': dict[str, float],
        'a_astro_mean_during_window': float,
        'a_astro_mean_at_window_start': float,
        'a_astro_mean_at_window_end': float,
        'mean_exc_rate_during_window': float,
        'wall_time_sec': float,
    }
    """

def run_cued_testing(net, patterns, imprints, config) -> dict:
    """Same structure as run_sustained_testing but with 200ms cue."""
```

### 4.2. experiments/snan/metrics.py

Аналитический модуль. Экспортирует:

```python
def separability_per_pattern_pair(results: dict) -> dict:
    """For each ordered pair (i, j), compute mean over reps:
    sep_ij = mean(corr_with_target_imprint_i for i, reps) -
             mean(corr_with_other_imprint_ij for i, reps)
    """

def aggregate_separability(results: dict, noise_level: float = None) -> float:
    """Average separability across all pattern pairs at given noise."""

def confusion_matrix(results: dict, noise_level: float) -> Tensor:
    """N×N matrix of mean correlations: C[i,j] = corr(recall_i, imprint_j)
    Diagonal = sep target hit, off-diagonal = pattern interference."""

def robustness_curve(
    results_acm: dict, results_snn: dict
) -> dict:
    """Returns {
        'noise_levels': [0.0, 0.1, 0.2, 0.3],
        'corr_acm_mean': [...], 'corr_acm_std': [...],
        'corr_snn_mean': [...], 'corr_snn_std': [...],
        'delta_corr_at_each_noise': [...],
    }"""

def verdict(
    sustained_acm: dict, sustained_snn: dict,
    cued_acm: dict, cued_snn: dict,
) -> dict:
    """Returns {
        'H1_sustained_at_noise_0': bool,  # delta_sep >= 0.05
        'H2_robustness': bool,             # corr gap at noise=0.3 >= 0.10
        'H3_cued_negligible': bool,        # cued delta_sep < 0.05
        'summary': "all_three_confirmed" | "H1_only" | "H1_H2_only" |
                   "H3_only" | "none_confirmed" | "other",
    }"""
```

### 4.3. experiments/snan/run_part_b.py

Точка входа эксперимента. CLI:

```bash
python experiments/snan/run_part_b.py \
  --config configs/snan_part_b.yaml \
  --output results/etap_8_impl \
  --phase pretrain | sustained | cued | all
```

Управление через CLI позволяет запустить:
- только pretrain (для отладки)
- только sustained (если pretrain уже есть)
- только cued (negative control)
- all (по умолчанию)

---

## §5. Главный эксперимент — Sustained Testing

### 5.1. Подэтап B.1 — разведка отбора паттернов

**Бюджет:** 5 минут (без compute, аналитика).

1. Загрузить все 10 паттернов из `experiments/snan/patterns.py`.
2. Для каждой комбинации `C(10, 7) = 120` подмножеств посчитать `min_pairwise_hamming` и `min_pairwise_density_diff`.
3. Выбрать топ-3 подмножества по `min_pairwise_hamming`.
4. Из них выбрать подмножество с минимальной `density_variance` (равномерные плотности — меньше bias).
5. Сохранить в JSON.

**JSON под ключом `B1_pattern_selection`:**

```json
{
  "B1_pattern_selection": {
    "selected_patterns": ["X", "U", "E", "A", "0", "1", "2"],  // пример
    "min_pairwise_hamming": <int>,
    "max_pairwise_overlap": <float>,
    "mean_density": <float>,
    "density_variance": <float>,
    "alternatives": [
      {"patterns": [...], "min_hamming": <int>, ...}
    ]
  }
}
```

**Plot:** `B1_pattern_pairwise.png` — heatmap попарного Hamming для выбранных 7 паттернов.

**Чекпоинт 1.** После B.1 — STOP. Студент/консультант одобряет выбор подмножества.

### 5.2. Подэтап B.2 — Pretrain

**Бюджет:** ~2 часа wall на 256.

1. Сеть из `configs/baseline.yaml`, seed=42.
2. `net.set_gamma(0.0)` (γ=0).
3. `net.stdp.set_learning_enabled(True)`.
4. Pretrain: 7 паттернов × 150 presentations × 200 мс, shuffled (seed=42).
   - active=95 Гц, inactive=10 Гц на 64 входах.
   - inter-pattern pause: 50 мс silence (0 Гц).
5. Сохранить:
   - `w_base_after_pretrain.pt` (12544 значений E→E матрицы)
   - `imprints.pt` — словарь `{pattern_name: (256,) tensor}`
   - JSON под ключом `B2_pretrain`:

```json
{
  "B2_pretrain": {
    "wall_time_sec": <float>,
    "w_base_mean_before": <float>,
    "w_base_std_before": <float>,
    "w_base_mean_after": <float>,
    "w_base_std_after": <float>,
    "delta_w_mean": <float>,
    "fraction_high_after": <float>,
    "fraction_low_after": <float>,
    "mean_exc_rate_during_pretrain": <float>,
    "imprint_summary": {
      "K": {"mean_hz": <float>, "max_hz": <float>, "sparsity_above_1hz": <float>},
      ...
    }
  }
}
```

**Plot:** `B2_pretrain_histograms.png` — `w_base` до/после, imprints для всех 7 паттернов.

### 5.3. Подэтап B.3 — Sustained Testing (главный эксперимент)

**Бюджет:** ~3 часа wall.

**Сценарий A — ACM-SNN (γ=2):**

1. Загрузить `w_base_after_pretrain.pt` и `imprints.pt`.
2. `net.set_gamma(2.0)`.
3. `net.stdp.set_learning_enabled(False)`.
4. Для каждого pattern P в {7 patterns}:
   - Для каждого noise_level в {0.0, 0.1, 0.2, 0.3}:
     - Для каждого rep в {0, 1, 2}:
       - **Reset state** (`net.reset_state()` — обнуляет membrane potentials, traces, Ca²⁺, a_astro)
       - **Warm-up** 6 сек @ 10 Гц на всех 64 (без записи)
       - **Cue:** битмапа P → salt-and-pepper с уровнем noise_level (seed = `42 + rep`) → конвертация в Poisson 95/10 Гц на 2000 мс
       - **Запись** в течение всех 2000 мс
       - **Pause** 1000 мс silence
       - Метрики окна [700, 2000] мс: firing rate каждого exc-нейрона
       - Сохранить в results.

**Сценарий B — SNN baseline (γ=0):**

Идентично сценарию A, но `net.set_gamma(0.0)`.

**Замеры в обоих сценариях:**

Для каждого (pattern, noise, rep):
- `recall_vector`: (256,) tensor mean firing rate
- `corr_with_target_imprint`: float (Pearson recall vs imprint[pattern])
- `corr_with_other_imprints`: dict {other_pattern: corr_with_that_imprint}
- `a_astro_mean_at_window_start`: a_astro в момент t=700 мс
- `a_astro_mean_at_window_end`: a_astro в момент t=2000 мс
- `a_astro_mean_during_window`: среднее за окно
- `mean_exc_rate_during_window`: средний firing rate exc-популяции
- `wall_time_sec`: реальное время этой итерации

**JSON под ключом `B3_sustained`:**

```json
{
  "B3_sustained": {
    "acm_snn": {
      "K": {
        "noise_0.0": [
          {"rep": 0, "corr_with_target": <float>, "corr_others": {...}, ...},
          {"rep": 1, ...}, {"rep": 2, ...}
        ],
        "noise_0.1": [...], "noise_0.2": [...], "noise_0.3": [...]
      },
      "X": {...}, ...
    },
    "snn_baseline": {... same structure ...},
    "aggregated": {
      "separability_acm_at_noise": {
        "0.0": <float>, "0.1": <float>, "0.2": <float>, "0.3": <float>
      },
      "separability_snn_at_noise": {...},
      "delta_separability_at_noise": {...},
      "mean_corr_with_target_acm": [<by noise>],
      "mean_corr_with_target_snn": [<by noise>],
      "delta_corr_at_noise_0.3": <float>
    }
  }
}
```

**Plots (4 шт):**

1. `B3_sustained_separability_curve.png` — Δsep vs noise level (2 кривые: ACM, SNN). Горизонтальные линии порогов 0.05 и 0.10.
2. `B3_sustained_robustness_curve.png` — corr_with_target vs noise level (две кривые с error bars).
3. `B3_sustained_confusion_acm.png` — 7×7 confusion matrix для ACM-SNN (среднее по reps, noise=0.0).
4. `B3_sustained_confusion_snn.png` — то же для SNN baseline.

**Чекпоинт 2.** После B.3 — STOP. Студент/консультант смотрит результаты и одобряет переход к Cued Testing (B.4) ИЛИ корректирует параметры если что-то не так.

**Pass-критерий для B.3 (для перехода к B.4):**
- `H1_sustained_at_noise_0`: True (delta_sep >= 0.05 при noise=0)
- ИЛИ `a_astro_mean_during_window` > 0.1 для ACM-SNN (хотя бы астроциты активны)

Если `a_astro_mean_during_window < 0.05` для ACM-SNN — это **второй sanity_failed** в части B. STOP без перехода к B.4, обсуждение со студентом.

---

## §6. Negative Control — Cued Testing

### 6.1. Подэтап B.4 — Cued Testing (negative control)

**Бюджет:** ~1 час wall.

Идентично B.3, но:
- `cue_duration_ms`: 200 (вместо 2000)
- `measurement_window_ms`: [50, 200] (вместо [700, 2000])
- Используются **те же** `w_base_after_pretrain.pt` и `imprints.pt`
- Reset state перед каждым cue

**JSON под ключом `B4_cued`:** структура идентична B3_sustained.

**Plots:**
- `B4_cued_separability_curve.png`
- `B4_cued_robustness_curve.png`
- `B4_cued_confusion_acm.png`, `B4_cued_confusion_snn.png`

**Ожидаемый результат (по разведке):**
- `Δsep_cued < 0.05` ∀ noise — подтверждение H3
- `a_astro_mean` ≈ 0 для ACM-SNN в окне [50, 200] (не успевает накопиться)

### 6.2. Подэтап B.5 — Сравнительный анализ Sustained vs Cued

**Бюджет:** 10 минут (без compute, только аналитика).

Аналитический модуль `metrics.compare_protocols(B3, B4)`:

```python
{
  "B5_comparison": {
    "delta_separability_sustained_minus_cued_at_noise_0.0": <float>,
    "delta_corr_sustained_minus_cued_at_noise_0.3": <float>,
    "a_astro_ratio_sustained_to_cued": <float>,
    "interpretation": "sustained_required_for_astrocytes" | "no_difference" | ...
  }
}
```

**Plot:** `B5_protocol_comparison.png` — 2×2 grid:
- (a) Δsep vs noise level (4 кривые: sustained ACM, sustained SNN, cued ACM, cued SNN)
- (b) corr_with_target vs noise level (те же 4)
- (c) a_astro_mean vs protocol type (2 bars per group, 4 groups: ACM-sus, ACM-cued, SNN-sus, SNN-cued)
- (d) w_eff_mean во время measurement window (те же 4 группы)

Этот plot — **главная визуализация для главы 3 ВКР**: одна картинка, показывающая, что временной масштаб критичен.

---

## §7. Метрики и Verdict

### 7.1. Финальный verdict

```json
{
  "B_final_verdict": {
    "H1_sustained_at_noise_0": <bool>,
    "H2_robustness_at_noise_0_3": <bool>,
    "H3_cued_negligible": <bool>,
    "summary": "all_three_confirmed" | "H1_only" | "H1_H2_only" | "H3_only" |
               "none_confirmed" | "other",
    "consequence_1_confirmed_in_reformulated_form": <bool>,
    "methodological_contribution": <bool>  // True если H3 + любая из H1/H2
  }
}
```

### 7.2. Пороги

| Hypothesis | Threshold | Источник |
|---|---|---|
| H1 (sustained, noise=0) | Δsep ≥ 0.05 | стандарт разведки |
| H2 (robustness, noise=0.3) | Δcorr ≥ 0.10 | сильнее, т.к. ожидаем сильный эффект |
| H3 (cued negligible) | Δsep < 0.05 | подтверждение разведки |

---

## §8. Регрессия и тесты

### 8.1. Регрессия

После добавления `set_gamma()` в `acm_snn.py`:
```bash
pytest -m regression
```

**Должно пройти бит-в-бит на 18 канонических метриках.** TOLERANCE=1e-6.

Если **не проходит** — `set_gamma()` влияет на default-pathway. Откатить, диагностировать. Не блокер для эксперимента (можно без метода, через прямой доступ), но это методический долг.

### 8.2. Юнит-тесты

```
tests/test_acm_snn_set_gamma.py:
  - test_set_gamma_changes_attribute()
  - test_set_gamma_zero_baseline_unchanged()  
  - test_set_gamma_two_modulates_w_eff()
  - test_set_gamma_doesnt_break_regression()  // smoke

tests/test_snan_protocol.py:
  - test_run_pretrain_returns_correct_shape()
  - test_run_sustained_testing_returns_correct_structure()
  - test_imprint_consistency()  // imprint[pattern] не нулевой после pretrain
  - test_noise_level_zero_recovers_clean_pattern()

tests/test_snan_metrics.py:
  - test_separability_at_zero_noise_is_finite()
  - test_confusion_matrix_diagonal_dominates()
  - test_robustness_curve_correct_length()
```

---

## §9. Структура коммитов

```
1.  etap-8-impl: ACMSNNNetwork.set_gamma() + tests + regression check
2.  etap-8-impl: experiments/snan/protocol.py (PretrainConfig, run_*)
3.  etap-8-impl: experiments/snan/metrics.py (separability, robustness, verdict)
4.  etap-8-impl: experiments/snan/run_part_b.py (CLI entry point)
5.  etap-8-impl: configs/snan_part_b.yaml + protocol tests
6.  etap-8-impl: B.1 pattern selection (7 patterns chosen)
    [CHECKPOINT 1]
7.  etap-8-impl: B.2 pretrain on 7 patterns (~2 hours)
8.  etap-8-impl: B.3 sustained testing ACM + SNN (~3 hours)
    [CHECKPOINT 2]
9.  etap-8-impl: B.4 cued testing negative control (~1 hour)
10. etap-8-impl: B.5 comparison analysis + main plot
11. etap-8-impl: REPORT_etap_8_impl.md + final regression check
    [FINAL STOP]
```

**Чекпоинт 1** после коммита 6 — обсуждение выбора паттернов.
**Чекпоинт 2** после коммита 8 — обсуждение результатов sustained, решение продолжать с cued.
**Финальный стоп** после коммита 11 — REPORT для научного консультанта.

---

## §10. Финальный REPORT_etap_8_impl.md

Структура:

```
1. TL;DR (5-7 строк, главные числа H1/H2/H3 + summary)
2. Хронология коммитов
3. Технические правки production (set_gamma + регрессия)
4. B.1 — выбор 7 паттернов (обоснование)
5. B.2 — Pretrain (Δw, гистограммы, imprints)
6. B.3 — Sustained Testing (главные кривые, confusion matrix, separability vs noise)
7. B.4 — Cued Negative Control
8. B.5 — Сравнительный анализ (главный plot)
9. Финальный verdict (H1, H2, H3 + summary)
10. Связь с переформулированным следствием 1 гипотезы ВКР
11. Методологический вклад работы (H3 + декомпозиция: архитектура/STDP/астроциты)
12. Рекомендации для главы 3 ВКР (структура раздела, основные plots, формулировки)
13. Что НЕ сделано и почему
14. Tech debt
```

---

## §11. Чего НЕ делать

- Не пытаться вернуться на 576 — это закрыто часть A.
- Не править `astrocyte.py`, `lif.py`, `synapse.py`, `monitor.py`,
  `learning/stdp.py` (`learning_enabled` уже добавлен в части A).
- Не править `baseline.yaml`.
- Не менять параметры STDP (`lr_pre`, `lr_post`, `a_plus`, `a_minus`,
  `tau_pre`, `tau_post`).
- Не менять `ca_threshold`, `tau_ca`, `alpha` астроцитов.
- Не делать push в main.
- **Не пытаться "починить" результаты подкручиванием параметров.**
  Если H1 не подтверждается — STOP, обсуждение.

---

## §12. Бюджет wall time

| Подэтап | Wall |
|---|---:|
| Коммиты 1-5 (имплементация) | ~20 мин (foreground) |
| B.1 (выбор паттернов) | 5 мин |
| **Чекпоинт 1** (обсуждение) | — |
| B.2 (pretrain) | ~2 часа |
| B.3 (sustained ACM + SNN) | ~3 часа |
| **Чекпоинт 2** (обсуждение) | — |
| B.4 (cued ACM + SNN) | ~1 час |
| B.5 (анализ) | 10 мин |
| REPORT + регрессия | ~30 мин |
| **Итого** | **~6.5 часов compute + дискуссии** |

---

## §13. Что ожидаем увидеть на финальном чекпоинте

После B.5 + REPORT_etap_8_impl.md:

1. **REPORT** — 13 секций, главный verdict.
2. **JSON** — все ключи (B1_pattern_selection, B2_pretrain, B3_sustained, B4_cued, B5_comparison, B_final_verdict).
3. **Plots** — 12-14 штук, главный — `B5_protocol_comparison.png`.
4. **Git log** — 11 коммитов части B + 1 финальный REPORT.
5. **Финальная регрессия** — PASSED бит-в-бит.

После этого — закрытие Этапа 8. Я (Claude-консультант) интегрирую результаты в главу 3 ВКР.

---

*TASK_etap_8_implementation.md составлен Claude (научный консультант)
14 мая 2026, на основе завершённой части A разведки
(REPORT_etap_8_recon.md) и согласования с Бендерской Е. Н.*
