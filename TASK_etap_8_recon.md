# TASK — Этап 8, часть A (разведка SNAN-протокола)

**Студент:** Кудрин Ф. Г., группа 5130901/20103.
**Тема:** «Биологически правдоподобные нейронные сети с астроцитарной модуляцией»
(ACM-SNN).
**Ветка:** `gpu-migration` (продолжение, без push в `main`).
**Дата:** 13 мая 2026.
**Зависит от:** завершённого Этапа 7 (батчирование, `REPORT_etap_7.md`).

---

## 0. Контекст и цель

Этап 8 — **проверка следствия 1 главной гипотезы ВКР** через SNAN-протокол
(situation-based neuromorphic memory) по аналогии с подходом
Gordleeva et al. (TNNLS, 2024, DOI: 10.1109/TNNLS.2023.3335450).
Прямое сравнение ACM-SNN vs SNN baseline по корреляции восстановления
паттернов из памяти при разных уровнях шума.

Этап 8 разбит на две части:
- **Часть A (этот TASK):** разведка. 5 узких экспериментов на текущем
  коде без архитектурных правок. Цель — снять риски, измерить
  ёмкость памяти сети эмпирически, зафиксировать параметры протокола.
- **Часть B (отдельный TASK после чекпоинта 1):** реализация полного
  протокола pretrain → freeze → testing с метриками и сравнением
  ACM-SNN vs SNN baseline.

**Главная цель части A:** на чекпоинте 1 ответить на 5 вопросов:
1. Различимы ли 10 hand-coded паттернов 8×8 как битовые карты?
2. Сходится ли STDP на одном паттерне за разумное время?
3. Какова эмпирическая ёмкость сети по N паттернам?
4. Какое оптимальное recall-окно?
5. Чисто ли переключается γ=0 (pretrain) → γ=2 (testing)?

---

## 1. Зафиксированные методологические решения

Эти решения приняты в дискуссии с научным консультантом
(чат от 13 мая 2026, на основе чтения оригинала Gordleeva 2024
и анализа архитектуры проекта). **Не пересматривать** без явного
запроса студента.

### 1.1. Объём Этапа 8

**Вариант А3 (гибрид):** pretrain + cued recall + 1–2 cycle подмены
паттернов как proof-of-concept. **Без** полного 7-cycle
situation-based loop (это требует ёмкости 15+ паттернов, которой у нас
почти наверняка нет).

### 1.2. Источник паттернов

**Hand-coded в коде**, не PIL/Pillow, не внешний fontmap. Состав:
**5 букв (K, X, U, E, A) + 5 цифр (0, 1, 2, 4, 7)**.

Состав цифр **изменён** относительно плана внедрения (там было
5, 7, 3, 8, 9). Причина — в hand-coded 8×8 цифры 3, 5, 8, 9
геометрически почти неразличимы (попарный overlap 60–88%, Hamming
distance 3–8 пикселей из 64). Состав 0, 1, 2, 4, 7 даёт попарный
overlap < 50% и Hamming ≥ 12 пикселей.

Конкретные битмапы зафиксированы в Приложении A этого документа.

### 1.3. Pretrain режим — γ=0 (без астроцитов)

Pretrain делается **в режиме чистой SNN без астроцитарной модуляции**
(γ=0). Это:
- соответствует методологии Gordleeva (pretrain SNN до включения
  bidirectional neuron-astrocyte interaction);
- даёт чистую интерпретацию: различие ACM-SNN vs SNN baseline в
  testing-фазе однозначно атрибутируется астроцитам, а не разным
  условиям обучения;
- сохраняет canonical `baseline_metrics.json` (Этап 7) неизменным —
  SNAN-эксперимент использует отдельный конфиг.

Testing — в режиме γ=2 (как canonical), STDP заморожен.

### 1.4. Сравнение ACM-SNN vs SNN baseline

**Один pretrain → два testing с разным γ.** Это даёт идеально честное
сравнение (одни и те же обученные `w_base`) и экономит compute:
- pretrain: γ=0, STDP on → сохранить `w_base`
- testing вариант 1 (acm_snn): γ=2, STDP off
- testing вариант 2 (snn_baseline): γ=0, STDP off

### 1.5. Hardcoded входные веса

`w_mean=2.0, w_std=0.3, w_max=4.0` в `acm_snn.py:88-95` **оставляем
как есть**. Они — рабочие параметры, без них сеть не функционирует
корректно. **Не править acm_snn.py**, но **зафиксировать эти значения
в `configs/snan_8x8.yaml`** как явный пункт `input_synapse_init`.
Перенос этих параметров в YAML целиком — задача Этапа 7.5 (после
Этапа 8), не сейчас.

### 1.6. STDP control API

Минимальная правка `learning/stdp.py`: добавить `learning_enabled: bool`
в `__init__` (по умолчанию `True` — бит-в-бит совместимо с текущим
поведением). Трассы pre/post обновляются всегда; только обновление
`w_base` зависит от флага. Деталь — §3 этого TASK.

### 1.7. Recall window

500 мс после начала cue. Это **предположение для разведки**;
финальное значение определится в A4.

---

## 2. Что нельзя ломать

**Жёсткие требования бит-в-бит:**

1. `pytest -m regression` (полный 400 000-шаговый canonical прогон)
   проходит **бит-в-бит** на текущем `baseline_metrics.json`.
   Все 18 канонических метрик не сдвигаются ни на один бит.
2. `pytest tests/` — 0 failures.
3. Smoke-тест проходит без правки эталонов.

**Что разрешено добавлять:**
- Новая папка `experiments/snan/` с модулями паттернов, шума, метрик.
- Новый конфиг `configs/snan_8x8.yaml`.
- Новые тесты в `tests/test_snan_*.py`.
- Новые скрипты в `scripts/etap_8_*.py`.

**Что разрешено править в production-коде:**
- **Только** добавление `learning_enabled` в `STDPLearner` (см. §3.3).
  Все остальные модули — без правок.

**Регрессионный тест после A:** обязателен `pytest -m regression`
перед финальным коммитом разведки.

---

## 3. Что нужно сделать (часть A)

### 3.1. A0 — подготовка инфраструктуры

Создать структуру папок и заглушки:

```
experiments/snan/
├── __init__.py
└── patterns.py          # содержит словарь паттернов из Приложения A
                         # + утилиты overlap/density/Hamming

tests/
└── test_snan_patterns.py  # проверка паттернов из A1

scripts/
└── etap_8_recon.py      # запускает A1–A5, сохраняет результаты в
                         # results/etap_8_recon.json (gitignored)
```

`patterns.py` должен экспортировать:

```python
PATTERNS: dict[str, np.ndarray]  # 10 паттернов, shape (8, 8), dtype int8

def to_input_vector(pattern: np.ndarray) -> torch.Tensor:
    """Конвертирует 8x8 паттерн в (64,) вектор для входа сети."""
    
def pattern_density(pattern: np.ndarray) -> float:
    """Доля активных пикселей."""
    
def pairwise_overlap(p1: np.ndarray, p2: np.ndarray) -> float:
    """IoU между паттернами."""
    
def hamming_distance(p1: np.ndarray, p2: np.ndarray) -> int:
    """Число различающихся пикселей."""
```

**Коммит:** `etap-8-recon: scaffold snan experiments package` (A0).

### 3.2. A1 — анализ паттернов (без запуска сети)

**Вопрос A1:** Различимы ли 10 hand-coded паттернов как битовые карты?

**Что делать:**

1. Загрузить `PATTERNS` из `experiments/snan/patterns.py`.
2. Посчитать:
   - density для каждого паттерна (должен быть в диапазоне 20–50%);
   - попарный overlap (IoU) — таблица 10×10;
   - попарная Hamming distance — таблица 10×10.
3. Проверить:
   - **все** попарные overlap < 50%;
   - **минимальная** Hamming distance ≥ 12 пикселей.

**Что сохранить в `results/etap_8_recon.json`:**

```json
{
  "A1_patterns": {
    "density": {"K": 0.234, "X": 0.250, ...},
    "max_pairwise_overlap": 0.43,
    "min_hamming_distance": 12,
    "worst_pair": ["X", "7"],
    "all_pass": true
  }
}
```

**Что сохранить как plot:** `results/etap_8_recon/A1_patterns.png` —
matplotlib фигура 10 субплотов 8×8 (по одному на паттерн), с подписями
имени и плотности. Используется для верификации глазом на чекпоинте 1.

**Тест:** `tests/test_snan_patterns.py::test_pairwise_overlap_below_threshold`
— автоматизированный pass-fail на условие из §3.2.3.

**Коммит:** `etap-8-recon: A1 pattern analysis` (после A0).

### 3.3. A2 — STDP-обучение на одном паттерне

**Вопрос A2:** Сходится ли STDP на одном паттерне за разумное время?

**Подготовка — правка `learning/stdp.py`:**

```python
class STDPLearner(nn.Module):
    def __init__(self, ..., learning_enabled: bool = True):
        ...
        self.learning_enabled = learning_enabled
    
    def set_learning_enabled(self, enabled: bool) -> None:
        self.learning_enabled = enabled
    
    def forward(self, pre_spikes, post_spikes):
        # Обновление трасс — ВСЕГДА (независимо от learning_enabled)
        # ... текущая логика обновления trace_pre / trace_post
        
        # Обновление w_base — ТОЛЬКО если learning_enabled
        if self.learning_enabled:
            # ... текущая логика STDP delta
            return dw  # (n_pre, n_post)
        else:
            # Возвращаем нулевой delta, чтобы вызывающий код не падал
            return torch.zeros(self.n_pre, self.n_post, ...)
```

**Бит-в-бит проверка:** прогнать `pytest -m regression` после правки.
При `learning_enabled=True` (дефолт) поведение должно остаться идентичным.
**Если регрессия сдвинется хоть на 1 бит — откатить правку и
обсудить со студентом.**

**Эксперимент A2:**

1. Создать canonical-сеть (config=baseline.yaml, seed=42).
2. **Переключить** `γ=0` (через `net.set_gamma(0.0)` или прямую правку
   буфера `net.gamma.fill_(0.0)` — проверить, что метод есть; если нет —
   зафиксировать в чекпоинте, что в B нужно добавить).
3. STDP включён (`learning_enabled=True` — дефолт).
4. Подать паттерн **K** на вход в виде Poisson-спайков 50 Гц на активные
   входные нейроны (=1 в bitmap), 0 Гц на неактивные.
   - Длительность одного предъявления: **200 мс** (2000 шагов dt=0.1).
   - Inter-presentation pause: **50 мс** (Poisson 0 Гц на всех входах).
   - Число повторений: **10**.
5. После обучения сохранить `w_base` E→E.

**Тест восстановления:**

6. Заморозить STDP (`net.stdp.set_learning_enabled(False)`).
7. Подать тот же паттерн K без шума, длительность **500 мс**.
8. Замерить firing rate каждого exc-нейрона за окно
   `[100, 500] мс` от начала cue (первые 100 мс — переходный процесс).
9. Сравнить вектор firing rate с **эталоном восстановления**:
   эталон — какой именно?

**Эталон восстановления — открытый вопрос:**

Gordleeva сравнивает recall с **целевым паттерном** через корреляцию.
Но у них паттерн = пиксель = нейрон (79×79 = 6241). У нас вход 64,
а pyramidal layer 256 — соответствия 1-в-1 нет.

**Решение:** в качестве эталонного вектора брать **усреднённую firing
rate ответа сети на этот же паттерн ВО ВРЕМЯ ПОСЛЕДНЕГО предъявления
в pretrain** (без шума, в установившемся режиме). Это «отпечаток
ответа» сети на чистый паттерн. Сохраняется в pretrain-фазе.

Корреляция между recall vector и target imprint:

```python
def correlation(recall: torch.Tensor, imprint: torch.Tensor) -> float:
    """Pearson correlation между двумя 256-векторами firing rate."""
    r = recall - recall.mean()
    i = imprint - imprint.mean()
    return (r * i).sum() / (r.norm() * i.norm() + 1e-9)
```

**Что сохранить:**

```json
{
  "A2_single_pattern": {
    "pretrain_w_base_mean_before": <float>,
    "pretrain_w_base_mean_after": <float>,
    "pretrain_w_base_std_after": <float>,
    "pretrain_w_base_bimodality": <float>,
        // bimodality coefficient или просто доля связей в верхней
        // и нижней третях диапазона [w_min, w_max]
    "recall_corr_no_noise": <float>,
    "recall_firing_rate_mean_hz": <float>,
    "all_pass": <bool>  // true если recall_corr >= 0.5
  }
}
```

**Plot:** `results/etap_8_recon/A2_single_pattern.png` — четырёхпанельный:
- (a) гистограмма `w_base` до pretrain
- (b) гистограмма `w_base` после pretrain
- (c) raster plot exc-нейронов во время recall
- (d) firing rate vector recall vs imprint (две кривые)

**Pass-критерий:** `recall_corr_no_noise >= 0.5`.

Если **fail (corr < 0.5)** — система не запоминает даже один паттерн.
Это блокирующая проблема для всего Этапа 8. **Не идти дальше A3 без
обсуждения со студентом.** Возможные причины: STDP параметры (lr_pre,
lr_post), Poisson rate, длительность предъявления, hardcoded входные
веса. Зафиксировать в отчёте чекпоинта 1 диагностику и предложить
варианты.

**Коммит:** `etap-8-recon: A2 single pattern STDP convergence`
(после регрессионного прохода).

### 3.4. A3 — sweep по числу паттернов

**Вопрос A3:** Какова эмпирическая ёмкость сети?

**Только если A2 прошёл.**

Sweep: **N ∈ {2, 3, 5, 7, 10}**. Для каждого N:

1. Тот же протокол A2, но pretrain на N паттернах в **случайном порядке**
   (seed=42, фиксированный shuffle), каждый паттерн × 10 повторений.
2. Сохранить `w_base` после pretrain.
3. Сохранить N imprint-векторов (отклик на каждый чистый паттерн в
   последнем предъявлении).
4. Для каждого паттерна — recall без шума, посчитать корреляцию с его
   imprint И с imprint всех остальных паттернов (cross-correlation).

**Что сохранить:**

```json
{
  "A3_capacity_sweep": {
    "N=2": {
      "patterns": ["K", "X"],
      "diagonal_corr_mean": <float>,    // среднее по диагонали
      "diagonal_corr_min": <float>,
      "off_diagonal_corr_max": <float>, // макс. на off-diagonal
      "separability": <float>           // diagonal_mean - off_diagonal_max
    },
    "N=3": {...},
    ...
  },
  "A3_estimated_capacity": <int>  // максимальный N, при котором
                                   // diagonal_corr_min >= 0.5 И
                                   // off_diagonal_corr_max <= 0.3
}
```

**Plot:** `results/etap_8_recon/A3_capacity_sweep.png` — таблица
heatmaps confusion-matrix-стиль для каждого N: diagonal должна быть
тёмной, off-diagonal — светлой.

**Решение по N для части B:** на чекпоинте 1 фиксируется
`A3_estimated_capacity`. Если ≥ 7 — для части B берём N=7 (соответствует
Gordleeva initial pool). Если 5 ≤ N < 7 — берём N=5. Если < 5 — это
блокирующая проблема, обсуждение со студентом.

**Коммит:** `etap-8-recon: A3 capacity sweep`.

### 3.5. A4 — профиль ответа на cue

**Вопрос A4:** Какое оптимальное recall-окно?

**Только если A3 определил ёмкость ≥ 5.**

1. Использовать сеть из A3 с `N = min(7, A3_estimated_capacity)`.
2. Заморозить STDP, переключить γ=2.
3. Для одного из обученных паттернов (например, первого по словарю):
   - подать cue с шумом **20%** (salt-and-pepper, см. §3.6 формула)
   - длительность cue: **200 мс**
   - продолжать симуляцию ещё **2000 мс** в режиме silence (Poisson 0 Гц)
4. Записать `exc_spikes` посекундно (точнее, бинировать в окна по 10 мс
   от 0 до 2200 мс от начала cue).
5. Посчитать `corr(spike_rate_window, imprint)` для каждого окна.

**Что сохранить:**

```json
{
  "A4_recall_window": {
    "corr_vs_time": [
      {"window_ms": [0, 10], "corr": <float>},
      ...
      {"window_ms": [2190, 2200], "corr": <float>}
    ],
    "peak_corr": <float>,
    "peak_window_ms": [<int>, <int>],
    "corr_at_500ms_after_onset": <float>,
    "recommended_recall_window_ms": [<int>, <int>]
        // окно, где corr близок к peak (>=90% peak)
        // — это рекомендация для части B
  }
}
```

**Plot:** `results/etap_8_recon/A4_recall_profile.png` — кривая
`corr(t)` с маркировкой:
- onset cue (t=0)
- offset cue (t=200 мс)
- peak corr
- предлагаемое recall window

**Pass-критерий:** `peak_corr >= 0.5` И `peak_window_ms` определён
(не пустой).

**Коммит:** `etap-8-recon: A4 recall window profile`.

### 3.6. A5 — sanity check γ переключения

**Вопрос A5:** Чисто ли переключается γ=0 (pretrain) → γ=2 (testing)?

**Не зависит от A2/A3/A4.** Может выполняться параллельно или после A1.

1. Создать canonical-сеть (config=baseline.yaml, seed=42).
2. **Сценарий I — checkpoint γ=0:**
   - выставить γ=0
   - прогнать 10 000 шагов (1 секунда) c входом = паттерн K, 50 Гц
   - сохранить:
     - `gamma`, `a_astro.mean()`, `a_astro.max()`,
     - `w_eff.mean()`, `w_eff.max()`,
     - `ca.mean()`, `ca.max()`,
     - mean exc firing rate
3. **Сценарий II — переключение γ=0 → γ=2 без сброса состояния:**
   - продолжить с того же state
   - выставить γ=2
   - прогнать ещё 10 000 шагов с тем же входом
   - сохранить те же метрики **сразу после переключения** и
     **через 1 секунду после переключения**
4. **Сценарий III — переключение γ=0 → γ=2 со сбросом state:**
   - reset сети (новый seed=42)
   - выставить γ=2 с самого начала
   - прогнать 10 000 шагов
   - сохранить те же метрики

**Что сохранить:**

```json
{
  "A5_gamma_switch": {
    "scenario_I_gamma0": {
      "a_astro_mean": <float>, ...
    },
    "scenario_II_switch": {
      "before_switch": {...},
      "immediately_after_switch": {...},
      "1s_after_switch": {...}
    },
    "scenario_III_fresh_gamma2": {...},
    "switching_method_works": <bool>,
        // true если в сценарии II сразу после переключения
        // w_eff = w_base × (1 + 2.0 × a_astro), а до переключения
        // w_eff == w_base
    "set_gamma_method_exists": <bool>
        // true если в ACMSNNNetwork есть метод set_gamma() / .gamma можно
        // менять напрямую
  }
}
```

**Pass-критерий:**
- `w_eff` сразу после переключения γ=0→γ=2 должен показать
  модуляцию (`w_eff.max() > w_base.max()`).
- Метод переключения γ должен быть либо уже существующим, либо очевидно
  добавляемым однострочником.

**Если `set_gamma_method_exists == false`** — это не блокер, но в части B
нужно будет добавить метод `ACMSNNNetwork.set_gamma(value: float)`.
Зафиксировать в чекпоинте.

**Коммит:** `etap-8-recon: A5 gamma switch sanity check`.

---

## 4. Salt-and-pepper noise

Эта формула используется в A4 (для cue с шумом 20%) и понадобится
в части B. Зафиксировать в `experiments/snan/cue.py`:

```python
def apply_salt_and_pepper(
    pattern: np.ndarray,  # (8, 8) int8 in {0, 1}
    noise_level: float,    # доля флипнутых пикселей
    rng: np.random.Generator,
) -> np.ndarray:
    """Случайно инвертирует noise_level долю пикселей.
    
    Salt-and-pepper в Gordleeva: каждый пиксель независимо
    инвертируется с вероятностью noise_level.
    """
    flat = pattern.flatten().copy()
    n_flip = int(round(noise_level * flat.size))
    flip_idx = rng.choice(flat.size, size=n_flip, replace=False)
    flat[flip_idx] = 1 - flat[flip_idx]
    return flat.reshape(pattern.shape)
```

**Тест:** при `noise_level=0.0` — паттерн не меняется.
При `noise_level=1.0` — паттерн инвертируется полностью
(если случайных индексов хватает).

---

## 5. Структура отчёта (REPORT_etap_8_recon.md)

После завершения A0–A5 — отчёт чекпоинта 1, по структуре
аналогичной `REPORT_etap_7_recon.md`. Минимальные разделы:

1. **Что сделано** — таблица атомарных коммитов A0–A5.
2. **Правка `STDPLearner`** — детальный diff и регрессионная проверка
   бит-в-бит.
3. **Результаты по A1** — таблица паттернов, overlap, Hamming.
4. **Результаты по A2** — recall corr на одном паттерне, гистограммы
   `w_base`.
5. **Результаты по A3** — таблица `A3_estimated_capacity`,
   confusion matrices.
6. **Результаты по A4** — рекомендуемое recall window.
7. **Результаты по A5** — работает ли γ-переключение.
8. **Рекомендации для части B:**
   - N паттернов для основного эксперимента
   - recall window
   - нужны ли правки в `ACMSNNNetwork` (set_gamma?)
   - какие риски остались
9. **Найденные дефекты / tech debt**.
10. **Что НЕ сделано и почему.**

---

## 6. Атомарные коммиты — итоговая последовательность

```
1. etap-8-recon: scaffold snan experiments package        (A0)
2. etap-8-recon: hand-coded 10 patterns + utilities        (A1)
3. etap-8-recon: STDPLearner.learning_enabled flag         (preparation for A2)
4. etap-8-recon: A2 single pattern STDP convergence        (A2)
5. etap-8-recon: A3 capacity sweep                         (A3)
6. etap-8-recon: A4 recall window profile                  (A4)
7. etap-8-recon: A5 gamma switch sanity check              (A5)
8. etap-8-recon: salt-and-pepper noise utility             (utility for A4)
9. etap-8-recon: completion report                         (REPORT_etap_8_recon.md)
```

После коммита 3 — **обязательно `pytest -m regression`** перед
продолжением.

После коммита 9 — **обязательный чекпоинт студенту/консультанту**
перед написанием TASK_etap_8_implementation.md.

---

## 7. Чего НЕ делать в части A

- Не имплементировать testing protocol (это часть B).
- Не имплементировать cycles подмены (это часть B).
- Не делать batched прогоны (B=1 достаточен для разведки).
- Не править `acm_snn.py`, `astrocyte.py`, `synapse.py`, `lif.py`,
  `monitor.py`, `welford.py`, `ring_buffer.py`, `snapshot.py`.
  **Единственное исключение** — `learning/stdp.py`: добавление флага
  `learning_enabled`.
- Не сдвигать `baseline_metrics.json`.
- Не делать push в `main`.
- Не править baseline.yaml.

---

## 8. Чекпоинт 1 — что хочу услышать от студента / консультанта

После полного прохода A0–A5 и REPORT_etap_8_recon.md — пауза.
Студент пересылает отчёт мне (Claude в чате). Я даю одно из трёх:

- **Зелёный свет на часть B** — с фиксацией параметров (N, recall window,
  нужна ли правка `ACMSNNNetwork`).
- **Жёлтый свет с корректировками** — если что-то в результатах
  заставляет пересмотреть план (например, ёмкость < 5 — придётся
  пересматривать конфиг или параметры STDP).
- **Красный свет** — если фундаментальные проблемы (A2 не прошёл —
  STDP не сходится). Дальнейший план зависит от диагностики.

После зелёного света я пишу `TASK_etap_8_implementation.md` — детальная
часть B.

---

## Приложение A — hand-coded паттерны

10 паттернов 8×8. Символы: `#` — активный пиксель (1), `.` — неактивный (0).
Размещение в коде — словарь `PATTERNS` в `experiments/snan/patterns.py`,
порядок ключей фиксирован.

```python
PATTERNS_RAW = {
    "K": [
        "#......#",
        "#.....#.",
        "#....#..",
        "#...#...",
        "#..#....",
        "#.#.....",
        "##......",
        "#.......",
    ],
    "X": [
        "#......#",
        ".#....#.",
        "..#..#..",
        "...##...",
        "...##...",
        "..#..#..",
        ".#....#.",
        "#......#",
    ],
    "U": [
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        ".#....#.",
        "..####..",
    ],
    "E": [
        "######..",
        "#.......",
        "#.......",
        "####....",
        "#.......",
        "#.......",
        "#.......",
        "######..",
    ],
    "A": [
        "...##...",
        "..#..#..",
        ".#....#.",
        "#......#",
        "########",
        "#......#",
        "#......#",
        "#......#",
    ],
    "0": [
        "..####..",
        ".######.",
        "##....##",
        "#......#",
        "#......#",
        "##....##",
        ".######.",
        "..####..",
    ],
    "1": [
        "...##...",
        "..###...",
        ".#.##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        ".######.",
    ],
    "2": [
        ".######.",
        "#......#",
        "......#.",
        ".....#..",
        "....#...",
        "...#....",
        ".##.....",
        "########",
    ],
    "4": [
        "#......#",
        "#......#",
        "#......#",
        "########",
        ".......#",
        ".......#",
        ".......#",
        ".......#",
    ],
    "7": [
        "########",
        "......#.",
        ".....#..",
        "....#...",
        "...#....",
        "..#.....",
        ".#......",
        "#.......",
    ],
}
```

**Зафиксированные свойства (проверены до этого TASK):**

- Плотность (доля активных): K=23%, X=25%, U=28%, E=33%, A=34%,
  0=50%, 1=34%, 2=34%, 4=28%, 7=23%.
- Максимальный попарный overlap (IoU): **43%** (пары K–7, K–X).
- Минимальная попарная Hamming distance: **12 пикселей** (K–7).
- Среднее попарное Hamming: **26.8 пикселей**.

Все пары < 50% overlap — это условие проходит автоматически.

---

## Приложение B — заметки для имплементации

### B.1. Как подавать паттерн на 64 входных нейрона

У нас 64 входа, паттерн 8×8 = 64 пикселя. Прямое соответствие:
`input_neuron[i*8 + j] ↔ pattern_pixel[i, j]`.

Активный пиксель → Poisson 50 Гц на этом входном нейроне.
Неактивный → 0 Гц (нет спайков, не «inverted firing»).

Это **отличается** от Gordleeva (там пиксель ↔ pyramidal neuron),
но согласуется с нашей архитектурой Этапов 1–7.

### B.2. Как замораживать STDP

После `pretrain` фазы:
```python
net.stdp.set_learning_enabled(False)
```

Это **не** обнуляет трассы (они продолжат обновляться). Это **только**
блокирует `w_base += dw`. Это нужно, чтобы переключение туда-обратно
не давало артефактов «холодного старта».

### B.3. Inter-pattern pause

Между предъявлениями паттернов в pretrain — **50 мс** silence (нулевой
вход). Это:
- даёт мембранным потенциалам пирамидных и инхибиторных нейронов
  релаксироваться к покою (τ_m = 20 мс);
- даёт следам spike traces в STDP затухнуть (типичный τ_stdp = 20 мс,
  за 50 мс — затухание в e^(-2.5) ≈ 0.08).

### B.4. Расчёт imprint

`imprint` для паттерна P — это среднее firing rate exc-нейронов
во время **последнего** предъявления P в pretrain, окно [50, 200] мс
от начала предъявления (первые 50 мс — переходный процесс).

Сохраняется как `(n_exc,) tensor` в словаре `imprints: dict[str, Tensor]`
параллельно с `w_base`.

### B.5. Конфиг snan_8x8.yaml (только для справки)

В части A конфиг **не нужен** (всё хардкодом в скриптах разведки).
В части B будет создан `configs/snan_8x8.yaml` с разделами:

```yaml
extends: baseline.yaml

snan:
  patterns:
    source: "hand_coded_alpha_digits_v4"  # ссылка на patterns.PATTERNS
    n_patterns: <определяется в чекпоинте 1>
    bitmap_size: 8
  
  input_synapse_init:  # явная фиксация hardcoded из acm_snn.py:88-95
    w_mean: 2.0
    w_std: 0.3
    w_max: 4.0
  
  pretrain:
    gamma: 0.0
    stdp_enabled: true
    n_presentations_per_pattern: 10
    presentation_duration_ms: 200
    inter_presentation_ms: 50
    poisson_rate_hz: 50.0
    pattern_order_seed: 42
    
  testing:
    stdp_enabled: false
    noise_levels: [0.10, 0.20, 0.30]
    cue_duration_ms: 200
    recall_window_ms: <определяется в A4>
    inter_test_pause_ms: 1000
    n_repetitions_per_pattern: 3
    
  testing_variants:
    - name: "acm_snn"
      gamma: 2.0
    - name: "snn_baseline"
      gamma: 0.0
  
  cycles:
    enabled: true
    n_cycles: 2
    replace_strategy: "random_one"
```

---

*TASK составлен Claude (научный консультант) 13 мая 2026
после полного восстановления контекста из HANDOFF, чтения оригинала
Gordleeva 2024 (через распаковку docx), серии методологических
дискуссий со студентом и hand-calibration 10 паттернов 8×8.*
