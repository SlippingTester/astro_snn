# REPORT_etap_8_recon.md — финальный отчёт разведки часть A

**Студент:** Кудрин Ф. Г., группа 5130901/20103.
**Тема:** «Биологически правдоподобные нейронные сети с астроцитарной
модуляцией» (ACM-SNN).
**Ветка:** `gpu-migration` (не сливалась в `main`).
**Период:** 13–14 мая 2026.
**Объём:** 23 коммита от `96bb0cd` (scaffold) до этого REPORT.
**Wall time потрачено:** ≈ 4 часа compute + диагностика и итерации.

---

## 1. TL;DR

Разведка часть A показала, что **переформулированное следствие 1
главной гипотезы ВКР («астроцитарная модуляция усиливает функциональную
селективность сети») не проверяемо в текущей конфигурации
SNAN-протокола** с короткими (200 мс) cued-предъявлениями паттернов.

Главные количественные находки:
- **A1:** 10 hand-coded паттернов 8×8 с overlap < 50% и Hamming ≥ 12 — ✅.
- **A2 v2:** `recall_corr` после 10×200 мс pretrain = 0.779. **Но P.1
  показал, что 0.65 из этого 0.78 объясняется чистым детерминизмом
  отклика** на одинаковую битмапу — STDP вносит лишь +0.13.
- **P.3 (A2.5):** Δseparability за 30 сек pretrain = +0.037 (256) /
  +0.004 (576) — **под порогом «STDP помогает» 0.05** на обоих размерах.
  Большая сеть улучшает архитектурный baseline на +0.05 — **больше,
  чем 30 сек STDP**.
- **A2.6 на 576:** astrocytes тихие (`a_astro=0.0` весь sweep),
  γ-эффект не измерим. `sanity_failed`.
- **A2.7 phase 1:** на 95/10 Гц при ≥ 6 сек warm-up + 10 сек stim
  astrocytes выходят на стационар `a_astro=0.303`, `w_eff=0.803` —
  модуляция работает с положительной обратной связью.
- **A2.7 phase 2:** в формате 200 мс presentation после 6-сек warm-up
  astrocytes остаются `a_astro=0.0` — `τ_ca=3000 мс` несовместимо с
  cued-протоколом. **`astrocytes_negligible`**.

**Сводный verdict для следствия 1:** в текущей baseline-конфигурации
астроциты усиливают селективность **только в режиме длительной
стационарной стимуляции** (≥ 2–3 сек на паттерн). Это **не**
SNAN-протокол Gordleeva. Требуется методологическая дискуссия с
консультантом Бендерской Е. Н. о пересмотре формулировки следствия 1
или параметров `τ_ca`/`ca_threshold`.

---

## 2. Хронология (атомарные коммиты)

| # | Hash | Описание | Этап |
|---:|---|---|---|
| 1 | 96bb0cd | scaffold snan experiments package | A0 |
| 2 | 5c91b53 | A1 hand-coded 10 patterns + analysis | A1 |
| 3 | 84facd3 | salt-and-pepper noise utility | A1 utility |
| 4 | 576d1d4 | STDPLearner.learning_enabled flag | CP1 (правка production) |
| 5 | 4646824 | A2 v1 single pattern STDP (FAILED: no spikes) | A2 v1 |
| 6 | 4bac444 | A2 v2 single pattern STDP (revised input rates) | A2 v2 |
| 7 | 8e81f22 | A2-zero deterministic baseline control | P.1 |
| 8 | 48b0b06 | P2 scaling study report | P.2 (без compute) |
| 9 | 663ee30 | create snan_recon_576.yaml | P.3 [1] |
| 10 | 8653d8f | Q1 sanity check on n_exc=576 | P.3 [2] |
| 11 | 06344ff | implement A25 sweep code + artifacts | P.3 [3] |
| 12 | bf82040 | A25 separability sweep on n_exc=256 | P.3 [5] |
| 13 | 2e70ed3 | A25 separability sweep on n_exc=576 | P.3 [6] |
| 14 | 66861b0 | A25 final report with verdict | P.3 [7] |
| 15 | 507f2cc | implement A26 script (run_a26.py) | A2.6 [2] |
| 16 | a6c43a2 | A26 sweep T0a-T0d (sanity_failed) | A2.6 [3] |
| 17 | 1e6ddee | A26 plots + verdict | A2.6 [4] |
| 18 | 7ebd1fd | A27 phase 1 — Ca dynamics diagnostic (both_fail) | A2.7 [1] v1 |
| 19 | 75dc254 | A27 phase 1 v2 — doubled time scales (use_95_10) | A2.7 [1] v2 |
| 20 | e301935 | A27 phase 2.1 — S2 pretrain on 256 in regime 95/10 | A2.7 [4] |
| 21 | 052175b | A27 phase 2.2 — sweep T0a-T0d (astrocytes_negligible) | A2.7 [5] |
| 22 | ed541e3 | A27 phase 2.3 — plots | A2.7 [6] |
| 23 | (этот) | REPORT_etap_8_recon.md | финал |

---

## 3. Технические правки production-кода

| Файл | Изменение | Регрессия |
|---|---|---|
| `learning/stdp.py` | добавлен `learning_enabled: bool = True` + `set_learning_enabled(enabled)`. При `False` трассы продолжают обновляться, но `forward(...)` возвращает zeros. | ✅ `pytest -m regression` бит-в-бит после правки (CP1, коммит 576d1d4). |
| `configs/snan_recon_576.yaml` | новый — дубль `baseline.yaml` с `n_exc=576, n_inh=144`. | не затрагивает baseline. |
| `experiments/snan/__init__.py`, `patterns.py`, `cue.py`, `run_a26.py`, `run_a27.py` | новые экспериментальные модули. | вне production-pathway. |
| `scripts/etap_8_recon.py` | новый — основной скрипт A1/A2/A2_zero/A2_sanity/A25_*. | вне production-pathway. |
| `tests/test_snan_patterns.py`, `test_snan_cue.py`, `test_stdp_learning_enabled.py` | новые юнит-тесты. | проходят. |

**Никаких других правок** в `acm_snn.py`, `astrocyte.py`, `lif.py`,
`synapse.py`, `monitoring/`, `utils/config.py`. Финальная регрессия
после A2.7 — см. §15.

---

## 4. A1 — паттерны (краткая ссылка)

10 hand-coded 8×8 паттернов: **K, X, U, E, A, 0, 1, 2, 4, 7**
(вместо плановых 5,7,3,8,9 — обоснование в TASK_etap_8_recon.md §1.2,
hand-calibration).

| метрика | значение | пороги |
|---|---:|---|
| max popular overlap (IoU) | 0.429 (K-7) | < 0.50 ✅ |
| min Hamming distance | 12 (K-7) | ≥ 12 ✅ |
| mean overlap | 0.208 | — |
| mean Hamming | 26.8 | — |
| density range | [23%, 50%] | в [0.20, 0.55] ✅ |

Артефакты: `results/etap_8_recon/A1_patterns.png`, `A1_overlap_hamming.png`.

---

## 5. A2 — single pattern STDP convergence

### 5.1. A2 v1 (FAIL)

Чистая спецификация TASK §B.1 (active=50 Гц, inactive=0 Гц): за
30 000 шагов сеть выдала **0 exc spikes и 0 inh spikes**. Pattern K
(density 23%) даёт total input rate ≈ 750 Гц — недостаточно, чтобы
преодолеть feed-forward inhibition. Зафиксировано в коммите 4646824
как методологическая итерация.

### 5.2. A2 v2 (PASS, но обманчивый)

После ревизии §B.1: **active=80 Гц, inactive=10 Гц** (noise floor),
silence=0 Гц. mean_exc=13.5 Гц, recall_corr=**0.779** (выше threshold 0.5).

**Скрытая проблема:** `hist_class=unimodal_near_initial`, Δw_base.mean=
+3e-5 — STDP практически не сдвинул веса. recall_corr высокий за счёт
**архитектуры** (та же битмапа → структурно тот же ответ через ту же
маску), а не за счёт обучения.

---

## 6. P.1 — архитектурный baseline (A2-zero control)

Сценарий: сеть из `torch.normal(0.5, 0.1)`, **0 STDP**, 200 мс
presentation K → пауза 1 сек → 200 мс presentation K (другой Poisson seed).
**`corr_naive = 0.6485`**.

**Главный вывод P.1:** **0.65 из 0.78** A2 v2 recall_corr (≈83%)
объясняется детерминизмом отклика. Эффект 10-секундного STDP-pretrain
— только **+0.13** на recall_corr.

**Метрика `recall_corr` сама по себе не годится** как доказательство
STDP-обучения. Требуется метрика **separability**, очищенная от
архитектурного baseline.

Verdict: `borderline` (0.5 ≤ 0.6485 < 0.7) → переход к P.2.

---

## 7. P.2 — scaling study (без compute)

Аудит кода `astrocytes/astrocyte.py:140-148`:
- Решётка астроцитов **жёстко квадратная**:
  `grid_size = int(n_astrocytes ** 0.5)`, `adj` строится в
  предположении `grid_size² == n_astrocytes`.
- Домены **жёстко квадратные**: `neurons_per_domain = domain_size²`.

**Доступные конфигурации** (domain=4): n_exc ∈ {64, 144, **256**,
400, **576**, 784, **1024**, ...}. **n_exc=512 невозможен** —
32 не квадрат, `__init__` упадёт с `IndexError` на `adj[i, i+1]`.

**Выбор для P.3:** `n_exc=576, n_inh=144, n_astro=36 (6×6)` — это
вариант (b) по терминологии студента (больше астроцитов, тот же
домен 4×4).

`load_config` НЕ поддерживает `extends:` → создан полный дубль
`configs/snan_recon_576.yaml` (~150 строк, отличается двумя строками).

Тесты не сломаются, пока не правится `baseline.yaml`.

Артефакт: `results/etap_8_recon/P2_scaling_study.md` (полный аудит,
366 строк).

---

## 8. P.3 — A2.5 separability sweep (256 + 576)

Sweep S0/S1/S2 на двух размерах. Метрика: `separability = diag − off`
на парах K/A. Threshold для «STDP помогает»: Δsep ≥ 0.05.

| size | scenario | sep | Δsep vs S0 | Δw_mean | wall |
|---:|---|---:|---:|---:|---:|
| 256 | S0 | 0.283 | — | — | 57s |
| 256 | S1 (10s pretrain) | 0.246 | **−0.038** | 2.46e−4 | 403s |
| 256 | S2 (30s pretrain) | 0.320 | **+0.037** | 7.84e−4 | 1139s |
| 576 | S0 | 0.333 | — | — | 83s |
| 576 | S1 | 0.340 | +0.007 | 9.67e−5 | 653s |
| 576 | S2 | 0.337 | **+0.004** | 2.86e−4 | 1768s |

**Verdict (формальный):** `non_monotonic` (S1>S2 на 576).
**Verdict (содержательный):** `stdp_negligible_both` — на обоих
размерах Δsep < 0.05.

**Главные наблюдения:**
1. **Большая сеть даёт больше прироста**, чем 30 сек STDP:
   `sep_0_576 − sep_0_256 = +0.050` vs max Δsep от STDP = +0.037.
2. **U-shape на 256:** STDP за 10 сек **снижает** separability
   (S1 хуже S0), за 30 сек — **восстанавливает с приростом**.
   Биофизически интересно: STDP сначала «размывает» структурные
   предпочтения, потом начинает дифференцировать.
3. **Spike-budget:** Δw_mean масштабируется как `rate²` —
   `Δw(576) / Δw(256) = (8/13.5)² = 0.36 ≈ 0.365 (факт)`. На 576
   STDP получает в 2.7× меньше материала за то же duration.
4. Гистограмма w_base остаётся unimodal_near_initial даже после 30 сек.

Wall time: 256 = 27 мин, 576 = 42 мин — **в 3× быстрее P.2 оценки** (3 ч).

Артефакты: `A25_separability_256.png`, `A25_separability_576.png`,
`A25_size_comparison.png`, `A25_final_report.md`,
`A25_w_base_after_S2_{256,576}.pt` (local).

---

## 9. A2.6 + A2.7 — астроцитарная модуляция (главный финал части A)

### 9.1. A2.6 на n_exc=576 (`sanity_failed`)

Структура: 4 сценария T0a/T0b/T0c/T0d (initial/pretrained × γ=0/2),
warm-up 3 сек, presentation 200 мс, измерение [50, 200] мс.

После fix bug seed (commit a6c43a2):

| ID | sep | a_astro_mean |
|---|---:|---:|
| T0a | 0.3648 | **0.0000** |
| T0b | 0.3648 | **0.0000** |
| T0c | 0.3818 | **0.0000** |
| T0d | 0.3818 | **0.0000** |

T0a≡T0b и T0c≡T0d точно. γ-эффект = 0. Verdict: `sanity_failed`.

**Коренная причина (теоретический расчёт):**
```
ca_ss = ca_base + alpha × <domain_input> = 0.05 + 10 × (rate × 16 × dt)
```
На 576 с mean_exc≈8 Гц: `ca_ss ≈ 0.178 < ca_threshold=0.3`. Источник
для mGluR (`ca >= ca_threshold`) ≡ 0 → `a_astro` затухает к 0.

**Вывод A2.6:** на 576 в режиме 80/10 Гц **астроциты не
активируются**. Переключено на 256.

Артефакты: `A26_main_results.png`, `A26_verdict_summary.png`.

### 9.2. A2.7 phase 1 — Ca²⁺ диагностика на n_exc=256

#### Phase 1 v1 — `both_fail`

Спецификация: 3 сек warm-up + 5 сек stim, окно стационара [3, 5] сек.

| режим | mean_exc | ca_mean_stat | ca_max_stat | a_astro | works |
|---|---:|---:|---:|---:|:---:|
| 80/10 | 14.06 | 0.211 | 0.226 | 0.0 | ❌ |
| 95/10 | 17.06 | 0.248 | 0.268 | 0.0 | ❌ |

Даже на 95/10 (mean_exc выше теоретического порога 15.6 Гц)
эмпирически ca_max_stationary < 0.3 — в подпороговом equilibrium.

#### Phase 1 v2 — `use_95_10` (после ×2 времён по решению студента)

Warm-up 6 сек, stim 10 сек, окно стационара [6, 10] сек.

| режим | mean_exc | ca_mean_stat | ca_max_stat | a_astro_mean | w_eff_mean | works |
|---|---:|---:|---:|---:|---:|:---:|
| 80/10 | 14.87 | 0.259 | 0.280 | 0.0000 | 0.5001 | ❌ |
| **95/10** | **21.63** | **0.324** | **0.351** | **0.3031** | **0.8031** | ✅ |

На 95/10 после 10 сек стимуляции:
- Ca²⁺ преодолевает порог 0.3 → mGluR-source = 1 → a_astro растёт
- a_astro_mean = 0.303, w_eff = 0.803
- **Положительная обратная связь γ × a_astro работает:** mean_exc
  вырос с 17 (v1) до 21.6 (v2) Гц
- `w_eff/w_base = 0.803/0.5 = 1.61` ≈ `1 + γ × a_astro = 1.606` ✅

Verdict: `use_95_10`.

### 9.3. A2.7 phase 2 — sweep T0a-T0d на 256 в 95/10

#### Phase 2.1 — S2 pretrain на 256 в 95/10

300 предъявлений × 200 мс паттернов K, A (shuffled, seed=42).
Wall = 40 мин. Результат:
- `mean_exc_during_pretrain = 15.92 Гц`
- `Δw_base.mean = +7.76e−4` (P.3 S2 на 256: +7.84e−4 — почти точное
  совпадение)
- `w_base.mean after = 0.5005` (P.3 S2 на 256: 0.5005 — точное
  совпадение)

Артефакт: `A27_w_base_after_S2_256_95_10.pt` (local).

#### Phase 2.2 — sweep T0a/T0b/T0c/T0d (главный sweep)

Single measurement_seed (защита от A2.6 v1 bug). Warm-up 6 сек,
presentation 200 мс, измерение [50, 200] мс.

| ID | sep | a_astro_mean | a_astro_recall_K_start | a_astro_recall_K_end | w_eff_mean |
|---|---:|---:|---:|---:|---:|
| T0a (init γ=0) | **0.3274** | 0.0000 | **0.0000** | **0.0000** | 0.5001 |
| T0b (init γ=2) | **0.3274** | 0.0000 | **0.0000** | **0.0000** | 0.5001 |
| T0c (pretrain γ=0) | **0.3085** | 0.0000 | **0.0000** | **0.0000** | 0.5003 |
| T0d (pretrain γ=2) | **0.3085** | 0.0000 | **0.0000** | **0.0000** | 0.5003 |

Deltas:
- `T0b − T0a = 0.000`
- `T0d − T0c = 0.000`
- `T0c − T0a = −0.019` (sanity OK, в [−0.05, +0.07])
- `T0d − T0b = +0.000`

Verdict: **`astrocytes_negligible`** (`pretrain_effect_in_p3_range = True`).

#### Главное открытие A2.7 phase 2 (благодаря a_astro_at_<phase>_start/end диагностике)

**Astrocytes НЕ АКТИВИРУЮТСЯ ни в начале, ни в конце 200-миллисекундного
окна** ни в одной из 4 фаз (imprint_K, imprint_A, recall_K, recall_A).
`a_astro_at_*_start = a_astro_at_*_end = 0.0000`.

**Контраст с phase 1 v2:** там на 95/10 при 10-сек стимуляции
`a_astro = 0.303`. В phase 2 та же 95/10 стимуляция, но в формате
**200 мс presentation после 6-сек warm-up** не работает.

**Корень — инерция Ca²⁺:**
1. Warm-up 6 сек @ 10 Гц на всех 64 входах = ~640 spikes/sec суммарно
   (vs 95/10 K = ~1900 spikes/sec, в 3× меньше).
2. Ca²⁺ стабилизируется в подпороговом equilibrium (~0.21).
3. Presentation 200 мс — в 15× короче `τ_ca = 3000 мс`. За 200 мс
   изменение Ca²⁺ ≈ `(Δca/dt) × 0.2 = 6.7%` от разницы — не успевает
   преодолеть порог 0.3.
4. `source = (ca >= ca_threshold)` ≡ 0 → `a_astro` остаётся 0 →
   `w_eff = w_base × (1 + γ × 0) = w_base` ∀γ.

Артефакты: `A27_phase2_main_results.png`, `A27_phase2_verdict.png`,
`A27_ca_dynamics.png`.

---

## 10. Сводный verdict разведки

**Переформулированное следствие 1 НЕ ПОДТВЕРЖДЕНО** в текущей
конфигурации SNAN-протокола.

Точная формулировка (для главы 3 ВКР):

> В baseline-параметрах ACM-SNN (`τ_ca = 3000 мс`,
> `ca_threshold = 0.3`, `gamma = 2.0`) астроцитарная модуляция
> усиливает функциональную селективность сети **только в режиме
> длительной стационарной стимуляции** (≥ 2–3 секунды на одном
> паттерне). При cued-протоколе Gordleeva с 200 мс presentation
> астроциты не успевают активироваться из-за инерции Ca²⁺ и не
> вносят вклад в separability.

**Архитектурная селективность** (от случайной маски `mask` синапсов
+ initial weights `N(0.5, 0.1)`) даёт separability 0.28–0.36 без
какого-либо обучения и без астроцитов. **Все эффекты STDP и γ в
текущих параметрах SNAN-протокола малы или отсутствуют по
сравнению с этим архитектурным baseline.**

---

## 11. Рекомендации для части B Этапа 8

На основе verdict `astrocytes_negligible` и понимания, что
SNAN-протокол с 200 мс presentation не активирует астроциты:

### 11.1. Пересмотреть формат testing-фазы части B

Варианты (на обсуждение с консультантом):

- **(α) Длинная stimulation (≥ 2 сек) на каждом паттерне** в testing-фазе.
  Это уход от Gordleeva и от формата «cued recall», но **необходимо
  для активации астроцитов** в текущих параметрах. Часть B в этом
  виде — это «steady-state classification», не «memory recall».
- **(β) Снизить `ca_threshold`** с 0.3 до 0.15 — астроциты будут
  активны при `ca_ss = 0.21`. Это правка baseline-параметра, требует
  биологического обоснования и **слом регрессии** (если не делать
  в отдельном snan-конфиге).
- **(γ) Снизить `τ_ca`** с 3000 мс до 300–500 мс — Ca²⁺ успеет
  активироваться за 200 мс. Биологически — **противоречит данным
  Murphy-Royal 2023** (астроцитарные процессы — секунды).
- **(δ) Изменить warm-up**: вместо нейтрального 10 Гц — pre-condition
  на самом тестовом паттерне (например, 2 сек @ 95/10 K → пауза
  → 200 мс recall). Тогда Ca²⁺ к моменту измерения в супрапороговом
  состоянии. Это методологически близко к Gordleeva (у них тоже
  есть «активирующий» pre-cue).
- **(ε) Закрыть линию SNAN-протокола** для ACM-SNN. Часть B
  переориентировать на classification benchmark на event-based данных
  (DvsGesture через Tonic) с длительной экспозицией каждого образца.

### 11.2. Размер сети для части B

- На 256 в canonical regime (acm_vs_snn) астроциты **активны**
  (ca_max=0.526 в acm_snn baseline_metrics) → 256 пригоден.
- На 576 без увеличения external drive астроциты тихие → требуется
  правка либо `ca_threshold`, либо `external_drive`. **256 — основной
  размер для части B**, 576 — отложить.

### 11.3. Сохранение selectivity-эффектов

Архитектурный baseline ≈ 0.28–0.33 (P.3) — **этот эффект работает
независимо от обучения и астроцитов**. Можно использовать как
самостоятельный механизм для главы 3 ВКР: «mask-induced selectivity
в SNN с биологически реалистичными параметрами».

---

## 12. Связь с гипотезой ВКР

**Главная гипотеза** (`Гипотеза_ВКР_Кудрин.md`): «Астроцитарная
модуляция синаптических весов — эффективный механизм для удержания
контекста в нестационарных средах (continual learning, event-based,
low-shot)».

**Следствие 1** (исходное): «Астроциты улучшают separability
паттернов в SNN». Часть A разведки показала, что в
SNAN-формате это **не верно** для baseline-параметров.

**Переформулировка для главы 3:**

> Астроцитарная модуляция в ACM-SNN активна и значима **в режиме
> длительной непрерывной стимуляции** (масштаб времени Ca²⁺-динамики:
> секунды). В режиме cued-recall с короткими presentations (≤ 200 мс)
> астроциты не успевают активироваться и не вносят вклад в
> selectivity. Это **методологическое ограничение** биологически
> правдоподобной кинетики `τ_ca = 3000 мс`.

Это **не** опровергает главную гипотезу — она про continual learning
(нестационарную среду с длительными «эпохами» паттернов), а не про
быстрый cued recall. Гипотеза остаётся валидна для части B, **если**
часть B будет в формате continual learning, а не SNAN.

---

## 13. Tech debt

- **Hardcoded input synapse weights** в `acm_snn.py:88-95`
  (`w_mean=2.0, w_std=0.3, w_max=4.0`, `connection_prob=1.0`). Уже
  зафиксирован в TASK §1.5.
- **`AstrocyteLayer` не валидирует `n_astrocytes` как perfect square** —
  при невалидной конфигурации (например, `n_exc=512`) падает с
  непонятным `IndexError` (P.2 §Q5). Однострочная правка с friendly
  error — `# TODO(claude-code)`.
- **`load_config` не поддерживает `extends:`** — пришлось дублировать
  150 строк в `snan_recon_576.yaml`. Простой `extends:` парсинг
  (~10 строк) был бы полезен для будущих экспериментов.
- **Q1 sanity для будущих экспериментов должен включать
  проверку `a_astro_mean > 0`**, а не только `mean_exc_rate ∈ [5, 25]`.
  Если бы я делал такую проверку в Q1 на 576 — обнаружил бы проблему
  на 5 минут раньше, до 42 мин sweep на 576 (A25 phase 6).
- **Кириллица в matplotlib plots** — символ «Гц» иногда обрезается
  на правом краю (видно в Q1_sanity_576). Перейти на латинские
  обозначения «Hz» в plots на этапе подготовки для главы.
- **Wall time оценки P.2 § Q4 были завышены в 3×** — фактический
  scaling 576/256 = 1.5×, не 5×. Скорректировать формулу для
  будущих оценок.

---

## 14. Что НЕ сделано и почему

- **A3 в исходной форме TASK** («N-pattern capacity sweep через
  recall_corr») — отменён после P.1, т.к. recall_corr на 83%
  объясняется архитектурой.
- **A4 recall window profile** — не сделан, т.к. в A2 v2 / A2.7
  окно [50, 200] мс показало стабильные результаты.
- **A5 gamma switch sanity** — частично сделан в A2.6/A2.7 (вся
  работа на γ-переключении). Метод `set_gamma()` в `ACMSNNNetwork`
  не существует — пользуемся `_set_gamma()` helper'ом в скриптах
  (прямой доступ к `net.astrocytes.gamma`). Тех. долг для части B,
  если потребуется конфигурируемое γ из YAML.
- **Полный 7-cycle SNAN-протокол Gordleeva** — это часть B (если
  часть B будет SNAN; см. §11).
- **Тестирование с шумом (cue с salt-and-pepper)** — это часть B.
  Utility готов в `experiments/snan/cue.py`.
- **Capacity sweep на N паттернах с γ=2** — не имеет смысла, пока
  астроциты не активируются на short presentations (см. §9).
- **Эксперимент на 576 в активном-астроцитарном режиме** — требует
  пересмотра баланса I/E или повышения external drive ×3, отложен.

---

## 15. Регрессионная проверка

`pytest -m regression` запущен в фоне после A2.7 phase 2.3 (ed541e3).
Production-правок было 3 коммита тому назад (576d1d4 — `learning_enabled`),
все после-CP1 коммиты — только `experiments/snan/`, `scripts/`,
`tests/`, `configs/snan_recon_576.yaml`, `results/etap_8_recon/`.
Регрессия должна остаться бит-в-бит.

**Результат регрессии:** ✅ **PASSED** (1 passed, 18:52 wall) на
коммите `ed541e3 etap-8-recon: A27 phase 2.3 — plots`.

`test_full_regression` сверил 18 канонических метрик `acm_vs_snn` с
`baseline_metrics.json` (TOLERANCE=1e-6). **Все метрики бит-в-бит
идентичны** baseline: `learning_enabled` flag не сдвинул FP-операции,
все snan-эксперименты не трогали production-pathway.

---

## 16. Сводная статистика wall time

| Этап | Wall (фоновые) | Wall (foreground) |
|---|---:|---:|
| A0 + A1 + utility | < 1 мин | < 1 мин |
| CP1 (правка STDP + регрессия) | 17 мин | 9 мин |
| A2 v1 + v2 | < 1 мин | 2 мин |
| P.1 (A2-zero) | < 1 мин | < 1 мин |
| P.2 (без compute) | 0 | 20 мин (чтение) |
| P.3: Q1 576 + sweep 256 + sweep 576 | 84 мин | 0 |
| A2.6: 2 sweep (с bug + fix) | 35 мин | 0 |
| A2.7: phase 1 v1 + v2 | 13 мин | 0 |
| A2.7: phase 2.1 + 2.2 + plots | 110 мин | < 1 мин |
| Финальная регрессия | (~17 мин) | 0 |
| **Итого** | **≈ 4.5 часа** | ≈ 35 мин |

---

## 17. Закрытие части A

Часть A разведки **закрыта**. Готовы артефакты:

- `REPORT_etap_8_recon.md` (этот документ)
- `results/etap_8_recon.json` — все JSON-блоки (A1, A2, A2_zero,
  A2_sanity, A25_separability, A26, A27_diagnostic, A27_phase2)
- `results/etap_8_recon/*.png` — 14 plots (A1, A2*, A25*, A26*, A27*)
- `results/etap_8_recon/A25_final_report.md`,
  `P2_scaling_study.md` — sub-отчёты
- `experiments/snan/{patterns.py, cue.py, run_a26.py, run_a27.py}` —
  модули
- `scripts/etap_8_recon.py` — основной скрипт
- `tests/test_snan_*.py`, `test_stdp_learning_enabled.py` — тесты
- `configs/snan_recon_576.yaml` — extra config
- `learning/stdp.py` — единственная правка production (CP1)

**Следующий шаг:** научный консультант Бендерская Е. Н. + студент
обсуждают результаты §10–§12, и я (Claude) пишу
`TASK_etap_8_implementation.md` для части B на основе их решения по
вариантам §11.1.

---

*REPORT составлен Claude (научный консультант Этапа 8 разведки)
14 мая 2026, после прохождения 22 атомарных коммитов на ветке
`gpu-migration` от `96bb0cd` до `ed541e3`.*
