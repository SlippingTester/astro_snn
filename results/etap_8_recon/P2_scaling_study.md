# P.2 — Аудит масштабирования сети ACM-SNN

**Дата:** 13 мая 2026.
**Контекст:** Этап 8, часть A, PATCH к TASK §P.2.
**Цель:** Понять, можно ли через YAML-конфиг (без правки production-кода)
создать сеть в 2 раза большую (≈512 exc, ≈128 inh, ≈32 астроцита).
**Что сделано:** Чтение кода `astrocytes/astrocyte.py`, `network/acm_snn.py`,
`synapses/synapse.py`, `utils/config.py`, `configs/baseline.yaml`,
`tests/`. **Без compute.**

---

## TL;DR (40-секундная версия)

- **Сеть строго привязана к квадратной решётке астроцитов.**
  `grid_size = int(n_astrocytes ** 0.5)`, и adjacency для gap junctions
  жёстко полагается, что `n_astrocytes == grid_size²`. При неквадратном
  `n_astrocytes` `__init__` либо упадёт с `IndexError` на инициализации
  adjacency, либо построит некорректный граф (см. §Q5).
- **Домены тоже строго квадратные:** `neurons_per_domain = domain_size²`.
- **`n_excitatory = grid² · domain²`** — единственное valid соотношение.
  Доступные конфигурации с `domain=4`:
  | n_exc | n_astro | grid | scale vs 256 |
  |---|---|---|---|
  | 256 | 16 | 4×4 | 1× (baseline) |
  | 400 | 25 | 5×5 | 1.56× |
  | **576** | **36** | **6×6** | **2.25×** ✅ |
  | 784 | 49 | 7×7 | 3.06× |
  | 1024 | 64 | 8×8 | 4× |
- **`n_exc = 512` НЕ достижимо без правки кода:** 512/16 = 32 астроцита,
  но 32 — не квадрат, sqrt(32) ≈ 5.66, решётка получится 5×5 + 7 узлов
  «вне квадрата» → IndexError в `adj` либо некорректные связи.
- **Предложение для P.3:** взять `n_exc=576` (≈ 2.25× по нейронам,
  ≈ 5× по синапсам E→E) — это **вариант (b) по терминологии студента**:
  больше астроцитов, тот же домен 4×4, тот же характер связности.
- **`load_config` НЕ поддерживает `extends:`** — это простой
  `yaml.safe_load`. Чтобы создать `configs/snan_recon_576.yaml`
  наследующим от `baseline.yaml`, придётся либо продублировать YAML
  полностью (1 файл, ~150 строк), либо добавить простой `extends`
  парсинг в `utils/config.py` (правка production-кода, ~10 строк).
- **Тесты:** `pytest -m regression` и `test_fast_smoke` читают
  `configs/baseline.yaml` — пока мы не правим этот файл, эталоны остаются
  валидны. Юнит-тесты `test_astrocyte.py`, `test_batched.py` создают
  AstrocyteLayer с своими параметрами (16/32/64 exc) — независимо от
  размера baseline. **Никакие тесты не сломаются.**
- **Wall time для 1 сек симуляции на n_exc=576: ~120–150 sec wall**
  (×5 относительно 256, доминирует O(n_exc²) в STDP outer и synapse
  forward). **Полный P.3 на 576 займёт 2–4 часа wall**.

---

## Q1 — Параметры YAML, отвечающие за размер сети

Все параметры размера живут в секции `architecture:` файла `configs/baseline.yaml`:

```yaml
architecture:
  n_excitatory: 256       # base.yaml:45
  n_inhibitory: 64        # base.yaml:46
  n_input: 64             # base.yaml:47
  connection_prob: 0.2    # base.yaml:48 — для recurrent E→E, exc→inh, inh→exc
  astrocyte_domain_size: 4  # base.yaml:49 — сторона квадратного домена
```

**Дополнительные параметры, влияющие на топологию:**
- `astrocytes.gap_junction.g_gap` — проводимость gap junctions (на размер
  не влияет, но плотность gap-связей определяется решёткой).
- `astrocytes.overlap_sigma` — гауссово перекрытие доменов; при `>0`
  включается weighted-mode (см. `astrocyte.py:118-133`), при `0` — чистый
  `domain_map` без перекрытия. Не влияет на число астроцитов.
- `_override_input_conn_prob: 0.8` — override плотности input→exc и
  input→inh синапсов (текущий baseline.yaml:148).

**Что НЕ управляется через YAML, hardcoded в `network/acm_snn.py`:**
- Input→Exc и Input→Inh `connection_prob=1.0` (acm_snn.py:90, 135) —
  потом переопределяется через `_override_input_conn_prob` если он есть.
- Input synapse weights: `w_mean=2.0, w_std=0.3, w_max=4.0`
  (acm_snn.py:91-92, 116, 126, 136-137) — этот пункт уже зафиксирован
  как tech debt в TASK_etap_8_recon.md §1.5.
- Аутапсы в E→E удаляются через `fill_diagonal_(0.0)` (acm_snn.py:227).

---

## Q2 — Что менять в YAML для сети ≈2×

### Жёсткое ограничение

`astrocyte.py:101-148` диктует:

```python
neurons_per_domain = domain_size * domain_size   # квадратный домен
n_astrocytes = ceil(n_excitatory / neurons_per_domain)
grid_size = int(n_astrocytes ** 0.5)             # квадратная решётка
# adjacency 4-связности строится в предположении grid_size² == n_astrocytes
```

Если `n_astrocytes != grid_size²` (например, 32 != 5²=25), то:
- узлы `i ∈ [grid_size², n_astrocytes)` («хвост» вне квадрата) получат
  неполные или некорректные связи в `adj`;
- для некоторых i выражение `adj[i, i+1] = 1.0` уйдёт за границы
  `adj.shape = (n_astrocytes, n_astrocytes)` и упадёт с `IndexError`
  (см. ментальное тестирование в §Q5).

### Доступные конфигурации (только квадратные n_astro)

| `n_excitatory` | `n_astrocytes` | `grid_size` | E→E матрица | scale vs baseline |
|---|---|---|---|---|
| 64 | 4 | 2×2 | 4 096 | 0.25× |
| 144 | 9 | 3×3 | 20 736 | 0.56× |
| **256** (baseline) | **16** | **4×4** | **65 536** | **1×** |
| 400 | 25 | 5×5 | 160 000 | 1.56× |
| **576** | **36** | **6×6** | **331 776** | **2.25×** ✅ выбираю |
| 784 | 49 | 7×7 | 614 656 | 3.06× |
| **1024** | **64** | **8×8** | **1 048 576** | **4×** |

### Рекомендация: `n_exc=576`

Это **вариант (b)** по терминологии студента (увеличиваем решётку
астроцитов, не размер домена):
- `n_excitatory: 576` (вместо 256)
- `n_inhibitory: 144` (сохранён ratio 25%, вместо 64)
- `astrocyte_domain_size: 4` (без изменений)
- `n_input: 64` (без изменений — паттерны 8×8 остаются)
- `connection_prob: 0.2` (без изменений)
- автоматически: `n_astrocytes = 576/16 = 36`, `grid_size = 6 → 6×6`

**Почему НЕ 512:**
- 512 / 16 = 32 астроцита, sqrt(32) = 5.66 → `grid_size = 5`, остаток 7
  узлов вне 5×5 квадрата → **`__init__` упадёт** на построении adj.

**Почему НЕ другие вариант (a) — увеличение домена:**
- `domain_size` — single int, домены строго квадратные.
- Чтобы получить n_exc=512 через (a): нужен domain_size такой, что
  `domain_size² · grid² = 512` с целыми domain и квадратной решёткой.
  Решений нет: 512 = 2⁹, при `grid²·domain² = 2⁹` — нечётное число
  факторов 2 → одна из переменных не целая после извлечения корня.
- Если 576: вариант (a) — `domain_size=6, grid_size=4, n_astro=16,
  n_exc=576`. Возможен через YAML без правки кода, но меняет «зону
  влияния» астроцита с 16 нейронов на 36 — это другой биофизический
  режим, и студент явно предпочитает (b).

### Способ создать `configs/snan_recon_576.yaml`

**Проблема:** `load_config` в `utils/config.py:12-33` — это просто
`yaml.safe_load(...)`. **`extends:` НЕ поддерживается.** Доступны два
пути:

**Путь 1 — продублировать YAML (без правок кода).** Скопировать
`configs/baseline.yaml` в `configs/snan_recon_576.yaml`, изменить три
строки:
```yaml
# было / стало
n_excitatory: 256 / 576
n_inhibitory: 64 / 144
# остальное идентично baseline.yaml
```
Это ~150 строк дублирования. Главная проблема — рассинхронизация при
будущих правках baseline.

**Путь 2 — добавить простой `extends:` в `utils/config.py`.** ~10 строк
правки production-кода:
```python
def load_config(path=None):
    config_path = ...
    raw = yaml.safe_load(open(config_path, encoding="utf-8"))
    if "extends" in raw:
        parent_path = config_path.parent / raw.pop("extends")
        parent = load_config(parent_path)
        parent = _deep_merge(parent, raw)
        return parent
    return raw
```
Затем `snan_recon_576.yaml`:
```yaml
extends: baseline.yaml
architecture:
  n_excitatory: 576
  n_inhibitory: 144
```

**Замечание:** Путь 2 — это правка production-кода, что нарушает §7
исходного TASK («не править acm_snn.py, astrocyte.py и т.д.»), но
`utils/config.py` в этот список явно не входит. Однако это всё-таки
правка core-логики, которая может потребовать собственного регрессионного
прогона (хотя при отсутствии `extends:` в существующих YAML — поведение
бит-в-бит то же).

**Моя рекомендация:** Путь 1 (дублирование) — для P.3 это разовая
конфигурация, не стоит правки кода ради одного эксперимента.

---

## Q3 — Что с `input_size=64` на расширенной сети

`n_input` остаётся 64 — паттерны 8×8 (см. `experiments/snan/patterns.py`)
не нужно переделывать. **Но баланс drive изменится:**

| Параметр | n_exc=256 | n_exc=576 | изменение |
|---|---|---|---|
| input → exc fan-out | 64×256 = 16 384 | 64×576 = 36 864 | ×2.25 синапсов |
| но fan-in на один exc | 64 | 64 | без изменений |
| input/exc population ratio | 25% | 11% | ×0.44 |
| recurrent E→E fan-in | 256×0.2 = 51 | 576×0.2 = 115 | ×2.25 |
| inh→exc fan-in | 64×0.2 = 13 | 144×0.2 = 29 | ×2.25 |

Качественно: при сохранении тех же `w_mean` и `connection_prob`:
- **рекуррентный fan-in вырастет в 2.25×** → больше «эхо» внутри сети,
  потенциально нестабильность;
- **inhibitory fan-in вырастет в 2.25×** → балансирует рост рекуррентного
  возбуждения, но точный баланс зависит от соотношения весов;
- **внешний drive на каждый exc остаётся 64** входов — пропорция
  external/internal изменится → exc-нейрон станет «более ведомым
  внутренней сетью», чем в baseline.

**Эмпирические следствия (требуют проверки в S0 на 576):**
- среднее firing rate **может оказаться выше** baseline 21 Гц
  из-за роста рекуррентного драйва;
- может потребоваться **пересмотр `active_rate_hz=80`** для попадания в
  целевую полосу [5, 25] Гц mean exc rate;
- **sanity-check на n_exc=576 обязателен** перед запуском S1/S2 —
  по аналогии с Q1 для A2 v2.

---

## Q4 — Оценка wall time для 1 сек симуляции на 576-exc

### Baseline эмпирика

- Canonical regression: **17 мин wall на 40 сек симуляции** = **25 sec
  wall per 1 sim sec** на n_exc=256 (`baseline_metrics.json` показывает
  3162 sec для prev регрессии, ~25 мин — это была эталонная машина;
  на текущей было 17 мин = 1004 sec → ~25 sec/sim-sec в наших условиях).

### Доминирующие операции per step

Per `step()` в `network/acm_snn.py:295-418`:
1. **Synapse forward** (`spikes @ w_eff`): для E→E — O(n_exc²). При 256
   → 65k операций. При 576 → 332k. **×5.1 FLOPS**.
2. **STDP `torch.outer(trace_pre, post_spikes)`**: O(n_exc²). **×5.1
   FLOPS**.
3. **Astrocyte gap junctions** (`adj @ ca`): O(n_astro²). При 16 → 256,
   при 36 → 1296. **×5.1 FLOPS**, но это маленький компонент.
4. **LIF forward** (n_exc + n_inh): **×2.25**, линейный.
5. **mGluR кинетика** (n_astrocytes): **×2.25**, линейный.

Доминирует O(n_exc²) — STDP outer и synapse forward.

### Оценка

- **Чистое FLOP scaling: ×5** (~125 sec wall / 1 sim sec)
- **С учётом кэш-эффектов:** для 576×576 матриц float32 = 1.3 MB, всё
  ещё в L2/L3 на современных CPU → реальное scaling близко к FLOPS,
  не выше.
- **С учётом overheads** (Python loop, мониторинг отключён): scaling
  может быть **немного ниже квадрата** — оценка **×4–5**, т.е.
  **100–125 sec wall на 1 sim sec на n_exc=576**.

### Бюджет P.3 на n_exc=576 (по спецификации §P.3)

| Сценарий | sim time | wall на 576 | wall на 256 |
|---|---|---|---|
| S0 (1 предъявление K + A + recall K + recall A + warm-up 4×500мс) | ~3.6 sec | ~7 мин | ~1.5 мин |
| S1 (50 reps × 200мс × 2 patterns + паузы + warm-up + recall) | ~28 sec | ~50 мин | ~12 мин |
| S2 (150 reps × 200мс × 2 patterns + ...) | ~75 sec | ~130 мин | ~32 мин |
| **Итого на один размер** | ~107 sec | **~3 часа на 576** | **~45 мин на 256** |

**Полный P.3 на двух размерах: ~3.75 часа.** Это **выше** оценки в
§P.3 (до 2 часов). Желательно обсудить со студентом, что важнее:
- **Вариант 1:** полный sweep S0/S1/S2 на 256 + S0/S1 без S2 на 576.
  Общее время ~2 часа.
- **Вариант 2:** только 256, полный sweep. ~45 мин.
- **Вариант 3:** полный sweep на двух размерах, ~3.75 часа.

---

## Q5 — Какие тесты сломаются

### Прямое чтение `configs/baseline.yaml` — не сломаются

Тесты, которые **читают** baseline.yaml и **не зависят** от его
содержимого (используют динамически):
- `tests/test_smoke.py::test_fast_smoke` — читает `n_input` из
  `config["architecture"]["n_input"]`, hardcoded только финальные
  эталоны (`_SMOKE_EXPECTED_V_FIRST_10`, `_W_EFF_MEAN`, `TOTAL_SPIKES_E`).
  Эталоны фиксированы для baseline.yaml. **Пока мы не правим baseline.yaml
  — эталоны валидны.**
- `tests/test_smoke.py::test_full_regression` — читает
  `baseline_metrics.json`. **Не сломается, если не правим baseline.yaml.**
- `tests/test_smoke.py::test_gpu_smoke` — то же.
- `tests/test_integration*.py` — динамически читают
  `n_excitatory/n_inhibitory/n_input` из конфига → **не сломаются**.

### Юнит-тесты с изолированными AstrocyteLayer

`tests/test_astrocyte.py` создаёт изолированные AstrocyteLayer со
своими параметрами (16/64/32 exc, domain=4). **Не зависят от baseline.**

`tests/test_batched.py:138-169` — то же (n_exc=64).

`tests/test_monitor.py` и `tests/test_plots.py` — мелкие unit-tests
с n_exc=4/8/16. **Не зависят.**

### Что СЛОМАЕТСЯ, если использовать неквадратный n_astrocytes

Ментально проверил `astrocyte.py:140-148` для гипотетического
`n_excitatory=512, domain_size=4 → n_astrocytes=32`:
- `grid_size = int(32 ** 0.5) = int(5.656) = 5`
- adjacency loop: для `i=31`, `row = 31//5 = 6`, `col = 31%5 = 1`
  - `col < grid_size - 1 = 4` → True → `adj[31, 32] = 1.0`
  - но `adj.shape = (32, 32)` → **IndexError: index 32 is out of bounds**

**Вывод:** запуск `n_excitatory=512` упадёт прямо в `AstrocyteLayer.__init__`
до первого forward. Это hard fail на этапе создания сети — не silent
bug, что хорошо.

### Производственный код, который **не** сломается

- `synapses/synapse.py` — все размеры в `register_buffer`, читаются из
  параметров конструктора.
- `learning/stdp.py` — то же.
- `neurons/lif.py` — то же.
- `monitoring/monitor.py` — читает размеры из config / runtime shapes.

---

## Дополнительное наблюдение: `load_config` не валидирует архитектуру

В `utils/config.py:12-33` нет валидации, что
`n_excitatory / (domain_size²)` даёт точный квадрат. Если студент
случайно поставит `n_excitatory: 500`, ошибка проявится только в
`AstrocyteLayer.__init__` с `IndexError`, без понятного сообщения.

**Tech debt (вне scope P.2):** добавить раннюю валидацию в
`AstrocyteLayer.__init__`:
```python
import math
sqrt_n = math.isqrt(self.n_astrocytes)
if sqrt_n * sqrt_n != self.n_astrocytes:
    raise ValueError(
        f"n_astrocytes={self.n_astrocytes} must be a perfect square "
        f"(for gap-junction grid). Suggest n_excitatory ∈ "
        f"{{256, 576, 1024, ...}} for domain_size=4."
    )
```
Эта правка не меняет существующее поведение для baseline (16=4²)
и других valid размеров, но даёт friendly error для невалидных.
**Зафиксировать как `# TODO(claude-code)`** — не делать сейчас.

---

## Резюме для решения студента

| Вопрос | Ответ |
|---|---|
| Достижимо ли «512 exc / 128 inh / 32 astro» через YAML? | **Нет.** 32 — не квадрат. |
| Ближайший достижимый размер ≈2×? | **n_exc=576 / n_inh=144 / n_astro=36** (грид 6×6). |
| Требуется правка production-кода? | **Опционально.** Без правки — продублировать YAML (Путь 1). С правкой — добавить `extends:` в `utils/config.py` (~10 строк). |
| Сломаются ли существующие тесты? | **Нет**, если не правим `configs/baseline.yaml`. |
| Wall time S0+S1+S2 на 576? | **~3 часа**. На 256 + 576: ~3.75 часа. |
| Какой вариант масштабирования по терминологии студента? | **(b)** — больше астроцитов (36 vs 16), тот же домен 4×4. |
| Что критично проверить перед P.3 на 576? | **Sanity-check** mean exc firing rate (как Q1 для A2 v2), чтобы драйв не выпал за [5, 25] Гц. Возможна нужна правка `active_rate_hz`. |

---

*Аудит проведён Claude в рамках Этапа 8 части A (P.2), 13 мая 2026.*
*Все ссылки на строки — на состояние коммита 8e81f22 (после A2-zero).*
