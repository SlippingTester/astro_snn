# TASK: Этап 5 — Реализация mGluR-кинетики

**Стадия плана:** Этап 5 (см. `План_внедрения_изменений-ACM-SNN (1).md`).
**Длительность:** ~5–6 часов активной работы + ~50 минут regression-прогон.
**Ветка:** `gpu-migration` (продолжение работы после Этапа 1.5).
**Контекст:** см. `CLAUDE.md`, `Гипотеза_ВКР_Кудрин.md`,
`REPORT_etap_0.md`, `REPORT_etap_1.md`, `REPORT_etap_2.md`,
`REPORT_etap_1_5.md`.

---

## Зачем этот этап

После Этапов 0–2 + 1.5 у нас есть стабильная device-агностичная симуляция
с регрессионной защитой и инфраструктурой мониторинга. Все эти этапы были
**инфраструктурными** — численное поведение симуляции не менялось.

Этап 5 — **первый исследовательский этап**. Он меняет физику модели:
заменяет мгновенную Heaviside-активацию астроцитов на двухтаймскейльную
кинетику метаботропных глутаматных рецепторов (mGluR). Это требование
пункта 4.7 подписанного задания ВКР («Развитие архитектуры за счёт
реализации кинетики метаботропных глутаматных рецепторов (mGluR)»).

**Биологическая мотивация.** Сейчас активация астроцита `a_astro` —
мгновенная функция от `[Ca²⁺]`: как только Ca²⁺ переходит порог,
модуляция включается на текущем шаге. В реальной биологии путь от Ca²⁺
до синаптической модуляции идёт через: высвобождение глиотрансмиттеров →
диффузия → связывание с mGluR → внутриклеточный каскад через G-белки.
Этот каскад имеет собственные константы времени, на 1–2 порядка медленнее,
чем сам Ca²⁺-сигнал. По заданию ВКР — `τ_rise≈500мс`, `τ_decay≈2000мс`
(точные значения должны быть обоснованы литературой в части A).

**Функциональное следствие.** mGluR-активация **отстаёт** от Ca²⁺-сигнала
и сглаживает его. После прекращения стимуляции модуляция продолжается
ещё ~1–3 секунды. Это формирует «биологическое окно памяти» — период,
в который сеть продолжает реагировать на недавнюю стимуляцию даже без
текущих спайков. Это первое количественное приближение к проверке
центральной гипотезы ВКР об удержании контекста астроцитарной модуляцией.

**Принципиальное отличие от предыдущих этапов.** Численное поведение
сети **обязательно изменится** — это не баг, это и есть смысл этапа.
`baseline_metrics.json` пересчитывается. Старый baseline сохраняется как
`baseline_metrics_premgluR.json` — исторический референс для текста ВКР.

---

## Принятые архитектурные решения

Зафиксированы перед стартом части A:

1. **5A — mGluR живёт в `AstrocyteLayer`**, не в отдельном модуле.
   Аргумент: Ca²⁺ → mGluR → активация — единая кинетическая цепочка
   астроцита, разделение на отдельные модули избыточно.

2. **5C — mGluR включён по умолчанию в `baseline.yaml`**
   (`use_mgluR: true`). В `default_config2.yaml` — `use_mgluR: false`
   (для обратной совместимости со стендами НИР, которые читают
   default-конфиг).

3. **Параметры τ_rise и τ_decay обоснуются литературой.** В части A
   разведки Claude Code читает релевантные PDF из `documents/` и
   приводит численные оценки с цитатами. Если значения из задания
   ВКР (500/2000 мс) подтверждаются литературой — используем; если
   литература даёт другие — обсуждаем перед B1.

---

## Жёсткие границы скоупа

**Что меняется на этом этапе:**
- `astrocytes/astrocyte.py` — добавление mGluR-кинетики и опции
  `use_mgluR`;
- `configs/baseline.yaml` — секция `mgluR:` + `use_mgluR: true`;
- `configs/default_config2.yaml` — секция `mgluR:` + `use_mgluR: false`;
- `tests/test_smoke.py` — обновление эталонов (если они сдвинулись);
- `baseline_metrics.json` — пересчёт;
- `tests/test_astrocyte.py` — добавление тестов на mGluR-кинетику;
- появление файла `baseline_metrics_premgluR.json` (исторический
  референс);
- появление графиков в `results/etap_5_mgluR/` (через мониторинг,
  для отчёта);
- появление `REPORT_etap_5.md`.

**Что НЕ меняется:**
- LIF, синапсы, STDP — никаких правок;
- структура `step()` и `run()` — никаких архитектурных изменений;
- `network/acm_snn.py` — не трогаем (если не понадобится мелкая
  правка для чтения новой секции конфига);
- инфраструктура мониторинга — используется как есть;
- никакой реализации Волны 2, никакого батчирования, никакого GPU.

---

## Структура работы — две части с жёстким чекпоинтом

- **Часть A — Разведка и обоснование** (~1.5 часа). Только чтение,
  без правок. Включает технический разбор кода **и** научное обоснование
  параметров через PDF.
- **Чекпоинт.** Сессия завершается. Пользователь возвращается к
  научному консультанту с отчётом, обсуждаются параметры τ_rise/τ_decay,
  любые архитектурные вопросы.
- **Часть B — Исполнение** (~3.5–4.5 часа активной работы + 50 мин regression).
  Пять атомарных коммитов в строгом порядке.

---

## Часть A — Разведка и обоснование

### Цель

Подготовить две вещи: (1) точную карту правок в коде, (2) научно
обоснованные параметры mGluR-кинетики.

### Техническая разведка

**1. Точная карта `astrocytes/astrocyte.py`.**

Привести в отчёте:
- точные строки, где сейчас вычисляется `a_astro` (Heaviside и/или
  sigmoid-вариант);
- какие сейчас buffer'ы зарегистрированы (`ca`, `a_astro`,
  `gap_conductance`, и т. д.);
- сигнатуры `__init__`, `forward`, `reset` (если есть);
- список ключей конфига, которые читает текущий `__init__`.

**2. Все потребители `a_astro` в кодовой базе.**

```bash
grep -rn 'a_astro' --include='*.py' .
```

Привести в отчёте, где используется. Цель — убедиться, что замена
вычисления `a_astro` на mGluR-кинетику не сломает потребителей
(они должны увидеть только изменённое значение, не изменённый интерфейс).

**3. Текущие эталонные значения.**

Привести в отчёте:
- `_SMOKE_EXPECTED_V_FIRST_10` (10 значений);
- `_SMOKE_EXPECTED_TOTAL_SPIKES_E`;
- `_SMOKE_EXPECTED_W_EFF_MEAN`;
- 18 чисел из `baseline_metrics.json` (9 для `acm_snn`, 9 для `snn_baseline`).

Это сохранится в отчёте как историческая запись для последующего
сравнения «до mGluR / после mGluR».

**4. Состояние ветки.**

```bash
git rev-parse --abbrev-ref HEAD  # должна быть gpu-migration
git log --oneline -10            # последние коммиты Этапа 1.5
git status --short               # должно быть чисто
```

**5. Прогон baseline regression на текущем коде.**

```bash
pytest tests/test_smoke.py -m regression -v --tb=short
```

Это **обязательный шаг**: убедиться, что **до начала Этапа 5** baseline
актуален и regression проходит. Если падает — это означает, что что-то
произошло между концом Этапа 1.5 и сейчас. Стоп, разбираться.

Время — порядка 25–50 минут. Запускать в фоне, пока идёт научная
разведка.

### Научная разведка

**6. Чтение литературы — обоснование τ_rise и τ_decay.**

Прочитать релевантные PDF в `documents/`:

- `Astrocyte_conceptual_framework.pdf` (Murphy-Royal et al.) —
  концептуальный фреймворк астроцитарной модуляции;
- `SituationBased_Neuromorphic_Memory_in_Spiking_NeuronAstrocyte_Network.pdf`
  (Gordleeva et al.) — SNAN, ситуационная память;
- `Informatiormance.pdf` (Nazari) — CNAN-архитектура;
- `Astrocytes_as_a_mechanism_for_contextuallyguided_network_dynamic.pdf`
  (Gong) — контекстная динамика;
- `AstrocyteEnabled_Advancements_in_Spiking_Neural.pdf` (Shen) —
  Astrocyte-enabled SNN.

Для каждого источника **искать** упоминания:
- временных констант mGluR-каскада (`τ_rise`, `τ_decay`, `time constant`,
  `kinetic time`, `recovery time`);
- констант Ca²⁺-индуцированного высвобождения глиотрансмиттеров
  (`gliotransmitter release`, `glutamate release time`);
- констант метаботропной активации в постсинаптическом нейроне
  (`metabotropic activation`, `mGluR activation kinetics`).

**Для каждой найденной численной оценки** в отчёт:

| Источник | Параметр | Значение | Цитата (страница) |
|----------|----------|----------|-------------------|
| Gordleeva 2025 | τ_decay astrocyte | ~3000 мс | «...» (стр. N) |
| ... | ... | ... | ... |

**Особо:** если в источнике вместо τ дана **частота** или **полупериод**,
конвертировать в τ через стандартные формулы (`τ = T_half / ln(2)`,
`τ = 1/(2π·f)`).

**7. Сводка диапазонов.**

В выводах раздела привести:

```
τ_rise:  диапазон по литературе [200, 800] мс
         задание ВКР: 500 мс
         рекомендация: 500 мс (середина диапазона, согласуется с заданием)

τ_decay: диапазон по литературе [1500, 3000] мс
         задание ВКР: 2000 мс
         рекомендация: 2000 мс
```

Если разброс **большой** (например, τ_decay от 500 до 5000 мс) — это
сигнал к обсуждению. Не выбирать самому, оставить решение пользователю.

Если для какого-то параметра в литературе **нет прямых данных**,
явно написать «прямых оценок не найдено, рекомендация — значение из
задания ВКР».

### Что НЕ делать в части A

- не создавать никаких файлов в индексе git;
- не делать `git add`, `git commit`;
- не править существующие файлы;
- не реализовывать mGluR;
- не пересчитывать baseline.

### Выходные артефакты части A

**1. Файл `/tmp/REPORT_etap_5_recon.md`** на русском, по структуре:

```markdown
# Отчёт по разведке Этапа 5

## Часть 1 — Техническая разведка

### 1. Карта astrocytes/astrocyte.py
<точные строки, buffer'ы, сигнатуры>

### 2. Потребители a_astro
<grep-таблица>

### 3. Текущие эталоны
<10 + 1 + 1 + 18 чисел>

### 4. Состояние ветки
<git log + status>

### 5. Pre-mGluR regression
<PASS / FAIL + время>

## Часть 2 — Научная разведка

### 6. Литературный обзор по mGluR-кинетике

#### Gordleeva 2025
<найденные числа + цитаты>

#### Murphy-Royal 2023
<...>

#### Nazari 2020
<...>

#### Gong 2024
<...>

#### Shen
<...>

### 7. Сводка диапазонов и рекомендации
<таблица τ_rise / τ_decay по источникам + рекомендация>

## Выводы и риски
<3–5 пунктов>
```

**2. Краткая выжимка в чат пользователю** (≤ 30 строк):

- одна строка про техническое состояние (всё ли ок, есть ли блокеры);
- одна строка про результат pre-mGluR regression (PASS / FAIL);
- одна строка про литературные диапазоны τ_rise;
- одна строка про литературные диапазоны τ_decay;
- одна строка про рекомендуемые значения;
- список из 1–4 пунктов «что нужно решить перед частью B».

### Конец части A

После написания отчёта — **остановиться**. Не выполнять ничего из
части B. Дождаться явного «ок» от пользователя.

---

## Часть B — Исполнение

### Предусловие

Часть B запускается только после явного «ок» от пользователя.
Возможны правки параметров τ_rise/τ_decay по итогам обсуждения отчёта
части A.

### Шаг B1 — Реализация mGluR в `AstrocyteLayer`

#### B1.1 — Расширение `__init__`

В `astrocytes/astrocyte.py:__init__` добавить чтение секции `mgluR`
из конфига:

```python
mgluR_cfg = config.get('mgluR', {})
self.use_mgluR: bool = mgluR_cfg.get('use_mgluR', False)
if self.use_mgluR:
    self.tau_rise_ms = mgluR_cfg['tau_rise_ms']    # 500 (по умолчанию)
    self.tau_decay_ms = mgluR_cfg['tau_decay_ms']  # 2000 (по умолчанию)
    self.register_buffer(
        'x_rise',
        torch.zeros(self.n_astrocytes),
    )
```

`x_rise` — вспомогательная переменная двойной экспоненты, аналогичная
той, что в `synapse.py` для AMPA/GABA. Регистрируется как buffer,
чтобы автоматически переезжать через `.to(device)` (Этап 1).

#### B1.2 — Метод `update_mgluR`

В `astrocytes/astrocyte.py` добавить новый метод (рядом с текущим
методом, вычисляющим Heaviside `a_astro`):

```python
def _update_mgluR(self, dt_ms: float) -> torch.Tensor:
    """Обновить mGluR-кинетику (двойная экспонента).

    Источник возбуждения: бинарный сигнал «Ca²⁺ перешёл порог».
    Уравнения:
        dx_rise/dt = -x_rise/τ_rise + Heaviside(Ca²⁺ - Ca_thr)
        da_astro/dt = -a_astro/τ_decay + x_rise/τ_rise
    """
    # Источник: бинарный сигнал, как в Heaviside-варианте
    source = (self.ca > self.ca_thr).float()

    # x_rise: rise-кинетика
    self.x_rise = self.x_rise * (1.0 - dt_ms / self.tau_rise_ms) + source * dt_ms

    # a_astro: decay-кинетика, питается от x_rise
    a_new = (
        self.a_astro * (1.0 - dt_ms / self.tau_decay_ms)
        + (self.x_rise / self.tau_rise_ms) * dt_ms
    )

    return a_new
```

**Замечание о численной устойчивости.** Для устойчивости явного Эйлера
требуется `dt < 2·τ_rise`. При `dt = 0.1 мс` и `τ_rise = 500 мс`
условие выполняется с гигантским запасом (`0.1 / 500 = 2·10⁻⁴`),
проблем не будет.

**Замечание про in-place vs rebind.** Здесь использован rebind
`self.x_rise = ...` для читаемости формулы. Если регрессия покажет
заметный overhead — переписать на in-place
(`self.x_rise.mul_(1 - dt_ms/tau_rise).add_(source * dt_ms)`).
Это не блокер, оставляем как `# TODO(claude-code): in-place if needed`.

#### B1.3 — Развилка в `forward()`

В существующем методе, где сейчас вычисляется `a_astro`:

```python
def forward(self, exc_spikes: torch.Tensor) -> dict:
    # ... обновление self.ca через scatter_add_, gap junctions, и т. д. ...

    # Развилка по способу вычисления a_astro
    if self.use_mgluR:
        a_new = self._update_mgluR(self.dt_ms)
    elif self.use_sigmoid:
        a_new = torch.sigmoid(self.alpha * (self.ca - self.ca_thr))
    else:
        a_new = (self.ca > self.ca_thr).float()  # Heaviside

    self.a_astro.copy_(a_new)  # in-place в зарегистрированный buffer

    # ... остальная логика forward ...
```

`self.a_astro` — уже зарегистрированный buffer (см. часть A пункт 1).
`copy_()` гарантирует, что потребители (синапсы) увидят корректное
значение без аллокации нового тензора.

#### B1.4 — Обновление `reset()` (если он есть)

Если в `AstrocyteLayer` есть метод `reset()` или `reset_state()` —
добавить туда:

```python
def reset(self) -> None:
    # ... существующее ...
    if self.use_mgluR:
        self.x_rise.zero_()
```

`a_astro` уже сбрасывается в существующем `reset()`.

#### B1.5 — Тесты на mGluR-кинетику

В `tests/test_astrocyte.py` добавить тесты по паттерну из Этапа 1
(проверка формы кривой двойной экспоненты, как для AMPA/GABA):

```python
def test_mgluR_kinetics_shape(tmp_path):
    """mGluR: импульс Ca²⁺ → a_astro нарастает, достигает пика,
    затухает экспоненциально с τ_decay.

    Аналитически для двойной экспоненты с источником в виде
    короткого импульса:
        t_peak ≈ τ_rise·τ_decay / (τ_decay - τ_rise) · ln(τ_decay/τ_rise)
              = 500·2000 / 1500 · ln(4) ≈ 924 мс
    После пика — экспоненциальное затухание с τ_decay = 2000 мс.
    """
    # Минимальный конфиг с одним астроцитом для изоляции
    config = _minimal_astrocyte_config(n_astrocytes=1, use_mgluR=True,
                                       tau_rise_ms=500, tau_decay_ms=2000)
    astro = AstrocyteLayer(config)

    # Поднять Ca²⁺ выше порога на короткий период (10 мс),
    # потом обнулить и наблюдать эволюцию a_astro
    dt_ms = 0.1
    n_pulse_steps = 100  # 10 мс импульса
    n_observe_steps = 50000  # 5 секунд наблюдения

    # Принудительно выставить ca выше порога во время импульса
    a_history = []
    for t in range(n_pulse_steps + n_observe_steps):
        if t < n_pulse_steps:
            astro.ca.fill_(config['astrocytes']['ca_thr'] + 0.1)  # выше порога
        else:
            astro.ca.fill_(0.0)  # ниже порога

        # Имитация шага без полного forward (изолируем mGluR)
        a = astro._update_mgluR(dt_ms)
        astro.a_astro.copy_(a)
        a_history.append(a[0].item())

    a_history = torch.tensor(a_history)

    # 1. Нарастание после старта
    assert a_history[100] > a_history[0], "a_astro must grow during pulse"

    # 2. Пик во временном окне 800–1100 мс (8000–11000 шагов)
    peak_idx = a_history.argmax().item()
    assert 8000 < peak_idx < 11000, (
        f"Peak time mismatch: expected ~9240 steps for τ_rise=500, "
        f"τ_decay=2000; got peak at step {peak_idx}"
    )

    # 3. Экспоненциальное затухание после пика
    # На большом отрезке t >> t_peak: a ∝ exp(-t/τ_decay)
    # a[20000] / a[40000] ≈ exp(20000·0.1 / 2000) = exp(1) ≈ 2.72
    if a_history[40000] > 1e-6:
        ratio = a_history[20000].item() / a_history[40000].item()
        assert 2.0 < ratio < 3.5, (
            f"Decay ratio mismatch: expected ~2.72, got {ratio}"
        )


def test_mgluR_disabled_uses_heaviside():
    """При use_mgluR=False поведение совпадает с Heaviside-вариантом."""
    config = _minimal_astrocyte_config(n_astrocytes=1, use_mgluR=False)
    astro = AstrocyteLayer(config)
    astro.ca.fill_(config['astrocytes']['ca_thr'] + 0.1)
    a = astro.forward(torch.zeros(...))['a_astro']
    assert a[0].item() == 1.0  # Heaviside даёт ровно 1.0


def test_mgluR_buffers_reset():
    """После reset() x_rise обнуляется."""
    config = _minimal_astrocyte_config(n_astrocytes=1, use_mgluR=True)
    astro = AstrocyteLayer(config)
    astro.ca.fill_(0.5)
    for _ in range(100):
        astro._update_mgluR(0.1)
    assert astro.x_rise.abs().max() > 0  # накопилось
    astro.reset()
    assert astro.x_rise.abs().max() == 0  # сбросилось
```

Помощник `_minimal_astrocyte_config(...)` — приватная функция в
`tests/test_astrocyte.py`, собирает минимальный валидный конфиг
для изоляции тестов.

#### Прогон тестов B1

```bash
pytest tests/test_astrocyte.py -v --tb=short
```

Все тесты passed. Существующие тесты Heaviside/sigmoid должны продолжать
работать (use_mgluR=False — путь без изменений).

#### Коммит B1

```
etap-5: implement mGluR double-exponential kinetics in AstrocyteLayer
```

В теле коммита:
- `astrocytes/astrocyte.py`: add `x_rise` buffer, `_update_mgluR()`
  method, `use_mgluR` flag, branch in `forward()`.
- `tests/test_astrocyte.py`: add 3 tests for mGluR kinetics shape,
  fallback to Heaviside, buffer reset.
- Numerically equivalent to Heaviside path when `use_mgluR=False`
  (regression-safe).

---

### Шаг B2 — Включение mGluR в конфиги

#### B2.1 — `configs/baseline.yaml`

Добавить в конец секции `astrocytes:` (или в новую секцию `mgluR:` —
по факту в коде, см. часть A):

```yaml
mgluR:
  use_mgluR: true
  tau_rise_ms: 500          # обоснование: см. REPORT_etap_5_recon.md
  tau_decay_ms: 2000        # обоснование: см. REPORT_etap_5_recon.md
```

Точные значения берутся из решения по итогам части A (могут
отличаться от 500/2000, если литература показала иное).

#### B2.2 — `configs/default_config2.yaml`

Добавить ту же секцию, но с `use_mgluR: false`:

```yaml
mgluR:
  use_mgluR: false           # Heaviside по умолчанию для совместимости со стендами НИР
  tau_rise_ms: 500
  tau_decay_ms: 2000
```

Это сохраняет обратную совместимость со стендами `experiments/param_sweep*.py`,
`experiments/overlap_domains.py` и т. д.

#### B2.3 — Краткая проверка

Прогнать smoke-тест **с обоими конфигами** через быстрый ad-hoc прогон:

```python
# Быстрая проверка, что оба конфига валидны
from utils.config import load_config
from network.acm_snn import ACMSNNNetwork

c1 = load_config("configs/baseline.yaml")
c2 = load_config("configs/default_config2.yaml")
net1 = ACMSNNNetwork(c1)  # use_mgluR=true
net2 = ACMSNNNetwork(c2)  # use_mgluR=false
print("Both configs valid")
```

#### Коммит B2

```
etap-5: enable mGluR by default in baseline config
```

В теле коммита:
- `configs/baseline.yaml`: add mgluR section with `use_mgluR: true`,
  τ_rise = 500 ms, τ_decay = 2000 ms.
- `configs/default_config2.yaml`: add mgluR section with
  `use_mgluR: false` for НИР backward compatibility.
- Parameter values justified by literature review in
  REPORT_etap_5_recon.md.

---

### Шаг B3 — Пересчёт baseline (критичный шаг)

#### B3.1 — Сохранить старый baseline как исторический

```bash
cp baseline_metrics.json baseline_metrics_premgluR.json
```

Этот файл войдёт в коммит B3 как исторический референс. Не удалять.

#### B3.2 — Прогон canonical experiment с новым baseline

```bash
python -m experiments.acm_vs_snn  # или существующая команда запуска
```

Это перезапишет `baseline_metrics.json` новыми числами.

#### B3.3 — Прогон smoke и проверка эталонов

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

**Ожидаемое поведение:** smoke-тест может либо пройти (если эталоны
не сдвинулись на коротких 1000 шагах — что вероятно при τ_rise=500 мс,
mGluR за 100 мс едва наберёт ~5% от плато), либо упасть с расхождением
эталонов.

**Если smoke прошёл** — эталоны не двигаем. Хороший знак, ничего
делать не надо.

**Если smoke упал** — обновить эталоны:
1. Добавить временный `print(...)` или `pytest -s` для получения
   фактических значений `v[0][:10]`, `total_spikes`, `w_eff_mean`.
2. Скопировать эти значения в `_SMOKE_EXPECTED_*` константы в
   `tests/test_smoke.py`.
3. Удалить временные принты.
4. Прогнать smoke ещё раз — должен пройти.
5. В отчёте записать **точные старые и новые значения** эталонов.

#### B3.4 — Прогон regression и подтверждение

```bash
pytest tests/test_smoke.py -m regression -v --tb=short
```

Должен пройти **с новым** `baseline_metrics.json`. Время — 25–50 мин.

#### B3.5 — Сравнительная таблица

В отчёт записать сравнение всех 18 метрик «pre-mGluR vs post-mGluR»:

| Метрика | Pre (Heaviside) | Post (mGluR) | Δ (абс.) | Δ (%) |
|---------|-----------------|--------------|----------|-------|
| acm_snn.e_rate_hz | 22.146 | ... | ... | ... |
| ... | ... | ... | ... | ... |

Это сравнение войдёт в `REPORT_etap_5.md` и в текст ВКР как
количественная характеристика влияния mGluR.

#### Коммит B3

```
etap-5: update baseline metrics for mGluR kinetics
```

В теле коммита:
- Save pre-mGluR baseline as `baseline_metrics_premgluR.json`
  (historical reference).
- Recompute `baseline_metrics.json` with mGluR enabled.
- Update `_SMOKE_EXPECTED_*` constants in `tests/test_smoke.py`
  if they shifted (otherwise note in commit body that they didn't).
- Regression passes against new baseline.

---

### Шаг B4 — Содержательный анализ через мониторинг

#### B4.1 — Прогон с включённым мониторингом

Создать временный скрипт `scripts/etap_5_mgluR_analysis.py`:

```python
"""Прогон canonical experiment с mGluR + monitoring enabled.

Сохраняет HDF5-snapshot и три графика в results/etap_5_mgluR/.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from utils.config import load_config
from network.acm_snn import ACMSNNNetwork
from monitoring.plots.reordered_raster import plot_reordered_raster
from monitoring.plots.phase_portrait import plot_phase_portrait
from monitoring.plots.psth import plot_psth

OUT_DIR = Path("results/etap_5_mgluR")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Конфиг с включённым мониторингом
config = load_config("configs/baseline.yaml")
config["monitoring"]["enabled"] = True
config["monitoring"]["snapshot_path"] = str(OUT_DIR / "snapshot.h5")

torch.manual_seed(42)
net = ACMSNNNetwork(config)

# Запуск canonical с маркировкой фаз
# ... (заполнить под структуру acm_vs_snn.py)
# net.set_phase("pattern_A"); net.run(input_A_phase, learn=True)
# net.set_phase("pattern_B"); net.run(input_B_phase, learn=True)
# net.set_phase("pattern_A"); net.run(input_A_phase_repeat, learn=True)
# net.set_phase("silence"); net.run(silence_phase, learn=True)

net.monitor.save_snapshot()

# Графики
domain_map = ...  # извлечь из net.astrocytes
fig1 = plot_reordered_raster(str(OUT_DIR / "snapshot.h5"), domain_map)
fig1.savefig(OUT_DIR / "raster.png")

fig2 = plot_phase_portrait(str(OUT_DIR / "snapshot.h5"),
                            x_var="ca", y_var="a_astro")
fig2.savefig(OUT_DIR / "phase_portrait_ca_aastro.png")

fig3 = plot_phase_portrait(str(OUT_DIR / "snapshot.h5"),
                            x_var="ca", y_var="weff_mean")
fig3.savefig(OUT_DIR / "phase_portrait_ca_weff.png")

fig4 = plot_psth(str(OUT_DIR / "snapshot.h5"),
                  event_name="phase_start:pattern_A",
                  window_pre_ms=2000, window_post_ms=8000, bin_size_ms=100)
fig4.savefig(OUT_DIR / "psth_pattern_A_onset.png")

print(f"Analysis artefacts saved to {OUT_DIR}")
```

**Замечание про точную команду запуска.** Конкретный API `net.run()`
и структуру входов взять из существующего `experiments/acm_vs_snn.py`
(точная сигнатура установлена в части A).

#### B4.2 — Запуск скрипта

```bash
python scripts/etap_5_mgluR_analysis.py
```

Время — порядка 25–50 минут (полный 40-секундный canonical).

#### B4.3 — Содержательная интерпретация графиков

В отчёте `REPORT_etap_5.md` для каждого графика записать ожидаемое
качественное поведение и фактическое:

- **`phase_portrait_ca_aastro.png`** — ожидание: при mGluR траектория
  в плоскости (Ca²⁺, a_astro) **не диагональ**, а **гистерезисная
  петля** (a_astro отстаёт при росте Ca²⁺ и продолжается при падении).
  Если петля наблюдается — mGluR работает.
- **`psth_pattern_A_onset.png`** — ожидание: w_eff растёт **с задержкой**
  ~500–1000 мс после onset фазы A, не мгновенно. Сравнить с pre-mGluR
  поведением (там рост был немедленным).
- **`raster.png`** — ожидание: общая картина спайков сохраняется,
  но возможны изменения в плотности по доменам.

Если ожидания не подтвердились — записать факт и обсудить, что это
значит. Это и есть исследовательская часть работы.

#### B4.4 — Сохранение графиков для ВКР

Графики из `results/etap_5_mgluR/` войдут в текст главы 3 ВКР как
иллюстрация перехода от Heaviside к mGluR. Имена файлов и пути
зафиксировать в отчёте.

#### Коммит B4

```
etap-5: add mGluR analysis script and produced figures
```

В теле коммита:
- `scripts/etap_5_mgluR_analysis.py`: canonical run with monitoring
  enabled, saves HDF5 snapshot and 4 figures to `results/etap_5_mgluR/`.
- `results/etap_5_mgluR/*.png`: figures (raster, phase portraits,
  PSTH).

**Замечание про .gitignore.** Сейчас `results/` в `.gitignore`. Для
этих конкретных артефактов сделать **исключение**:

```
results/
!results/etap_5_mgluR/
results/etap_5_mgluR/*.h5     # HDF5 не коммитим, .png коммитим
```

Логика: PNG'и нужны для текста ВКР и должны попасть в репозиторий;
HDF5-снапшоты можно перегенерировать через скрипт.

---

### Шаг B5 — Отчёт `REPORT_etap_5.md`

Структура (на русском):

```markdown
# Отчёт по выполнению Этапа 5

## Что сделано
<пункты с галочками по B1–B4>

## Реализация mGluR
- Уравнения двойной экспоненты (привести как написано в TASK)
- Параметры: τ_rise = ... мс, τ_decay = ... мс, обоснованы в
  REPORT_etap_5_recon.md
- Файлы: astrocytes/astrocyte.py, tests/test_astrocyte.py

## Сравнение pre-mGluR vs post-mGluR

### Smoke-эталоны
| Метрика | Pre | Post | Δ |
|---------|-----|------|---|
| _SMOKE_EXPECTED_V_FIRST_10[0] | -64.998... | ... | ... |
| _SMOKE_EXPECTED_TOTAL_SPIKES_E | 8 | ... | ... |
| _SMOKE_EXPECTED_W_EFF_MEAN | 0.5001... | ... | ... |

### Regression-метрики (canonical 40 sec)
| Метрика | Pre (Heaviside) | Post (mGluR) | Δ (абс.) | Δ (%) |
|---------|-----------------|--------------|----------|-------|
| acm_snn.e_rate_hz | 22.146 | ... | ... | ... |
| ... все 18 ... | | | | |

### Физическая интерпретация различий
<3–5 абзацев: какие изменения ожидались, какие наблюдались, что это значит>

## Содержательный анализ через мониторинг

### Phase portrait (Ca², a_astro)
<вставить ![](results/etap_5_mgluR/phase_portrait_ca_aastro.png)>
<интерпретация: гистерезис?>

### PSTH вокруг pattern_A onset
<вставить картинку>
<интерпретация: задержка отклика?>

### Reordered raster
<вставить картинку>
<интерпретация: изменения в активности доменов?>

## Связь с гипотезой ВКР
<один абзац: подтверждает ли наблюдаемое поведение часть гипотезы про
удержание контекста? Какую именно?>

## Найденные дефекты (TODO)
<если что-то нашли>

## Что НЕ сделано и почему
- TODO про in-place mGluR-update — отложено до профилирования (Этап 4).
- Параметрические исследования зависимости от τ_rise / τ_decay —
  отложены до Волны 2 мониторинга.

## Готовность к Этапу 6 (dynamic gap junctions)
<да / нет / условно>
```

#### Коммит B5

```
docs: add etap-5 completion report
```

---

## Что НЕ делать в части B

Категорически:

- не трогать LIF, синапсы, STDP — они не имеют отношения к mGluR;
- не менять структуру `step()` или `run()` — никаких архитектурных
  изменений;
- не вводить батчирование (Этап 7);
- не пытаться оптимизировать через GPU (нет CUDA);
- не делать `git push`;
- не сливать в `main`;
- не добавлять зависимости вне списка из `CLAUDE.md`;
- не переписывать `experiments/*.py` (они продолжают работать с
  `default_config2.yaml`, где `use_mgluR=false`);
- не делать «попутных» оптимизаций в `astrocyte.py` (если что-то
  заметили — пометить `# TODO(claude-code)` и упомянуть в отчёте,
  не править).

Допустимые правки:

- расширение `astrocytes/astrocyte.py` (mGluR-кинетика);
- расширение `tests/test_astrocyte.py` (тесты);
- расширение `configs/baseline.yaml` и `configs/default_config2.yaml`
  (секция mgluR);
- обновление `_SMOKE_EXPECTED_*` в `tests/test_smoke.py` (если
  сдвинулись);
- перезапись `baseline_metrics.json`, добавление
  `baseline_metrics_premgluR.json`;
- создание `scripts/etap_5_mgluR_analysis.py`;
- добавление `results/etap_5_mgluR/*.png` через .gitignore exception;
- создание `REPORT_etap_5.md`.

---

## Критерии приёмки

Часть A считается принятой, когда:

- [ ] `REPORT_etap_5_recon.md` написан полностью по структуре;
- [ ] выжимка в чат не превышает 30 строк;
- [ ] карта `astrocytes/astrocyte.py` точная (номера строк);
- [ ] потребители `a_astro` перечислены полностью;
- [ ] текущие 30 чисел эталонов зафиксированы в отчёте;
- [ ] **pre-mGluR regression прошёл** (текущий код актуален);
- [ ] изучены минимум 4 PDF из `documents/`;
- [ ] для каждого источника указаны найденные численные оценки или
      явно указано «оценок не найдено»;
- [ ] сводная таблица диапазонов τ_rise / τ_decay построена;
- [ ] рекомендация по конкретным значениям дана с обоснованием;
- [ ] в репозитории нет никаких изменений (`git status` чист).

Часть B считается принятой, когда:

- [ ] `astrocytes/astrocyte.py` содержит `x_rise` buffer,
      `_update_mgluR()` метод, развилку в `forward()` через `use_mgluR`;
- [ ] `tests/test_astrocyte.py` содержит минимум 3 теста на mGluR
      (форма кривой, fallback на Heaviside, reset);
- [ ] все тесты в `tests/test_astrocyte.py` проходят;
- [ ] `configs/baseline.yaml` содержит секцию `mgluR:` с
      `use_mgluR: true`;
- [ ] `configs/default_config2.yaml` содержит секцию `mgluR:` с
      `use_mgluR: false`;
- [ ] `baseline_metrics_premgluR.json` сохранён в индексе git;
- [ ] `baseline_metrics.json` пересчитан с mGluR-кинетикой;
- [ ] эталоны `_SMOKE_EXPECTED_*` обновлены **или** явно зафиксировано,
      что они не сдвинулись;
- [ ] `pytest tests/test_smoke.py -m smoke` проходит;
- [ ] `pytest tests/test_smoke.py -m regression` проходит с новым baseline;
- [ ] `pytest tests/` показывает 0 failures (skipped допустимы);
- [ ] `scripts/etap_5_mgluR_analysis.py` создан и успешно запущен;
- [ ] минимум 3 графика лежат в `results/etap_5_mgluR/`;
- [ ] `.gitignore` обновлён с исключением для `results/etap_5_mgluR/*.png`;
- [ ] 5 атомарных коммитов созданы (B1–B5);
- [ ] `REPORT_etap_5.md` лежит в индексе git, на русском, по структуре;
- [ ] push не сделан.

---

## Если что-то пошло не так

Любая из ситуаций ниже — **повод остановиться и сообщить пользователю**:

- pre-mGluR regression падает в части A — текущее состояние не
  актуально, что-то произошло между Этапом 1.5 и сейчас;
- литература даёт радикально другие диапазоны (например, τ_decay =
  100 мс или 50 секунд) — нужно решение пользователя;
- mGluR-тесты не проходят (форма кривой не соответствует ожидаемой) —
  ошибка в реализации уравнений или параметрах;
- regression на новом baseline даёт «безумные» значения (например,
  `e_rate_hz = 0` или `ca_max = inf`) — численная нестабильность,
  разбираться;
- эталоны smoke сдвинулись на >50% (т. е. поведение на 100 мс
  принципиально изменилось) — это неожиданно, mGluR должен быть
  медленным; разбираться;
- phase portrait не показывает гистерезиса (траектория идёт по
  диагонали `a_astro = (Ca²⁺ > thr)`) — mGluR не работает или
  параметры не дают ожидаемого поведения; разбираться;
- скрипт `scripts/etap_5_mgluR_analysis.py` падает на этапе
  `net.set_phase()` или `monitor.save_snapshot()` — проблема
  интеграции мониторинга, разбираться;
- больше 8 рабочих часов потрачено на часть B без regression —
  возможен скрытый блок, обсудить;
- внутренние конфликты в задании.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения.
Все изменения требований идут через пользователя в чат.*
