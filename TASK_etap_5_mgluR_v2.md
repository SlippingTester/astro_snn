# TASK: Этап 5 — Реализация mGluR-кинетики (v2, часть B)

**Стадия плана:** Этап 5, часть B (см. `План_внедрения_изменений-ACM-SNN (1).md`).
**Версия:** v2 — переписано после выполнения части A и анализа `REPORT_etap_5_recon.md`.
**Длительность:** ~3.5–4.5 часа активной работы + ~50 минут regression-прогон.
**Ветка:** `gpu-migration` (продолжение работы после Этапа 1.5).
**Контекст:** см. `CLAUDE.md`, `Гипотеза_ВКР_Кудрин.md`, `experiments_full.md`,
`REPORT_etap_0.md`, `REPORT_etap_1.md`, `REPORT_etap_2.md`,
`REPORT_etap_1_5.md`, `REPORT_etap_5_recon.md`.

---

## Что изменилось в v2 относительно исходного задания

После части A установлены факты, потребовавшие правок (5 пунктов):

1. **`AstrocyteLayer.__init__` принимает kwargs, не словарь конфига.** Новые параметры (`use_mgluR`, `tau_rise_ms`, `tau_decay_ms`) добавляются как kwargs с дефолтами; распаковка из YAML — на стороне `network/acm_snn.py` рядом с существующими `astro_cfg.get(...)`.

2. **Метод сброса называется `reset_state`, не `reset`.** В отличие от `ACMSNNNetwork.reset()`. В B1.4 имя исправлено.

3. **`a_astro` пишется через rebind (L177/L179) в существующих ветках.** Это уже так, не наше нарушение Этапа 2. Для **новой mGluR-ветки** используем `.copy_()` (улучшение). Существующие ветки Heaviside/sigmoid **не трогаем** (запрет «попутных» оптимизаций).

4. **Параметры τ_rise=500 мс, τ_decay=2000 мс обоснованы научной разведкой.** В TASK v2 включён обзор с прямыми цитатами из 5 источников (Murphy-Royal 2023, Gordleeva 2025, Nazari 2020, Shen 2024, Заметка 4 НИР). См. секцию «Научное обоснование параметров» ниже.

5. **Pre-mGluR regression PASS подтверждён** (1900.99 с, все 18 метрик `1e-6`). Текущее состояние ветки актуально, блокеров нет.

---

## Зачем этот этап

После Этапов 0–2 + 1.5 — стабильная инфраструктура. Этап 5 — **первый исследовательский этап**: меняет физику модели заменой мгновенной Heaviside-активации астроцита на двухтаймскейльную кинетику mGluR-каскада. Это требование пункта 4.7 подписанного задания ВКР.

**Биологическая мотивация.** Сейчас `a_astro = (ca > Ca_thr).float()` — мгновенный Heaviside. В реальной биологии путь Ca²⁺ → активация синапса идёт через:

1. высвобождение глиотрансмиттеров (глутамат, D-серин, ATP) при превышении порога Ca²⁺;
2. диффузия в перисинаптическое пространство;
3. связывание с метаботропными рецепторами (mGluR) на пре-/постсинаптической мембране;
4. внутриклеточный каскад через G-белки и вторичные мессенджеры;
5. модуляция эффективной проводимости синапса.

Каскад имеет **собственные временные константы** на 1–2 порядка медленнее самого Ca²⁺-сигнала.

**Функциональное следствие.** mGluR-активация **отстаёт** от Ca²⁺ и сглаживает его. После прекращения стимуляции модуляция продолжается ещё ~1–3 секунды — это формирует «биологическое окно памяти», в течение которого сеть продолжает реагировать на недавнюю стимуляцию. Первое количественное приближение к проверке центральной гипотезы ВКР об удержании контекста через астроцитарную модуляцию.

**Принципиальное отличие от предыдущих этапов.** Численное поведение сети **изменится**. `baseline_metrics.json` пересчитывается. Старый baseline сохраняется как `baseline_metrics_premgluR.json` — исторический референс для текста ВКР.

---

## Научное обоснование параметров mGluR

Часть A установила, что в литературе **прямых единых значений `τ_rise` и `τ_decay` для mGluR-каскада не зафиксировано** — разные модели используют разные приближения этого процесса. Однако совокупность источников даёт ясный диапазон, в который попадают рекомендованные значения 500/2000 мс.

| Источник | Цитата | Что даёт |
|----------|--------|----------|
| **Murphy-Royal 2023** (Nat. Neurosci., DOI 10.1038/s41593-023-01448-8) | «~90% of astrocyte Ca²⁺ events are an **order of magnitude slower** than neuron Ca²⁺ events» (раздел "Are astrocytes slow?") | Нижняя граница астроцитарной шкалы: ~10× медленнее нейронов (~20-50 мс) → ~200-500 мс |
| **Murphy-Royal 2023** | «signals that fluctuate over the course of **seconds to hours**» | Верхняя граница: единицы секунд для рабочих процессов |
| **Murphy-Royal 2023** | «small, **sub-second proto-events** reflecting Ca²⁺ release» | Подтверждение порядка сотен мс для базовых событий |
| **Gordleeva 2025** (SNAN, IEEE TNNLS, DOI 10.1109/TNNLS.2023.3329525) | «millisecond scale of firing neurons and the **second scale** of gliotransmitter release» (стр. 884) | Прямое противопоставление шкал; гл иотрансмиттер-релиз — секунды |
| **Gordleeva 2025** | «timescale of model... is **seconds**» при описании Ca²⁺-динамики (стр. 884) | Подтверждение секундной шкалы для Ca²⁺ |
| **Shen 2024** (AstroSNN, arXiv:2312.07625) | «τ_a is set to values exponentially distributed **between 32 and 512**» (раздел Methods, стр. 12) | Логарифмический диапазон астроцитарных констант, при типичном dt=1-4 мс это 32-2048 мс — наши 500/2000 в этом диапазоне |
| **Shen 2024** | «time constants for astrocytes... reflecting their varying capacities for **temporal integration**» | Обоснование разных временных шкал; rise (быстрый край) и decay (медленный край) — естественное следствие |
| **Заметка 4 в `experiments_full.md`** (внутренний документ Кудрина) | «Кинетика mGluR (двойная экспонента **τ_rise~500 мс, τ_decay~2000 мс**) → частотная чувствительность Ca²⁺ → контрастность между доменами → усиление эффекта gap junctions» | Прямое инженерное обоснование выбранных значений в проекте |

**Сводное обоснование.**

`τ_rise = 500 мс` соответствует «быстрому краю» астроцитарной шкалы по Murphy-Royal (на порядок медленнее нейронов — нейроны ~20-50 мс, астроциты ~200-500 мс). Это согласуется с диапазоном sub-second proto-events. Попадает в нижнюю четверть диапазона Shen `τ_a ∈ [32, 512]` шагов при dt ≈ 1 мс.

`τ_decay = 2000 мс` находится в середине классической Ca²⁺-шкалы 1-5 секунд по Murphy-Royal и Gordleeva, согласуется с прямым утверждением Gordleeva о «second scale of gliotransmitter release».

Соотношение `τ_decay / τ_rise = 4` даёт аналитический пик двойной экспоненты:

```
t_peak = τ_r × τ_d / (τ_d - τ_r) × ln(τ_d / τ_r) = 500 × 2000 / 1500 × ln(4) ≈ 924 мс
```

Это среднее время mGluR-отклика, обеспечивающее частотную чувствительность Ca²⁺ — мотивация Заметки 4 НИР.

**В тексте ВКР глава 3** будет ссылаться на эти источники с указанием страниц/разделов. Формат списка литературы по ГОСТ Р 7.0.5-2008 — оформляется при сборке окончательного списка литературы.

---

## Жёсткие границы скоупа

**Что меняется:**
- `astrocytes/astrocyte.py` — добавление mGluR-кинетики и kwargs;
- `network/acm_snn.py` — распаковка mGluR-параметров из YAML;
- `configs/baseline.yaml` — секция `mgluR:` + `use_mgluR: true`;
- `configs/default_config2.yaml` — секция `mgluR:` + `use_mgluR: false`;
- `tests/test_smoke.py` — обновление эталонов (если сдвинулись);
- `baseline_metrics.json` — пересчёт;
- `tests/test_astrocyte.py` — добавление тестов на mGluR;
- появление `baseline_metrics_premgluR.json` (исторический референс);
- появление графиков в `results/etap_5_mgluR/` (через мониторинг);
- появление `REPORT_etap_5.md`.

**Что НЕ меняется:**
- LIF, синапсы, STDP — никаких правок;
- структура `step()` и `run()` — никаких архитектурных изменений;
- существующие ветки `a_astro` (Heaviside/sigmoid) — rebind остаётся как есть;
- инфраструктура мониторинга — используется как есть;
- стенды НИР `experiments/*.py` — не трогать.

---

## Шаг B1 — Реализация mGluR в `AstrocyteLayer`

### B1.1 — Добавление kwargs в `__init__`

В `astrocytes/astrocyte.py` в сигнатуру `__init__` добавить три новых kwargs (после существующих `dynamic_gap`, `g_max`, `k_half`, `overlap_sigma`):

```python
def __init__(
    self,
    n_excitatory=256,
    domain_size=4,
    tau_ca=3000.0,
    ca_base=0.05,
    ca_threshold=0.3,
    alpha=0.1,
    gamma=2.0,
    g_gap=0.05,
    use_sigmoid=False,
    sigmoid_slope=10.0,
    dt=0.1,
    dynamic_gap=False,
    g_max=0.05,
    k_half=0.1,
    overlap_sigma=0.0,
    # --- Этап 5: mGluR-кинетика ---
    use_mgluR: bool = False,
    tau_rise_ms: float = 500.0,
    tau_decay_ms: float = 2000.0,
):
    super().__init__()
    # ... существующая логика ...

    # --- Этап 5: mGluR-кинетика ---
    self.use_mgluR = use_mgluR
    if use_mgluR:
        self.tau_rise_ms = tau_rise_ms
        self.tau_decay_ms = tau_decay_ms
        self.register_buffer(
            'x_rise',
            torch.zeros(self.n_astrocytes),
        )
```

Дефолт `use_mgluR=False` сохраняет полную обратную совместимость со всеми существующими тестами и стендами НИР, которые инстанциируют `AstrocyteLayer` без mGluR-параметров.

### B1.2 — Распаковка в `network/acm_snn.py`

Найти блок инициализации `self.astrocytes = AstrocyteLayer(...)` (~L167). После существующих `astro_cfg.get(...)` добавить:

```python
mgluR_cfg = cfg.get('mgluR', {})
self.astrocytes = AstrocyteLayer(
    # ... существующие параметры ...
    use_mgluR=mgluR_cfg.get('use_mgluR', False),
    tau_rise_ms=mgluR_cfg.get('tau_rise_ms', 500.0),
    tau_decay_ms=mgluR_cfg.get('tau_decay_ms', 2000.0),
)
```

Если секции `mgluR` в YAML нет — используются дефолты `(False, 500, 2000)`, что эквивалентно «mGluR выключен». Это fail-safe аналогично `monitoring`-секции из Этапа 1.5.

### B1.3 — Метод `_update_mgluR`

В `astrocytes/astrocyte.py` добавить новый метод (после существующих, перед `forward`):

```python
def _update_mgluR(self) -> torch.Tensor:
    """Обновить mGluR-кинетику (двойная экспонента).

    Источник возбуждения — бинарный сигнал «Ca²⁺ перешёл порог»,
    тот же что в Heaviside-варианте. Отличие — в кинетике отклика:
    мгновенная функция заменена на двойную экспоненту с константами
    τ_rise (быстрая фаза подъёма) и τ_decay (медленный спад).

    Уравнения (явный Эйлер):
        x_rise(t+dt) = x_rise(t) * (1 - dt/τ_rise) + source(t) * dt
        a_astro(t+dt) = a_astro(t) * (1 - dt/τ_decay)
                      + (x_rise(t+dt) / τ_rise) * dt

    Численная устойчивость явного Эйлера: dt/τ_rise = 0.1/500 = 2e-4,
    dt/τ_decay = 0.1/2000 = 5e-5 — запас 4 порядка, проблем не будет.

    Returns:
        a_astro_new: тензор формы (n_astrocytes,) — обновлённая активация.
    """
    # Источник — бинарный сигнал, как в Heaviside
    source = (self.ca >= self.ca_threshold).float()

    # x_rise: rise-кинетика, in-place
    self.x_rise.mul_(1.0 - self.dt / self.tau_rise_ms).add_(source * self.dt)

    # a_astro: decay-кинетика, питается от x_rise
    a_new = (
        self.a_astro * (1.0 - self.dt / self.tau_decay_ms)
        + (self.x_rise / self.tau_rise_ms) * self.dt
    )

    return a_new
```

**Замечание про in-place vs rebind.** В этом методе `x_rise` обновляется in-place (`.mul_()`, `.add_()`), `a_astro` пока вычисляется через rebind (возвращается новый тензор `a_new`). Это согласуется со стилем существующего кода Heaviside/sigmoid веток.

### B1.4 — Развилка в `forward()`

В существующем методе `forward` найти блок L176-179, где вычисляется `a_astro`:

```python
# БЫЛО:
if self.use_sigmoid:
    self.a_astro = torch.sigmoid(self.sigmoid_slope * (self.ca - self.ca_threshold))
else:
    self.a_astro = (self.ca >= self.ca_threshold).float()

# СТАЛО:
if self.use_mgluR:
    # Этап 5: двухтаймскейльная кинетика mGluR-каскада
    a_new = self._update_mgluR()
    self.a_astro.copy_(a_new)  # in-place в зарегистрированный buffer
elif self.use_sigmoid:
    self.a_astro = torch.sigmoid(self.sigmoid_slope * (self.ca - self.ca_threshold))
else:
    self.a_astro = (self.ca >= self.ca_threshold).float()
```

Порядок ветвей: mGluR > sigmoid > Heaviside. Если `use_mgluR=True`, остальные опции игнорируются — это явно прописано в комментарии.

**Только** mGluR-ветка использует `.copy_()` (улучшение по принципу Этапа 2). Существующие ветки sigmoid/Heaviside остаются с rebind — не трогаем.

### B1.5 — Обновление `reset_state()`

В `astrocytes/astrocyte.py:135` метод называется `reset_state` (не `reset`).

```python
def reset_state(self) -> None:
    """Сбросить состояние всех буферов в исходное значение."""
    self.ca.fill_(self.ca_base)
    self.a_astro.zero_()
    if self.use_mgluR:
        self.x_rise.zero_()
```

### B1.6 — Тесты на mGluR-кинетику

В `tests/test_astrocyte.py` добавить три теста по паттерну из Этапа 1 (проверка формы кривой, как для AMPA/GABA).

Сначала добавить вспомогательную функцию (если её ещё нет):

```python
def _make_isolated_astrocyte(use_mgluR=False, tau_rise_ms=500.0,
                              tau_decay_ms=2000.0, **overrides):
    """Создать изолированный AstrocyteLayer с одним астроцитом для тестов."""
    defaults = {
        'n_excitatory': 16,
        'domain_size': 4,
        'tau_ca': 3000.0,
        'ca_base': 0.05,
        'ca_threshold': 0.3,
        'alpha': 0.1,
        'gamma': 2.0,
        'g_gap': 0.0,            # выключаем gap junctions для изоляции
        'use_sigmoid': False,
        'dt': 0.1,
        'use_mgluR': use_mgluR,
        'tau_rise_ms': tau_rise_ms,
        'tau_decay_ms': tau_decay_ms,
    }
    defaults.update(overrides)
    return AstrocyteLayer(**defaults)
```

Тесты:

```python
def test_mgluR_kinetics_shape():
    """mGluR: импульс Ca²⁺ → a_astro нарастает, достигает пика во временном
    окне 800-1100 мс, затухает экспоненциально с τ_decay.

    Аналитически: t_peak = τ_r·τ_d/(τ_d - τ_r)·ln(τ_d/τ_r) ≈ 924 мс.
    """
    astro = _make_isolated_astrocyte(use_mgluR=True, tau_rise_ms=500.0,
                                       tau_decay_ms=2000.0)

    # Подаём Ca²⁺ выше порога на 10 мс, потом опускаем ниже
    dt_ms = 0.1
    n_pulse_steps = 100   # 10 мс импульса
    n_observe_steps = 50000  # 5 секунд наблюдения

    a_history = []
    for t in range(n_pulse_steps + n_observe_steps):
        if t < n_pulse_steps:
            astro.ca.fill_(astro.ca_threshold + 0.1)  # выше порога
        else:
            astro.ca.fill_(0.0)

        # Изолированный вызов mGluR без полного forward
        a_new = astro._update_mgluR()
        astro.a_astro.copy_(a_new)
        a_history.append(astro.a_astro[0].item())

    a_history = torch.tensor(a_history)

    # 1. Нарастание после старта
    assert a_history[100] > a_history[0], (
        f"a_astro must grow during pulse: a[0]={a_history[0]}, a[100]={a_history[100]}"
    )

    # 2. Пик во временном окне 8000-11000 шагов (800-1100 мс)
    peak_idx = a_history.argmax().item()
    peak_value = a_history.max().item()
    assert 8000 < peak_idx < 11000, (
        f"Peak time mismatch: expected ~9240 steps for τ_rise=500, τ_decay=2000; "
        f"got peak at step {peak_idx}"
    )
    assert peak_value > 0.0, f"Peak must be positive, got {peak_value}"

    # 3. Экспоненциальное затухание после пика
    # На отрезке t >> t_peak: a_astro ∝ exp(-t / τ_decay)
    # a[20000] / a[40000] ≈ exp(20000·0.1 / 2000) = exp(1) ≈ 2.72
    if a_history[40000].item() > 1e-10:
        ratio = a_history[20000].item() / a_history[40000].item()
        assert 2.0 < ratio < 3.5, (
            f"Decay ratio mismatch: expected ~2.72 (e^1), got {ratio}"
        )


def test_mgluR_disabled_fallback_to_heaviside():
    """При use_mgluR=False поведение совпадает с Heaviside-вариантом."""
    astro = _make_isolated_astrocyte(use_mgluR=False, use_sigmoid=False)
    astro.ca.fill_(astro.ca_threshold + 0.1)

    spikes_zero = torch.zeros(astro.n_excitatory)
    a = astro.forward(spikes_zero)

    # Heaviside даёт ровно 1.0 для ca > threshold
    assert a[0].item() == 1.0, (
        f"Heaviside fallback expected a=1.0, got {a[0].item()}"
    )


def test_mgluR_buffers_reset():
    """После reset_state() x_rise и a_astro обнуляются."""
    astro = _make_isolated_astrocyte(use_mgluR=True)

    # Накапливаем активацию
    astro.ca.fill_(astro.ca_threshold + 0.1)
    for _ in range(1000):
        a_new = astro._update_mgluR()
        astro.a_astro.copy_(a_new)

    assert astro.x_rise.abs().max() > 0, "x_rise must accumulate"
    assert astro.a_astro.abs().max() > 0, "a_astro must accumulate"

    astro.reset_state()

    assert astro.x_rise.abs().max() == 0, "x_rise must be zeroed after reset_state"
    assert astro.a_astro.abs().max() == 0, "a_astro must be zeroed after reset_state"
```

### Прогон тестов B1

```bash
pytest tests/test_astrocyte.py -v --tb=short
```

Все тесты проходят, включая существующие (которые работают с `use_mgluR=False`).

### Коммит B1

```
etap-5: implement mGluR double-exponential kinetics in AstrocyteLayer
```

В теле коммита (на английском):
- `astrocytes/astrocyte.py`: add `x_rise` buffer, `_update_mgluR()` method,
  `use_mgluR` flag with kwargs `tau_rise_ms`, `tau_decay_ms`. Branch in
  `forward()` selects mGluR / sigmoid / Heaviside path.
- `network/acm_snn.py`: unpack `mgluR` config section into AstrocyteLayer kwargs.
- `tests/test_astrocyte.py`: add 3 tests for mGluR kinetics shape (peak at
  ~924 ms, exponential decay with τ_decay), Heaviside fallback when disabled,
  buffer reset.
- Numerically equivalent to existing Heaviside path when `use_mgluR=False`
  (regression-safe). Parameter values 500/2000 ms justified by literature
  review (see TASK §"Научное обоснование параметров").

---

## Шаг B2 — Включение mGluR в конфиги

### B2.1 — `configs/baseline.yaml`

Добавить новую секцию верхнего уровня (после секции `astrocytes:`):

```yaml
# Этап 5 — кинетика mGluR-каскада. Заменяет мгновенную Heaviside-активацию
# астроцита на биологически правдоподобную двойную экспоненту:
#   x_rise(t+dt) = x_rise(t)·(1-dt/τ_rise) + source·dt
#   a_astro(t+dt) = a_astro(t)·(1-dt/τ_decay) + (x_rise/τ_rise)·dt
# Параметры τ_rise=500 мс, τ_decay=2000 мс обоснованы литературным обзором
# (Murphy-Royal 2023, Gordleeva 2025, Shen 2024) и Заметкой 4 НИР.
# Аналитический пик двойной экспоненты — ~924 мс.
mgluR:
  use_mgluR: true
  tau_rise_ms: 500.0
  tau_decay_ms: 2000.0
```

### B2.2 — `configs/default_config2.yaml`

Добавить ту же секцию, но с `use_mgluR: false` для совместимости со стендами НИР:

```yaml
# Этап 5 — кинетика mGluR-каскада. По умолчанию выключено в default-конфиге
# для обратной совместимости со стендами НИР (experiments/param_sweep*.py
# и др.), которые читают этот конфиг. Включается явно в baseline.yaml для
# canonical-эксперимента.
mgluR:
  use_mgluR: false
  tau_rise_ms: 500.0
  tau_decay_ms: 2000.0
```

### B2.3 — Sanity-проверка обоих конфигов

```bash
python -c "
from utils.config import load_config
from network.acm_snn import ACMSNNNetwork

c1 = load_config('configs/baseline.yaml')
c2 = load_config('configs/default_config2.yaml')

print(f'baseline.yaml mgluR: {c1.get(\"mgluR\")}')
print(f'default_config2.yaml mgluR: {c2.get(\"mgluR\")}')

import torch
torch.manual_seed(42)
net1 = ACMSNNNetwork(c1)  # use_mgluR=true, должен иметь x_rise buffer
torch.manual_seed(42)
net2 = ACMSNNNetwork(c2)  # use_mgluR=false, x_rise может не быть

assert net1.astrocytes.use_mgluR == True
assert hasattr(net1.astrocytes, 'x_rise')
assert net2.astrocytes.use_mgluR == False
print('Both configs valid, both networks instantiated successfully.')
"
```

### Коммит B2

```
etap-5: enable mGluR by default in baseline config
```

В теле коммита:
- `configs/baseline.yaml`: add `mgluR:` section with `use_mgluR: true`,
  `τ_rise = 500 ms`, `τ_decay = 2000 ms`.
- `configs/default_config2.yaml`: add `mgluR:` section with
  `use_mgluR: false` for НИР-stand backward compatibility.
- Parameter values justified by literature: Murphy-Royal 2023
  (Nat. Neurosci.), Gordleeva 2025 (IEEE TNNLS), Shen 2024 (arXiv).

---

## Шаг B3 — Пересчёт baseline (критичный gating-шаг)

### B3.1 — Сохранить старый baseline как исторический

```bash
cp baseline_metrics.json baseline_metrics_premgluR.json
```

Этот файл войдёт в коммит B3 как исторический референс. **Не удалять**.

### B3.2 — Прогон canonical experiment с новым baseline

```bash
python experiments/acm_vs_snn.py
```

(Или той командой, что определена в репозитории; точная — из `experiments/acm_vs_snn.py:__main__`.)

Это перезапишет `baseline_metrics.json` новыми числами. Время — порядка 25-50 минут.

### B3.3 — Прогон smoke и проверка эталонов

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

**Ожидание.** При τ_rise = 500 мс mGluR за 100 мс симуляции едва набирает ~5% от плато. Поэтому smoke-эталоны **скорее всего не сдвинутся**. Это нормально — mGluR медленный, на коротких прогонах он почти не виден.

**Если smoke прошёл** — эталоны не двигаем, идём дальше.

**Если smoke упал**:
1. Запустить тест с временным `print(...)` (или `pytest -s`) для получения фактических значений `v[0][:10]`, `total_spikes`, `w_eff_mean`.
2. Скопировать новые значения в константы `_SMOKE_EXPECTED_*` в `tests/test_smoke.py`.
3. Удалить временные принты.
4. Прогнать smoke ещё раз — должен пройти.
5. В отчёте записать **точные старые и новые значения** эталонов и величину сдвига.

### B3.4 — Прогон regression и подтверждение

```bash
pytest tests/test_smoke.py -m regression -v --tb=short
```

Должен пройти **с новым** `baseline_metrics.json`. Время — 25-50 мин.

### B3.5 — Сравнительная таблица «до vs после»

В `REPORT_etap_5.md` (шаг B5) записать сравнение всех 18 метрик:

| Метрика | Pre (Heaviside) | Post (mGluR) | Δ (абс.) | Δ (%) |
|---------|-----------------|--------------|----------|-------|
| acm_snn.e_rate_hz | 22.146 | ... | ... | ... |
| acm_snn.i_rate_hz | 29.963 | ... | ... | ... |
| acm_snn.ca_max | 0.5737 | ... | ... | ... |
| acm_snn.ca_mean_steady | 0.5650 | ... | ... | ... |
| acm_snn.w_eff_min | 0.5001 | ... | ... | ... |
| acm_snn.w_eff_max | 1.5007 | ... | ... | ... |
| acm_snn.w_eff_amplitude | 1.0006 | ... | ... | ... |
| acm_snn.w_base_mean | 0.5004 | ... | ... | ... |
| acm_snn.w_base_std | 0.1014 | ... | ... | ... |
| snn_baseline.* (9 строк) | ... | ... | ... | ... |

Это сравнение войдёт в текст ВКР как количественная характеристика влияния mGluR.

### Коммит B3

```
etap-5: update baseline metrics for mGluR kinetics
```

В теле коммита:
- Save pre-mGluR baseline as `baseline_metrics_premgluR.json` (historical reference).
- Recompute `baseline_metrics.json` with mGluR enabled (use_mgluR=true).
- Update `_SMOKE_EXPECTED_*` constants in `tests/test_smoke.py` if shifted
  (otherwise note in commit body that they remained stable, which confirms
  that mGluR effect at 100 ms simulation is < 1e-4).
- Regression passes against new baseline; numerical change attributable
  entirely to mGluR kinetics.

---

## Шаг B4 — Содержательный анализ через мониторинг

### B4.1 — Скрипт анализа

Создать файл `scripts/etap_5_mgluR_analysis.py`:

```python
"""Прогон canonical experiment с mGluR + monitoring enabled.

Сохраняет HDF5-snapshot и набор графиков в results/etap_5_mgluR/ для
анализа поведения mGluR-кинетики: фазовый портрет (Ca²⁺, a_astro)
ожидаемо показывает гистерезис; PSTH вокруг onset фазы — задержку отклика.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import matplotlib
matplotlib.use("Agg", force=True)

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

# Здесь — полный canonical-сценарий (A → B → A → silence × 10 секунд)
# Точная реализация — взять из experiments/acm_vs_snn.py, импортировав
# helper-функции или скопировав минимум для прогона с set_phase().
# Псевдокод:
#   net.set_phase("pattern_A"); net.run(input_A_phase, learn=True)
#   net.set_phase("pattern_B"); net.run(input_B_phase, learn=True)
#   net.set_phase("pattern_A"); net.run(input_A_repeat, learn=True)
#   net.set_phase("silence");   net.run(silence_phase, learn=True)
# Конкретные имена и сигнатуры — из acm_vs_snn.py.

net.monitor.save_snapshot()

# Графики
domain_map = net.astrocytes.domain_map  # из AstrocyteLayer
fig1 = plot_reordered_raster(str(OUT_DIR / "snapshot.h5"), domain_map)
fig1.savefig(OUT_DIR / "raster.png", dpi=150)

fig2 = plot_phase_portrait(str(OUT_DIR / "snapshot.h5"),
                            x_var="ca", y_var="a_astro")
fig2.savefig(OUT_DIR / "phase_portrait_ca_aastro.png", dpi=150)

fig3 = plot_phase_portrait(str(OUT_DIR / "snapshot.h5"),
                            x_var="ca", y_var="weff_mean")
fig3.savefig(OUT_DIR / "phase_portrait_ca_weff.png", dpi=150)

fig4 = plot_psth(str(OUT_DIR / "snapshot.h5"),
                  event_name="phase_start:pattern_A",
                  window_pre_ms=2000, window_post_ms=8000, bin_size_ms=100)
fig4.savefig(OUT_DIR / "psth_pattern_A_onset.png", dpi=150)

print(f"Analysis artefacts saved to {OUT_DIR}")
```

**Замечание про точную команду запуска canonical.** API `net.run()` и структура входов — взять из `experiments/acm_vs_snn.py`, не выдумывать свою.

### B4.2 — Запуск скрипта

```bash
python scripts/etap_5_mgluR_analysis.py
```

Время — порядка 25–50 минут (полный 40-секундный canonical с включённым мониторингом).

### B4.3 — Содержательная интерпретация графиков

В отчёте `REPORT_etap_5.md` для каждого графика записать ожидание и факт:

- **`phase_portrait_ca_aastro.png`** — ожидание: при mGluR траектория в плоскости (Ca²⁺, a_astro) **не диагональ**, а **гистерезисная петля**: a_astro отстаёт при росте Ca²⁺ и продолжается при падении. Это качественный наблюдаемый признак того, что mGluR работает.
- **`psth_pattern_A_onset.png`** — ожидание: w_eff растёт **с задержкой** ~500-1000 мс после onset фазы A (это τ_rise mGluR), не мгновенно как в pre-mGluR. Сравнить с тем, как было раньше (мгновенный отклик).
- **`raster.png`** — ожидание: общая картина спайков сохраняется, но возможны изменения плотности по доменам.

Если ожидания не подтвердились — записать факт как есть и обсудить, что это значит. Это и есть исследовательская часть.

### B4.4 — `.gitignore` exception для PNG

В `.gitignore` добавить exception для папки `etap_5_mgluR`:

```gitignore
# (существующий блок)
results/

# Этап 5 — графики анализа mGluR для главы 3 ВКР
!results/etap_5_mgluR/
results/etap_5_mgluR/*.h5
```

Логика: PNG'и нужны для текста ВКР и должны быть в индексе git; HDF5-снапшоты можно перегенерировать через скрипт.

### Коммит B4

```
etap-5: add mGluR analysis script and produced figures
```

В теле коммита:
- `scripts/etap_5_mgluR_analysis.py`: canonical run with monitoring enabled,
  saves HDF5 snapshot and 4 figures to `results/etap_5_mgluR/`.
- `results/etap_5_mgluR/*.png`: figures (raster, phase portraits, PSTH).
- `.gitignore`: exception for `results/etap_5_mgluR/*.png`, while excluding HDF5.

---

## Шаг B5 — Отчёт `REPORT_etap_5.md`

Структура (на русском):

```markdown
# Отчёт по выполнению Этапа 5

## Что сделано
<пункты с галочками по B1-B4>

## Реализация mGluR
- Уравнения двойной экспоненты
- Параметры: τ_rise=500 мс, τ_decay=2000 мс, обоснование — см. TASK v2 §"Научное обоснование параметров"
- Файлы: astrocytes/astrocyte.py, network/acm_snn.py, tests/test_astrocyte.py

## Сравнение pre-mGluR vs post-mGluR

### Smoke-эталоны
| Метрика | Pre | Post | Δ |
|---------|-----|------|---|
| _SMOKE_EXPECTED_V_FIRST_10[0] | -64.998... | ... | ... |
| _SMOKE_EXPECTED_TOTAL_SPIKES_E | 8 | ... | ... |
| _SMOKE_EXPECTED_W_EFF_MEAN | 0.5001... | ... | ... |

### Regression-метрики (canonical 40 sec) — все 18 чисел

(полная таблица из B3.5)

### Физическая интерпретация различий
<3-5 абзацев>

## Содержательный анализ через мониторинг

### Phase portrait (Ca²⁺, a_astro)
![](results/etap_5_mgluR/phase_portrait_ca_aastro.png)
<интерпретация: гистерезис?>

### PSTH вокруг pattern_A onset
![](results/etap_5_mgluR/psth_pattern_A_onset.png)
<интерпретация: задержка отклика?>

### Reordered raster
![](results/etap_5_mgluR/raster.png)
<интерпретация: изменения активности доменов?>

## Связь с гипотезой ВКР
<один абзац: подтверждает ли наблюдаемое поведение часть гипотезы про
удержание контекста? Какую именно?>

## Найденные дефекты (TODO)

## Что НЕ сделано и почему
- TODO про in-place mGluR a_astro: оставлено как rebind для согласования
  стиля с существующими ветками; in-place — Этап 4 (профилирование).
- Параметрические исследования зависимости от τ_rise / τ_decay —
  отложены до Волны 2 мониторинга.

## Готовность к Этапу 6 (dynamic gap junctions)
<да / нет / условно>
```

### Коммит B5

```
docs: add etap-5 completion report
```

---

## Что НЕ делать в части B

Категорически:

- не трогать LIF, синапсы, STDP;
- не менять структуру `step()` или `run()`;
- не трогать существующие ветки `a_astro` (Heaviside/sigmoid) — их rebind остаётся как есть;
- не вводить батчирование (Этап 7);
- не оптимизировать через GPU (CUDA нет);
- не делать `git push`;
- не сливать в `main`;
- не добавлять зависимости вне списка из `CLAUDE.md`;
- не переписывать `experiments/*.py` — они работают с `default_config2.yaml` где `use_mgluR=false`;
- не делать «попутных» оптимизаций — если что-то заметили, пометить `# TODO(claude-code)` и упомянуть в отчёте.

Допустимые правки:

- `astrocytes/astrocyte.py` (mGluR-кинетика);
- `network/acm_snn.py` (распаковка mGluR-секции YAML);
- `tests/test_astrocyte.py` (тесты);
- `configs/baseline.yaml`, `configs/default_config2.yaml` (секция `mgluR:`);
- `tests/test_smoke.py` (обновление эталонов **только если сдвинулись**);
- перезапись `baseline_metrics.json`, добавление `baseline_metrics_premgluR.json`;
- создание `scripts/etap_5_mgluR_analysis.py`;
- добавление `results/etap_5_mgluR/*.png` через `.gitignore` exception;
- создание `REPORT_etap_5.md`.

---

## Критерии приёмки части B

- [ ] `astrocytes/astrocyte.py` содержит `x_rise` buffer, `_update_mgluR()` метод,
      три новых kwargs (`use_mgluR`, `tau_rise_ms`, `tau_decay_ms`),
      развилку в `forward()`;
- [ ] `network/acm_snn.py` распаковывает секцию `mgluR` из YAML в kwargs;
- [ ] `tests/test_astrocyte.py` содержит минимум 3 теста на mGluR
      (форма кривой с пиком ~924 мс, fallback на Heaviside, `reset_state`);
- [ ] все тесты в `tests/test_astrocyte.py` проходят;
- [ ] `configs/baseline.yaml` содержит секцию `mgluR:` с `use_mgluR: true`;
- [ ] `configs/default_config2.yaml` содержит секцию `mgluR:` с `use_mgluR: false`;
- [ ] `baseline_metrics_premgluR.json` сохранён в индексе git;
- [ ] `baseline_metrics.json` пересчитан с mGluR;
- [ ] эталоны `_SMOKE_EXPECTED_*` обновлены **или** явно зафиксировано в отчёте,
      что они не сдвинулись (с цифровым подтверждением);
- [ ] `pytest tests/test_smoke.py -m smoke` проходит;
- [ ] `pytest tests/test_smoke.py -m regression` проходит с новым baseline;
- [ ] `pytest tests/` показывает 0 failures (skipped допустимы);
- [ ] `scripts/etap_5_mgluR_analysis.py` создан и успешно запущен;
- [ ] минимум 3 PNG-графика лежат в `results/etap_5_mgluR/`;
- [ ] `.gitignore` обновлён с исключением `!results/etap_5_mgluR/`;
- [ ] 5 атомарных коммитов созданы (B1-B5);
- [ ] `REPORT_etap_5.md` лежит в индексе git, на русском, по структуре,
      с заполненной сравнительной таблицей 18 метрик;
- [ ] push не сделан.

---

## Если что-то пошло не так

Любая из ситуаций ниже — **повод остановиться и сообщить пользователю**:

- mGluR-тесты не проходят (форма кривой не соответствует ожидаемой) —
  ошибка в реализации уравнений или в параметрах;
- regression на новом baseline даёт «безумные» значения (например,
  `e_rate_hz = 0` или `ca_max = inf` или `nan`) — численная нестабильность,
  разбираться;
- эталоны smoke сдвинулись на >50% (т. е. поведение на 100 мс
  принципиально изменилось) — это неожиданно, mGluR должен быть
  медленным; разбираться;
- phase portrait не показывает гистерезиса — mGluR не работает или
  параметры не дают ожидаемого поведения;
- скрипт `scripts/etap_5_mgluR_analysis.py` падает на этапе
  `net.set_phase()` или `monitor.save_snapshot()` — проблема интеграции
  мониторинга, разбираться;
- `network/acm_snn.py` не распаковывает секцию `mgluR` из конфига
  (например, ключи попадают в неправильный namespace) — разбираться;
- больше 8 рабочих часов потрачено на часть B без regression-прогона —
  возможен скрытый блок, обсудить;
- внутренние конфликты в задании.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения.
Все изменения требований идут через пользователя в чат.*
