# TASK Этапа 7 (часть B) — Исполнение батчирования

**Студент:** Кудрин Ф. Г., группа 5130901/20103.
**Ветка:** `gpu-migration`.
**Зависит от:** Этап 7 часть A (REPORT_etap_7_recon.md), все предыдущие этапы.
**Окружение:** локально, CPU. GPU smoke опционально.

---

## Решения по 8 открытым вопросам разведки (A8)

Все 8 рекомендаций Claude Code из A8 **приняты пользователем**. Зафиксированы для исполнения:

1. **Стратегия B=1: бит-в-бит** — `baseline_metrics.json` не сдвигается. Микро-эксперимент A4.1 подтвердил эквивалентность.
2. **Гибрид shared/per-batch:** `w_base`, `mask` — shared `(n_pre, n_post)`; `w_eff` E→E синапса — per-batch `(B, n_pre, n_post)`; `w_eff` остальных синапсов — shared.
3. **STDP агрегация:** `.mean(dim=0)`.
4. **Override-блоки** исправляются **до батчирования** (отдельный коммит **B0** как пререквизит).
5. **NetworkMonitor:** минимальная Опция A — пишет только `batch[0]`.
6. **GPU:** CPU primary; GPU smoke только если есть доступ.
7. **API:** auto-promote `1D → (1, N)` на входе forward, squeeze на выходе при auto-promoted=True.
8. **Бюджет:** **4–6 рабочих дней** (оценка A6 принимается; план «2–4» — оптимистичен).

---

## Скоуп части B

### Что делаем

- **B0:** исправить override-блоки `acm_snn.py:138-162` (пререквизит).
- **B1:** добавить `B`-измерение в LIFNeuronLayer + auto-promote 1D API.
- **B2:** добавить `B`-измерение в SynapseLayer (гибрид: w_base/mask shared, w_eff E→E per-batch).
- **B3:** добавить `B`-измерение в AstrocyteLayer (включая dynamic_gap и mGluR).
- **B4:** добавить `B`-измерение в STDPLearner (einsum + `.mean()` агрегация).
- **B5:** обновить ACMSNNNetwork (включая `_step_counter` без batch).
- **B6:** минимальная адаптация NetworkMonitor (Опция A: пишем `batch[0]`).
- **B7:** новые batch-тесты (8 шт. из A3.3).
- **B8:** адаптация существующих тестов под auto-promote API.
- **B9:** CPU-бенчмарк B=1 vs B=4 vs B=16, отчёт об overhead.
- **B10:** отчёт `REPORT_etap_7.md`.

### Что НЕ делаем

- никаких новых архитектурных фич (только batch-измерение);
- никаких изменений в `baseline.yaml`;
- никаких изменений в `baseline_metrics.json` (бит-в-бит при B=1!);
- никаких изменений в HDF5-схеме snapshot;
- никаких изменений в Welford / RingBuffer API (они получают только `batch[0]`);
- GPU тесты не блокирующие — только если есть доступ;
- никаких изменений в существующих эталонах smoke.

---

## Часть B — исполнение

### B0. Исправление override-блоков (пререквизит)

**Файл:** `network/acm_snn.py:138-162`.

**Атомарный коммит:** `etap-7: fix override blocks to use buffer copy instead of Parameter rebind`.

#### Проблема

Текущий код в трёх условных блоках (для override `input_w_mean`,
`input_inh_w_mean`, `input_conn_prob`):

```python
if "_override_input_w_mean" in cfg:
    self.syn_input_exc.w_base = nn.Parameter(...)  # ← rebind buffer как Parameter
    self.syn_input_exc.w_eff = ...                 # ← обычный тензор, не Buffer
```

При `B=1` это бомба замедленного действия: после `.to(device)` `w_eff` останется на CPU. На batch это будет лавиной багов.

#### Решение

Заменить rebind на in-place `.copy_()` в существующий буфер:

```python
if "_override_input_w_mean" in cfg:
    new_w = torch.full_like(self.syn_input_exc.w_base, cfg["_override_input_w_mean"])
    self.syn_input_exc.w_base.copy_(new_w)
    # w_eff остаётся зарегистрированным буфером, обновится в первом forward
```

Аналогично для других двух блоков. **Численный результат не меняется** — те же значения в тех же буферах, просто без потери `register_buffer`-семантики.

#### Регрессионная защита B0

1. `pytest -m smoke` — должен пройти без правки эталонов (значения не меняются).
2. `pytest tests/` — 76 passed.
3. Прогон canonical 40 с с одним из override-конфигов (например, `_override_input_w_mean=2.0` если он используется в каком-то скрипте) — проверить, что метрики идентичны историческим.

**Gating-критерий B0:** все 76 unit-тестов проходят, smoke бит-в-бит совпадает.

---

### B1. Батчирование LIFNeuronLayer

**Файл:** `neurons/lif.py`.

**Атомарный коммит:** `etap-7: batch dimension in LIFNeuronLayer with 1D auto-promote API`.

#### Изменения

1. В `forward(i_syn)`:
   - первой строкой auto-promote: `was_1d = (i_syn.dim() == 1); if was_1d: i_syn = i_syn.unsqueeze(0)`;
   - перед `return`: `if was_1d: spikes = spikes.squeeze(0)`.

2. Внутри forward — все операции уже broadcast-совместимы, **кроме строк 101–102** (rebind на `self.v = ...`). Переписать на in-place:
   ```python
   self.v.mul_(1.0 - spikes).add_(self.v_reset * spikes)
   self.ref_counter.mul_(1.0 - spikes).add_((self.t_ref / self.dt) * spikes)
   ```

3. `reset_state()`: убедиться, что `self.v.fill_(self.v_rest)` корректно при batch (broadcast по B автоматический). При первом auto-promote `v` остаётся `(n_neurons,)` — это OK, потому что broadcast `(n_neurons,) + (B, n_neurons) = (B, n_neurons)` работает.

4. **Развилка для buffer shape:** возможны два варианта:
   - **(a)** `v` остаётся `(n_neurons,)`, broadcast на batch при операциях;
   - **(b)** `v` имеет shape `(B, n_neurons)`, требует `set_batch_size(B)` метода.

   **Рекомендация: вариант (b)** — `v` shape `(B, n_neurons)` с методом `set_batch_size(B)`, который пересоздаёт буферы. Это **проще для отладки** и **корректно для STDP**, где нужны разные trace на разных batch-элементах.

   При первом forward, если `v.shape[0] != i_syn.shape[0]`, автоматически вызвать `self.set_batch_size(i_syn.shape[0])`. Это даст auto-promote из коробки.

5. `set_batch_size(B)`:
   ```python
   def set_batch_size(self, batch_size: int) -> None:
       """Пересоздаёт буферы под новый размер batch."""
       self.v = torch.full((batch_size, self.n_neurons), self.v_rest, device=self.v.device)
       self.ref_counter = torch.zeros((batch_size, self.n_neurons), device=self.v.device)
       # register_buffer не нужно повторно — атрибут уже зарегистрирован
   ```

   **Важно:** rebind на новый тензор — это OK при инициализации (вне forward). Но **в forward** rebind запрещён — там только in-place.

**Gating-критерий B1:** старые тесты `test_lif.py` проходят при подаче `(n_neurons,)` входа; новые тесты `test_batched_lif_*` (см. B7) проходят при `(B, n_neurons)`.

---

### B2. Батчирование SynapseLayer

**Файл:** `synapses/synapse.py`.

**Атомарный коммит:** `etap-7: batch dimension in SynapseLayer with hybrid weight strategy`.

#### Стратегия weights

| Атрибут | Shape | Стратегия |
|---|---|---|
| `w_base` | `(n_pre, n_post)` | shared |
| `mask` | `(n_pre, n_post)` | shared |
| `w_eff` | `(n_pre, n_post)` если **не E→E** или `(B, n_pre, n_post)` если **E→E** | гибрид |
| `x_rise`, `I_syn` | `(B, n_post)` | per-batch |

Параметр `is_modulated: bool` в `__init__` (по умолчанию `False`); только E→E синапс создаётся с `is_modulated=True` в `acm_snn.py`.

#### Изменения

1. `set_batch_size(B)`:
   ```python
   def set_batch_size(self, batch_size: int) -> None:
       self.x_rise = torch.zeros((batch_size, self.n_post), device=...)
       self.I_syn = torch.zeros((batch_size, self.n_post), device=...)
       if self.is_modulated:
           self.w_eff = self.w_base.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
       # else: w_eff остаётся shared (n_pre, n_post)
   ```

2. `forward(pre_spikes)`:
   - auto-promote через `set_batch_size` при несовпадении shape (см. B1);
   - matmul теперь зависит от `is_modulated`:
     ```python
     if self.is_modulated:
         # w_eff: (B, n_pre, n_post), pre_spikes: (B, n_pre)
         spike_input = torch.einsum('bpo,bp->bo', self.w_eff * self.mask, pre_spikes)
     else:
         # w_eff: (n_pre, n_post), pre_spikes: (B, n_pre)
         spike_input = pre_spikes @ (self.w_eff * self.mask)
     ```
   - **Критично для B=1 бит-в-бит:** при `is_modulated=False, B=1` форма `pre_spikes @ (w_eff*mask)` после squeeze должна совпадать с `(w_eff*mask).T @ pre_spikes_1d`. Микро-эксперимент A4 подтвердил.

3. `update_effective_weights(mod)`:
   - если `is_modulated=True`: `self.w_eff.copy_(self.w_base.unsqueeze(0) * mod)` где `mod: (B, n_pre, n_post)`;
   - если `is_modulated=False`: эта функция не должна вызываться (assert или silent ignore).

4. `clamp_weights()`: clamp на `w_base` (всегда shared), не на `w_eff`.

**Gating-критерий B2:** старые тесты `test_synapse.py` проходят при 1D-входе; STDP-обновления `w_base` (shared) при B>1 — корректны (см. B4).

---

### B3. Батчирование AstrocyteLayer

**Файл:** `astrocytes/astrocyte.py`.

**Атомарный коммит:** `etap-7: batch dimension in AstrocyteLayer (Ca, mGluR, gap_junction)`.

#### Изменения

1. `set_batch_size(B)` для `ca`, `a_astro`, `domain_input`, `x_rise` (если mGluR).

2. `forward(spikes)`:
   - auto-promote;
   - `domain_input.zero_()` → in-place;
   - `scatter_add_` на dim=1: `domain_map_b = self.domain_map.unsqueeze(0).expand(B, -1)`;
   - вся Ca²⁺-динамика — поэлементная, broadcast пройдёт сам.

3. `_gap_junction_current()`:
   - static-ветка:
     ```python
     # adj: (n_astro, n_astro), ca: (B, n_astro)
     adj_ca = self.ca @ self.adj.T  # (B, n_astro)
     return self.g_gap * (adj_ca - self.degree * self.ca)
     ```
   - dynamic-ветка (обе формы — linear_denom и hill_n2):
     ```python
     g_eff = ...  # (B, n_astro), формула как сейчас
     g_matrix = 0.5 * (g_eff.unsqueeze(1) + g_eff.unsqueeze(2))  # (B, n_astro, n_astro)
     diff = self.ca.unsqueeze(1) - self.ca.unsqueeze(2)          # (B, n_astro, n_astro)
     current = (self.adj.unsqueeze(0) * g_matrix * diff).sum(dim=2)
     ```

4. `compute_modulation()`:
   - без overlap: `return 1.0 + self.gamma * self.a_astro[:, self.domain_map]`  # (B, n_exc);
   - с overlap: тот же broadcast, индексация по batch автоматическая.

5. **mGluR-ветка** в `_update_a_astro()`: `x_rise: (B, n_astro)`, операции уже broadcast-совместимы.

**Gating-критерий B3:** все 16 тестов `test_astrocyte.py` проходят (включая B1 тесты gap_form из Этапа 6) при 1D-входе; новые batch-тесты gap_junction проходят.

---

### B4. Батчирование STDPLearner

**Файл:** `learning/stdp.py`.

**Атомарный коммит:** `etap-7: batch dimension in STDPLearner with einsum and mean aggregation`.

#### Изменения

1. `set_batch_size(B)` для `trace_pre`, `trace_post`.

2. `forward(pre_spikes, post_spikes, w, mask)`:
   - auto-promote;
   - trace updates — поэлементные, broadcast-совместимы;
   - outer → einsum:
     ```python
     dw_plus = self.a_plus * torch.einsum('bi,bj->bij', self.trace_pre, post_spikes)
     dw_minus = -self.a_minus * torch.einsum('bi,bj->bij', pre_spikes, self.trace_post)
     dw = dw_plus + dw_minus  # (B, n_pre, n_post)
     ```
   - **агрегация по batch:** `dw = dw.mean(dim=0)`  # (n_pre, n_post)
   - возвращаемый `dw` имеет shape shared — то же, что у `w_base`;
   - применение в `acm_snn.py`: `self.syn_exc_exc.w_base += dw` — работает (`w_base` shared).

3. **Критично для B=1 бит-в-бит:** при B=1 `einsum('bi,bj->bij', a.unsqueeze(0), b.unsqueeze(0)).squeeze(0)` совпадает с `outer(a, b)` бит-в-бит. После `.mean(dim=0)` это идентично исходному. Микро-эксперимент A4.1 (Test 3) подтвердил.

4. **Опция переключения агрегации:** добавить параметр `aggregation: str = "mean"` в `__init__`. Допустимые: `"mean"`, `"sum"`. Дефолт `"mean"` обеспечивает бит-в-бит при B=1.

**Gating-критерий B4:** старые тесты `test_stdp.py` (если есть) проходят при 1D-входе; новый `test_batched_stdp_einsum_vs_outer` проходит.

---

### B5. Батчирование ACMSNNNetwork

**Файл:** `network/acm_snn.py`.

**Атомарный коммит:** `etap-7: batch dimension in ACMSNNNetwork with global step counter`.

#### Изменения

1. `set_batch_size(B)`:
   - проброс на все sub-modules: LIF (exc, inh), Synapse (5 шт.), Astrocyte, STDP;
   - re-allocate `exc_spikes_prev`, `inh_spikes_prev` — `(B, n_exc/inh)`;
   - `_step_counter` **остаётся `(1,)` long** — глобальный счётчик, не батчится.

2. `step(input_spikes, learn=True)`:
   - auto-promote через `set_batch_size` при несовпадении;
   - `_step_counter += 1` — без изменений (in-place, broadcast не нужен);
   - все вызовы sub-modules `.forward(...)` принимают batched-тензоры.

3. `mod_matrix` в шаге 5:
   ```python
   modulation = self.astrocytes.compute_modulation()  # (B, n_exc)
   mod_matrix = modulation.unsqueeze(1).expand(-1, self.n_exc, -1)  # (B, n_exc, n_exc)
   self.syn_exc_exc.update_effective_weights(mod_matrix)
   ```

4. `set_phase(name)`:
   - `self._current_phase = name` — без изменений (строка, не тензор);
   - `int(self._step_counter.item())` — без изменений (синхронизация редкая, см. A7.3).

5. `reset()`: проброс на sub-modules, `_step_counter.zero_()`.

**Gating-критерий B5:** smoke (`test_fast_smoke`) бит-в-бит совпадает с историческим при `B=1` (auto-promote срабатывает); новый `test_batched_canonical_smoke` (B=4, 100 мс) показывает что `batch[0]` == не-batched.

---

### B6. Минимальная адаптация NetworkMonitor (Опция A)

**Файл:** `monitoring/monitor.py`.

**Атомарный коммит:** `etap-7: NetworkMonitor accepts batched state, records batch[0] only`.

#### Изменения

В `update(state)` первой строкой:

```python
def update(self, state: dict) -> None:
    if not self.enabled:
        return
    # Этап 7: при batch берём только batch[0] (single representative trace)
    # Полноценный batched monitor — задача Wave 3 после Этапа 9/10.
    BATCHED_KEYS = {"exc_spikes", "inh_spikes", "exc_v", "ca", "a_astro"}
    state = {
        k: (v[0] if (isinstance(v, torch.Tensor) and k in BATCHED_KEYS and v.dim() >= 2) else v)
        for k, v in state.items()
    }
    # ... остальная логика без изменений ...
```

Это сохраняет существующее поведение при `B=1` (auto-promoted shape `(1, N)` → `[0]` → `(N,)`) и **бит-в-бит** не сдвигает Welford/RingBuffer.

**Gating-критерий B6:** все 13 тестов `test_monitor.py` проходят (передают 1D state — `state[k].dim() < 2`, slice не срабатывает); test_full_regression проходит на старом baseline.

---

### B7. Новые batch-тесты

**Файл:** `tests/test_batched.py` (новый).

**Атомарный коммит:** `etap-7: batch functionality tests`.

#### 8 тестов из A3.3

1. `test_batched_lif_identity_at_B1` — `(1, n)` вход даёт тот же выход, что `(n,)`.
2. `test_batched_lif_independence` — разные `i_syn[0]` и `i_syn[1]` дают разные `v`, `spikes`.
3. `test_batched_stdp_einsum_vs_outer` — einsum для каждого batch-элемента == outer.
4. `test_batched_gap_junction_independence` — разные `ca[0]` и `ca[1]` дают разные `J_gap`.
5. `test_batched_astrocyte_reset` — после `reset_state()` все B копий зануляются.
6. `test_batched_canonical_smoke` — короткий canonical 100 мс на `B=4`, `batch[0]` совпадает с не-batched.
7. `test_batched_seed_reproducibility` — два прогона с `seed=42` дают одинаковый результат.
8. `test_batched_modulation_per_element` — `w_eff` E→E синапса различается между batch-элементами.

**Gating-критерий B7:** все 8 новых тестов проходят, итого `pytest tests/` — 84+ passed.

---

### B8. Адаптация существующих тестов

**Файл:** все `tests/test_*.py` из Категории 2 (21 тест).

**Атомарный коммит:** `etap-7: adapt existing tests for batched modules via 1D auto-promote`.

#### Изменения

**Большинство тестов не требуют правки** — auto-promote делает API совместимым. Но для уверенности проверить все 21:

- `test_monitor.py` (13) — передают 1D state, slice не срабатывает (см. B6). **Должны пройти без правки.**
- `test_integration.py`, `test_integration2.py` — full-network, передают `(n_input,)`. Auto-promote в `step()` обрабатывает. **Должны пройти без правки.**
- `test_synapse.py:test_synapse_with_lif` — связка, передают 1D. **Должны пройти.**
- `test_visualization.py` (3) — full-network → plot. **Должны пройти.**
- `test_lif.py` — 1D вход. **Должны пройти.**

**Если что-то падает после B5** — это сигнал, что auto-promote где-то не сработал. Тогда **не править тест**, а починить auto-promote.

**Gating-критерий B8:** `pytest tests/` (без regression) — 84+ passed, 0 failures. Бит-в-бит совпадение с эталонами smoke.

---

### B9. CPU-бенчмарк batch overhead

**Файл:** `scripts/etap_7_batch_benchmark.py` (новый).

**Атомарный коммит:** `etap-7: CPU benchmark for batch overhead`.

#### Что делает

Прогоняет canonical 10 с (короткий вариант, для скорости) на трёх batch-размерах:

- `B=1` — wall time, ожидаемо ≈ исходный (без batch);
- `B=4` — wall time, ожидаемое ≤ 2×;
- `B=16` — wall time, ожидаемое ≤ 4×.

Метрики:
- wall time per step (μs);
- relative speedup (B / wall_time);
- memory usage (через `torch.cuda.max_memory_allocated` при GPU, или `psutil.Process` при CPU).

#### Выход

`results/etap_7_batch_benchmark.json`:
```json
{
  "B=1": {"wall_time_s": ..., "us_per_step": ..., "mem_mb": ...},
  "B=4": {...},
  "B=16": {...}
}
```

**Gating-критерий B9:** все 3 прогона завершаются без ошибок; B=1 overhead < 10% по сравнению с pre-Этап-7 (если есть исторические данные); B=16 даёт хотя бы 2× speedup относительно B=1 (на CPU это уже хорошо).

**Бюджет CPU:** ~3 × 30 с = 1.5 мин.

---

### B10. Отчёт REPORT_etap_7.md

**Атомарный коммит:** `docs: add etap-7 completion report`.

#### Структура

```
1. Что сделано (чек-лист B0-B9)

2. Реализация
   2.1 B0: исправление override-блоков
   2.2 B1: batch в LIFNeuronLayer + auto-promote
   2.3 B2: batch в SynapseLayer (гибрид weights)
   2.4 B3: batch в AstrocyteLayer
   2.5 B4: batch в STDPLearner (einsum + mean)
   2.6 B5: batch в ACMSNNNetwork (_step_counter не батчится)
   2.7 B6: NetworkMonitor batch[0]-mode

3. Проверки B=1 бит-в-бит
   - smoke совпадает с эталоном
   - test_full_regression проходит
   - canonical 40 с метрики идентичны baseline_metrics.json

4. Тесты B7: новая batch-функциональность
   - 8 тестов, что проверяют, результаты

5. Бенчмарк B9
   - таблица B=1, B=4, B=16: время, память
   - speedup на CPU
   - прогноз для GPU

6. Связь с гипотезой ВКР
   - батчирование разблокирует:
     - параллельные seed-прогоны (статистическая значимость τ_decay sweep);
     - SNAN (Этап 8) — много паттернов одновременно;
     - Split-MNIST (Этап 9) — mini-batch CL.

7. Найденные дефекты (TODO)
   - override-блоки исправлены, но техдолг Parameter→Buffer в других местах
     (если есть) остаётся;
   - NetworkMonitor пишет batch[0] — Wave 3 для полноценного batched monitor.

8. Что НЕ сделано и почему
   - GPU smoke (если нет доступа);
   - полноценный batched monitor (отложен на Wave 3);
   - бенчмарк на больших B>16 (нерелевантно на CPU).

9. Готовность к Этапу 8 (SNAN)
   - параллельные прогоны разрешены;
   - per-batch w_eff позволит разделять контексты на batch-уровне.
```

---

## Регрессионная защита

После **каждого коммита B0–B9**:

1. **Smoke** (`pytest -m smoke`, ~10 сек) — должен пройти без правки эталонов. **Главное гарантирующее свойство стратегии 1 «бит-в-бит».**
2. **`pytest tests/`** (~12 мин) — 0 failures на старых тестах + проходят новые B7.

После B9 (перед B10):

3. **Regression** (`pytest -m regression`, ~25-30 мин) — должен пройти на текущем `baseline_metrics.json` без правок.

**Если эталоны сдвигаются на любом шаге** — это нарушение скоупа Этапа 7 (бит-в-бит при B=1). Остановиться, разобраться, **до коммита**.

---

## Атомарные коммиты Этапа 7

1. `etap-7: fix override blocks to use buffer copy instead of Parameter rebind` (B0)
2. `etap-7: batch dimension in LIFNeuronLayer with 1D auto-promote API` (B1)
3. `etap-7: batch dimension in SynapseLayer with hybrid weight strategy` (B2)
4. `etap-7: batch dimension in AstrocyteLayer (Ca, mGluR, gap_junction)` (B3)
5. `etap-7: batch dimension in STDPLearner with einsum and mean aggregation` (B4)
6. `etap-7: batch dimension in ACMSNNNetwork with global step counter` (B5)
7. `etap-7: NetworkMonitor accepts batched state, records batch[0] only` (B6)
8. `etap-7: batch functionality tests` (B7)
9. `etap-7: adapt existing tests for batched modules via 1D auto-promote` (B8) — может быть пустым коммитом, если auto-promote работает без правок
10. `etap-7: CPU benchmark for batch overhead` (B9)
11. `docs: add etap-7 completion report` (B10)

Push не делается. Merge в `main` не делается.

---

## Бюджет

| Подэтап | Время Claude Code |
|---|---|
| B0 — override fix | ~1 ч |
| B1 — LIF batch | ~3 ч |
| B2 — Synapse batch | ~4 ч |
| B3 — Astrocyte batch | ~3 ч |
| B4 — STDP batch | ~2 ч |
| B5 — ACMSNNNetwork batch | ~2 ч |
| B6 — Monitor batch[0] | ~1 ч |
| B7 — новые batch-тесты | ~3 ч |
| B8 — адаптация старых тестов | ~1 ч (если auto-promote работает) |
| B9 — бенчмарк | ~1 ч |
| B10 — отчёт | ~2 ч |
| **Итого** | **~23 ч** |

**CPU:** smoke + regression ~30 мин × несколько прогонов = ~1.5 ч + бенчмарк 1.5 мин = ~2 ч CPU.

**Длительность по календарю:** **4–6 рабочих дней** (как оценено в A6).

---

## Чекпоинт после B5

После завершения B5 (батчирование ACMSNNNetwork) — **обязательный промежуточный статус** мне:

1. Проходит ли smoke бит-в-бит на эталоне?
2. Проходит ли test_full_regression на текущем baseline?
3. Есть ли неожиданности в auto-promote?
4. Есть ли проблемы с _step_counter, override-блоками, NetworkMonitor?

Если **что-то отклоняется бит-в-бит** — **остановиться, не идти дальше**. Это критическое нарушение стратегии 1, которое нужно разбирать вместе.

---

## Что меняется в проекте после Этапа 7

- **Production-код:** `neurons/lif.py`, `synapses/synapse.py`, `astrocytes/astrocyte.py`, `learning/stdp.py`, `network/acm_snn.py`, `monitoring/monitor.py`.
- **Тесты:** новый `tests/test_batched.py` (8 тестов), без правки существующих.
- **Скрипты:** новый `scripts/etap_7_batch_benchmark.py`.
- **Результаты:** `results/etap_7_batch_benchmark.json`.
- **Документация:** `REPORT_etap_7.md`.
- **baseline.yaml, baseline_metrics.json, тесты Категории 1, 3, 4 — НЕ меняются.**

---

*TASK создан Claude (научный консультант) на основе принятых рекомендаций разведки A1-A8.
Стратегия 1 «бит-в-бит при B=1» — основной критерий качества.
Auto-promote 1D → (1, N) обеспечивает обратную совместимость API.*
