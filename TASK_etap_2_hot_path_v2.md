# TASK: Этап 2 — Уборка горячего пути (v2, часть B)

**Стадия плана:** Этап 2, часть B (см. `План_внедрения_изменений-ACM-SNN (1).md`).
**Версия:** v2 — переписано после выполнения части A и анализа `REPORT_etap_2_recon.md`.
**Длительность:** ~1.5 часа активной работы + ~50 минут regression-прогон.
**Ветка:** `gpu-migration` (продолжение работы после Этапа 1).
**Контекст:** см. `CLAUDE.md`, `REPORT_etap_0.md`, `REPORT_etap_1.md`, `REPORT_etap_2_recon.md`.

---

## Что изменилось в v2 относительно исходного задания

После части A установлены факты, потребовавшие правок:

1. **Из четырёх `.clone()` в hot-path два — семантически обязательны.**
   `exc_v.clone()` (L281) и `ca.clone()` (L282) защищают историю от
   in-place мутаций буферов в `LIFNeuronLayer.forward:94` (`self.v += dv*active`)
   и `AstrocyteLayer.forward:164` (`self.ca += d_ca`). Без клонов все
   элементы `history["exc_v"]` и `history["ca"]` будут указывать на
   финальное состояние буфера. На CPU/GPU `.clone()` не вызывает
   синхронизации, только аллокацию. Аллокация снимается на Этапе 4
   через pre-allocated history. Шаг B2 из v1 **пропускается**.
2. **`*_spikes_prev` правится единственным способом.** Buffer'ы уже
   зарегистрированы в `__init__` (L199, L200). Вместо rebind через
   `.clone()` используем in-place `.copy_()` в существующий buffer.
   Сценарий 3.1 из v1, без альтернатив.
3. **Публичный API `history["w_eff_mean"]` нельзя менять на `list[Tensor]`.**
   Разведка нашла блокеры:
   - `tests/test_integration.py:69-70`, `test_integration2.py:54,74,81` —
     f-string `{w_eff_mean[0]:.4f}` падает на 0-d тензоре с `TypeError`;
   - `experiments/param_sweep2.py:60` — арифметика `[-1] - [0]` на
     тензорах меняет тип результата словаря;
   - `experiments/acm_vs_snn.py:88` — `torch.tensor(list_of_tensors)`
     работает с UserWarning, ненадёжно.
   Поэтому конвертация обратно в `list[float]` в `run()` сразу после
   цикла **обязательна**. Постобработка в `experiments/` не трогается.
4. **Вариант конвертации — B** (`torch.stack(...).tolist()`):
   один sync вместо `n_steps`, оптимально для GPU.
5. **Других hot-path синхронизаций не обнаружено.** Шаг B4 из v1
   **пропускается**. `.item()` встречается только в `get_state()`
   методах вне hot-path.
6. **Структура части B сокращена до трёх шагов** (B1, B2, B3) вместо шести.

---

## Цели части B

1. Отложить `.item()` для `w_eff_mean` из hot-path в постобработку `run()`.
2. Заменить `.clone()` на `.copy_()` для `exc_spikes_prev` и `inh_spikes_prev`.
3. Зафиксировать `exc_v.clone()` и `ca.clone()` в коде с комментарием-обоснованием.
4. Прогнать полный regression и убедиться в численной идентичности.

---

## Предусловие

Часть B запускается только после явного «ок» от пользователя. Текущее
сообщение в чате — подтверждение перехода к части B по этой версии TASK.

---

## Шаг B1 — Отложить `.item()` для `w_eff_mean`

### Правка в `network/acm_snn.py`

**В `step()` строка 283** заменить:

```python
# БЫЛО:
"w_eff_mean": self.syn_exc_exc.w_eff.mean().item(),

# СТАЛО:
"w_eff_mean": self.syn_exc_exc.w_eff.mean(),  # 0-d тензор, .item() отложен
```

**В `run()` после цикла, до возврата `history`** добавить блок:

```python
# Конвертация скалярных тензоров в Python-float после цикла.
# Один torch.stack + один .tolist() вместо n_steps синхронизаций в hot-path.
# Публичный API history["w_eff_mean"] остаётся list[float] (см. потребители
# в tests/test_integration*.py и experiments/param_sweep*.py).
history["w_eff_mean"] = torch.stack(history["w_eff_mean"]).tolist()
```

Поместить этот блок **между циклом `for t in range(n_steps)` и блоком
`torch.stack(...)` для тензорных ключей** (`exc_spikes`, `inh_spikes`,
`exc_v`, `ca`). Логика: сначала специальная обработка `w_eff_mean`,
потом стандартный stack для остальных.

### Что должно остаться неизменным

- **Постобработка в `experiments/acm_vs_snn.py`** (`compute_metrics`,
  `_plot_all`, JSON-сохранение) — не трогаем.
- **Тесты** — не трогаем.
- **Сторонние стенды** (`experiments/param_sweep*.py`,
  `experiments/overlap_domains.py`, `overnight_training.py`,
  `stdp_structure_test.py`, `sweep_membrane.py`) — не трогаем.

После правки публичный API `history["w_eff_mean"]` остаётся `list[float]`
длины `n_steps`. Внешне ничего не изменилось.

### Прогон smoke

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

Должен пройти без правки эталонов. Эталон `_SMOKE_EXPECTED_W_EFF_MEAN = 0.5001192092895508`
сохраняется бит-в-бит — `mean()` детерминирован, `.item()` и `.tolist()`
возвращают одинаковые Python-float'ы из одинаковых float32 тензоров.

**Если эталон сдвинулся — стоп**, отчёт пользователю.

### Коммит B1

Сообщение коммита (на английском):

```
etap-2: defer w_eff_mean .item() out of hot path
```

В теле коммита:
- `network/acm_snn.py`: store `w_eff_mean` as 0-d Tensor in `step()`,
  convert to `list[float]` once via `torch.stack(...).tolist()` in `run()`.
- Eliminates one CUDA stream synchronisation per step (n_steps total
  in canonical experiment).
- Public API `history["w_eff_mean"]` remains `list[float]`,
  `experiments/`, `tests/` unaffected.

---

## Шаг B2 — Заменить `.clone()` на `.copy_()` для `*_spikes_prev`

### Правка в `network/acm_snn.py`

**В `step()` строки 275–276** заменить:

```python
# БЫЛО:
self.exc_spikes_prev = exc_spikes.clone()
self.inh_spikes_prev = inh_spikes.clone()

# СТАЛО:
self.exc_spikes_prev.copy_(exc_spikes)
self.inh_spikes_prev.copy_(inh_spikes)
```

### Что важно понимать

- Buffer'ы уже зарегистрированы в `__init__` (L199, L200).
- `.copy_()` — in-place запись данных в **существующий** буфер,
  без аллокации нового тензора.
- На GPU `.copy_()` асинхронный, sync не вызывает.
- **Семантическое различие:** теперь `_buffers["exc_spikes_prev"]` —
  один и тот же тензор на всю симуляцию (в нём только данные
  обновляются), а не новый тензор каждый шаг. Если внешний код
  хранит ссылку на `model.exc_spikes_prev` между шагами, эта ссылка
  теперь будет «живой» и обновляться вместе с буфером.
- Беглый поиск по репо в части A показал: таких внешних пользователей
  нет ни в production-коде, ни в тестах. Семантическое изменение
  безопасно, но **обязательно к фиксации в `REPORT_etap_2.md`**
  как «изменение поведения, проверенное на отсутствие нарушенных
  пользователей».

### `exc_v.clone()` и `ca.clone()` — оставляем

В тех же строках (`step()` L281, L282):

```python
return {
    ...,
    "exc_v": self.exc_neurons.v.clone(),  # ← оставить
    "ca": self.astrocytes.ca.clone(),     # ← оставить
    ...
}
```

К каждой строке добавить пояснительный комментарий:

```python
return {
    ...,
    # Защита от in-place мутации self.v в LIFNeuronLayer.forward L94
    # (self.v += dv*active). Без clone() history хранил бы ссылки
    # на буфер, и все элементы списка после цикла указывали бы на
    # финальное состояние. Аллокация per-step — Этап 4 (pre-allocated history).
    "exc_v": self.exc_neurons.v.clone(),
    # Защита от in-place мутации self.ca в AstrocyteLayer.forward L164
    # (self.ca += d_ca). Аналогично exc_v.
    "ca": self.astrocytes.ca.clone(),
    ...
}
```

Это **единственная** правка для `exc_v`/`ca` — добавление комментариев,
без изменения логики. Цель — чтобы при будущих ревью никто не подумал
«это забытый clone, можно убрать».

### Прогон smoke

```bash
pytest tests/test_smoke.py -m smoke -v --tb=short
```

Должен пройти без правки эталонов. Эталоны `_SMOKE_EXPECTED_V_FIRST_10`
и `_SMOKE_EXPECTED_TOTAL_SPIKES_E` зависят от значений `exc_spikes_prev`
и `inh_spikes_prev` на втором и последующих шагах — численно `.copy_()`
делает ровно то же самое, что и rebind с `.clone()`.

**Если эталон сдвинулся — стоп**, отчёт пользователю.

### Коммит B2

Сообщение коммита:

```
etap-2: replace .clone() with .copy_() for *_spikes_prev buffers
```

В теле коммита:
- `network/acm_snn.py`: in `step()`, replace
  `self.exc_spikes_prev = exc_spikes.clone()` (and same for `inh_`)
  with in-place `self.exc_spikes_prev.copy_(exc_spikes)`.
- Buffers were already registered in `__init__` (L199, L200);
  this avoids per-step rebind and tensor allocation in hot path.
- Add documentation comments to `exc_v.clone()` and `ca.clone()`
  explaining why they remain (in-place buffer mutations in LIF/astrocyte
  forward; pre-allocated history is Этап 4).

---

## Шаг B3 — Регрессионный прогон и отчёт

### B3.1 — Полная регрессия

```bash
pytest tests/test_smoke.py -m regression -v --tb=short
```

Время — порядка 25–50 минут на CPU (зависит от загрузки CPU другими
процессами).

Должен пройти без правки `baseline_metrics.json`. Все 9 метрик для
ACM-SNN и SNN baseline должны совпасть с зафиксированным эталоном
с точностью `1e-6`.

**Если regression падает** — это блокер. Возможные причины:
- какая-то правка из B1/B2 сдвинула накопительное поведение в более
  длительной перспективе (smoke на 1000 шагов мог не поймать);
- скрытое взаимодействие правок, которое проявилось только на
  длительной симуляции.

В таком случае — стоп, отчёт пользователю с описанием расхождения.

### B3.2 — Финальный smoke и pytest tests/

```bash
pytest tests/test_smoke.py -m smoke -v
pytest tests/ -v --tb=short
```

`pytest tests/` должен дать 0 failures (skipped — `test_gpu_smoke`,
deselected — `test_full_regression` через `addopts`).

### B3.3 — `REPORT_etap_2.md`

Положить в корень репозитория `REPORT_etap_2.md` на русском по структуре:

```markdown
# Отчёт по выполнению Этапа 2

## Что сделано

- [x] **Шаг B1** — `.item()` для `w_eff_mean` отложен из hot-path
      (коммит `<sha>`).
- [x] **Шаг B2** — `.clone()` для `exc_spikes_prev`/`inh_spikes_prev`
      заменён на `.copy_()`. `exc_v`/`ca` clone оставлены с
      пояснительными комментариями (коммит `<sha>`).
- [x] Полный regression-прогон пройден без правки `baseline_metrics.json`.
- [x] Smoke-тест проходит после каждого шага.
- [x] `pytest tests/` — 0 failures.

## Шаг B1 — `.item()` для `w_eff_mean`

- **Правка:** в `step()` возвращаем 0-d тензор; в `run()` после цикла —
  `torch.stack(...).tolist()` для конвертации в `list[float]`.
- **Коммит:** `<sha>`.
- **Smoke после:** PASS, эталон `_SMOKE_EXPECTED_W_EFF_MEAN` не менялся.
- **Файлы:** `network/acm_snn.py` (+N/-M строк).

## Шаг B2 — `.clone()` для `*_spikes_prev`

- **Правка:** заменили rebind через `.clone()` на in-place `.copy_()`
  в существующие buffer'ы.
- **Семантическое изменение:** идентичность тензора в
  `_buffers["exc_spikes_prev"]` теперь сохраняется на всю симуляцию;
  внешних пользователей, держащих ссылку на этот буфер между шагами,
  в репозитории нет (проверено в части A).
- **`exc_v`/`ca` clone оставлены** с пояснительными комментариями —
  семантически обязательны для защиты от in-place мутации буферов
  в `LIFNeuronLayer.forward:94` и `AstrocyteLayer.forward:164`.
- **Коммит:** `<sha>`.
- **Smoke после:** PASS, эталоны не менялись.
- **Файлы:** `network/acm_snn.py` (+N/-M строк, из них N — комментарии).

## Регрессионный прогон

- **Время:** ... сек (~25–50 мин).
- **Результат:** PASS.
- **`baseline_metrics.json`:** не менялся.
- **Все эталоны test_fast_smoke:** не менялись.

## Найденные дефекты (TODO для следующих этапов)

| Файл, строка | Проблема | Этап решения |
|---|---|---|
| `network/acm_snn.py:281,282` | `.clone()` для `exc_v`/`ca` — аллокация в hot-path | 4 (pre-allocated history) |
| `network/acm_snn.py:138-161` | Override-блоки через `Parameter` вместо `Buffer` | 4+ |
| ... (если что-то ещё нашлось) | ... | ... |

## Что НЕ сделано и почему

- **`exc_v.clone()` и `ca.clone()` оставлены** — семантически
  обязательная защита от in-place мутаций. На CPU/GPU не вызывают
  синхронизации, только аллокацию. Аллокация снимается на Этапе 4
  через pre-allocated history.
- **Шаг B4 из v1 (другие синхронизации) пропущен** — в части A
  не найдено других мест `.item()`/`.tolist()`/`.numpy()`/`print()`
  в hot-path всех 5 модулей симуляции.
- **GPU-валидация не выполнена** — CUDA на dev-машине нет
  (PyTorch CPU-only). Шаг B1 даёт реальный выигрыш только на GPU,
  на CPU `.item()` и `.tolist()` практически бесплатны.

## Готовность к Этапу 3

<да / нет / условно с пояснением>
```

### B3.4 — Коммит отчёта

Сообщение коммита:

```
docs: add etap-2 completion report
```

---

## Что НЕ делать в части B

Категорически:

- не трогать `exc_v.clone()` и `ca.clone()` — семантически обязательны
  (только добавление пояснительных комментариев);
- не менять структуру `history` (Этап 4);
- не вводить pre-allocated тензоры (Этап 4);
- не вводить батчирование (Этап 7);
- не менять формулы LIF, AMPA/GABA, Ca²⁺-динамики, gap junctions, STDP;
- не менять эталоны в `test_fast_smoke` или числа в `baseline_metrics.json`
  — это блокер;
- не делать `git push`;
- не сливать в `main`;
- не делать «попутных» оптимизаций;
- не править override-блоки в `network/acm_snn.py:138-161`
  (Parameter vs Buffer — Этап 4+);
- не править сторонние стенды НИР в `experiments/`;
- не править постобработку в `experiments/acm_vs_snn.py`
  (публичный API `history` сохраняется, постобработка работает как есть).

Допустимые правки:

- замена `self.syn_exc_exc.w_eff.mean().item()` на
  `self.syn_exc_exc.w_eff.mean()` в `step()`;
- добавление блока `torch.stack(...).tolist()` для `w_eff_mean` в `run()`;
- замена `self.exc_spikes_prev = exc_spikes.clone()` на
  `self.exc_spikes_prev.copy_(exc_spikes)` (и симметрично для `inh_`);
- добавление пояснительных комментариев к `exc_v.clone()` и `ca.clone()`.

---

## Критерии приёмки

Часть B считается принятой, когда:

- [ ] `step()` возвращает `w_eff_mean` как 0-d Tensor, не Python float;
- [ ] `run()` содержит блок `torch.stack(history["w_eff_mean"]).tolist()`
      перед возвратом;
- [ ] публичный API `history["w_eff_mean"]` остался `list[float]`;
- [ ] `step()` использует `.copy_()` для обоих `*_spikes_prev`;
- [ ] `exc_v.clone()` и `ca.clone()` остались, с пояснительными
      комментариями;
- [ ] `pytest tests/test_smoke.py -m smoke` проходит после каждого из B1, B2;
- [ ] `pytest tests/test_smoke.py -m regression` проходит в B3;
- [ ] эталоны `_SMOKE_EXPECTED_V_FIRST_10`, `_SMOKE_EXPECTED_TOTAL_SPIKES_E`,
      `_SMOKE_EXPECTED_W_EFF_MEAN` не менялись;
- [ ] числа в `baseline_metrics.json` не менялись;
- [ ] `pytest tests/` показывает 0 failures (skipped допустимы);
- [ ] три атомарных коммита созданы (B1, B2, отчёт);
- [ ] `REPORT_etap_2.md` лежит в индексе git, на русском, по структуре;
- [ ] push не сделан.

---

## Если что-то пошло не так

Любая из ситуаций ниже — **повод остановиться и сообщить пользователю**:

- эталоны `_SMOKE_EXPECTED_*` смещаются после B1 или B2;
- regression-тест падает после всех правок;
- `torch.stack(history["w_eff_mean"]).tolist()` падает с
  `RuntimeError` (например, разные dtype элементов) — это означает,
  что `w_eff` где-то даёт не float32, требуется разбирательство;
- `.copy_()` падает с `RuntimeError: shape mismatch` — означает, что
  `exc_spikes`/`inh_spikes` имеют другую форму, чем зарегистрированный
  buffer (что-то поменялось в LIF между Этапом 1 и сейчас);
- какой-то из «оставляемых» `.clone()` (`exc_v`, `ca`) случайно тронут —
  стоп, проверить, что это не сдвинуло эталоны;
- больше 3 рабочих часов потрачено на правки (без regression-прогона) —
  это означает, что что-то идёт не так, скоуп узкий;
- внутренние конфликты в задании.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения.
Все изменения требований идут через пользователя в чат.*
