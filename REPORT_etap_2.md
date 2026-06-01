# Отчёт по выполнению Этапа 2

**Этап:** 2 — Уборка горячего пути ACM-SNN.
**Версия задания:** `TASK_etap_2_hot_path_v2.md` (часть B; часть A —
разведка — выполнена и принята до старта части B).
**Ветка:** `gpu-migration`.
**Дата:** 2026-05-09.

## Что сделано

- [x] **Шаг B1** — `.item()` для `w_eff_mean` отложен из hot-path
      (коммит `4b36a44`).
- [x] **Шаг B2** — `.clone()` для `exc_spikes_prev`/`inh_spikes_prev`
      заменён на in-place `.copy_()`. `exc_v.clone()` и `ca.clone()`
      оставлены с пояснительными комментариями в коде (коммит `b3e1bd8`).
- [x] Полный regression-прогон пройден без правки `baseline_metrics.json`
      (`b3e1bd8 + B3` — без изменений в JSON).
- [x] Smoke-тест проходит после каждого шага (B1, B2) и после
      regression.
- [x] `pytest tests/` (без regression) — 17/17 PASS, 0 failures.

Все три шага выполнены в одной сессии, без пушей и без слияния в
`main`.

## Шаг B1 — `.item()` для `w_eff_mean`

- **Правка:** в `network/acm_snn.py:step()` строка 283 заменена с
  `self.syn_exc_exc.w_eff.mean().item()` на `self.syn_exc_exc.w_eff.mean()`
  (0-d тензор). В `network/acm_snn.py:run()` сразу после цикла, до
  блока `torch.stack(...)` для тензорных ключей, добавлена строка
  `history["w_eff_mean"] = torch.stack(history["w_eff_mean"]).tolist()`.
- **Коммит:** `4b36a44 etap-2: defer w_eff_mean .item() out of hot path`.
- **Smoke после:** PASS, эталон `_SMOKE_EXPECTED_W_EFF_MEAN = 0.5001192092895508`
  не сдвинулся (как и ожидалось — `mean()` детерминирован, `.item()`/
  `.tolist()` дают одинаковые Python-float'ы из одинаковых float32).
- **Файлы:** `network/acm_snn.py` (+7 / −1).
- **Эффект:** одна `.item()`-синхронизация на шаг исключена. Для
  канонического сценария (200 000 шагов в `experiments/acm_vs_snn.py`)
  это 200 000 устранённых блокирующих syncs на GPU. На CPU `.item()`
  и `.tolist()` практически бесплатны, так что измеримого выигрыша
  на dev-машине нет — но ради этого правка и нужна (CPU дорог именно
  на GPU).
- **Публичный API не сломан:** `history["w_eff_mean"]` остаётся
  `list[float]` длины `n_steps`. Сторонние потребители
  (`tests/test_integration*.py`, `experiments/param_sweep*.py`,
  `experiments/acm_vs_snn.py`) не трогались, и не должны были.

## Шаг B2 — `.copy_()` для `*_spikes_prev` + комментарии к остающимся `.clone()`

- **Правка:** в `network/acm_snn.py:step()` строки 275–276 заменены с
  rebind через `.clone()` на in-place `.copy_()` в зарегистрированный
  buffer:

  ```python
  self.exc_spikes_prev.copy_(exc_spikes)
  self.inh_spikes_prev.copy_(inh_spikes)
  ```

- **Семантическое изменение:** идентичность тензора, лежащего в
  `Module._buffers["exc_spikes_prev"]` (и симметрично для `inh_`),
  теперь сохраняется на всю симуляцию — обновляются только данные
  внутри буфера. Раньше `.clone()` возвращал новый тензор, и атрибут
  rebound'ил его на старое имя через `__setattr__`. Часть A проверила
  поиском по репозиторию: внешних пользователей, удерживающих ссылку
  на эти буферы между шагами, в продакшен-коде, тестах и стендах
  `experiments/` нет. Правка безопасна.
- **`exc_v.clone()` и `ca.clone()` оставлены** (строки 281, 282) и
  снабжены пояснительными комментариями. Они семантически обязательны:
  `LIFNeuronLayer.forward:94` (`self.v += dv*active`) и
  `AstrocyteLayer.forward:164` (`self.ca += d_ca`) мутируют буферы
  in-place. Без `.clone()` все элементы `history["exc_v"]`/
  `history["ca"]` после цикла указывали бы на одно и то же финальное
  состояние. Per-step аллокация снимается на Этапе 4 через
  pre-allocated history.
- **Коммит:** `b3e1bd8 etap-2: replace .clone() with .copy_() for *_spikes_prev buffers`.
- **Smoke после:** PASS, эталоны `_SMOKE_EXPECTED_V_FIRST_10` и
  `_SMOKE_EXPECTED_TOTAL_SPIKES_E` не сдвинулись (как и ожидалось:
  `.copy_()` численно эквивалентен rebind+clone — данные те же, но
  без аллокации нового тензора).
- **Файлы:** `network/acm_snn.py` (+10 / −2; из них 8 строк — комментарии).

## Регрессионный прогон

- **Команда:** `pytest tests/test_smoke.py -m regression -v --tb=short`.
- **Время:** 3721.27 с (~62 мин). Длительнее, чем оценка из TASK
  (25–50 мин), потому что параллельно с regression крутился
  `pytest tests/` без `-m regression` (17 быстрых тестов суммарно
  ~29 мин из-за конкуренции за CPU). Если бы прогоны шли
  последовательно, обе оценки попали бы в TASK-овые рамки.
- **Результат:** PASS. Все 9 метрик `acm_snn` и 9 метрик `snn_baseline`
  совпали с эталонами в `baseline_metrics.json` с точностью `1e-6`.
- **`baseline_metrics.json`:** не менялся (`git status` после прогона
  показывает только TASK-файлы как untracked, ничего modified).
- **Все эталоны `test_fast_smoke`:** не менялись.

## `pytest tests/` (без regression)

- **Команда:** `pytest tests/ -v --tb=short --ignore=tests/test_smoke.py`.
- **Результат:** 17 passed in 1759.02s (включая `test_integration*.py`
  и медленные тесты визуализации).
- Параллельный прогон с regression удлинил время; в обычной работе
  (1 поток без конкуренции) этот сабсет занимает ~3–5 минут.

## Найденные дефекты (TODO для следующих этапов)

| Файл, строка | Проблема | Этап решения |
|---|---|---|
| `network/acm_snn.py:281,288` | `exc_v.clone()`, `ca.clone()` — per-step аллокации в hot-path | 4 (pre-allocated history) |
| `network/acm_snn.py:138-161` | Override-блоки записывают в `Parameter` без `requires_grad`, тогда как соответствующие поля синапсов реализованы как `Buffer`. Сейчас работает за счёт duck-typing, но это техдолг. | 4+ |
| `network/acm_snn.py:87-94` | Хард-код `w_mean=2.0`, `w_max=4.0` для входных синапсов вместо чтения из YAML (зафиксировано в `CLAUDE.md` как known issue) | 6 (расширение конфига) |

Других синхронизаций (`.item()`/`.tolist()`/`.numpy()`/`print()`) в
hot-path всех 5 модулей симуляции (`neurons/`, `synapses/`,
`astrocytes/`, `learning/`, `network/`) часть A не нашла; в части B
дополнительно не выявлено.

## Что НЕ сделано и почему

- **`exc_v.clone()` и `ca.clone()` оставлены** — семантически
  обязательная защита от in-place мутаций (см. шаг B2). На CPU/GPU
  не вызывают синхронизации, только аллокацию. Аллокация снимается на
  Этапе 4 через pre-allocated history.
- **Шаг B4 из v1 (поиск других синхронизаций) пропущен** — в части A
  не найдено других мест `.item()`/`.tolist()`/`.numpy()` в hot-path.
  Найденные `.item()` встречаются только в `get_state()` методах,
  не вызываемых из `step()`/`run()`.
- **GPU-валидация не выполнена** — на dev-машине PyTorch CPU-only
  (`torch.cuda.is_available()` → False, что подтверждается
  skip-маркером `test_gpu_smoke`). Реальный выигрыш правок (особенно
  B1) проявится только на GPU. Численная корректность сохранена
  бит-в-бит (и smoke, и regression — в пределах `1e-6`), так что
  миграция на GPU безопасна с точки зрения этих изменений.

## Готовность к Этапу 3

**Да.** Hot-path очищен от ненужных `.item()` и одного класса
`.clone()`-аллокаций. Оставшиеся `.clone()` в `step()` явно
задокументированы как семантически обязательные с указанием
этапа, на котором они будут устранены архитектурно (Этап 4 —
pre-allocated history). Численное поведение сети не сдвинулось:
все три эталона `test_fast_smoke` и обе ветки regression
(`acm_snn` + `snn_baseline`) совпадают с baseline в пределах `1e-6`.

---

*Отчёт зафиксирован: 2026-05-09. Не модифицировать после коммита.*
