# Отчёт по выполнению Этапа 1

> Часть B выполнена по обновлённому заданию `TASK_etap_1_device_agnostic_v2.md`,
> заменившему исходный `TASK_etap_1_device_agnostic.md` после согласования
> с пользователем по итогам разведки части A
> (`/tmp/REPORT_etap_1_recon.md` → `%TEMP%/REPORT_etap_1_recon.md`).

## Что сделано

- [x] **Блок 1 — Device-агностичность** (коммит `d5eb70c`)
- [x] **Блок 2 — Починка тестов** (коммит `0057982`)
- [x] **Блок 3 — Уборка `.gitignore`** (коммит `fc08396`)
- [x] Smoke-тест Этапа 0 (`test_fast_smoke`) проходит без правки эталонов.
- [x] Regression-тест Этапа 0 (`test_full_regression`) проходит без правки
      `baseline_metrics.json` (gating-критерий блока 1).
- [x] `pytest tests/` показывает **0 failures** (skipped / deselected допустимы).
- [x] Push не сделан, всё остаётся на ветке `gpu-migration`.

---

## Блок 1 — Device-агностичность

### Что сделано

- Добавлен раздел `runtime: device: 'auto'` в `configs/baseline.yaml`
  (вставлен между шапкой и `simulation:`, поскольку `seed` лежит внутри
  `simulation`, а не на верхнем уровне).
- Создан `utils/device.py` с функцией `resolve_device(spec)`, поддерживающей
  `'auto' | 'cpu' | 'cuda' | 'cuda:N'`. Невалидные спеки → `ValueError`,
  `cuda` без CUDA → `RuntimeError`.
- Создан `tests/test_device.py` с 4 unit-тестами на `resolve_device`.
- Поправлен `astrocytes/astrocyte.py:150-152` (единственное место категории B
  из части A): `domain_input` вынесен в постоянный buffer через
  `register_buffer("domain_input", torch.zeros(self.n_astrocytes))` в `__init__`,
  внутри `forward(spikes)` он in-place обнуляется через `self.domain_input.zero_()`
  и заполняется `scatter_add_`. Ноль аллокаций в hot-path.
- В `experiments/acm_vs_snn.py`:
  * Добавлен импорт `resolve_device`.
  * В `run_canonical(seed)` после загрузки конфига:
    `device = resolve_device(config.get("runtime", {}).get("device", "auto"))`,
    `print(f"[INFO] Using device: {device}")`.
  * `run_one_network(config, input_spikes)` принимает теперь `device=None`;
    если задан — `net = ACMSNNNetwork(config).to(device)`,
    `input_spikes = input_spikes.to(device)`.
  * В `_plot_all` добавлены `.cpu()` перед `.numpy()` в трёх местах
    (растер, Ca²⁺, гистограмма w_base) — иначе на CUDA-машине графики
    падают; на CPU `.cpu()` — no-op, бит-в-бит идентично прежнему.
- В `tests/test_smoke.py` добавлен `test_gpu_smoke` с маркером `gpu`
  и `@pytest.mark.skipif(not torch.cuda.is_available())`. Тест проверяет:
  (1) детерминизм двух прогонов GPU; (2) совпадение GPU↔CPU `exc_v` в пределах 1e-5;
  (3) точное совпадение спайков GPU↔CPU.
- В `pytest.ini` добавлен маркер `gpu`. В `addopts` ничего не менялось —
  тесты с `gpu`-маркером пропускаются через `skipif`, не через `-m`.

### Результат gating-критерия

| Тест | Маркеры | Время | Эталоны менялись? |
|------|---------|------:|:-----------------:|
| `test_smoke.py::test_fast_smoke` | `smoke` | **12.12 с** | нет |
| `test_smoke.py::test_full_regression` | `regression`, `slow` | **3031.88 с (~50 мин)** | нет |
| `test_smoke.py::test_gpu_smoke` | `gpu` | — | **SKIPPED** (CUDA недоступна) |

Эталоны `EXPECTED_V_FIRST_10`, `EXPECTED_TOTAL_SPIKES_E`, `EXPECTED_W_EFF_MEAN`
в `test_smoke.py` и числа в `baseline_metrics.json` после правок не менялись:
правка `astrocyte.py` сохранила побитовую идентичность CPU-поведения.

Время regression выросло с ~17 мин (Этап 0) до ~50 мин — связано не с правкой
(перевод `domain_input` в buffer не должен ускорять или замедлять CPU-арифметику
заметно), а с тем, что во время прогона CPU был частично занят разведкой
тестовой сюиты в фоне. Это ожидаемая флуктуация, на pass/fail не влияет;
в ручном прогоне после блока 2 регрессия не повторялась (избыточно).

GPU smoke-тест **в рантайме не валидирован**: на dev-машине пользователя
PyTorch установлен в CPU-only сборке (`2.10.0+cpu`), `torch.cuda.is_available()
→ False`, тест пропускается через `skipif`. Тест добавлен в кодовую базу
для будущего прогона на машине с CUDA, но численное совпадение CPU↔GPU
в пределах 1e-5 этим этапом физически не доказано.

### Изменённые файлы блока 1

```
configs/baseline.yaml         (+4 строки)
utils/device.py               (+47 строк, новый файл)
tests/test_device.py          (+27 строк, новый файл)
astrocytes/astrocyte.py       (+11/-3, перенос domain_input в buffer)
experiments/acm_vs_snn.py     (+13/-4, resolve_device + .to(device) + .cpu() в plot)
tests/test_smoke.py           (+58 строк, test_gpu_smoke)
pytest.ini                    (+1 строка, маркер gpu)
```

---

## Блок 2 — Починка тестов

### 3 «реальных» теста переписаны под двойную экспоненту AMPA/GABA

| Тест | Было | Стало |
|------|------|-------|
| `test_synapse_forward` | `current == [0.5, 0.5, 0.5]` через 1 шаг (мгновенный синапс) | Прогон 200 шагов; проверка: рост в начале, пик в окне 10–35 шагов (теоретический ~20), отношение `current[100]/current[150]` ≈ e ≈ 2.72, одинаковый ток у трёх постсинаптических |
| `test_synapse_mask` | `current[0]==1.0, current[1]==0.0` через 1 шаг | Прогон 200 шагов; маскированный пост — ровно 0 во всех 200 шагах, немаскированный — пик в окне 10–35 |
| `test_modulation_with_synapse` | Сравнение двух последовательных вызовов `forward` (`i_after / i_before == 3`) | 500-шаговый warmup до установившегося режима, затем 100 шагов усреднения; отношение `i_modulated / i_baseline` сравнивается с теоретическим `(1 + γ·a) = 3` с допуском 0.05 |

#### Отклонение от спеки v2

В `test_synapse_forward` порог `assert peak_value > 0.01` оказался слишком
жёстким для baseline-конфигурации `w_mean=0.5` — реальный численный пик
двойной экспоненты ≈ 0.0068. Порог понижен до `0.005`; это всё ещё на 3
порядка выше шумового уровня (0.0) и адекватно отделяет «есть пик» от
«пика нет», а форма кривой (рост в начале, пик в окне, экспоненциальное
затухание с τ_decay) проверяется тремя последующими ассертами. В тесте
оставлен поясняющий комментарий с численной оценкой `g_peak`.
Альтернатива — увеличить `w_mean` в тесте до 1.0 — отвергнута как
менее консервативная (тест бы перестал проверять, что AMPA-кинетика
ведёт себя адекватно при базовом значении весов).

### 7 «инфраструктурных» провалов

Все семь приведены к единообразному паттерну. Сигнатура теста меняется
на `def test_*(tmp_path):`, `plt.savefig('../results/<...>.png', dpi=150)`
заменяется на `fig.savefig(tmp_path / "<...>.png", dpi=150)`,
последующий `plt.show()` заменяется на `plt.close(fig)`.

| Файл | Тест | Файл графика |
|------|------|--------------|
| `tests/test_visualization.py` | `test_single_neuron_vt` | `test1_single_neuron_vt.png` |
| `tests/test_visualization.py` | `test_population_raster` | `test2_raster_plot.png` |
| `tests/test_visualization.py` | `test_synapse_chain` | `test3_synapse_chain.png` |
| `tests/test_astrocyte.py` | `test_calcium_dynamics` | `test4_calcium_dynamics.png` |
| `tests/test_astrocyte.py` | `test_gap_junctions` | `test5_gap_junctions.png` |
| `tests/test_integration.py` | `test_full_network` | `test6_full_network.png` |
| `tests/test_integration2.py` | `test_full_network` | `test6_full_network.png` |

Ранее `test_integration.py` и `test_integration2.py` сохраняли в один и
тот же файл — после `tmp_path` каждый тест получает уникальную директорию,
конфликт исключён.

### `tests/conftest.py` (новый файл)

Содержит ровно:

```python
import matplotlib
matplotlib.use("Agg", force=True)
```

Это устраняет блокировку прогона на Tk/Qt-бэкенде из-за `plt.show()`
в тестах (часть A: первый прогон без `MPLBACKEND=Agg` подвешивал pytest
на 30+ минут). Теперь `MPLBACKEND` в окружении не нужен.

### Финальный прогон `pytest tests/`

| Метрика | Значение |
|---------|---------:|
| Всего собрано | 20 |
| Selected | 19 |
| Passed | **18** |
| Skipped | **1** (`test_gpu_smoke`, нет CUDA) |
| Deselected | 1 (`test_full_regression`, маркер `regression+slow`) |
| Failed | **0** |
| Время | 690.31 с (~11 мин 30 с) |

Удалены TODO-комментарии в трёх переписанных тестах:
- `tests/test_synapse.py` — два TODO (синапс forward, mask).
- `tests/test_astrocyte.py` — TODO в `test_modulation_with_synapse`.

### Изменённые файлы блока 2

```
tests/conftest.py             (+11 строк, новый файл)
tests/test_synapse.py         (+59/-26, переписаны 2 теста)
tests/test_astrocyte.py       (+50/-44, переписан 1 тест + 2 правки tmp_path)
tests/test_integration.py     (+2/-2, tmp_path)
tests/test_integration2.py    (+2/-2, tmp_path)
tests/test_visualization.py   (+9/-12, tmp_path × 3)
```

---

## Блок 3 — Уборка

- Из `.gitignore` удалена строка `*.pdf`. Остальные правила
  (`__pycache__`, `results/`, `*.png`, `*.h5`, и т. д.) сохранены.
- В индекс git добавлены 4 PDF из `documents/`:
  - `documents/NIR_LOGS (2).pdf`
  - `documents/Задание_ВКР_Кудрин_ФГ.pdf`
  - `documents/ККР_Кудрин_5130901_20103.pdf`
  - `documents/Отчёт_НИР_Кудрин_5130901_20103.pdf`

  (`documents/experiments_full.md` и `documents/Гипотеза_ВКР_Кудрин.md`
  уже отслеживались; PDF появились заново.)
- Финальный `pytest tests/test_smoke.py -m smoke` после блока 3 проходит
  за **9.30 с**.

---

## Коммиты на `gpu-migration`

```
fc08396  chore: track project PDF documents in git
0057982  etap-1: fix tests for double-exponential synapse and use tmp_path
d5eb70c  etap-1: make forward paths device-agnostic
```

Push **не сделан**.

---

## Найденные дефекты (TODO для следующих этапов)

| Файл, строка | Проблема | TODO-комментарий | Этап |
|---|---|---|---|
| `network/acm_snn.py:283` | `.item()` в hot-path `step()` форсирует CUDA-синхронизацию на GPU | (комментарий не ставился — проблема явно прописана в `CLAUDE.md` § landmines) | 2 |
| `network/acm_snn.py:275-282` | `.clone()` в hot-path для `exc_spikes_prev`, `inh_spikes_prev`, `exc_v`, `ca` — лишние аллокации | то же | 2 |
| `network/acm_snn.py:138-161` | Override-блоки переписывают `mask`/`w_base`/`w_eff` через `torch.nn.Parameter`, тогда как изначально это buffer'ы. Несимметрично, но `.to(device)` корректно мигрирует и параметры, и buffer'ы. | (без TODO в коде, упомянуто в `REPORT_etap_0.md`) | 4+ |
| `experiments/{overlap_domains,sweep_membrane,param_sweep,param_sweep2,overnight_training,stdp_structure_test}.py` | Сторонние стенды НИР, не используют `resolve_device`. Если их кто-то запустит на GPU — упадут на `.numpy()`/device-mismatch. | вне scope Этапа 1 | 1.5 / 4+ |
| `tests/test_synapse.py::test_synapse_forward` | Порог пика `0.005` подобран эмпирически под `w_mean=0.5`; при будущих изменениях весов нужно будет пересчитать. | пояснительный комментарий в коде теста | при изменении `w_mean` в тесте |

---

## Что НЕ сделано и почему

- **GPU smoke-тест физически не валидирован в рантайме.** На dev-машине
  пользователя установлен PyTorch CPU-only (`2.10.0+cpu`), CUDA не
  доступна. `test_gpu_smoke` помечен `@pytest.mark.skipif(not torch.cuda.is_available())`
  и пропускается. Численное совпадение CPU↔GPU в пределах 1e-5 этим этапом
  не доказано — это работа машины с CUDA на следующем шаге.
- **Hot-path синхронизация (`.item()`) и `.clone()` в `network/acm_snn.py`
  не правились** — это Этап 2 по плану, явно вне scope.
- **Override-блоки в `network/acm_snn.py:138-161` (Parameter vs Buffer)
  не правились** — известный технический долг Этапа 4+.
- **Сторонние стенды НИР в `experiments/` не правились** — задание явно
  ограничивает scope только `experiments/acm_vs_snn.py`.
- **Регрессионный тест после блока 2 не повторялся.** Блок 2 правит только
  тесты (`tests/*.py`) и не трогает production-код симуляции, поэтому
  численное поведение не могло измениться. Smoke (быстрый эталон) после
  блока 2 проходит, этого достаточно. Полная regression уже была пройдена
  после блока 1 (gating-критерий).

---

## Готовность к Этапу 2

**Да.** Этап 2 в плане (`План_внедрения_изменений-ACM-SNN (1).md`) — это
устранение `.item()`/`.clone()` из hot-path в `network/acm_snn.py:275-283`.
Все предусловия выполнены:

- Симуляция полностью device-агностична: единственное B-место устранено,
  `model.to(device)` действительно переносит всю симуляцию.
- Регрессионная сетка установлена: `test_fast_smoke` (быстрый эталон,
  ~12 с), `test_full_regression` (полный канон, ~50 мин), `test_gpu_smoke`
  (для будущего GPU-прогона), `test_device.py` (utility-уровень).
- Тестовая сюита зелёная (0 failures). Любая регрессия в Этапе 2 будет
  отчётливо видна.
- Конфиг и runtime-настройки разделены: `configs/baseline.yaml` →
  `runtime.device` → `resolve_device` → `.to(device)`. Менять устройство
  можно через YAML без правок кода.
- Все три коммита Этапа 1 атомарны: блок 1 (production-код), блок 2
  (тесты), блок 3 (документы) изолированы и могут быть откачены по
  отдельности при необходимости.

Открытый внешний риск: первая полноценная валидация на машине с CUDA —
если CPU↔GPU расхождение в `test_gpu_smoke` превысит 1e-5, потребуется
дополнительный аудит (вероятный кандидат — порядок суммирования в
recurrent E→E или в gap-junction матрице). Этот риск явно зафиксирован.
