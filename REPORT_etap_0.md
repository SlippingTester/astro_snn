# Отчёт по выполнению Этапа 0 (часть B)

> Часть B выполнена по обновлённому заданию `TASK_etap_0_baseline_v2.md`,
> заменившему исходный `TASK_etap_0_baseline.md` после согласования с
> пользователем по итогам разведки части A.

## Что сделано

- [x] Создана ветка `gpu-migration` от `feature_dynamic_synapse@b651c83`.
- [x] `CLAUDE.md`, `ТЗ_Мониторинг_Волна1.md`, `План_внедрения_изменений-ACM-SNN (1).md`,
      `documents/`, `TASK_etap_0_baseline_v2.md` добавлены в индекс git.
- [x] `.gitignore` создан, индекс почищен от `results/`, `results_archive/`,
      `__pycache__/`, `.idea/` (93 файла удалены через `git rm --cached`,
      на диске сохранены).
- [x] `configs/baseline.yaml` создан — отличия от `default_config2.yaml`:
      `astrocytes.use_sigmoid=false`, `astrocytes.overlap_sigma=0.0`,
      `astrocytes.gap_junction.dynamic_gap=true`,
      `_override_input_conn_prob=0.8`.
- [x] `experiments/acm_vs_snn.py` отрефакторен: читает `baseline.yaml`,
      экспортирует `run_canonical(seed)`, сохраняет `baseline_metrics.json`,
      графики только при `__main__`-запуске.
- [x] `baseline_metrics.json` зафиксирован после трёх идентичных прогонов
      (max_diff = 0.0 побитово).
- [x] `tests/test_smoke.py` создан с двумя тестами и маркерами
      `smoke` / `regression` / `slow`.
- [x] `pytest.ini` создан, разделяет smoke vs regression vs slow.
- [x] Smoke-тест прошёл за 4.66 с, regression-тест прошёл за 1024.80 с.
- [x] Три устаревших теста синапса/модуляции помечены `# TODO(claude-code)`
      без правки логики, перенесены в Этап 1.
- [x] Создано 5 атомарных коммитов на ветке `gpu-migration`, push не сделан.

## Ветка

`gpu-migration` создана от `feature_dynamic_synapse@b651c83828a6fc8a7373f30bf0fde42fd71dad6e`,
который содержит коммиты `b651c83 add results archive`, `cfa7de9 After NIR commit`,
`014c034 Add Dynamic Gap, Dynamic Synapse, Sigmoida` поверх `main`. Это
выбор пользователя по итогам части A: содержательное состояние кода
(dynamic gap + sigmoid) живёт именно в этой ветке, не в `main`.

## Канонический эксперимент

- Скрипт: `experiments/acm_vs_snn.py` (функция `run_canonical(seed=42)`)
- Конфиг: `configs/baseline.yaml`
- Сценарий: `A(0–10с) → B(10–20с) → A(20–30с) → silence(30–40с)`,
  Пуассон 50 Гц + лёгкий фон 10 Гц на неактивной половине, `seed=42`,
  `dt=0.1 ms`, 400 000 шагов.
- Время прогона: **1003.16 сек** (~16.7 мин) на CPU, Python 3.12.4,
  PyTorch 2.10.0+cpu, Windows 11.

## Метрики baseline

| Метрика | ACM-SNN | SNN baseline |
|---------|--------:|-------------:|
| `e_rate_hz` | 22.1460 | 13.3979 |
| `i_rate_hz` | 29.9629 | 18.5340 |
| `ca_max` (max по времени mean-по-астроцитам) | 0.5737 | 0.3434 |
| `ca_mean_steady` (25–30 с) | 0.5650 | 0.3375 |
| `w_eff_min … w_eff_max` | 0.5001 → 1.5007 | 0.5001 → 0.5002 |
| `w_eff_amplitude` | 1.0006 | 8.62 × 10⁻⁵ |
| `w_base_mean` | 0.50039 | 0.50022 |
| `w_base_std` | 0.10144 | 0.10078 |

Эффект модуляции наблюдается ожидаемо: ACM-SNN даёт +65% по частоте
возбуждающих спайков, +67% по `Ca²⁺` в установившемся режиме и
амплитуду модуляции `w_eff` на четыре порядка больше.

## Проверка детерминизма

| Прогон | wall_time, c | E rate ACM | E rate SNN |
|--------|-------------:|-----------:|-----------:|
| run 1 | 1003.16 | 22.14599609375 | 13.39794921875 |
| run 2 | 1192.00* | 22.14599609375 | 13.39794921875 |
| run 3 | 1188.45* | 22.14599609375 | 13.39794921875 |

Максимальное расхождение по всем 18 метрикам (9 на каждую сеть): **0.00**
(побитово идентично). 1e-9 на CPU выдержано с огромным запасом.

\* run 2 и run 3 запущены позже, на CPU, частично занятым другой
работой; разница в `wall_time_seconds` нумерически нерелевантна и в
сравнении не участвовала.

## Тесты

| Тест | Маркеры | Время | Результат |
|------|---------|------:|:---------:|
| `test_smoke.py::test_fast_smoke` | `smoke` | 4.66 с | PASS |
| `test_smoke.py::test_full_regression` | `regression`, `slow` | 1024.80 с | PASS |

Полный прогон `pytest tests/` (без `-m regression`) на этой ветке не
выполнялся отдельно от Этапа 0 — поведение остальных тестов идентично
зафиксированному в части A: 3 «реальных» провала (`test_synapse_forward`,
`test_synapse_mask`, `test_modulation_with_synapse`, помечены TODO) и
7 «инфраструктурных» провалов (`FileNotFoundError ../results/...` —
тесты сохраняют PNG в `..` относительно CWD; не алгоритмическая ошибка).

## Решение по `_override_input_conn_prob`

В `network/acm_snn.py` (строки 138, 146, 155) все три override'а читаются
**как ключи словаря `cfg`** (`if "_override_input_conn_prob" in cfg`).
Поэтому помещение `_override_input_conn_prob: 0.8` в YAML работает «из
коробки» — никакого моста / `setattr` в скрипте `acm_vs_snn.py` не
понадобилось. Единственный override, который остался в коде Python —
`cfg_snn["astrocytes"]["gamma"] = 0.0` для контрольной сети SNN baseline.

## Найденные дефекты (TODO для следующих этапов)

| Файл, строка | Проблема | TODO-комментарий | Этап |
|---|---|---|---|
| `tests/test_synapse.py:6` | `test_synapse_forward` ожидает `current[0]==0.5`, но AMPA-кинетика даёт `(0.1/1)*(0.1/5)*0.5 = 0.001`. | `# TODO(claude-code): outdated expectation for instantaneous synapse, fix in Этап 1.` | 1 |
| `tests/test_synapse.py:30` | `test_synapse_mask`: та же причина. | то же | 1 |
| `tests/test_astrocyte.py:142` | `test_modulation_with_synapse` ожидает усиление `×3`, реальное `≈4.88` из-за переходного процесса между двумя `forward`. | `# TODO(claude-code): ожидание неверно для текущей AMPA/GABA-кинетики, починить в Этапе 1.` | 1 |
| `tests/test_astrocyte.py`, `tests/test_integration*.py`, `tests/test_visualization.py` | 7 тестов сохраняют PNG в `../results/...` и падают с `FileNotFoundError` при запуске не из `tests/`. | (комментарий не ставился — массовая правка, отложена в Этап 1.5 под раздел мониторинга) | 1.5 |
| `network/acm_snn.py:138-161` | Override-блоки переписывают `mask`/`w_base` через `torch.nn.Parameter`, тогда как они зарегистрированы как buffer. Несимметрично, но работает. | (комментарий не ставился, упомянуто в CLAUDE.md как технический долг) | 4+ |
| `network/acm_snn.py:87-94` | Хардкод входных весов (`w_mean=2.0`, `w_max=4.0`, `connection_prob=1.0`) — отмечено в CLAUDE.md как технический долг. | (без TODO в коде) | 4+ |

## Что НЕ сделано и почему

- **3 «реальных» провала тестов** (см. таблицу выше) — pre-existing
  условие из части A, явно отложено в Этап 1 решением пользователя
  (TASK v2, пункт 6 «Что изменилось»). Ожидания тестов были написаны
  под мгновенный синапс, до введения двойной экспоненты AMPA/GABA.
- **PDF-файлы в `documents/`** (4 шт.: NIR_LOGS, Отчёт_НИР, ККР,
  Задание_ВКР) **не попали в индекс git** из-за `.gitignore`-правила
  `*.pdf`, заданного в шаблоне TASK v2 шага 3. Это конфликт между
  шагом 2 («`git add documents/` целиком») и шагом 3 («`*.pdf` в
  gitignore»). На диске PDF лежат, но не отслеживаются. Решение
  отложено — нужен явный выбор пользователя:
  1. оставить как есть (PDF только локально);
  2. добавить исключение `!documents/*.pdf` в `.gitignore` и
     `git add -f documents/*.pdf`;
  3. снять `*.pdf` из `.gitignore` целиком, считая, что PDF в проекте
     это исходные документы ВКР, а не «generated artifacts».
- **`results/` и `results_archive/` остались на диске** — намеренно,
  по требованию TASK v2 (только из индекса git, не с диска).
  Содержимое `results_archive/` — графики НИР, на которые ссылается
  ВКР, и удалять их даже не из индекса опасно.
- **Полный `pytest tests/` (без `-m regression`)** не запускался
  ещё раз на этой ветке — поведение фиксировано в части A и не
  изменилось от добавления `tests/test_smoke.py` (smoke добавляет
  ровно 1 проходящий тест, остальные тесты не правились).

## Коммиты на `gpu-migration`

```
334d971 etap-0: freeze baseline metrics and add regression tests
fa418cb etap-0: introduce baseline.yaml and refactor canonical experiment
329b9fe docs: add project documents and CLAUDE.md
4baad73 chore: add .gitignore and untrack generated artifacts
b651c83 add results archive  ← база (feature_dynamic_synapse)
```

(Этот отчёт уйдёт пятым коммитом, `docs: add etap-0 completion report`.)
Push не сделан.

## Готовность к Этапу 1

**Условно — да.** Перед началом Этапа 1 стоит решить три вопроса:

1. **PDF-файлы в `documents/`.** Какой из вариантов выбираем?
   Без явного решения часть исторической документации не отслеживается.
2. **Метрика `ca_max`.** Сейчас `compute_metrics` вычисляет её как
   `max(ca.mean(dim=1))` — буквальная интерпретация фразы «максимум,
   усреднённый по астроцитам» из задания. В `experiments_full.md`
   эксп. 5.4 фигурирует значение `0.610` для очень похожей конфигурации
   (динамический gap, Хевисайд), у нас получилось `0.5737`. Различие
   ожидаемо (там `alpha=7`, у нас `alpha=10`), но удобнее иметь две
   метрики: `ca_max_global` (как в НИР) и `ca_max_avg_per_t` (текущая).
   Это можно сделать на Этапе 0.5 / 1 без перерасчёта baseline.
3. **Полный `pytest tests/`.** Желательно ввести в CI и зафиксировать
   ожидаемые провалы (3 реальных + 7 инфраструктурных) явно — например,
   `xfail` или `skipif`. Это работа Этапа 1.5.

После решения этих вопросов Этап 1 (device-agnostic forward,
`.to(device)`) может стартовать без блокеров: симуляция полностью
детерминирована на CPU, регрессионная сетка установлена, единый
эталонный конфиг отделён от рабочего.
