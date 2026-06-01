# PATCH-GPU-02a — Фаза 1A fix-up + CPU baseline reproducibility check

> **Тип:** двухсекционный патч. Section 1 — фикс существующего теста.
> Section 2 — диагностический прогон существующей CPU-регрессии.
>
> **Цель:** (1) закрыть Фазу 1A зелёным с двухуровневым порогом,
> (2) установить, проходит ли `test_full_regression` на текущем HEAD
> + torch 2.11.0+cu128 CPU, и при необходимости — переэталонировать.
>
> **Изменения в production-коде:** нет.
> **Артефакты:** правка `tests/test_gpu_regression_singlestep.py` (per-tensor tol),
> stdout прогона `test_full_regression` на CPU, опциональный новый
> `baseline_metrics.json` (только если будет принято решение
> переэталонировать).
>
> **Stop-чекпоинт:** один жёсткий после Section 2. Не идти ни в
> PATCH-GPU-02b (GPU canonical), ни в переэталонирование без явного
> «иду дальше».

---

## 0. Контекст

После PATCH-GPU-01 у нас:

- Phase 0 smoke на cuda: PASS, ~2.4 мс/шаг, всё на cuda, без NaN/Inf.
- Phase 1A single-step (100 шагов, abs_tol=1e-6): 37/41 тензоров
  bit-exact, 4 FAIL с `max_abs = 3.815e-06` — ровно 1 ULP в float32
  для значений ~1. Все 4 — в `syn_input_*.{I_syn, x_rise}`.
- Причина: float-редукция cuBLAS в плотном mat-vec (input conn_prob=0.8,
  w_mean=2.0) даёт разные младшие биты на CPU vs GPU. Это
  **корректное** поведение float32, не баг.

**Решение:** двухуровневый порог.

- `1e-6` strict — для всех буферов и параметров, не задействующих
  плотный mat-vec в forward.
- `1e-4` relaxed — для `syn_input_exc.{I_syn, x_rise}` и
  `syn_input_inh.{I_syn, x_rise}` (×25 запаса от наблюдаемого 1 ULP,
  с расчётом на накопление при более длинных прогонах).

**Дополнительный риск, выявленный в разведке:**

- baseline_metrics.json снят на torch 2.10.0+cpu (Этап 0,
  git_commit=792e6fbd), сейчас HEAD=9f70ef5 + torch 2.11.0+cu128.
- Между этими точками — патчи Этапа 8 (block2d, topographic,
  direct_poisson), изолированные флагами, но регрессия с этого
  момента не прогонялась.
- Последний подтверждённый PASS `test_full_regression` на CPU — на
  коммите b3e1bd8 (Этап 2).
- Это пять месяцев без регрессионного контроля.

**Чтобы PATCH-GPU-02b (GPU canonical) имел чистый смысл, нам нужно
сначала на тех же входных условиях прогнать `test_full_regression`
на CPU + torch 2.11.** Если PASS — переходим к GPU. Если FAIL —
переэталонируем на текущем HEAD+CPU+torch 2.11 и потом GPU.

---

## Section 1 — Правка теста `test_gpu_regression_singlestep.py`

### 1.1. Цель правки

Заменить плоский порог `ABS_TOL = 1e-6` на per-tensor словарь.
Поведение: для каждого тензора в state_dict — лукап по имени,
fallback на strict если имени нет в словаре.

### 1.2. Конкретные правки

Файл: `tests/test_gpu_regression_singlestep.py`

#### Правка 1.2.1 — заменить константу `ABS_TOL`

**Удалить строку:**
```python
ABS_TOL = 1e-6
```

**Вставить вместо неё:**
```python
# Двухуровневый порог:
#   - strict (1e-6) для буферов и параметров, не задействующих
#     плотный mat-vec в forward;
#   - relaxed (1e-4) для кинетических буферов input-синапсов, где
#     mat-vec по плотной матрице (conn_prob=0.8, w_mean=2.0) даёт
#     различия в порядке float-редукции cuBLAS vs CPU.
#
# Обоснование relaxed=1e-4: ×25 запаса от наблюдаемого 1 ULP
# (3.815e-6) в Phase 1A — с расчётом на накопление при более
# длинных прогонах и более плотных входах. Всё ещё на 4 порядка
# ниже значимости для нейрофизиологических метрик.
ABS_TOL_STRICT = 1e-6
ABS_TOL_RELAXED = 1e-4

# Имена тензоров в state_dict, для которых применяется relaxed-порог.
# Совпадение по точному имени (без wildcard) — список явный, чтобы
# любое новое расхождение было заметно сразу.
RELAXED_TENSORS = frozenset({
    "syn_input_exc.I_syn",
    "syn_input_exc.x_rise",
    "syn_input_inh.I_syn",
    "syn_input_inh.x_rise",
})


def _tol_for(name: str) -> float:
    """Per-tensor абсолютный порог."""
    return ABS_TOL_RELAXED if name in RELAXED_TENSORS else ABS_TOL_STRICT
```

#### Правка 1.2.2 — обновить `_compare_state_dicts`

**Заменить строку:**
```python
        passed = max_abs <= ABS_TOL
```

**На:**
```python
        passed = max_abs <= _tol_for(name)
```

#### Правка 1.2.3 — обновить `_print_diff_table`

**Заменить строку:**
```python
    print(f"Summary: {n_pass}/{n_total} tensors within tol={ABS_TOL:.0e}")
```

**На:**
```python
    print(
        f"Summary: {n_pass}/{n_total} tensors within tol "
        f"(strict={ABS_TOL_STRICT:.0e}, relaxed={ABS_TOL_RELAXED:.0e} "
        f"for {len(RELAXED_TENSORS)} input-synapse kinetic buffers)"
    )
```

#### Правка 1.2.4 — обновить header таблицы (чтобы видеть применённый порог)

**Найти блок:**
```python
    print(f"{'tensor':<60} {'max_abs':>12} {'max_rel':>12}  status")
    print("-" * 100)
    for name, max_abs, max_rel, passed in rows:
        status = "OK" if passed else "FAIL"
        print(f"{name:<60} {max_abs:>12.3e} {max_rel:>12.3e}  {status}")
```

**Заменить на:**
```python
    print(f"{'tensor':<60} {'max_abs':>12} {'max_rel':>12} {'tol':>10}  status")
    print("-" * 110)
    for name, max_abs, max_rel, passed in rows:
        status = "OK" if passed else "FAIL"
        tol = _tol_for(name)
        print(
            f"{name:<60} {max_abs:>12.3e} {max_rel:>12.3e} "
            f"{tol:>10.1e}  {status}"
        )
```

#### Правка 1.2.5 — обновить сообщение в `pytest.fail`

**Найти:**
```python
    if failures:
        msg_lines = [
            f"\n{len(failures)} tensors exceed abs_tol={ABS_TOL:.0e}:",
        ]
        for name, max_abs, max_rel, _ in failures:
            msg_lines.append(
                f"  - {name}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
            )
        pytest.fail("\n".join(msg_lines))
```

**Заменить на:**
```python
    if failures:
        msg_lines = [
            f"\n{len(failures)} tensors exceed per-tensor tolerance:",
        ]
        for name, max_abs, max_rel, _ in failures:
            tol = _tol_for(name)
            msg_lines.append(
                f"  - {name}: max_abs={max_abs:.3e} > {tol:.1e}, "
                f"max_rel={max_rel:.3e}"
            )
        pytest.fail("\n".join(msg_lines))
```

#### Правка 1.2.6 — обновить docstring модуля и теста

**Найти в шапке файла:**
```
Цель: убедиться, что 100 шагов на cuda дают state_dict, идентичный
CPU-эталону, с порогом max_abs_diff ≤ 1e-6 поэлементно.
```

**Заменить на:**
```
Цель: убедиться, что 100 шагов на cuda дают state_dict, идентичный
CPU-эталону, с двухуровневым порогом:
    - strict 1e-6 для основной массы тензоров;
    - relaxed 1e-4 для syn_input_*.{I_syn, x_rise} (плотный mat-vec
      даёт расхождение в порядке float-редукции cuBLAS, ~1 ULP).
```

### 1.3. Запуск после правок

```powershell
cd D:\Fyodor\astro_snn
.venv\Scripts\python.exe -m pytest tests/test_gpu_regression_singlestep.py -v -s
```

**Ожидание:** PASS.

Если по какой-то причине FAIL — значит relaxed-порог 1e-4 недостаточен.
Это маловероятно (наблюдали 3.815e-6, запас 25×), но если случится —
stop, прислать stdout, обсудим.

---

## Section 2 — CPU baseline reproducibility check

### 2.1. Цель

Прогнать существующий `test_full_regression` (CPU, 400k шагов, ~52 мин)
на текущем HEAD + torch 2.11.0+cu128 CPU. Установить, воспроизводится
ли `baseline_metrics.json` от Этапа 0 (torch 2.10).

### 2.2. Команда

```powershell
cd D:\Fyodor\astro_snn

# Логирование stdout в файл — критично, прогон длинный, не хочется
# потерять. -s гарантирует вывод print()-ов из run_canonical.
.venv\Scripts\python.exe -m pytest tests\test_smoke.py::test_full_regression -v -s -m "regression" `
    2>&1 | Tee-Object -FilePath results\etap_gpu\phase1b_cpu_repro_stdout.txt
```

### 2.3. Контроль выполнения

- Wall-time ожидаемый: ~50–55 мин (эталонный был 52 мин на CPU).
- На каждый из двух прогонов (acm_snn, snn_baseline) `run_canonical`
  должен напечатать `[INFO] Using device: cpu` — это нам важно
  зафиксировать, что прогон шёл именно на CPU.
- Если ноутбук уйдёт в sleep — прогон оборвётся. Нужно либо
  держать машину активной, либо запустить через `Start-Process`
  с фоновым процессом и мониторить через `Get-Content -Wait`.

### 2.4. Что прислать после прогона

1. **Полный stdout** (файл `phase1b_cpu_repro_stdout.txt`).
2. **Exit code** pytest.
3. **Wall-time** (pytest сам напечатает в конце).
4. **Краткая таблица расхождений**, если test FAIL:
   - Для каждой из 18 метрик: `expected`, `actual`, `abs_diff`, `rel_diff`.
   - Это нужно для решения «принимаем дрейф / переэталонируем».

   Команду на extract можно сформировать так (если test FAIL,
   pytest напечатает первое расхождение и упадёт; чтобы увидеть
   все 18 — нужен отдельный helper):

   ```powershell
   # ТОЛЬКО ЕСЛИ FAIL — extract всех 18 метрик через minimal-скрипт
   .venv\Scripts\python.exe - <<EOF
   import json
   from pathlib import Path
   from experiments.acm_vs_snn import run_canonical
   ROOT = Path(".").resolve()
   expected = json.loads((ROOT / "baseline_metrics.json").read_text(encoding="utf-8"))["metrics"]
   actual = run_canonical(seed=42)
   print(f"\n{'net':<14}{'metric':<20}{'expected':>16}{'actual':>16}{'abs_diff':>14}{'rel_diff':>14}")
   print("-" * 94)
   for net in ("acm_snn", "snn_baseline"):
       for key, v_exp in expected[net].items():
           v_act = actual[net][key]
           diff = abs(v_act - v_exp)
           rel = diff / max(abs(v_exp), 1e-12)
           print(f"{net:<14}{key:<20}{v_exp:>16.6e}{v_act:>16.6e}{diff:>14.3e}{rel:>14.3e}")
   EOF
   ```

   ВАЖНО: этот extract-скрипт сам делает ещё один полный прогон
   (~52 мин). Поэтому запускать его **только** если test FAIL и
   мне нужна полная таблица для решения. Если test PASS — extract
   не нужен.

### 2.5. Возможные исходы и действия

#### Исход A — PASS

Эталон валиден на torch 2.11 CPU. Stop-чекпоинт, я анализирую
stdout, потом пишу PATCH-GPU-02b (GPU canonical против того же
эталона).

#### Исход B — FAIL с малыми расхождениями (rel < 1e-3 для всех метрик)

Скорее всего это дрейф torch 2.10 → 2.11 (изменения в Generator-state
или в реализации операций). Stop-чекпоинт, я анализирую таблицу
расхождений. Решение по варианту, который ты уже выбрал —
**переэталонировать на текущем HEAD+CPU+torch 2.11**. Это будет
отдельный мини-PATCH (`PATCH-GPU-02a-retal`) на пересохранение
JSON-а с обновлёнными метаданными.

#### Исход C — FAIL с большими расхождениями (rel > 1e-3 для хотя бы одной метрики)

Это уже не numeric drift, это **сдвиг default pathway** где-то
между Этапом 2 и текущим HEAD. Несмотря на то, что патчи Этапа 8
изолированы флагами — что-то всё равно протекло. Stop, не
переэталонировать, не принимать. Нужна отдельная диагностика
(git bisect между Этапом 2 и HEAD на CPU, без torch upgrade).

#### Исход D — FAIL с NaN/Inf или exception

Серьёзный регресс. Stop, диагностика по traceback.

### 2.6. Чего НЕ делать

- Не запускать GPU-прогон сейчас. Сначала CPU validates against эталон.
- Не пересохранять `baseline_metrics.json` автоматически, даже если FAIL.
- Не править `run_canonical`, `acm_vs_snn.py`, `acm_snn.py`,
  `astrocyte.py`, `synapse.py` ни на одну строку.
- Не коммитить ничего. Тест из Section 1 остаётся untracked.
- Не запускать regression_block2d параллельно — это лишний час wall.

---

## 3. Сводный чек-лист исполнения

- [ ] Section 1: 6 правок в `tests/test_gpu_regression_singlestep.py`
      применены.
- [ ] `pytest tests/test_gpu_regression_singlestep.py -v -s` → PASS.
- [ ] Section 2: `test_full_regression` запущен на CPU, stdout
      сохранён в `results/etap_gpu/phase1b_cpu_repro_stdout.txt`.
- [ ] Зафиксирован wall-time прогона.
- [ ] Зафиксирован exit code pytest.
- [ ] Если FAIL — extract-скрипт §2.4 запущен, **полная таблица
      18 метрик** приложена.
- [ ] Stop, ничего больше не запускать.

---

## 4. После анализа исхода Section 2

Я смотрю результаты и пишу один из трёх следующих документов:

- **Исход A (PASS):** PATCH-GPU-02b — GPU canonical против
  существующего эталона.
- **Исход B (малый дрейф):** PATCH-GPU-02a-retal — переэталонирование
  на текущем HEAD+CPU+torch 2.11. Затем PATCH-GPU-02b против нового
  эталона.
- **Исход C (большой дрейф):** PATCH-GPU-02a-bisect — диагностика
  через git bisect, без перехода на GPU до устранения регресса.

---

## 5. Git state по итогам PATCH-GPU-02a

**Untracked** (новое):
- `results/etap_gpu/phase1b_cpu_repro_stdout.txt`

**Modified** (после Section 1):
- `tests/test_gpu_regression_singlestep.py` (был untracked после
  PATCH-GPU-01, остаётся untracked, но содержимое изменилось)

Никаких коммитов, никаких push. Это сохраняется до сводного
merge-патча в конце GPU-валидации.
