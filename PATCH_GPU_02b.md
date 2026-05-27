# PATCH-GPU-02b — GPU canonical reproducibility + CPU 2.11 isolated drift

> **Цель:** замкнуть GPU-валидацию по трём направлениям:
> (1) воспроизводимость GPU между прогонами (двойной прогон на cuda,
> попарное сравнение 18 метрик),
> (2) измерить изолированный дрейф torch 2.10 CPU → torch 2.11 CPU,
> (3) внедрить pre-flight device assertion как структурный фикс
> против нарушения протокола, обнаруженного в PATCH-GPU-02a.
>
> **Изменения в production-коде:** 3 строки в
> `experiments/acm_vs_snn.py` (расширение сигнатуры `run_canonical`,
> аддитивно, default-поведение не меняется).
> **Новые файлы:** `tests/_device_assert.py`,
> `tests/test_gpu_canonical_repro.py`,
> `tests/test_cpu_canonical_repro.py`.
> **Wall-time:** Section 2 ~60 мин, Section 3 ~52 мин,
> суммарно ~110 мин последовательно.
>
> **Stop-чекпоинты:** два жёстких.
> - после Section 2 (GPU reproducibility), решение о Section 3;
> - после Section 3 (CPU 2.11), решение о PATCH-GPU-02c (block2d).

---

## 0. Контекст и почему именно так

### 0.1. Что мы уже знаем

- `baseline_metrics.json` (torch 2.10 CPU, Этап 0) воспроизводится
  в пределах `1e-6` на (torch 2.11 + cu128 + cuda:0, HEAD Этапа 8).
  Это **transitivity-аргумент**: и торч-апгрейд, и CPU→GPU, и
  пять месяцев правок default pathway в сумме дают дрейф `< 1e-6`.
- Section 1 PATCH-GPU-02a (двухуровневый порог в Phase 1A) — PASS,
  41/41 тензоров.

### 0.2. Что нужно ещё установить

**(a) GPU reproducibility.** Из transitivity-аргумента известно,
что GPU 2.11 близок к CPU 2.10. Это **не означает**, что два
независимых прогона на GPU дают одинаковый результат. Если cuBLAS
использует `cublasGemmEx` с auto-выбором алгоритма, выбор может
зависеть от состояния hardware (температура, текущая загрузка
SM-блоков). Для всех будущих экспериментов (Этап 9 continual
learning, Gordleeva-scale) **обязательно** иметь воспроизводимость
GPU↔GPU в пределах того же порога, иначе ни одна метрика «эффекта
астроцитарной модуляции» не сможет быть отличена от run-to-run
шума.

**(b) Изолированный дрейф torch 2.10 → 2.11 CPU.** Полезно для двух
целей: для ВКР (фраза в методологии: «эталон совместим с torch 2.11
без переэталонирования»), и для будущих обновлений torch (точка
отсчёта для понимания, как минорные апгрейды влияют на нумерику).

**(c) Pre-flight device assertion.** В PATCH-GPU-02a исполнитель
запустил тест с `runtime.device: auto`, что на машине с cuda
автоматически дало cuda:0. Это произошло, потому что в тесте не
было явной проверки фактического устройства. На этом этапе мы
вводим **архитектурный механизм**, который не даст повторить
ошибку: helper `tests/_device_assert.py`, который во всех GPU/CPU
тестах вызывается **до** длинного прогона и валит тест за 0.01с,
если устройство не то.

### 0.3. Правка в production: почему 3 строки

В Section 2 нам нужно из теста принудительно прогнать
`run_canonical` на cuda. Текущая сигнатура — `run_canonical(seed=42,
_return_history=False)`, device читается из конфига.

Студент выбрал вариант «добавить device= в run_canonical».
Реализация — **минимально-инвазивная**: новый kwarg `device=None`,
если не None — он переписывает `cfg["runtime"]["device"]` перед
вызовом `resolve_device`. Default-поведение (device читается из
конфига) сохраняется bit-exact. Все существующие call-sites
(`tests/test_smoke.py::test_full_regression`, `main()`) продолжают
работать без правок.

### 0.4. Что НЕ делаем

- Не трогаем `acm_snn.py`, `astrocyte.py`, `synapse.py`,
  `network/*` — production вычислительного ядра не меняется.
- Не переэталонируем `baseline_metrics.json` — он валиден.
- Не трогаем block2d (это PATCH-GPU-02c).
- Не запускаем `regression_block2d` маркер.

---

## Section 1 — Pre-flight device assertion helper

### 1.1. Новый файл `tests/_device_assert.py`

Создать файл с этим содержимым (underscore prefix — намёк pytest
не пытаться собирать его как тестовый модуль):

```python
"""Helper for asserting actual compute device in GPU/CPU regression tests.

Использование:
    from tests._device_assert import assert_device_is, ensure_runtime_device

    @pytest.fixture
    def cfg_gpu(baseline_cfg):
        return ensure_runtime_device(baseline_cfg, "cuda")

    def test_something(cfg_gpu):
        net = build_net(cfg_gpu)
        assert_device_is(net, "cuda")  # валит за миллисекунды если CPU
        ...

Мотивация: PATCH-GPU-02a показал, что текстовых reminder-ов
«запустить на GPU/CPU» недостаточно — runtime.device='auto' молча
выбирает доступное устройство. Этот helper делает выбор явным и
проверяемым.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn


_VALID_DEVICES = frozenset({"cpu", "cuda"})


def ensure_runtime_device(cfg: dict[str, Any], device: str) -> dict[str, Any]:
    """Вернуть deep-copy cfg с runtime.device = {device}.

    Не модифицирует входной cfg in-place. Если device='cpu' и
    cuda недоступна — это не ошибка (cpu всегда доступен). Если
    device='cuda' и cuda недоступна — RuntimeError немедленно.
    """
    if device not in _VALID_DEVICES:
        raise ValueError(
            f"ensure_runtime_device: device must be one of {_VALID_DEVICES}, "
            f"got {device!r}"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "ensure_runtime_device: cuda requested but torch.cuda.is_available() "
            "returned False. Cannot run GPU test."
        )

    new_cfg = copy.deepcopy(cfg)
    new_cfg.setdefault("runtime", {})["device"] = device
    return new_cfg


def assert_device_is(module: nn.Module, expected: str) -> None:
    """Проверить, что все тензоры в `module.state_dict()` лежат на
    устройстве типа `expected` ('cpu' или 'cuda').

    Падает с понятным сообщением, перечисляя первые 5 тензоров не
    на ожидаемом устройстве. Время выполнения — миллисекунды
    (без synchronize, без аллокаций).
    """
    if expected not in _VALID_DEVICES:
        raise ValueError(
            f"assert_device_is: expected must be one of {_VALID_DEVICES}, "
            f"got {expected!r}"
        )

    misplaced: list[tuple[str, str]] = []
    for name, tensor in module.state_dict().items():
        if tensor.device.type != expected:
            misplaced.append((name, str(tensor.device)))
            if len(misplaced) >= 5:
                break

    if misplaced:
        details = "\n".join(
            f"  - {name}: on {dev}, expected {expected}"
            for name, dev in misplaced
        )
        raise AssertionError(
            f"assert_device_is: {len(misplaced)}+ tensors not on {expected!r}:\n"
            f"{details}"
        )


def assert_canonical_ran_on(device: str, stdout: str) -> None:
    """Проверить по stdout, что run_canonical напечатал ожидаемое устройство.

    Парсит строку '[INFO] Using device: {device}' и сравнивает с
    expected. Падает с понятным сообщением, если строка отсутствует
    или содержит другое устройство.

    Используется в тестах, которые гоняют run_canonical через
    pytest capsys / capfd для пост-проверки.
    """
    if device not in _VALID_DEVICES:
        raise ValueError(
            f"assert_canonical_ran_on: device must be one of {_VALID_DEVICES}, "
            f"got {device!r}"
        )

    marker = "[INFO] Using device:"
    matching_lines = [
        line.strip() for line in stdout.splitlines() if marker in line
    ]
    if not matching_lines:
        raise AssertionError(
            f"assert_canonical_ran_on: marker {marker!r} not found in stdout. "
            f"Cannot verify device. First 500 chars of stdout:\n{stdout[:500]}"
        )

    for line in matching_lines:
        # Формат: '[INFO] Using device: cuda:0' или '[INFO] Using device: cpu'
        # Берём всё после ':' и проверяем, что начинается с expected device type.
        device_str = line.split(marker, 1)[1].strip()
        if not device_str.startswith(device):
            raise AssertionError(
                f"assert_canonical_ran_on: expected device starting with "
                f"{device!r}, but run_canonical reported {device_str!r}. "
                f"Full line: {line!r}"
            )
```

### 1.2. Минимальная правка в `experiments/acm_vs_snn.py`

Файл: `experiments/acm_vs_snn.py`, функция `run_canonical`,
строки 110–140.

#### Правка 1.2.1 — расширить сигнатуру

**Найти:**
```python
def run_canonical(seed=42, _return_history=False):
```

**Заменить на:**
```python
def run_canonical(seed=42, _return_history=False, device=None):
```

#### Правка 1.2.2 — обновить docstring (вставить новый параметр после `seed`)

**Найти:**
```python
    Parameters
    ----------
    seed : int
        Начальный seed для всех источников рандома.
    _return_history : bool
        Если True — дополнительно вернуть `history` обеих сетей и сами сети
        (используется при построении графиков в main()).
```

**Заменить на:**
```python
    Parameters
    ----------
    seed : int
        Начальный seed для всех источников рандома.
    _return_history : bool
        Если True — дополнительно вернуть `history` обеих сетей и сами сети
        (используется при построении графиков в main()).
    device : str or None
        Если задан ('cpu' или 'cuda') — override `runtime.device` в конфиге.
        Если None (default) — используется значение из конфига как было.
        Аддитивно: при device=None поведение не меняется.
```

#### Правка 1.2.3 — применить override перед resolve_device

**Найти:**
```python
    config = load_config(BASELINE_CFG)
    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]

    device = resolve_device(config.get("runtime", {}).get("device", "auto"))
    print(f"[INFO] Using device: {device}")
```

**Заменить на:**
```python
    config = load_config(BASELINE_CFG)
    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]

    # device-override: если передан явный device, перезаписать
    # runtime.device в локальной копии конфига до resolve_device.
    if device is not None:
        config.setdefault("runtime", {})["device"] = device

    device = resolve_device(config.get("runtime", {}).get("device", "auto"))
    print(f"[INFO] Using device: {device}")
```

**Внимание:** имя локальной переменной `device` перекрывается с
именем аргумента — это сделано намеренно. После строки `device =
resolve_device(...)` `device` становится результатом resolve
(`torch.device`), и дальше используется как раньше. До этой строки
`device` — это передаваемый `str|None` или `None`. Можно бы было
переименовать в `device_override`, но я выбираю минимальную
правку — три строки, без переименований.

### 1.3. Проверка после правок Section 1

```powershell
cd D:\Fyodor\astro_snn

# 1. Syntax check на модифицированном файле
.venv\Scripts\python.exe -m py_compile experiments\acm_vs_snn.py

# 2. Helper-модуль импортируется без ошибок
.venv\Scripts\python.exe -c "from tests._device_assert import assert_device_is, ensure_runtime_device, assert_canonical_ran_on; print('OK')"

# 3. Существующий test_full_regression не должен сломаться от
#    добавления нового kwarg — проверяем collect-only
.venv\Scripts\python.exe -m pytest tests/test_smoke.py::test_full_regression --collect-only -q

# 4. Phase 1A regression всё ещё PASS
.venv\Scripts\python.exe -m pytest tests/test_gpu_regression_singlestep.py -v -s
```

Ожидание: все 4 команды зелёные. Если что-то падает — stop, прислать.

---

## Section 2 — GPU canonical reproducibility (двойной прогон)

### 2.1. Цель

Прогнать `run_canonical(device="cuda")` дважды подряд в одном
процессе. Сравнить два полученных набора по 18 метрик. Порог
**`abs_tol=1e-6, rel_tol=1e-6`** (тот же, что у CPU-эталона —
если GPU воспроизводимость хуже CPU, это нужно знать).

Это **внутри-процессная** воспроизводимость. Между процессами
(разные запуски Python) она может быть хуже из-за initialization
of CUDA generator state — это отдельный вопрос, на этом этапе не
закрываем.

### 2.2. Новый файл `tests/test_gpu_canonical_repro.py`

```python
"""GPU canonical reproducibility test (PATCH-GPU-02b, Section 2).

Запускает run_canonical(device='cuda') ДВАЖДЫ подряд в одном
процессе. Сравнивает 18 метрик между прогонами с порогом 1e-6.

Назначение: установить, что run-to-run на GPU стабилен — обязательное
условие для всех будущих экспериментов (Этап 9, Gordleeva-scale).

Wall-time: ~60 минут (два прогона по ~30 мин).

Запуск:
    .venv\\Scripts\\python.exe -m pytest tests/test_gpu_canonical_repro.py -v -s -m gpu_regression_long
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests._device_assert import assert_canonical_ran_on

pytestmark = [pytest.mark.gpu_regression_long, pytest.mark.slow]


REPO_ROOT = Path(__file__).resolve().parent.parent
ABS_TOL = 1e-6
REL_TOL = 1e-6


@pytest.fixture(scope="module")
def cuda_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return True


def test_gpu_canonical_reproducibility(cuda_available, capfd):
    """Два независимых прогона run_canonical на cuda → сравнение 18 метрик."""
    from experiments.acm_vs_snn import run_canonical

    # --- Run 1 ---
    print("\n=== GPU canonical run #1 ===")
    result1 = run_canonical(seed=42, device="cuda")

    # Перехватить stdout до сих пор и убедиться, что прогон шёл
    # на cuda. capfd.readouterr() возвращает накопленный output
    # с момента старта теста и сбрасывает буфер.
    captured1 = capfd.readouterr()
    print(captured1.out, end="")  # пробросить обратно в stdout
    assert_canonical_ran_on("cuda", captured1.out)

    # --- Run 2 ---
    print("\n=== GPU canonical run #2 ===")
    result2 = run_canonical(seed=42, device="cuda")

    captured2 = capfd.readouterr()
    print(captured2.out, end="")
    assert_canonical_ran_on("cuda", captured2.out)

    # --- Сравнение ---
    print("\n=== GPU run-to-run diff ===")
    print(f"{'net':<14}{'metric':<20}{'run1':>16}{'run2':>16}{'abs_diff':>14}{'rel_diff':>14}  status")
    print("-" * 110)

    failures = []
    for net in ("acm_snn", "snn_baseline"):
        for key, v1 in result1[net].items():
            v2 = result2[net][key]
            diff = abs(v2 - v1)
            rel = diff / max(abs(v1), 1e-12)
            passed = (diff <= ABS_TOL) or (rel <= REL_TOL)
            status = "OK" if passed else "FAIL"
            print(
                f"{net:<14}{key:<20}{v1:>16.6e}{v2:>16.6e}"
                f"{diff:>14.3e}{rel:>14.3e}  {status}"
            )
            if not passed:
                failures.append((net, key, v1, v2, diff, rel))

    print(
        f"\nWall-time: run1={result1['wall_time_seconds']}s, "
        f"run2={result2['wall_time_seconds']}s"
    )

    if failures:
        msg = [f"GPU run-to-run drift exceeds tol (abs={ABS_TOL:.0e}, rel={REL_TOL:.0e}):"]
        for net, key, v1, v2, diff, rel in failures:
            msg.append(
                f"  {net}.{key}: run1={v1:.6e}, run2={v2:.6e}, "
                f"abs={diff:.3e}, rel={rel:.3e}"
            )
        pytest.fail("\n".join(msg))
```

### 2.3. Регистрация маркера

Если в `pytest.ini` не зарегистрирован `gpu_regression_long` —
добавить:

```ini
markers =
    ...
    gpu_regression_long: long-running GPU regression tests (>30min wall)
```

И **обязательно** убедиться, что новый маркер исключён из дефолтного
`addopts`:

```ini
addopts = -m "not regression and not regression_block2d and not slow and not gpu_regression_long"
```

(если строка addopts уже была обновлена в предыдущих патчах —
проверить, что `gpu_regression_long` либо явно добавлен в исключения,
либо подпадает под `not slow` через `pytestmark`).

### 2.4. Запуск

```powershell
cd D:\Fyodor\astro_snn
.venv\Scripts\python.exe -m pytest tests/test_gpu_canonical_repro.py -v -s -m gpu_regression_long `
    2>&1 | Tee-Object -FilePath results\etap_gpu\phase2_gpu_repro_stdout.txt
```

### 2.5. Pre-flight контроль (выполнять до длинного прогона)

**ОБЯЗАТЕЛЬНО** перед запуском убедиться, что:

```powershell
# Sanity: cuda visible
.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print('cuda OK')"

# Sanity: helper импортируется
.venv\Scripts\python.exe -c "from tests._device_assert import assert_canonical_ran_on; print('helper OK')"

# Sanity: новый kwarg работает (БЫСТРАЯ проверка, не полный прогон)
.venv\Scripts\python.exe -c "from experiments.acm_vs_snn import run_canonical; import inspect; sig = inspect.signature(run_canonical); assert 'device' in sig.parameters; print('signature OK:', sig)"
```

Если все три зелёные — запускать длинный pytest.
Если какой-то падает — stop, прислать stdout, в Section 2 не идти.

### 2.6. Что прислать после Section 2

1. Полный stdout (файл `phase2_gpu_repro_stdout.txt`).
2. Exit code pytest.
3. Wall-time обоих прогонов (он напечатан в самом тесте + pytest).
4. Текстом — сводный вывод: «18/18 PASS» или «N/18 FAIL, max_abs=X».
5. **Не запускать** Section 3, пока я не дал OK.

### 2.7. Возможные исходы Section 2

**A: 18/18 PASS.** GPU run-to-run стабилен в пределах 1e-6.
Это сильный позитивный результат. Идём в Section 3.

**B: Часть FAIL, но `abs_diff` всё ещё ≤ 1e-3.** GPU
воспроизводимость хуже CPU. Это **ожидаемо** для сложного pipeline
с многими редукциями. Нужно зафиксировать как known limitation:
для всех будущих GPU-экспериментов планировать
multi-seed averaging (минимум 3 seed-а), чтобы run-to-run шум не
маскировал эффект. Не блокер, идём в Section 3.

**C: `abs_diff` > 1e-3.** Серьёзный недетерминизм. Stop, нужно
включать `torch.use_deterministic_algorithms(True)` и
переоценивать стратегию.

---

## Section 3 — CPU 2.11 isolated drift measurement

### 3.1. Цель

Прогнать **один** раз `run_canonical(device="cpu")` на текущем
torch 2.11.0+cu128 (в CPU-режиме). Сравнить с
`baseline_metrics.json` (torch 2.10 эталон). Измерить изолированный
дрейф torch 2.10 → 2.11 CPU.

Wall-time: ~52 мин.

### 3.2. Новый файл `tests/test_cpu_canonical_repro.py`

```python
"""CPU canonical reproducibility on torch 2.11 (PATCH-GPU-02b, Section 3).

Прогон run_canonical(device='cpu') на текущем torch 2.11.0+cu128.
Сравнение с baseline_metrics.json (снят на torch 2.10.0+cpu).

Назначение: измерить изолированный дрейф torch 2.10 → 2.11 CPU,
не смешивая его с CPU↔GPU расхождением. Используется для
документации (ВКР, методология).

Wall-time: ~52 минуты (один прогон, две сети).

Запуск:
    .venv\\Scripts\\python.exe -m pytest tests/test_cpu_canonical_repro.py -v -s -m gpu_regression_long
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._device_assert import assert_canonical_ran_on

pytestmark = [pytest.mark.gpu_regression_long, pytest.mark.slow]


REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_JSON = REPO_ROOT / "baseline_metrics.json"

# Двухуровневый порог:
#   strict — рассчитываем на близость к эталону;
#   relaxed — на случай минорного дрейфа между торч-версиями.
# Если все 18/18 окажутся под strict — отлично, можем закрыть.
# Если что-то между strict и relaxed — known torch-drift, документируем.
ABS_TOL_STRICT = 1e-6
ABS_TOL_RELAXED = 1e-3


def test_cpu_canonical_against_baseline(capfd):
    """Прогон run_canonical на CPU, сверка с baseline_metrics.json."""
    from experiments.acm_vs_snn import run_canonical

    assert BASELINE_JSON.exists(), f"{BASELINE_JSON} missing"
    expected = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))["metrics"]

    print("\n=== CPU canonical run on torch 2.11 ===")
    actual = run_canonical(seed=42, device="cpu")

    captured = capfd.readouterr()
    print(captured.out, end="")
    assert_canonical_ran_on("cpu", captured.out)

    print("\n=== CPU 2.11 vs baseline (torch 2.10) diff ===")
    print(f"{'net':<14}{'metric':<20}{'expected':>16}{'actual':>16}{'abs_diff':>14}{'rel_diff':>14}  status")
    print("-" * 110)

    over_strict = []
    over_relaxed = []
    for net in ("acm_snn", "snn_baseline"):
        for key, v_exp in expected[net].items():
            v_act = actual[net][key]
            diff = abs(v_act - v_exp)
            rel = diff / max(abs(v_exp), 1e-12)
            if diff <= ABS_TOL_STRICT or rel <= ABS_TOL_STRICT:
                status = "OK"
            elif diff <= ABS_TOL_RELAXED or rel <= ABS_TOL_RELAXED:
                status = "WARN"
                over_strict.append((net, key, diff, rel))
            else:
                status = "FAIL"
                over_relaxed.append((net, key, v_exp, v_act, diff, rel))
            print(
                f"{net:<14}{key:<20}{v_exp:>16.6e}{v_act:>16.6e}"
                f"{diff:>14.3e}{rel:>14.3e}  {status}"
            )

    print(f"\nWall-time: {actual['wall_time_seconds']}s")
    print(f"Summary: {len(over_strict)} over strict, {len(over_relaxed)} over relaxed")

    if over_relaxed:
        msg = [
            f"\nCPU drift exceeds relaxed tol (abs={ABS_TOL_RELAXED:.0e}):"
        ]
        for net, key, v_exp, v_act, diff, rel in over_relaxed:
            msg.append(
                f"  {net}.{key}: expected={v_exp:.6e}, actual={v_act:.6e}, "
                f"abs={diff:.3e}, rel={rel:.3e}"
            )
        pytest.fail("\n".join(msg))

    # Если есть WARN — печатаем и проходим (это known torch-drift, не FAIL).
    if over_strict:
        print(
            f"\n[NOTE] {len(over_strict)} metrics drifted above strict 1e-6 "
            f"but within relaxed 1e-3. This is documented torch 2.10 → 2.11 "
            f"CPU drift, not a regression."
        )
```

### 3.3. Запуск

```powershell
cd D:\Fyodor\astro_snn
.venv\Scripts\python.exe -m pytest tests/test_cpu_canonical_repro.py -v -s -m gpu_regression_long `
    2>&1 | Tee-Object -FilePath results\etap_gpu\phase3_cpu_211_stdout.txt
```

### 3.4. Что прислать после Section 3

1. Полный stdout.
2. Exit code.
3. Wall-time.
4. **Сводка**: сколько метрик в OK / WARN / FAIL. Если есть WARN —
   полный список с числовыми значениями diff.
5. Stop, ничего больше не запускать.

### 3.5. Возможные исходы Section 3

**A: 18/18 OK (под strict 1e-6).** CPU дрейф torch 2.10 → 2.11
отсутствует. Сильное заявление для методологии ВКР.

**B: Часть WARN (между strict и relaxed).** Есть минорный
torch-drift. Документируем, переэталонирования не требует
(transitivity уже сработал).

**C: Часть FAIL (> relaxed 1e-3).** Серьёзный torch-drift.
Маловероятно (мы уже знаем, что суммарный дрейф 2.10 CPU → 2.11
GPU < 1e-6), но если случится — это означает, что CPU↔GPU
расхождение **компенсирует** torch-drift, что было бы удивительно.
В этом случае — отдельная диагностика.

---

## 4. Сводный чек-лист исполнения

### Section 1 — helper и production-правка

- [ ] Создан `tests/_device_assert.py` ровно по содержимому §1.1.
- [ ] Применены 3 правки в `experiments/acm_vs_snn.py` (§1.2.1–1.2.3).
- [ ] `py_compile` без ошибок.
- [ ] Helper импортируется.
- [ ] `test_full_regression --collect-only` без ошибок.
- [ ] `test_gpu_regression_singlestep` всё ещё PASS.

### Section 2 — GPU repro

- [ ] Создан `tests/test_gpu_canonical_repro.py`.
- [ ] Маркер `gpu_regression_long` зарегистрирован в `pytest.ini`
      и исключён из default addopts.
- [ ] Pre-flight §2.5 — все три зелёные.
- [ ] Запущен полный test, stdout в `phase2_gpu_repro_stdout.txt`.
- [ ] Stop, прислать результат.

### Section 3 — CPU 2.11 repro (после OK от консультанта)

- [ ] Создан `tests/test_cpu_canonical_repro.py`.
- [ ] Запущен полный test, stdout в `phase3_cpu_211_stdout.txt`.
- [ ] Stop, прислать результат.

### Что НЕ делать

- Не коммитить, не пушить.
- Не запускать `regression_block2d`.
- Не править `acm_snn.py`, `astrocyte.py`, `synapse.py`,
  `network/*`, `baseline.yaml`.
- Не пересохранять `baseline_metrics.json`.

---

## 5. Git state по итогам PATCH-GPU-02b

**Modified:**
- `experiments/acm_vs_snn.py` (3 строки)
- `pytest.ini` (новый маркер)

**Untracked:**
- `tests/_device_assert.py`
- `tests/test_gpu_canonical_repro.py`
- `tests/test_cpu_canonical_repro.py`
- `results/etap_gpu/phase2_gpu_repro_stdout.txt`
- `results/etap_gpu/phase3_cpu_211_stdout.txt`

Всё остаётся локально, без коммитов.
