# PATCH-GPU-01 — Фаза 0 (smoke) + Фаза 1A (single-step CPU↔GPU регрессия)

> **Цель:** убедиться, что весь существующий код работает на cuda и что
> через 100 шагов симуляции CPU- и GPU-копии модели дают идентичный
> state_dict с точностью `max_abs_diff ≤ 1e-6` поэлементно.
>
> **Базис:** релизный torch 2.11.0+cu128, RTX 5060 Ti (sm_120), 8 ГБ VRAM
> (~6.4 ГБ свободно), ветка `gpu-migration`.
>
> **Изменения в production-коде:** нет.
> **Артефакты:** один новый файл `tests/test_gpu_regression_singlestep.py`.
>
> **Stop-чекпоинты:** один жёсткий после Фазы 1A — прислать diff-таблицу
> и дождаться анализа консультанта до Фазы 1B.

---

## 0. Контекст и обоснование решений

### 0.1. Почему модель инициализируется на CPU и потом `.to(cuda)`

`ACMSNNNetwork.__init__` использует `torch.rand`, `torch.normal`, и
`torch.randperm` без явной передачи `device=` и без явной передачи
`generator=`. Это значит, что инициализация работает с **default
generator-ом**, привязанным к **тому устройству, на котором
аллоцируется тензор**.

- При создании модели на CPU инициализация идёт через CPU Generator.
- При создании модели сразу на GPU инициализация идёт через CUDA
  Generator.

CPU и CUDA Generator-ы — **независимые потоки случайных чисел**,
даже при одинаковом `torch.manual_seed(42)`. `torch.manual_seed`
просто сидирует **оба** генератора одним числом, но это разные
RNG-state, и они дают разные последовательности.

Следствие: если создать `ACMSNNNetwork` на CPU и независимо
`ACMSNNNetwork` на GPU — у них будут **разные веса с шага 0**, и
сравнение state_dict бессмысленно.

**Правильный путь:** инициализировать обе модели на CPU (одна и та же
последовательность RNG), потом одну из них перенести `.to('cuda')`.
`Module.to()` корректно переносит все `nn.Parameter` и
`register_buffer`-тензоры на новое устройство, сохраняя значения.

### 0.2. Почему 100 шагов и порог 1e-6

100 шагов = 10 мс симуляции — достаточно для прогона через все
pathway'и: LIF update (E и I), AMPA/GABA-кинетика, mGluR (с
τ_rise=500 мс — выйдет на ~2% пика), Ca²⁺-динамика (выйдет на
α·rate·dt ≈ 0.01 от равновесия), gap junctions, STDP-трейсы.

100 шагов не позволяют накопить значимую float32-ошибку
(`~100 × ε_machine ≈ 1.2e-5` в худшем случае, но реально гораздо
меньше из-за компенсаций). Порог `1e-6` ловит расхождения **в одной
операции**, не накопленные.

### 0.3. Что делаем со scatter_add

`AstrocyteLayer.forward` использует `scatter_add_` для агрегации
спайков по доменам (`astrocyte.py:274,279`). На CUDA это
**недетерминированная** операция из-за порядка атомиков.

**Однако:** спайки — это целочисленные 0/1 значения, и сумма по
любому порядку даёт **одно и то же целое число** (с точностью до
float-представления целых, что для значений ≤ 16 даёт **bit-exact**
результат в float32). То есть `scatter_add` спайков на GPU **должен
быть bit-exact** с CPU-версией.

Если этот тест провалится именно на `astrocytes.domain_input` —
проблема не в scatter_add, а где-то ещё.

### 0.4. Что делаем с `torch.use_deterministic_algorithms`

**Не включаем.** Причина: для bit-exact сравнения CPU↔GPU нам не
нужен детерминизм cuBLAS/cuDNN в этом тесте — мы не используем
matmul-ы свёрток. У нас всё на element-wise операциях и одном
scatter_add (см. 0.3).

Включать детерминистский режим имеет смысл, когда будем гонять
canonical 400k шагов (Фаза 1B) и сравнивать с `baseline_metrics.json`
— там накопленная ошибка может стать существенной. Это решение
отложим до результатов Фазы 1A.

### 0.5. Что делаем с `monitoring`

В тесте `monitoring.enabled = False` (как в `baseline.yaml`). Монитор
аллоцирует ring-buffer и делает `.item()` синхронизации — для
single-step регрессии это лишние осложнения. Bit-exact регрессия
монитора — отдельная задача (если вообще нужна).

---

## 1. Файл к созданию

### 1.1. Путь
```
tests/test_gpu_regression_singlestep.py
```

### 1.2. Полное содержимое

```python
"""
GPU regression test (Phase 1A): single-step CPU↔GPU equivalence.

Цель: убедиться, что 100 шагов на cuda дают state_dict, идентичный
CPU-эталону, с порогом max_abs_diff ≤ 1e-6 поэлементно.

Метод:
    1. Инициализация модели на CPU с torch.manual_seed(42).
    2. Сериализация state_dict → CPU-эталон.
    3. Создание второй модели на CPU с тем же seed → перенос .to('cuda').
    4. Генерация общего input_spikes на CPU с torch.manual_seed(123).
    5. Параллельный прогон 100 шагов на обеих моделях.
    6. Сравнение state_dict поэлементно → max_abs_diff по каждому
       тензору.

Запуск:
    .venv\\Scripts\\python.exe -m pytest tests/test_gpu_regression_singlestep.py -v -s

Метки:
    pytest.mark.gpu_regression — для селективного запуска.

Skip-условия:
    - CUDA недоступна.
    - Нет sm_120 (можно мягко отключить — но на этой машине это
      означает, что что-то сломалось в окружении).
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

# Импорт продакшн-модели. Тестовый файл лежит в tests/, который
# является пакетом (предполагаем conftest или sys.path-настройку
# через pytest.ini в корне репо).
from network.acm_snn import ACMSNNNetwork


# --- Константы теста ---
N_STEPS = 100
ABS_TOL = 1e-6
SEED_MODEL = 42
SEED_INPUT = 123
N_INPUT_DEFAULT = 64  # для генерации входа, если cfg недоступен на этом этапе


# --- Маркеры ---
pytestmark = [pytest.mark.gpu_regression]


# --- Фикстуры ---

@pytest.fixture(scope="module")
def baseline_cfg() -> dict:
    """Загрузить baseline.yaml как dict.

    Тест лежит в tests/, baseline.yaml — в корне репозитория.
    """
    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = repo_root / "baseline.yaml"
    if not cfg_path.exists():
        pytest.skip(f"baseline.yaml not found at {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Гарантируем, что monitoring отключён (для чистого сравнения).
    cfg.setdefault("monitoring", {})["enabled"] = False
    # Гарантируем, что device='auto' не повлияет — мы будем явно
    # двигать модель через .to().
    cfg.setdefault("runtime", {})["device"] = "cpu"
    return cfg


@pytest.fixture(scope="module")
def cuda_available() -> bool:
    """Проверить, что CUDA доступна и видит хотя бы одно устройство."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available — Phase 1A GPU test skipped")
    if torch.cuda.device_count() < 1:
        pytest.skip("No CUDA devices visible — Phase 1A GPU test skipped")
    return True


# --- Helpers ---

def _build_cpu_model(cfg: dict) -> ACMSNNNetwork:
    """Создать модель на CPU с фиксированным seed.

    Используем torch.manual_seed(SEED_MODEL) — сидирует CPU и CUDA
    generators одной константой. Здесь существенен CPU generator,
    потому что вся инициализация (torch.rand, torch.normal в
    SynapseLayer, AstrocyteLayer, STDPLearner) идёт на CPU.
    """
    torch.manual_seed(SEED_MODEL)
    model = ACMSNNNetwork(config=cfg)
    model.eval()  # отключить любые training-mode эффекты
    return model


def _generate_input_spikes(n_steps: int, n_input: int) -> torch.Tensor:
    """Сгенерировать общий вход на CPU с фиксированным seed.

    Возвращает float32 тензор формы (n_steps, n_input) со значениями
    0/1. Плотность ~0.2 — соответствует характерному poisson-входу
    baseline.
    """
    torch.manual_seed(SEED_INPUT)
    spikes = (torch.rand(n_steps, n_input) < 0.2).float()
    return spikes


def _compare_state_dicts(
    sd_cpu: dict[str, torch.Tensor],
    sd_gpu: dict[str, torch.Tensor],
) -> list[tuple[str, float, float, bool]]:
    """Сравнить два state_dict-а поэлементно.

    Returns
    -------
    list of (name, max_abs_diff, max_rel_diff, passed)
        passed=True если max_abs_diff <= ABS_TOL.
    """
    assert sd_cpu.keys() == sd_gpu.keys(), (
        f"State dict keys differ:\n"
        f"  CPU only: {set(sd_cpu) - set(sd_gpu)}\n"
        f"  GPU only: {set(sd_gpu) - set(sd_cpu)}"
    )

    rows: list[tuple[str, float, float, bool]] = []
    for name in sorted(sd_cpu.keys()):
        t_cpu = sd_cpu[name].detach().to("cpu", dtype=torch.float64)
        t_gpu = sd_gpu[name].detach().to("cpu", dtype=torch.float64)

        assert t_cpu.shape == t_gpu.shape, (
            f"Shape mismatch for {name!r}: "
            f"CPU={tuple(t_cpu.shape)}, GPU={tuple(t_gpu.shape)}"
        )

        diff = (t_cpu - t_gpu).abs()
        max_abs = diff.max().item() if diff.numel() > 0 else 0.0

        denom = t_cpu.abs().clamp_min(1e-12)
        max_rel = (diff / denom).max().item() if diff.numel() > 0 else 0.0

        passed = max_abs <= ABS_TOL
        rows.append((name, max_abs, max_rel, passed))
    return rows


def _print_diff_table(
    rows: list[tuple[str, float, float, bool]],
    title: str,
) -> None:
    """Вывести таблицу различий в читаемом виде."""
    print(f"\n=== {title} ===")
    print(f"{'tensor':<60} {'max_abs':>12} {'max_rel':>12}  status")
    print("-" * 100)
    for name, max_abs, max_rel, passed in rows:
        status = "OK" if passed else "FAIL"
        print(f"{name:<60} {max_abs:>12.3e} {max_rel:>12.3e}  {status}")
    n_pass = sum(1 for r in rows if r[3])
    n_total = len(rows)
    print("-" * 100)
    print(f"Summary: {n_pass}/{n_total} tensors within tol={ABS_TOL:.0e}")


# --- Основной тест ---

def test_singlestep_cpu_gpu_bitexact(baseline_cfg, cuda_available):
    """Phase 1A: 100 шагов CPU↔GPU, порог 1e-6 на state_dict."""

    # --- 1. CPU-модель и CPU-эталон ---
    model_cpu = _build_cpu_model(baseline_cfg)

    # --- 2. GPU-модель: создаётся на CPU с тем же seed, потом .to('cuda') ---
    model_gpu = _build_cpu_model(baseline_cfg).to("cuda")

    # Sanity: до прогона state_dict-ы должны быть идентичны
    # (модули создавались с одним и тем же seed).
    pre_rows = _compare_state_dicts(
        model_cpu.state_dict(), model_gpu.state_dict()
    )
    pre_failures = [r for r in pre_rows if not r[3]]
    if pre_failures:
        _print_diff_table(pre_rows, "PRE-RUN DIFF (must be all zero)")
        pytest.fail(
            f"Pre-run state_dicts differ in {len(pre_failures)} tensors. "
            f"This means initialization is not deterministic between two "
            f"calls with torch.manual_seed({SEED_MODEL}). "
            f"Investigate before proceeding."
        )

    # --- 3. Общий вход ---
    n_input = model_cpu.n_input
    input_cpu = _generate_input_spikes(N_STEPS, n_input)
    input_gpu = input_cpu.to("cuda")

    # --- 4. reset обеих моделей перед прогоном ---
    model_cpu.reset()
    model_gpu.reset()

    # --- 5. Прогон 100 шагов параллельно ---
    # learn=True — мы хотим включить STDP, чтобы прогнать через всю
    # vertical pipeline.
    with torch.no_grad():
        for t in range(N_STEPS):
            model_cpu.step(input_cpu[t], learn=True)
            model_gpu.step(input_gpu[t], learn=True)

    # Синхронизация GPU перед сравнением (на всякий случай — step
    # на cuda может быть асинхронным относительно host).
    torch.cuda.synchronize()

    # --- 6. Сравнение state_dict-ов ---
    sd_cpu = model_cpu.state_dict()
    sd_gpu = model_gpu.state_dict()

    rows = _compare_state_dicts(sd_cpu, sd_gpu)
    _print_diff_table(rows, f"POST-RUN DIFF (after {N_STEPS} steps)")

    failures = [r for r in rows if not r[3]]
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

### 1.3. Шаги выполнения

```powershell
# Из корня репозитория
cd D:\Fyodor\astro_snn

# 1. Создать файл по пути выше с содержимым из 1.2.
#    (любым редактором; в Claude Code — через filesystem tool)

# 2. Убедиться, что pytest видит маркер.
.venv\Scripts\python.exe -m pytest tests/test_gpu_regression_singlestep.py --collect-only -q
#    Ожидание: 1 test collected.
#    Если PytestUnknownMarkWarning про gpu_regression — это OK,
#    но можно добавить маркер в pytest.ini (см. п. 1.4).

# 3. Сбор существующих регрессий — sanity на новом окружении.
.venv\Scripts\python.exe -m pytest tests/ -m regression --collect-only -q
#    Ожидание: тесты собираются без ошибок импорта.
#    Если есть ImportError — фиксируем и присылаем traceback,
#    в Фазу 1A не идём.
```

### 1.4. (Опционально) регистрация маркера

Если `pytest.ini` / `pyproject.toml` уже регистрируют маркеры —
добавить туда `gpu_regression: GPU equivalence regression tests`.
Если их нет — пропустить, warning не блокирует.

---

## 2. Фаза 0 — Smoke на cuda (выполнить до Фазы 1A)

### 2.1. Что выполнить

```powershell
.venv\Scripts\python.exe - <<EOF
import torch
import yaml
from pathlib import Path
from network.acm_snn import ACMSNNNetwork

with open("baseline.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["monitoring"]["enabled"] = False
cfg["runtime"]["device"] = "cpu"

torch.manual_seed(42)
model = ACMSNNNetwork(cfg).to("cuda")
model.eval()
model.reset()

# Один прогон 500 мс = 5000 шагов с dt=0.1
n_steps = int(500.0 / cfg["simulation"]["dt"])
torch.manual_seed(123)
inp = (torch.rand(n_steps, model.n_input, device="cuda") < 0.2).float()

import time
torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    for t in range(n_steps):
        model.step(inp[t], learn=True)
torch.cuda.synchronize()
t1 = time.perf_counter()

print(f"Smoke run: {n_steps} steps in {t1 - t0:.3f}s wall on cuda")
print(f"Final exc_v mean: {model.exc_neurons.v.mean().item():.4f}")
print(f"Final astro Ca mean: {model.astrocytes.ca.mean().item():.4f}")
print(f"Final w_eff mean: {model.syn_exc_exc.w_eff.mean().item():.4f}")

# Проверка устройств всех ключевых буферов
print("\n=== Buffer devices ===")
for name, buf in model.state_dict().items():
    if buf.device.type != "cuda":
        print(f"  WARN: {name} is on {buf.device}")
print("All buffers on cuda" if all(b.device.type == "cuda"
      for b in model.state_dict().values()) else "Some buffers off cuda!")
EOF
```

### 2.2. Что прислать

Полный stdout. Я смотрю:
- Прогон завершился без exceptions.
- Wall-time зафиксирован (для оценки бюджета Gordleeva-scale в следующих PATCH).
- Все буферы на cuda.
- Финальные mean-значения не NaN / не Inf.

---

## 3. Фаза 1A — основной запуск

### 3.1. Команда

```powershell
.venv\Scripts\python.exe -m pytest tests/test_gpu_regression_singlestep.py -v -s
```

### 3.2. Что прислать

1. **Полный stdout pytest**, включая diff-таблицу POST-RUN DIFF
   (она печатается в любом случае — и при успехе, и при провале).
2. **Wall-time** теста (pytest сам напечатает в конце).
3. **Exit code** pytest.

### 3.3. Возможные исходы

**PASS — все тензоры ≤ 1e-6.** Переходим к Фазе 1B (canonical 400k
шагов + сравнение с `baseline_metrics.json`). Я напишу следующий
PATCH.

**FAIL — часть тензоров > 1e-6, но < 1e-3.** Анализирую diff-таблицу
по типу тензоров:
- Если разъезжаются непрерывные state-переменные
  (`astrocytes.ca`, `astrocytes.a_astro`, `exc_neurons.v`,
  `synapses.s_ampa/s_gaba/x_rise`) — это накопление float-ошибки,
  ожидаемо, но не на 100 шагах. Углубимся.
- Если разъезжаются веса (`syn_*.w_base`, `syn_*.w_eff`) — это
  STDP-путь, скорее всего тоже накопление, но через `dw`.

**FAIL — что-то ≥ 1e-3 или вообще inf/nan.** Это **баг**, не
числовой дрейф. Стопим, чиним.

**FAIL на PRE-RUN.** Это сигнал, что инициализация не
детерминирована **внутри одного процесса** между двумя
`_build_cpu_model` вызовами с одним seed. Гипотезы: где-то есть
скрытое `torch.empty` без явной инициализации, или есть
`torch.randperm` / какой-то ещё RNG-вызов без seed-протоки. Не
блокер для тестирования, но архитектурный вопрос — обсудим.

---

## 4. Stop-чекпоинт

После Фазы 1A — **жёсткий stop**. Не идём ни в какие следующие
фазы (1B canonical 400k, Фазу 2 флаговые пути) без явного «иду
дальше» от консультанта.

Не делать:
- Не править `acm_snn.py`, `astrocyte.py`, `synapse.py` и прочие
  production-модули.
- Не пытаться «подкрутить» инициализацию, если есть FAIL.
- Не запускать canonical 400k на cuda.
- Не делать `git commit` / `git push` без отдельного запроса.

Можно:
- Зафиксировать локально новый файл `tests/test_gpu_regression_singlestep.py`
  как untracked (не коммитить).
- Сохранить stdout прогонов отдельно (например, в
  `results/etap_gpu/phase1a_stdout.txt`) — пригодится для отчёта.

---

## 5. Чек-лист исполнения для Claude Code

- [ ] Создан файл `tests/test_gpu_regression_singlestep.py` ровно
      по содержимому из §1.2.
- [ ] `pytest --collect-only` на новом файле проходит (1 test).
- [ ] `pytest --collect-only -m regression` на существующих тестах
      проходит без ошибок импорта.
- [ ] Выполнен smoke из §2.1, stdout сохранён.
- [ ] Выполнен основной тест из §3.1, stdout сохранён.
- [ ] Присланы консультанту:
      - smoke stdout (§2),
      - pytest stdout с diff-таблицей (§3),
      - exit code pytest,
      - подтверждение «остановился, жду анализа».
