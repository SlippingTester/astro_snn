"""
GPU regression test (Phase 1A): single-step CPU↔GPU equivalence.

Цель: убедиться, что 100 шагов на cuda дают state_dict, идентичный
CPU-эталону, с двухуровневым порогом:
    - strict 1e-6 для основной массы тензоров;
    - relaxed 1e-4 для syn_input_*.{I_syn, x_rise} (плотный mat-vec
      даёт расхождение в порядке float-редукции cuBLAS, ~1 ULP).

Метод:
    1. Инициализация модели на CPU с torch.manual_seed(42).
    2. Сериализация state_dict -> CPU-эталон.
    3. Создание второй модели на CPU с тем же seed -> перенос .to('cuda').
    4. Генерация общего input_spikes на CPU с torch.manual_seed(123).
    5. Параллельный прогон 100 шагов на обеих моделях.
    6. Сравнение state_dict поэлементно -> max_abs_diff по каждому
       тензору.

Запуск:
    .venv\\Scripts\\python.exe -m pytest tests/test_gpu_regression_singlestep.py -v -s

Метки:
    pytest.mark.gpu_regression - для селективного запуска.

Skip-условия:
    - CUDA недоступна.
    - Нет sm_120 (мягкого отключения по sm не делаем: на этой машине
      это означает поломку окружения).

Отклонения от PATCH_GPU_01 §1.2: путь к baseline.yaml исправлен с
``repo_root / "baseline.yaml"`` на ``repo_root / "configs" / "baseline.yaml"``
- эталонный конфиг лежит в configs/, см. дерево репозитория.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from network.acm_snn import ACMSNNNetwork


# --- Константы теста ---
N_STEPS = 100
# Двухуровневый порог:
#   - strict (1e-6) для буферов и параметров, не задействующих
#     плотный mat-vec в forward;
#   - relaxed (1e-4) для кинетических буферов input-синапсов, где
#     mat-vec по плотной матрице (conn_prob=0.8, w_mean=2.0) даёт
#     различия в порядке float-редукции cuBLAS vs CPU.
#
# Обоснование relaxed=1e-4: x25 запаса от наблюдаемого 1 ULP
# (3.815e-6) в Phase 1A - с расчётом на накопление при более
# длинных прогонах и более плотных входах. Всё ещё на 4 порядка
# ниже значимости для нейрофизиологических метрик.
ABS_TOL_STRICT = 1e-6
ABS_TOL_RELAXED = 1e-4

# Имена тензоров в state_dict, для которых применяется relaxed-порог.
# Совпадение по точному имени (без wildcard) - список явный, чтобы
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


SEED_MODEL = 42
SEED_INPUT = 123


# --- Маркеры ---
pytestmark = [pytest.mark.gpu_regression]


# --- Фикстуры ---

@pytest.fixture(scope="module")
def baseline_cfg() -> dict:
    """Загрузить configs/baseline.yaml как dict.

    Тест лежит в tests/, baseline.yaml - в configs/ от корня репозитория.
    """
    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = repo_root / "configs" / "baseline.yaml"
    if not cfg_path.exists():
        pytest.skip(f"baseline.yaml not found at {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("monitoring", {})["enabled"] = False
    cfg.setdefault("runtime", {})["device"] = "cpu"
    return cfg


@pytest.fixture(scope="module")
def cuda_available() -> bool:
    """Проверить, что CUDA доступна и видит хотя бы одно устройство."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available - Phase 1A GPU test skipped")
    if torch.cuda.device_count() < 1:
        pytest.skip("No CUDA devices visible - Phase 1A GPU test skipped")
    return True


# --- Helpers ---

def _build_cpu_model(cfg: dict) -> ACMSNNNetwork:
    """Создать модель на CPU с фиксированным seed.

    Используем torch.manual_seed(SEED_MODEL) - сидирует CPU и CUDA
    generators одной константой. Здесь существенен CPU generator,
    потому что вся инициализация (torch.rand, torch.normal в
    SynapseLayer, AstrocyteLayer, STDPLearner) идёт на CPU.
    """
    torch.manual_seed(SEED_MODEL)
    model = ACMSNNNetwork(config=cfg)
    model.eval()
    return model


def _generate_input_spikes(n_steps: int, n_input: int) -> torch.Tensor:
    """Сгенерировать общий вход на CPU с фиксированным seed.

    Возвращает float32 тензор формы (n_steps, n_input) со значениями
    0/1. Плотность ~0.2 - соответствует характерному poisson-входу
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

        passed = max_abs <= _tol_for(name)
        rows.append((name, max_abs, max_rel, passed))
    return rows


def _print_diff_table(
    rows: list[tuple[str, float, float, bool]],
    title: str,
) -> None:
    """Вывести таблицу различий в читаемом виде."""
    print(f"\n=== {title} ===")
    print(f"{'tensor':<60} {'max_abs':>12} {'max_rel':>12} {'tol':>10}  status")
    print("-" * 110)
    for name, max_abs, max_rel, passed in rows:
        status = "OK" if passed else "FAIL"
        tol = _tol_for(name)
        print(
            f"{name:<60} {max_abs:>12.3e} {max_rel:>12.3e} "
            f"{tol:>10.1e}  {status}"
        )
    n_pass = sum(1 for r in rows if r[3])
    n_total = len(rows)
    print("-" * 100)
    print(
        f"Summary: {n_pass}/{n_total} tensors within tol "
        f"(strict={ABS_TOL_STRICT:.0e}, relaxed={ABS_TOL_RELAXED:.0e} "
        f"for {len(RELAXED_TENSORS)} input-synapse kinetic buffers)"
    )


# --- Основной тест ---

def test_singlestep_cpu_gpu_bitexact(baseline_cfg, cuda_available):
    """Phase 1A: 100 шагов CPU<->GPU, порог 1e-6 на state_dict."""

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
    with torch.no_grad():
        for t in range(N_STEPS):
            model_cpu.step(input_cpu[t], learn=True)
            model_gpu.step(input_gpu[t], learn=True)

    torch.cuda.synchronize()

    # --- 6. Сравнение state_dict-ов ---
    sd_cpu = model_cpu.state_dict()
    sd_gpu = model_gpu.state_dict()

    rows = _compare_state_dicts(sd_cpu, sd_gpu)
    _print_diff_table(rows, f"POST-RUN DIFF (after {N_STEPS} steps)")

    failures = [r for r in rows if not r[3]]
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
