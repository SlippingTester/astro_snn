"""CPU canonical reproducibility on torch 2.11 (PATCH-GPU-02b, Section 3).

Прогон run_canonical(device='cpu') на текущем torch 2.11.0+cu128.
Сравнение с baseline_metrics.json (снят на torch 2.10.0+cpu).

Назначение: измерить изолированный дрейф torch 2.10 -> 2.11 CPU,
не смешивая его с CPU<->GPU расхождением. Используется для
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
#   strict - рассчитываем на близость к эталону;
#   relaxed - на случай минорного дрейфа между торч-версиями.
# Если все 18/18 окажутся под strict - отлично, можем закрыть.
# Если что-то между strict и relaxed - known torch-drift, документируем.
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

    # Если есть WARN - печатаем и проходим (это known torch-drift, не FAIL).
    if over_strict:
        print(
            f"\n[NOTE] {len(over_strict)} metrics drifted above strict 1e-6 "
            f"but within relaxed 1e-3. This is documented torch 2.10 -> 2.11 "
            f"CPU drift, not a regression."
        )
