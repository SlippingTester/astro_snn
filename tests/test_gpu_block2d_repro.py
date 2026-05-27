"""GPU canonical reproducibility test for domain_layout=block2d.

Зеркало tests/test_gpu_canonical_repro.py, но через
experiments.snan.gen_block2d_baseline.run_canonical_layout("block2d", ...).

Запускает run_canonical_layout(device='cuda') ДВАЖДЫ подряд в одном
процессе. Сравнивает 18 метрик между прогонами с порогом 1e-6.

Назначение: установить, что run-to-run на GPU стабилен и для
block2d раскладки доменов — symmetric к linear case (Section 2
PATCH-GPU-02b).

Wall-time: ~26 минут (два прогона по ~13 мин; block2d ~1.4x быстрее
linear из-за более компактной 2D-индексации).

Запуск:
    .venv\\Scripts\\python.exe -m pytest tests/test_gpu_block2d_repro.py -v -s -m gpu_regression_long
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


def test_gpu_block2d_canonical_reproducibility(cuda_available, capfd):
    """Два независимых прогона run_canonical_layout('block2d') на cuda."""
    from experiments.snan.gen_block2d_baseline import run_canonical_layout

    # --- Run 1 ---
    print("\n=== GPU block2d canonical run #1 ===")
    result1 = run_canonical_layout("block2d", seed=42, device="cuda")

    captured1 = capfd.readouterr()
    print(captured1.out, end="")
    assert_canonical_ran_on("cuda", captured1.out)

    # --- Run 2 ---
    print("\n=== GPU block2d canonical run #2 ===")
    result2 = run_canonical_layout("block2d", seed=42, device="cuda")

    captured2 = capfd.readouterr()
    print(captured2.out, end="")
    assert_canonical_ran_on("cuda", captured2.out)

    # --- Сравнение ---
    print("\n=== GPU block2d run-to-run diff ===")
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
        msg = [f"GPU block2d run-to-run drift exceeds tol "
               f"(abs={ABS_TOL:.0e}, rel={REL_TOL:.0e}):"]
        for net, key, v1, v2, diff, rel in failures:
            msg.append(
                f"  {net}.{key}: run1={v1:.6e}, run2={v2:.6e}, "
                f"abs={diff:.3e}, rel={rel:.3e}"
            )
        pytest.fail("\n".join(msg))
