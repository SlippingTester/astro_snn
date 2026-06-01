"""L2-расстояние между двумя состояниями ACM-SNN.

См. секцию «Модуль 5» в ``ТЗ_Мониторинг_Волна1.md``. Базовая метрика
«насколько изменилось состояние сети» — Frobenius-норма разности,
нормализованная на ``sqrt(numel)`` для сравнимости компонент разной
размерности.
"""

from __future__ import annotations

import torch


_DEFAULT_COMPONENTS = ("w_base", "w_eff", "ca", "voltage_mean")


def l2_state_distance(
    snapshot_a: dict,
    snapshot_b: dict,
    components: list[str] | tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Покомпонентное нормализованное L2-расстояние между состояниями.

    Parameters
    ----------
    snapshot_a, snapshot_b : dict
        Словари с тензорами/массивами состояния. Ожидаемые ключи —
        ``components``.
    components : list[str] | tuple[str, ...] | None
        Список компонент для сравнения. По умолчанию —
        ``("w_base", "w_eff", "ca", "voltage_mean")``.

    Returns
    -------
    dict[str, float]
        Словарь ``{component: distance}``, нормализованный
        ``‖a - b‖ / sqrt(numel)``.
    """
    if components is None:
        components = list(_DEFAULT_COMPONENTS)

    result: dict[str, float] = {}
    for c in components:
        a = torch.as_tensor(snapshot_a[c])
        b = torch.as_tensor(snapshot_b[c])
        if a.shape != b.shape:
            raise ValueError(
                f"shape mismatch on '{c}': a={tuple(a.shape)}, b={tuple(b.shape)}"
            )
        diff = (a - b).flatten().to(torch.float64)
        n = max(diff.numel(), 1)
        result[c] = float(torch.linalg.vector_norm(diff).item() / (n**0.5))
    return result
