"""Phase portrait — траектория системы в плоскости (x, y).

См. секцию «Модуль 6 — Phase Portrait» в ``ТЗ_Мониторинг_Волна1.md``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from monitoring.snapshot import SnapshotReader


def plot_phase_portrait(
    snapshot_path: str,
    x_var: str = "ca",
    y_var: str = "weff_mean",
    domain_idx: int | None = None,
    color_by: str = "time",
    figsize: tuple[float, float] = (8, 8),
) -> Figure:
    """Фазовый портрет в плоскости ``(x_var, y_var)``.

    Parameters
    ----------
    snapshot_path : str
        Путь к HDF5-снапшоту.
    x_var, y_var : {'ca', 'voltage', 'weff_mean'}
        Переменные на осях. Берутся из соответствующих кольцевых буферов
        и усредняются по нейронам/доменам, если ``domain_idx is None``.
    domain_idx : int | None
        Если задан — берётся динамика конкретного домена/нейрона.
        Игнорируется для ``weff_mean`` (там скаляр).
    color_by : {'time', 'phase'}
        Цветовое кодирование точек траектории.
    figsize : tuple
        Размер фигуры.
    """
    monitor = SnapshotReader.read(snapshot_path)
    x = _extract_trajectory(monitor, x_var, domain_idx)
    y = _extract_trajectory(monitor, y_var, domain_idx)
    n = min(x.shape[0], y.shape[0])
    if n == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "(empty buffer)", ha="center", va="center")
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        return fig
    x = x[:n].numpy()
    y = y[:n].numpy()

    fig, ax = plt.subplots(figsize=figsize)
    if color_by == "time":
        colours = np.arange(n)
        sc = ax.scatter(x, y, c=colours, cmap="viridis", s=8)
        fig.colorbar(sc, ax=ax, label="step (buffer index)")
    else:
        # Простейший цвет — постоянный; реализация по фазам — Волна 2.
        ax.plot(x, y, "-", linewidth=0.8, alpha=0.7)
        ax.scatter(x, y, s=4)

    ax.plot(x, y, "-", linewidth=0.4, alpha=0.4, color="grey")
    ax.set_xlabel(x_var if domain_idx is None else f"{x_var}[{domain_idx}]")
    ax.set_ylabel(y_var if domain_idx is None else f"{y_var}[{domain_idx}]")
    ax.set_title(f"Phase portrait: {x_var} vs {y_var}")
    fig.tight_layout()
    return fig


def _extract_trajectory(
    monitor,
    var: str,
    domain_idx: int | None,
) -> torch.Tensor:
    """Получить 1D-трассу длины T из соответствующего буфера."""
    if var == "weff_mean":
        return monitor.weff_mean_history.get_ordered()
    if var == "ca":
        ca = monitor.ca_buffer.get_ordered()  # (T, n_astro)
        if ca.numel() == 0:
            return ca
        if domain_idx is None:
            return ca.mean(dim=1)
        return ca[:, domain_idx]
    if var == "voltage":
        v = monitor.voltage_buffer.get_ordered()  # (T, n_exc)
        if v.numel() == 0:
            return v
        if domain_idx is None:
            return v.mean(dim=1)
        return v[:, domain_idx]
    raise ValueError(f"unknown var={var!r}; expected 'ca'|'voltage'|'weff_mean'")
