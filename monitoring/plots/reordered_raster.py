"""Reordered raster plot — спайки последних N шагов с сортировкой.

Источник данных: ``/buffers/spikes_exc`` + ``/accumulators/spike_counts_exc``
из HDF5-снапшота. См. секцию «Модуль 6 — Reordered Raster»
в ``ТЗ_Мониторинг_Волна1.md``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

from monitoring.snapshot import SnapshotReader


def plot_reordered_raster(
    snapshot_path: str,
    domain_map: torch.Tensor,
    title: str = "Reordered raster plot",
    figsize: tuple[float, float] = (12, 6),
    sort_by: str = "domain",
) -> Figure:
    """Raster plot последних N шагов с сортировкой нейронов.

    Parameters
    ----------
    snapshot_path : str
        Путь к HDF5-файлу со снапшотом монитора.
    domain_map : torch.Tensor
        Тензор формы ``(n_exc,)`` — индекс домена астроцита для каждого нейрона.
    title : str
        Заголовок графика.
    figsize : tuple[float, float]
        Размер фигуры в дюймах.
    sort_by : {'domain', 'rate', 'domain_then_rate'}
        Принцип сортировки нейронов:
            * ``domain`` — по индексу домена (горизонтальные «полосы»);
            * ``rate`` — по средней частоте спайков;
            * ``domain_then_rate`` — внутри домена по частоте.
    """
    monitor = SnapshotReader.read(snapshot_path)
    spikes = monitor.spike_buffer_exc.get_ordered()  # (T, n_exc)
    n_exc = spikes.shape[1] if spikes.ndim == 2 else 0

    if domain_map.shape[0] != n_exc:
        raise ValueError(
            f"domain_map size {domain_map.shape[0]} != n_exc {n_exc}"
        )

    rates = monitor.spike_counts_exc.float()
    order = _resolve_order(sort_by, domain_map, rates)
    spikes_sorted = spikes[:, order] if spikes.numel() > 0 else spikes
    domains_sorted = domain_map[order]

    fig, ax = plt.subplots(figsize=figsize)
    if spikes_sorted.numel() > 0:
        times, neurons = torch.where(spikes_sorted > 0)
        if times.numel() > 0:
            colours = domains_sorted[neurons].numpy()
            ax.scatter(
                times.numpy(),
                neurons.numpy(),
                c=colours,
                s=2,
                cmap="viridis",
            )

    # Вертикальные пунктиры на событиях (в координатах буфера).
    T = spikes.shape[0] if spikes.ndim == 2 else 0
    buffer_offset = monitor.total_steps - T + 1 if T > 0 else 0
    for name, step in monitor.events:
        pos = step - buffer_offset
        if 0 <= pos < T:
            ax.axvline(pos, color="red", linestyle="--", alpha=0.5, linewidth=0.8)

    ax.set_xlabel(f"Step (offset {buffer_offset:+d} from buffer start)")
    ax.set_ylabel(f"Neuron index (sorted by {sort_by})")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _resolve_order(
    sort_by: str,
    domain_map: torch.Tensor,
    rates: torch.Tensor,
) -> torch.Tensor:
    if sort_by == "domain":
        return torch.argsort(domain_map)
    if sort_by == "rate":
        return torch.argsort(rates, descending=True)
    if sort_by == "domain_then_rate":
        chunks = []
        for d in torch.unique(domain_map):
            indices = torch.where(domain_map == d)[0]
            sub = torch.argsort(rates[indices], descending=True)
            chunks.append(indices[sub])
        return torch.cat(chunks) if chunks else torch.arange(domain_map.shape[0])
    raise ValueError(
        f"unknown sort_by={sort_by!r}; expected 'domain'|'rate'|'domain_then_rate'"
    )
