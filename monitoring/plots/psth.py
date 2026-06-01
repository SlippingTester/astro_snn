"""PSTH — Peri-Stimulus Time Histogram.

См. секцию «Модуль 6 — PSTH» в ``ТЗ_Мониторинг_Волна1.md``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from monitoring.snapshot import SnapshotReader


def plot_psth(
    snapshot_path: str,
    event_name: str,
    window_pre_ms: float = 500.0,
    window_post_ms: float = 2000.0,
    bin_size_ms: float = 50.0,
    dt_ms: float = 0.1,
    neuron_filter: str = "all",
    figsize: tuple[float, float] = (10, 5),
) -> Figure:
    """Peri-Stimulus Time Histogram, выровненный по событиям ``event_name``.

    Parameters
    ----------
    snapshot_path : str
        Путь к HDF5-снапшоту.
    event_name : str
        Имя события для выравнивания (например, ``"phase_start:pattern_A"``).
    window_pre_ms, window_post_ms : float
        Окно до и после события, миллисекунды.
    bin_size_ms : float
        Ширина бина гистограммы, миллисекунды.
    dt_ms : float
        Шаг симуляции в миллисекундах. Дефолт — 0.1 (стандартный для проекта).
    neuron_filter : {'all'} (Волна 1)
        В Волне 1 — только ``'all'`` (среднее по нейронам). Фильтры по домену
        или активности — Волна 2.
    figsize : tuple
        Размер фигуры.
    """
    monitor = SnapshotReader.read(snapshot_path)
    spikes = monitor.spike_buffer_exc.get_ordered()  # (T, n_exc)
    T = spikes.shape[0] if spikes.ndim == 2 else 0
    buffer_offset = monitor.total_steps - T + 1 if T > 0 else 0

    matching_steps = [s for n, s in monitor.events if n == event_name]
    pre_steps = int(round(window_pre_ms / dt_ms))
    post_steps = int(round(window_post_ms / dt_ms))
    bin_steps = max(int(round(bin_size_ms / dt_ms)), 1)

    n_bins = (pre_steps + post_steps) // bin_steps
    if n_bins < 1:
        n_bins = 1
    bin_centres_ms = np.linspace(
        -window_pre_ms + bin_size_ms / 2,
        window_post_ms - bin_size_ms / 2,
        n_bins,
    )
    accumulator = np.zeros(n_bins, dtype=np.float64)
    counts_per_bin = np.zeros(n_bins, dtype=np.int64)

    for ev_step in matching_steps:
        for b in range(n_bins):
            bin_start_abs = ev_step - pre_steps + b * bin_steps
            bin_end_abs = bin_start_abs + bin_steps
            bin_start_buf = bin_start_abs - buffer_offset
            bin_end_buf = bin_end_abs - buffer_offset
            lo = max(bin_start_buf, 0)
            hi = min(bin_end_buf, T)
            if hi <= lo:
                continue
            slc = spikes[lo:hi]
            if neuron_filter == "all":
                if slc.numel() > 0:
                    accumulator[b] += float(slc.float().mean(dim=1).sum().item())
                    counts_per_bin[b] += hi - lo
            else:
                raise ValueError(
                    f"neuron_filter={neuron_filter!r} not supported in Wave 1"
                )

    rate = np.where(
        counts_per_bin > 0,
        accumulator / np.maximum(counts_per_bin, 1) / (dt_ms * 1e-3),
        0.0,
    )

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(
        bin_centres_ms,
        rate,
        width=bin_size_ms * 0.95,
        align="center",
        color="steelblue",
        edgecolor="black",
        linewidth=0.3,
    )
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("time relative to event (ms)")
    ax.set_ylabel("mean firing rate (Hz)")
    n_repeats = len(matching_steps)
    ax.set_title(
        f"PSTH: {event_name} (n_repeats={n_repeats})"
    )
    fig.tight_layout()
    return fig
