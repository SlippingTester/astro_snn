"""Аналитические графики Волны 1.

Все три функции принимают путь к HDF5-снапшоту и возвращают
``matplotlib.figure.Figure``. Внутри ``plt.show()`` не вызывается —
вызывающий код решает, отображать или сохранять.
"""

from monitoring.plots.phase_portrait import plot_phase_portrait
from monitoring.plots.psth import plot_psth
from monitoring.plots.reordered_raster import plot_reordered_raster

__all__ = [
    "plot_phase_portrait",
    "plot_psth",
    "plot_reordered_raster",
]
