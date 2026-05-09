"""Monitoring module — Wave 1.

Подключается к симуляции через ``NetworkMonitor`` и единственный вызов
в ``ACMSNNNetwork.step()``. По умолчанию выключен (нулевой overhead).

См. ``ТЗ_Мониторинг_Волна1.md`` и ``monitoring/README.md``.
"""

from monitoring.welford import WelfordAccumulator

__all__ = ["WelfordAccumulator"]
