"""Monitoring module — Wave 1.

Подключается к симуляции через ``NetworkMonitor`` и единственный вызов
в ``ACMSNNNetwork.step()``. По умолчанию выключен (нулевой overhead).

См. ``ТЗ_Мониторинг_Волна1.md`` и ``monitoring/README.md``.
"""

from monitoring.monitor import NetworkMonitor, get_phase_at_step
from monitoring.ring_buffer import RingBuffer
from monitoring.welford import WelfordAccumulator

__all__ = [
    "NetworkMonitor",
    "RingBuffer",
    "WelfordAccumulator",
    "get_phase_at_step",
]
