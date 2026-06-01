"""``NetworkMonitor`` — координатор онлайн-статистик ACM-SNN.

Подключается к симуляции через единственный вызов ``monitor.update(state)``
из ``ACMSNNNetwork.step()``. По умолчанию выключен — нулевой overhead.

При ``enabled=true`` ведёт:
    * счётчики спайков на нейрон;
    * Welford-статистики V и Ca²⁺;
    * ISI-агрегаты (sum, count, last_spike_time);
    * кольцевые буферы последних N шагов спайков, V, Ca²⁺ и среднего w_eff;
    * лог событий ``events: list[(name, step)]`` — фазы эксперимента
      хранятся здесь, а не как отдельный ``phase_buffer`` (см. TASK v2).

См. секцию «Модуль 3» в ``ТЗ_Мониторинг_Волна1.md`` и пункт 1
«Что изменилось в v2» в ``TASK_etap_1_5_monitoring_wave1_v2.md``.
"""

from __future__ import annotations

from typing import Any

import torch

from monitoring.ring_buffer import RingBuffer
from monitoring.welford import WelfordAccumulator


_DEFAULT_MONITORING_CONFIG: dict[str, Any] = {
    "enabled": False,
    "buffer_size": 1000,
    "record_voltage": True,
    "record_isi": True,
    "snapshot_path": None,
}


def get_phase_at_step(step: int, events: list[tuple[str, int]]) -> str:
    """Восстановить активную фазу на момент ``step`` через event log.

    Алгоритм: найти последнее событие ``"phase_start:<name>"`` с шагом
    ≤ ``step``. Возвращает ``"unknown"``, если ни одного ``phase_start``
    до ``step`` не было.

    Эта функция — top-level, не метод класса. Используется графиками для
    аннотирования траекторий и графиков по фазе.
    """
    active = "unknown"
    for name, ev_step in events:
        if not name.startswith("phase_start:"):
            continue
        if ev_step > step:
            break
        active = name[len("phase_start:") :]
    return active


def _resolve_n_astrocytes(n_excitatory: int, domain_size: int) -> int:
    """Зеркало логики ``AstrocyteLayer.__init__`` для подсчёта числа доменов."""
    neurons_per_domain = domain_size * domain_size
    return (n_excitatory + neurons_per_domain - 1) // neurons_per_domain


class NetworkMonitor:
    """Координатор онлайн-статистик и буферов мониторинга.

    Parameters
    ----------
    config : dict
        Полный словарь конфигурации сети. Ожидает ключ ``architecture``
        с подключами ``n_excitatory``, ``n_inhibitory``, ``astrocyte_domain_size``.
        Опционально читает секцию ``monitoring``; если её нет — fail-safe
        дефолты (``enabled=False`` в первую очередь).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        mon_cfg = {**_DEFAULT_MONITORING_CONFIG, **config.get("monitoring", {})}
        self._enabled: bool = bool(mon_cfg["enabled"])
        self._buffer_size: int = int(mon_cfg["buffer_size"])
        self._record_voltage: bool = bool(mon_cfg["record_voltage"])
        self._record_isi: bool = bool(mon_cfg["record_isi"])
        self._snapshot_path: str | None = mon_cfg["snapshot_path"]

        arch = config["architecture"]
        n_exc = int(arch["n_excitatory"])
        n_inh = int(arch["n_inhibitory"])
        domain_size = int(arch["astrocyte_domain_size"])
        n_astro = _resolve_n_astrocytes(n_exc, domain_size)

        self._n_exc = n_exc
        self._n_inh = n_inh
        self._n_astro = n_astro

        # TODO(claude-code): spike_counts_exc/inh are plain tensors, not register_buffer —
        # they stay on CPU when model.to(cuda) is called, causing device mismatch in update().
        # Fix: move to register_buffer or add explicit .to(device) in NetworkMonitor.to().
        self.spike_counts_exc = torch.zeros(n_exc, dtype=torch.long)
        self.spike_counts_inh = torch.zeros(n_inh, dtype=torch.long)
        self.voltage_stats = WelfordAccumulator(shape=(n_exc,))
        self.calcium_stats = WelfordAccumulator(shape=(n_astro,))
        self.weff_mean_history = RingBuffer(self._buffer_size, item_shape=())

        # ISI tracking. last_spike_time = -1 означает «спайков ещё не было».
        self.last_spike_time_exc = torch.full((n_exc,), -1, dtype=torch.long)
        self.isi_sum_exc = torch.zeros(n_exc, dtype=torch.float32)
        self.isi_count_exc = torch.zeros(n_exc, dtype=torch.long)

        # События — фазы хранятся здесь как ("phase_start:<name>", step).
        self.events: list[tuple[str, int]] = []

        # Кольцевые буферы последних N шагов
        self.spike_buffer_exc = RingBuffer(self._buffer_size, item_shape=(n_exc,))
        self.voltage_buffer = RingBuffer(self._buffer_size, item_shape=(n_exc,))
        self.ca_buffer = RingBuffer(self._buffer_size, item_shape=(n_astro,))

        self.total_steps: int = 0

    # -- Публичный API --

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def buffer_size(self) -> int:
        return self._buffer_size

    #: Этап 7/B6: ключи state, которые в batched режиме приходят как
    #: ``(B, ...)``. Для совместимости с Welford / RingBuffer / ISI Волны 1
    #: NetworkMonitor пишет только trace первого элемента батча. Полноценный
    #: batched-monitor — задача Волны 3 после Этапов 9/10.
    _BATCHED_KEYS = frozenset(
        {"exc_spikes", "inh_spikes", "exc_v", "ca", "a_astro"})

    def update(self, state: dict[str, Any]) -> None:
        """Обновить статистики и буферы одним вызовом.

        При ``enabled=False`` метод делает ранний return — нулевой overhead.

        Ожидаемые ключи в ``state``:
            ``exc_spikes``, ``inh_spikes``, ``exc_v``, ``ca``, ``a_astro``,
            ``w_eff``, ``w_base``, ``step_tensor`` (``torch.long`` shape
            ``(1,)``), ``phase`` (str). ``a_astro``, ``w_base``, ``phase``
            пока не используются в Волне 1, но передаются для будущих волн.

        Этап 7/B6: при batched-режиме ACMSNNNetwork пробрасывает тензоры
        формы ``(B, ...)``; здесь они сужаются до ``(...)`` через
        ``state[k] = state[k][0]`` (Опция A). В 1D-режиме slice не
        срабатывает (``dim() < 2``) — бит-в-бит со старым поведением.
        """
        if not self._enabled:
            return

        # Этап 7/B6: slice batched-тензоров до batch[0]. Делается до всех
        # последующих операций, чтобы Welford / RingBuffer / ISI работали
        # с 1D-state как раньше.
        state = {
            k: (v[0] if (isinstance(v, torch.Tensor)
                         and k in self._BATCHED_KEYS
                         and v.dim() >= 2)
                else v)
            for k, v in state.items()
        }

        # Единственная sync-точка, защищена `enabled`-гейтом.
        step = int(state["step_tensor"].item())
        self.total_steps = step

        exc_spikes = state["exc_spikes"]
        inh_spikes = state["inh_spikes"]

        # Счётчики спайков.
        self.spike_counts_exc += exc_spikes.to(torch.long)
        self.spike_counts_inh += inh_spikes.to(torch.long)

        # Welford для V и Ca²⁺.
        if self._record_voltage:
            self.voltage_stats.update(state["exc_v"])
        self.calcium_stats.update(state["ca"])

        # ISI на возбуждающих нейронах: для нейронов, у которых был
        # предыдущий спайк (last_spike >= 0) и есть текущий спайк —
        # засчитать ISI = step - last_spike.
        if self._record_isi:
            spike_mask = exc_spikes > 0
            prev_active = self.last_spike_time_exc >= 0
            both = spike_mask & prev_active
            # Векторизовано без `.any()`-синхронизации: где both=False —
            # дельта 0 и счётчик не растёт.
            isi_delta = torch.where(
                both,
                (step - self.last_spike_time_exc).to(torch.float32),
                torch.zeros_like(self.isi_sum_exc),
            )
            self.isi_sum_exc += isi_delta
            self.isi_count_exc += both.to(torch.long)
            # Обновить last_spike_time для всех нейронов, спайкнувших на этом шаге.
            self.last_spike_time_exc = torch.where(
                spike_mask,
                torch.full_like(self.last_spike_time_exc, step),
                self.last_spike_time_exc,
            )

        # Кольцевые буферы.
        self.weff_mean_history.push(state["w_eff"].mean())
        self.spike_buffer_exc.push(exc_spikes)
        if self._record_voltage:
            self.voltage_buffer.push(state["exc_v"])
        self.ca_buffer.push(state["ca"])

    def mark_event(self, name: str, step: int) -> None:
        """Зарегистрировать событие — пара ``(name, step)`` в логе.

        Используется ``ACMSNNNetwork.set_phase()`` для маркировки фаз
        эксперимента (``"phase_start:<name>"``).
        """
        self.events.append((str(name), int(step)))

    def get_summary(self) -> dict[str, Any]:
        """Текущая сводка статистик. Используется для логирования и отладки."""
        return {
            "enabled": self._enabled,
            "total_steps": self.total_steps,
            "n_events": len(self.events),
            "buffer_full": self.spike_buffer_exc.is_full(),
            "spike_counts_exc_total": int(self.spike_counts_exc.sum().item()),
            "spike_counts_inh_total": int(self.spike_counts_inh.sum().item()),
            "voltage_mean_avg": float(self.voltage_stats.mean.mean().item()),
            "calcium_mean_avg": float(self.calcium_stats.mean.mean().item()),
            "isi_count_total": int(self.isi_count_exc.sum().item()),
        }

    def save_snapshot(self, path: str | None = None) -> str:
        """Сохранить полное состояние в HDF5. Реализуется в шаге B4."""
        final_path = path if path is not None else self._snapshot_path
        if final_path is None:
            raise ValueError(
                "snapshot_path is not configured and no path argument given"
            )
        # Импорт ленивый, т. к. snapshot.py создаётся в шаге B4.
        from monitoring.snapshot import SnapshotWriter

        SnapshotWriter.write(self, final_path)
        return final_path

    @classmethod
    def load_snapshot(cls, path: str) -> "NetworkMonitor":
        """Восстановить монитор из HDF5. Реализуется в шаге B4."""
        from monitoring.snapshot import SnapshotReader

        return SnapshotReader.read(path)

    def reset(self) -> None:
        """Полный сброс всех накопителей и буферов."""
        self.spike_counts_exc.zero_()
        self.spike_counts_inh.zero_()
        self.voltage_stats.reset()
        self.calcium_stats.reset()
        self.weff_mean_history.reset()
        self.last_spike_time_exc.fill_(-1)
        self.isi_sum_exc.zero_()
        self.isi_count_exc.zero_()
        self.events = []
        self.spike_buffer_exc.reset()
        self.voltage_buffer.reset()
        self.ca_buffer.reset()
        self.total_steps = 0
