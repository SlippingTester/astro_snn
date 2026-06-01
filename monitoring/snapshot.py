"""HDF5-сериализация состояния ``NetworkMonitor``.

Структура файла зафиксирована в `ТЗ_Мониторинг_Волна1.md` секция «Модуль 4»
с правкой v2: ``/buffers/phase`` отсутствует, фазы хранятся в ``/events``.

См. ``monitoring/README.md`` для примеров использования.
"""

from __future__ import annotations

import datetime
from typing import Any

import h5py
import numpy as np
import torch

from monitoring.monitor import NetworkMonitor


_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


def _ringbuffer_to_h5(group: h5py.Group, name: str, ring) -> None:
    """Сохранить RingBuffer как dataset с тремя attrs."""
    arr = ring._buffer.detach().cpu().numpy()
    ds = group.create_dataset(name, data=arr)
    ds.attrs["capacity"] = ring.capacity
    ds.attrs["write_pointer"] = ring.write_pointer
    ds.attrs["is_full"] = bool(ring.is_full())


def _h5_to_ringbuffer(group: h5py.Group, name: str, ring) -> None:
    """Восстановить RingBuffer in-place из dataset с attrs."""
    ds = group[name]
    arr = ds[...]
    expected_capacity = int(ds.attrs["capacity"])
    if expected_capacity != ring.capacity:
        raise ValueError(
            f"RingBuffer capacity mismatch on '{name}': "
            f"snapshot={expected_capacity}, monitor={ring.capacity}"
        )
    ring._buffer.copy_(torch.from_numpy(arr).to(ring._buffer.dtype))
    ring._write_pointer = int(ds.attrs["write_pointer"])
    ring._is_full = bool(ds.attrs["is_full"])


class SnapshotWriter:
    """Запись состояния ``NetworkMonitor`` в HDF5."""

    @staticmethod
    def write(monitor: NetworkMonitor, path: str) -> None:
        """Сохранить полное состояние монитора в файл ``path``."""
        with h5py.File(path, "w") as f:
            # --- /metadata ---
            meta = f.create_group("metadata")
            meta.attrs["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            meta.attrs["total_steps"] = int(monitor.total_steps)
            meta.attrs["n_excitatory"] = int(monitor._n_exc)
            meta.attrs["n_inhibitory"] = int(monitor._n_inh)
            meta.attrs["n_astrocytes"] = int(monitor._n_astro)
            meta.attrs["buffer_size"] = int(monitor.buffer_size)
            meta.attrs["record_voltage"] = bool(monitor._record_voltage)
            meta.attrs["record_isi"] = bool(monitor._record_isi)
            meta.attrs["enabled"] = bool(monitor.enabled)

            # --- /accumulators ---
            acc = f.create_group("accumulators")
            v = acc.create_group("voltage")
            v.create_dataset("n", data=int(monitor.voltage_stats.n))
            v.create_dataset("mean", data=monitor.voltage_stats.mean.detach().cpu().numpy())
            v.create_dataset("M2", data=monitor.voltage_stats.M2.detach().cpu().numpy())

            c = acc.create_group("calcium")
            c.create_dataset("n", data=int(monitor.calcium_stats.n))
            c.create_dataset("mean", data=monitor.calcium_stats.mean.detach().cpu().numpy())
            c.create_dataset("M2", data=monitor.calcium_stats.M2.detach().cpu().numpy())

            acc.create_dataset(
                "spike_counts_exc",
                data=monitor.spike_counts_exc.detach().cpu().numpy(),
            )
            acc.create_dataset(
                "spike_counts_inh",
                data=monitor.spike_counts_inh.detach().cpu().numpy(),
            )

            # --- /isi ---
            isi = f.create_group("isi")
            isi.create_dataset("sum", data=monitor.isi_sum_exc.detach().cpu().numpy())
            isi.create_dataset("count", data=monitor.isi_count_exc.detach().cpu().numpy())
            isi.create_dataset(
                "last_time", data=monitor.last_spike_time_exc.detach().cpu().numpy()
            )

            # --- /buffers ---
            bufs = f.create_group("buffers")
            _ringbuffer_to_h5(bufs, "spikes_exc", monitor.spike_buffer_exc)
            _ringbuffer_to_h5(bufs, "voltage", monitor.voltage_buffer)
            _ringbuffer_to_h5(bufs, "ca", monitor.ca_buffer)
            _ringbuffer_to_h5(bufs, "weff_mean", monitor.weff_mean_history)

            # --- /events ---
            ev = f.create_group("events")
            names = [str(n) for n, _ in monitor.events]
            steps = np.asarray([int(s) for _, s in monitor.events], dtype=np.int64)
            ev.create_dataset("names", data=names, dtype=_STR_DTYPE)
            ev.create_dataset("steps", data=steps)


class SnapshotReader:
    """Чтение состояния ``NetworkMonitor`` из HDF5."""

    @staticmethod
    def read(path: str) -> NetworkMonitor:
        """Полное чтение со всем содержимым: статистики, ISI, буферы, события."""
        with h5py.File(path, "r") as f:
            meta = f["metadata"].attrs
            n_exc = int(meta["n_excitatory"])
            n_inh = int(meta["n_inhibitory"])
            n_astro = int(meta["n_astrocytes"])
            buffer_size = int(meta["buffer_size"])
            record_voltage = bool(meta["record_voltage"])
            record_isi = bool(meta["record_isi"])
            enabled = bool(meta["enabled"])

            # n_excitatory + astrocyte_domain_size → монитор сам пересчитает
            # n_astrocytes по той же формуле, что и AstrocyteLayer. Подбираем
            # domain_size, при котором результат совпадёт. Для квадратной
            # решётки domain_size = sqrt(n_exc / n_astro). При неполном
            # делении формула AstrocyteLayer использует ceil — поэтому
            # просто восстанавливаем по одному из стандартных значений.
            # Вместо ад-хока — пересчитываем сами и проверяем сходимость.
            domain_size = _infer_domain_size(n_exc, n_astro)

            config = {
                "architecture": {
                    "n_excitatory": n_exc,
                    "n_inhibitory": n_inh,
                    "astrocyte_domain_size": domain_size,
                },
                "monitoring": {
                    "enabled": enabled,
                    "buffer_size": buffer_size,
                    "record_voltage": record_voltage,
                    "record_isi": record_isi,
                    "snapshot_path": None,
                },
            }
            mon = NetworkMonitor(config)
            mon.total_steps = int(meta["total_steps"])

            # --- accumulators ---
            acc = f["accumulators"]
            v = acc["voltage"]
            mon.voltage_stats.n = int(v["n"][()])
            mon.voltage_stats.mean = torch.from_numpy(v["mean"][...]).to(
                mon.voltage_stats.mean.dtype
            )
            mon.voltage_stats.M2 = torch.from_numpy(v["M2"][...]).to(
                mon.voltage_stats.M2.dtype
            )

            c = acc["calcium"]
            mon.calcium_stats.n = int(c["n"][()])
            mon.calcium_stats.mean = torch.from_numpy(c["mean"][...]).to(
                mon.calcium_stats.mean.dtype
            )
            mon.calcium_stats.M2 = torch.from_numpy(c["M2"][...]).to(
                mon.calcium_stats.M2.dtype
            )

            mon.spike_counts_exc = torch.from_numpy(acc["spike_counts_exc"][...]).to(
                torch.long
            )
            mon.spike_counts_inh = torch.from_numpy(acc["spike_counts_inh"][...]).to(
                torch.long
            )

            # --- isi ---
            isi = f["isi"]
            mon.isi_sum_exc = torch.from_numpy(isi["sum"][...]).to(torch.float32)
            mon.isi_count_exc = torch.from_numpy(isi["count"][...]).to(torch.long)
            mon.last_spike_time_exc = torch.from_numpy(isi["last_time"][...]).to(
                torch.long
            )

            # --- buffers ---
            bufs = f["buffers"]
            _h5_to_ringbuffer(bufs, "spikes_exc", mon.spike_buffer_exc)
            _h5_to_ringbuffer(bufs, "voltage", mon.voltage_buffer)
            _h5_to_ringbuffer(bufs, "ca", mon.ca_buffer)
            _h5_to_ringbuffer(bufs, "weff_mean", mon.weff_mean_history)

            # --- events ---
            ev = f["events"]
            names = [n.decode("utf-8") if isinstance(n, bytes) else str(n)
                     for n in ev["names"][...]]
            steps = [int(s) for s in ev["steps"][...]]
            mon.events = list(zip(names, steps))

        return mon

    @staticmethod
    def read_summary(path: str) -> dict[str, Any]:
        """Лёгкое чтение: только метаданные и финальные скаляры, без буферов."""
        with h5py.File(path, "r") as f:
            meta = dict(f["metadata"].attrs)
            n_exc = int(meta["n_excitatory"])
            n_inh = int(meta["n_inhibitory"])
            n_astro = int(meta["n_astrocytes"])

            acc = f["accumulators"]
            voltage_n = int(acc["voltage"]["n"][()])
            calcium_n = int(acc["calcium"]["n"][()])
            spikes_exc_total = int(acc["spike_counts_exc"][...].sum())
            spikes_inh_total = int(acc["spike_counts_inh"][...].sum())

            n_events = int(f["events"]["steps"].shape[0])

        return {
            **{k: (v.item() if hasattr(v, "item") else v) for k, v in meta.items()},
            "n_excitatory": n_exc,
            "n_inhibitory": n_inh,
            "n_astrocytes": n_astro,
            "voltage_stats_n": voltage_n,
            "calcium_stats_n": calcium_n,
            "spike_counts_exc_total": spikes_exc_total,
            "spike_counts_inh_total": spikes_inh_total,
            "n_events": n_events,
        }


def _infer_domain_size(n_excitatory: int, n_astrocytes: int) -> int:
    """Подобрать ``domain_size``, при котором AstrocyteLayer-математика даёт ``n_astrocytes``.

    Логика AstrocyteLayer:
        n_astrocytes = ceil(n_excitatory / domain_size**2)

    Перебираем разумный диапазон domain_size (1..32), возвращаем первый,
    дающий нужное значение. Это позволяет восстановить config из снапшота
    без хранения domain_size явно (он не входит в стандартные метаданные
    мониторинга — только n_astrocytes уже посчитанный).
    """
    for ds in range(1, 33):
        per_domain = ds * ds
        n = (n_excitatory + per_domain - 1) // per_domain
        if n == n_astrocytes:
            return ds
    raise ValueError(
        f"Cannot infer domain_size for n_excitatory={n_excitatory}, "
        f"n_astrocytes={n_astrocytes}"
    )
