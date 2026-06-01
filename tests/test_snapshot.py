"""Тесты для ``monitoring.snapshot.SnapshotWriter`` / ``SnapshotReader``."""

from pathlib import Path

import torch

from monitoring.monitor import NetworkMonitor
from monitoring.snapshot import SnapshotReader, SnapshotWriter


def _make_config(
    n_exc: int = 16,
    n_inh: int = 4,
    domain_size: int = 2,
    buffer_size: int = 50,
    enabled: bool = True,
) -> dict:
    return {
        "architecture": {
            "n_excitatory": n_exc,
            "n_inhibitory": n_inh,
            "astrocyte_domain_size": domain_size,
        },
        "monitoring": {
            "enabled": enabled,
            "buffer_size": buffer_size,
            "record_voltage": True,
            "record_isi": True,
            "snapshot_path": None,
        },
    }


def _populate_monitor(mon: NetworkMonitor, n_exc: int, n_inh: int, n_astro: int,
                     n_steps: int = 100) -> None:
    """Прогнать монитор серией синтетических обновлений."""
    torch.manual_seed(42)
    for step in range(n_steps):
        spikes_exc = torch.bernoulli(torch.full((n_exc,), 0.1))
        spikes_inh = torch.bernoulli(torch.full((n_inh,), 0.1))
        state = {
            "exc_spikes": spikes_exc,
            "inh_spikes": spikes_inh,
            "exc_v": torch.randn(n_exc) * 5 - 65,
            "ca": torch.rand(n_astro) * 0.5,
            "a_astro": torch.zeros(n_astro),
            "w_eff": torch.full((n_exc, n_exc), 0.5) + torch.randn(n_exc, n_exc) * 0.01,
            "w_base": torch.full((n_exc, n_exc), 0.5),
            "step_tensor": torch.tensor([step], dtype=torch.long),
            "phase": "test",
        }
        mon.update(state)


def test_snapshot_roundtrip(tmp_path: Path):
    """Сохранение и загрузка восстанавливают все накопители побитово."""
    cfg = _make_config(n_exc=16, n_inh=4, domain_size=2, buffer_size=50)
    n_astro = 16 // 4
    mon = NetworkMonitor(cfg)
    _populate_monitor(mon, 16, 4, n_astro, n_steps=100)
    mon.mark_event("phase_start:A", 10)
    mon.mark_event("phase_start:B", 50)

    snap_path = tmp_path / "test.h5"
    SnapshotWriter.write(mon, str(snap_path))
    assert snap_path.exists()

    restored = SnapshotReader.read(str(snap_path))

    # Размерности.
    assert restored._n_exc == mon._n_exc
    assert restored._n_inh == mon._n_inh
    assert restored._n_astro == mon._n_astro
    assert restored.buffer_size == mon.buffer_size
    assert restored.total_steps == mon.total_steps

    # Welford-накопители.
    assert restored.voltage_stats.n == mon.voltage_stats.n
    assert torch.equal(restored.voltage_stats.mean, mon.voltage_stats.mean)
    assert torch.equal(restored.voltage_stats.M2, mon.voltage_stats.M2)
    assert restored.calcium_stats.n == mon.calcium_stats.n
    assert torch.equal(restored.calcium_stats.mean, mon.calcium_stats.mean)
    assert torch.equal(restored.calcium_stats.M2, mon.calcium_stats.M2)

    # Спайк-счётчики и ISI.
    assert torch.equal(restored.spike_counts_exc, mon.spike_counts_exc)
    assert torch.equal(restored.spike_counts_inh, mon.spike_counts_inh)
    assert torch.equal(restored.isi_sum_exc, mon.isi_sum_exc)
    assert torch.equal(restored.isi_count_exc, mon.isi_count_exc)
    assert torch.equal(restored.last_spike_time_exc, mon.last_spike_time_exc)

    # Кольцевые буферы.
    assert torch.equal(
        restored.spike_buffer_exc.get_ordered(),
        mon.spike_buffer_exc.get_ordered(),
    )
    assert torch.equal(
        restored.voltage_buffer.get_ordered(),
        mon.voltage_buffer.get_ordered(),
    )
    assert torch.equal(
        restored.ca_buffer.get_ordered(),
        mon.ca_buffer.get_ordered(),
    )
    assert torch.equal(
        restored.weff_mean_history.get_ordered(),
        mon.weff_mean_history.get_ordered(),
    )

    # События.
    assert restored.events == mon.events


def test_snapshot_read_summary(tmp_path: Path):
    """read_summary() возвращает только метаданные без больших буферов."""
    cfg = _make_config(n_exc=16, n_inh=4, domain_size=2, buffer_size=50)
    mon = NetworkMonitor(cfg)
    _populate_monitor(mon, 16, 4, 4, n_steps=50)
    mon.mark_event("phase_start:A", 10)

    snap_path = tmp_path / "summary.h5"
    SnapshotWriter.write(mon, str(snap_path))

    summary = SnapshotReader.read_summary(str(snap_path))

    expected_keys = {
        "n_excitatory",
        "n_inhibitory",
        "n_astrocytes",
        "voltage_stats_n",
        "calcium_stats_n",
        "spike_counts_exc_total",
        "spike_counts_inh_total",
        "n_events",
    }
    assert expected_keys.issubset(summary.keys())
    assert summary["n_excitatory"] == 16
    assert summary["voltage_stats_n"] == 50
    assert summary["n_events"] == 1


def test_snapshot_size_under_5mb(tmp_path: Path):
    """Размер файла для типичного эксперимента — не более 5 МБ.

    Конфиг: 1000 buffer steps, n_exc=256, n_astro=16.
    """
    cfg = _make_config(n_exc=256, n_inh=64, domain_size=4, buffer_size=1000)
    mon = NetworkMonitor(cfg)
    _populate_monitor(mon, 256, 64, 16, n_steps=1000)

    snap_path = tmp_path / "big.h5"
    SnapshotWriter.write(mon, str(snap_path))

    size_mb = snap_path.stat().st_size / (1024 * 1024)
    assert size_mb < 5.0, f"snapshot size {size_mb:.2f} MB exceeds 5 MB target"


def test_snapshot_with_utf8_events(tmp_path: Path):
    """События с UTF-8 строками (включая кириллицу) сериализуются корректно."""
    cfg = _make_config(n_exc=16, n_inh=4, domain_size=2, buffer_size=20)
    mon = NetworkMonitor(cfg)
    mon.mark_event("phase_start:паттерн_A", 100)
    mon.mark_event("phase_start:паттерн_B", 500)
    mon.mark_event("custom_event_λ", 250)

    snap_path = tmp_path / "utf8.h5"
    SnapshotWriter.write(mon, str(snap_path))
    restored = SnapshotReader.read(str(snap_path))

    assert restored.events == mon.events


def test_snapshot_partial_buffer_roundtrip(tmp_path: Path):
    """Round-trip для не заполненного до конца буфера."""
    cfg = _make_config(n_exc=8, n_inh=2, domain_size=2, buffer_size=100)
    mon = NetworkMonitor(cfg)
    # 30 шагов в буфер на 100 — не заполнен.
    _populate_monitor(mon, 8, 2, 2, n_steps=30)
    assert not mon.spike_buffer_exc.is_full()

    snap_path = tmp_path / "partial.h5"
    SnapshotWriter.write(mon, str(snap_path))
    restored = SnapshotReader.read(str(snap_path))

    assert not restored.spike_buffer_exc.is_full()
    assert restored.spike_buffer_exc.write_pointer == mon.spike_buffer_exc.write_pointer
    assert torch.equal(
        restored.spike_buffer_exc.get_ordered(),
        mon.spike_buffer_exc.get_ordered(),
    )


def test_save_load_through_monitor_methods(tmp_path: Path):
    """monitor.save_snapshot() и NetworkMonitor.load_snapshot() работают."""
    cfg = _make_config(n_exc=16, n_inh=4, domain_size=2, buffer_size=20)
    mon = NetworkMonitor(cfg)
    _populate_monitor(mon, 16, 4, 4, n_steps=15)

    snap_path = tmp_path / "via_method.h5"
    saved = mon.save_snapshot(str(snap_path))
    assert saved == str(snap_path)
    assert snap_path.exists()

    restored = NetworkMonitor.load_snapshot(str(snap_path))
    assert restored.total_steps == mon.total_steps
    assert torch.equal(restored.spike_counts_exc, mon.spike_counts_exc)
