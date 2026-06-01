"""Тесты для ``monitoring.monitor.NetworkMonitor``."""

import numpy as np
import pytest
import torch

from monitoring.monitor import NetworkMonitor, get_phase_at_step


def _make_config(
    enabled: bool = True,
    n_exc: int = 16,
    n_inh: int = 4,
    domain_size: int = 2,
    buffer_size: int = 100,
    record_voltage: bool = True,
    record_isi: bool = True,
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
            "record_voltage": record_voltage,
            "record_isi": record_isi,
            "snapshot_path": None,
        },
    }


def _make_state(
    n_exc: int,
    n_inh: int,
    n_astro: int,
    step: int,
    exc_spikes: torch.Tensor | None = None,
    inh_spikes: torch.Tensor | None = None,
) -> dict:
    if exc_spikes is None:
        exc_spikes = torch.zeros(n_exc)
    if inh_spikes is None:
        inh_spikes = torch.zeros(n_inh)
    return {
        "exc_spikes": exc_spikes,
        "inh_spikes": inh_spikes,
        "exc_v": torch.full((n_exc,), -65.0),
        "ca": torch.full((n_astro,), 0.05),
        "a_astro": torch.zeros(n_astro),
        "w_eff": torch.full((n_exc, n_exc), 0.5),
        "w_base": torch.full((n_exc, n_exc), 0.5),
        "step_tensor": torch.tensor([step], dtype=torch.long),
        "phase": "test",
    }


def test_monitor_init_with_config():
    """Все накопители имеют правильные формы."""
    cfg = _make_config(n_exc=32, n_inh=8, domain_size=4, buffer_size=50)
    mon = NetworkMonitor(cfg)
    n_astro = 32 // 16  # = 2

    assert mon.spike_counts_exc.shape == (32,)
    assert mon.spike_counts_inh.shape == (8,)
    assert mon.voltage_stats.mean.shape == (32,)
    assert mon.calcium_stats.mean.shape == (n_astro,)
    assert mon.weff_mean_history.capacity == 50
    assert mon.last_spike_time_exc.shape == (32,)
    assert torch.all(mon.last_spike_time_exc == -1)
    assert mon.events == []
    assert mon.total_steps == 0
    assert mon.enabled is True


def test_monitor_init_without_monitoring_section():
    """Без секции `monitoring` — fail-safe дефолты, enabled=False."""
    cfg = {
        "architecture": {
            "n_excitatory": 16,
            "n_inhibitory": 4,
            "astrocyte_domain_size": 2,
        },
        # секции `monitoring` нет
    }
    mon = NetworkMonitor(cfg)
    assert mon.enabled is False
    assert mon.buffer_size == 1000


def test_monitor_update_disabled_is_noop():
    """При enabled=False update() не меняет ни одного накопителя."""
    cfg = _make_config(enabled=False)
    mon = NetworkMonitor(cfg)

    # Снимаем состояние «до».
    spike_counts_before = mon.spike_counts_exc.clone()
    voltage_n_before = mon.voltage_stats.n
    events_before = list(mon.events)
    total_before = mon.total_steps

    state = _make_state(
        n_exc=16,
        n_inh=4,
        n_astro=4,
        step=42,
        exc_spikes=torch.ones(16),
        inh_spikes=torch.ones(4),
    )
    mon.update(state)

    assert torch.equal(mon.spike_counts_exc, spike_counts_before)
    assert mon.voltage_stats.n == voltage_n_before
    assert mon.events == events_before
    assert mon.total_steps == total_before


def test_monitor_update_enabled_updates_voltage_stats():
    """При enabled=True voltage_stats.mean совпадает с numpy после серии update()."""
    cfg = _make_config(enabled=True, n_exc=8, n_inh=2, domain_size=2)
    mon = NetworkMonitor(cfg)

    torch.manual_seed(0)
    voltages = []
    for step in range(50):
        v = torch.randn(8) * 5 - 65
        voltages.append(v.numpy())
        state = _make_state(8, 2, n_astro=2, step=step)
        state["exc_v"] = v
        mon.update(state)

    np_mean = np.stack(voltages).mean(axis=0)
    assert mon.voltage_stats.n == 50
    assert torch.allclose(
        mon.voltage_stats.mean, torch.from_numpy(np_mean).float(), atol=1e-5
    )


def test_monitor_spike_counts():
    """Счётчики спайков накапливают по нейронам."""
    cfg = _make_config(enabled=True, n_exc=4, n_inh=2, domain_size=2)
    mon = NetworkMonitor(cfg)

    # Шаги: spikes_exc = [1,0,1,0], [0,1,1,0], [1,1,1,0], [0,0,0,0]
    spike_patterns = [
        torch.tensor([1.0, 0.0, 1.0, 0.0]),
        torch.tensor([0.0, 1.0, 1.0, 0.0]),
        torch.tensor([1.0, 1.0, 1.0, 0.0]),
        torch.tensor([0.0, 0.0, 0.0, 0.0]),
    ]
    for step, sp in enumerate(spike_patterns):
        state = _make_state(4, 2, n_astro=1, step=step, exc_spikes=sp)
        mon.update(state)

    # ИТОГО: [2, 2, 3, 0]
    assert torch.equal(
        mon.spike_counts_exc, torch.tensor([2, 2, 3, 0], dtype=torch.long)
    )


def test_monitor_isi():
    """Два спайка на нейроне 0 на шагах 5 и 15 → isi_sum=10, isi_count=1."""
    cfg = _make_config(enabled=True, n_exc=4, n_inh=2, domain_size=2)
    mon = NetworkMonitor(cfg)

    for step in range(20):
        sp = torch.zeros(4)
        if step == 5 or step == 15:
            sp[0] = 1.0
        state = _make_state(4, 2, n_astro=1, step=step, exc_spikes=sp)
        mon.update(state)

    assert mon.isi_sum_exc[0].item() == 10.0
    assert mon.isi_count_exc[0].item() == 1
    # На остальных нейронах ISI не накопился.
    assert mon.isi_sum_exc[1:].sum().item() == 0.0
    assert mon.isi_count_exc[1:].sum().item() == 0


def test_monitor_mark_event():
    """mark_event() добавляет кортеж (name, step) в events."""
    cfg = _make_config(enabled=True)
    mon = NetworkMonitor(cfg)

    mon.mark_event("phase_start:pattern_A", 100)
    mon.mark_event("phase_start:pattern_B", 500)

    assert mon.events == [
        ("phase_start:pattern_A", 100),
        ("phase_start:pattern_B", 500),
    ]


def test_monitor_get_summary():
    """get_summary() возвращает dict с нужными ключами без падения."""
    cfg = _make_config(enabled=True)
    mon = NetworkMonitor(cfg)
    state = _make_state(16, 4, 4, step=1, exc_spikes=torch.ones(16))
    mon.update(state)

    summary = mon.get_summary()
    expected_keys = {
        "enabled",
        "total_steps",
        "n_events",
        "buffer_full",
        "spike_counts_exc_total",
        "spike_counts_inh_total",
        "voltage_mean_avg",
        "calcium_mean_avg",
        "isi_count_total",
    }
    assert set(summary.keys()) == expected_keys
    assert summary["enabled"] is True
    assert summary["total_steps"] == 1


def test_monitor_reset():
    """reset() возвращает все накопители в исходное состояние."""
    cfg = _make_config(enabled=True)
    mon = NetworkMonitor(cfg)

    for step in range(10):
        sp = torch.ones(16)
        state = _make_state(16, 4, 4, step=step, exc_spikes=sp)
        mon.update(state)
    mon.mark_event("phase_start:test", 5)

    mon.reset()

    assert torch.all(mon.spike_counts_exc == 0)
    assert torch.all(mon.spike_counts_inh == 0)
    assert mon.voltage_stats.n == 0
    assert mon.calcium_stats.n == 0
    assert torch.all(mon.last_spike_time_exc == -1)
    assert torch.all(mon.isi_sum_exc == 0)
    assert torch.all(mon.isi_count_exc == 0)
    assert mon.events == []
    assert mon.total_steps == 0
    assert not mon.spike_buffer_exc.is_full()


def test_monitor_save_snapshot_without_path_raises():
    """save_snapshot() без path и без snapshot_path в конфиге — ValueError."""
    cfg = _make_config(enabled=True)
    mon = NetworkMonitor(cfg)
    with pytest.raises(ValueError):
        mon.save_snapshot()


def test_get_phase_at_step():
    """get_phase_at_step() корректно восстанавливает активную фазу."""
    events = [
        ("phase_start:A", 100),
        ("other_event", 200),  # не phase_start, игнорируется
        ("phase_start:B", 500),
        ("phase_start:A", 1000),
    ]
    assert get_phase_at_step(50, events) == "unknown"
    assert get_phase_at_step(100, events) == "A"
    assert get_phase_at_step(200, events) == "A"
    assert get_phase_at_step(499, events) == "A"
    assert get_phase_at_step(500, events) == "B"
    assert get_phase_at_step(999, events) == "B"
    assert get_phase_at_step(1000, events) == "A"
    assert get_phase_at_step(99999, events) == "A"


def test_get_phase_at_step_empty_events():
    """Пустой список событий → 'unknown' для любого шага."""
    assert get_phase_at_step(0, []) == "unknown"
    assert get_phase_at_step(1000, []) == "unknown"


def test_monitor_buffer_after_overflow():
    """Кольцевые буферы хранят последние N шагов после переполнения."""
    cfg = _make_config(enabled=True, n_exc=4, n_inh=2, domain_size=2, buffer_size=5)
    mon = NetworkMonitor(cfg)

    for step in range(8):
        sp = torch.full((4,), float(step))
        state = _make_state(4, 2, 1, step=step, exc_spikes=sp)
        mon.update(state)

    assert mon.spike_buffer_exc.is_full()
    out = mon.spike_buffer_exc.get_ordered()
    assert out.shape == (5, 4)
    # Последние 5 шагов (step 3..7), на каждом spikes = step.
    assert torch.equal(out[:, 0], torch.tensor([3.0, 4.0, 5.0, 6.0, 7.0]))
