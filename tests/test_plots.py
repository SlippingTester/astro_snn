"""Round-trip тесты для трёх графиков из ``monitoring.plots``."""

from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import torch

from monitoring.monitor import NetworkMonitor
from monitoring.plots.phase_portrait import plot_phase_portrait
from monitoring.plots.psth import plot_psth
from monitoring.plots.reordered_raster import plot_reordered_raster


def _make_synthetic_snapshot(tmp_path: Path, n_steps: int = 50) -> str:
    """Создаёт минимальный snapshot для тестирования графиков."""
    config = {
        "architecture": {
            "n_excitatory": 64,
            "n_inhibitory": 16,
            "astrocyte_domain_size": 4,
        },
        "monitoring": {
            "enabled": True,
            "buffer_size": 100,
            "record_voltage": True,
            "record_isi": True,
            "snapshot_path": None,
        },
    }
    monitor = NetworkMonitor(config)
    monitor.mark_event("phase_start:pattern_A", 0)

    n_exc, n_astro = 64, 4
    torch.manual_seed(0)
    for step in range(n_steps):
        spikes = torch.bernoulli(torch.full((n_exc,), 0.1))
        monitor.update({
            "exc_spikes": spikes,
            "inh_spikes": torch.bernoulli(torch.full((16,), 0.1)),
            "exc_v": torch.randn(n_exc) * 5 - 65,
            "ca": torch.rand(n_astro) * 0.5,
            "a_astro": torch.zeros(n_astro),
            "w_eff": torch.full((n_exc, n_exc), 0.5),
            "w_base": torch.full((n_exc, n_exc), 0.5),
            "step_tensor": torch.tensor([step], dtype=torch.long),
            "phase": "pattern_A",
        })

    monitor.mark_event("phase_start:pattern_B", 25)

    snap_path = tmp_path / "synthetic.h5"
    monitor.save_snapshot(str(snap_path))
    return str(snap_path)


def test_plot_reordered_raster_roundtrip(tmp_path):
    snap_path = _make_synthetic_snapshot(tmp_path)
    domain_map = torch.arange(64) // 16  # 16 нейронов на домен → 4 домена

    fig = plot_reordered_raster(snap_path, domain_map)
    assert isinstance(fig, matplotlib.figure.Figure)

    out_path = tmp_path / "raster.png"
    fig.savefig(out_path)
    assert out_path.exists()
    plt.close(fig)


def test_plot_reordered_raster_sort_modes(tmp_path):
    """Все три режима сортировки возвращают Figure без ошибок."""
    snap_path = _make_synthetic_snapshot(tmp_path)
    domain_map = torch.arange(64) // 16

    for mode in ("domain", "rate", "domain_then_rate"):
        fig = plot_reordered_raster(snap_path, domain_map, sort_by=mode)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)


def test_plot_phase_portrait_roundtrip(tmp_path):
    snap_path = _make_synthetic_snapshot(tmp_path)

    fig = plot_phase_portrait(snap_path, x_var="ca", y_var="weff_mean")
    assert isinstance(fig, matplotlib.figure.Figure)
    fig.savefig(tmp_path / "phase.png")
    plt.close(fig)


def test_plot_phase_portrait_voltage_ca(tmp_path):
    """Поддержка пары (voltage, ca)."""
    snap_path = _make_synthetic_snapshot(tmp_path)

    fig = plot_phase_portrait(snap_path, x_var="voltage", y_var="ca")
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)


def test_plot_psth_roundtrip(tmp_path):
    snap_path = _make_synthetic_snapshot(tmp_path)

    fig = plot_psth(
        snap_path,
        event_name="phase_start:pattern_B",
        window_pre_ms=2.0,
        window_post_ms=2.0,
        bin_size_ms=0.5,
    )
    assert isinstance(fig, matplotlib.figure.Figure)
    fig.savefig(tmp_path / "psth.png")
    plt.close(fig)


def test_plot_psth_no_matching_event_returns_figure(tmp_path):
    """Событие с указанным именем отсутствует — функция всё равно возвращает Figure."""
    snap_path = _make_synthetic_snapshot(tmp_path)

    fig = plot_psth(
        snap_path,
        event_name="nonexistent_event",
        window_pre_ms=1.0,
        window_post_ms=1.0,
        bin_size_ms=0.5,
    )
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)
