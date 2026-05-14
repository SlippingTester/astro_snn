"""Тесты для experiments/snan/metrics.py.

Используют синтетические results-структуры (без реального прогона сети).
"""
from __future__ import annotations

from experiments.snan.metrics import (
    aggregate_separability, confusion_matrix, robustness_curve,
    separability_at_noise, verdict, compare_protocols,
)


def _make_fake_results(
    pattern_names: list[str],
    noise_levels: list[float],
    n_reps: int,
    diag_corr: float,
    off_corr: float,
    a_astro_mean: float,
):
    """Синтетические results: каждый rep даёт одинаковые corr_with_target
    = diag_corr и corr_with_others[*] = off_corr.
    """
    per_pattern = {}
    for pname in pattern_names:
        per_pattern[pname] = {}
        for nl in noise_levels:
            nl_key = f"noise_{nl:.2f}"
            reps = []
            for r in range(n_reps):
                corr_others = {
                    other: off_corr for other in pattern_names if other != pname
                }
                reps.append({
                    "rep": r,
                    "corr_with_target": diag_corr,
                    "corr_with_others": corr_others,
                    "a_astro_mean_during_window": a_astro_mean,
                    "a_astro_at_window_start": a_astro_mean,
                    "a_astro_at_window_end": a_astro_mean,
                    "mean_exc_rate_during_window_hz": 10.0,
                    "wall_time_sec": 0.1,
                })
            per_pattern[pname][nl_key] = reps
    return {
        "per_pattern": per_pattern,
        "config": {"pattern_names": pattern_names},
        "wall_time_sec": 0.0,
    }


def test_separability_at_zero_noise():
    """diag=0.8, off=0.4 → separability=0.4."""
    res = _make_fake_results(
        ["K", "A", "X"], [0.0], n_reps=3,
        diag_corr=0.8, off_corr=0.4, a_astro_mean=0.3,
    )
    sep = separability_at_noise(res, 0.0)
    assert abs(sep["diag"] - 0.8) < 1e-6
    assert abs(sep["off"] - 0.4) < 1e-6
    assert abs(sep["separability"] - 0.4) < 1e-6


def test_confusion_matrix_diagonal_dominates():
    """C[i,i] = diag_corr, C[i,j] = off_corr for i!=j."""
    res = _make_fake_results(
        ["K", "A"], [0.0], n_reps=2,
        diag_corr=0.9, off_corr=0.3, a_astro_mean=0.0,
    )
    cm = confusion_matrix(res, 0.0)
    assert cm["pattern_names"] == ["K", "A"]
    m = cm["matrix"]
    assert abs(m[0][0] - 0.9) < 1e-6
    assert abs(m[1][1] - 0.9) < 1e-6
    assert abs(m[0][1] - 0.3) < 1e-6
    assert abs(m[1][0] - 0.3) < 1e-6


def test_robustness_curve_correct_length():
    """robustness_curve возвращает массивы длины N_noise."""
    res_acm = _make_fake_results(
        ["K", "A"], [0.0, 0.1, 0.2, 0.3], n_reps=3,
        diag_corr=0.8, off_corr=0.3, a_astro_mean=0.3,
    )
    res_snn = _make_fake_results(
        ["K", "A"], [0.0, 0.1, 0.2, 0.3], n_reps=3,
        diag_corr=0.6, off_corr=0.3, a_astro_mean=0.0,
    )
    rob = robustness_curve(res_acm, res_snn)
    assert len(rob["noise_levels"]) == 4
    assert len(rob["corr_acm_mean"]) == 4
    assert len(rob["corr_snn_mean"]) == 4
    assert len(rob["delta_corr_at_each_noise"]) == 4
    # ACM corr=0.8, SNN corr=0.6 → delta=+0.2.
    for d in rob["delta_corr_at_each_noise"]:
        assert abs(d - 0.2) < 1e-6


def test_aggregate_separability_keys():
    """aggregate_separability возвращает корректные ключи и значения."""
    res_acm = _make_fake_results(
        ["K", "A"], [0.0, 0.3], n_reps=2,
        diag_corr=0.8, off_corr=0.3, a_astro_mean=0.3,
    )
    res_snn = _make_fake_results(
        ["K", "A"], [0.0, 0.3], n_reps=2,
        diag_corr=0.7, off_corr=0.4, a_astro_mean=0.0,
    )
    agg = aggregate_separability(res_acm, res_snn)
    assert "by_noise" in agg
    assert "noise_0.00" in agg["by_noise"]
    assert "noise_0.30" in agg["by_noise"]
    # ACM sep=0.5, SNN sep=0.3 → delta=0.2.
    assert abs(
        agg["by_noise"]["noise_0.00"]["delta_separability"] - 0.2
    ) < 1e-6


def test_verdict_h1_h2_h3_pass():
    """all_three_confirmed когда все три гипотезы выполнены."""
    sustained_acm = _make_fake_results(
        ["K", "A"], [0.0, 0.3], n_reps=3,
        diag_corr=0.8, off_corr=0.3, a_astro_mean=0.3,
    )
    sustained_snn = _make_fake_results(
        ["K", "A"], [0.0, 0.3], n_reps=3,
        diag_corr=0.6, off_corr=0.5, a_astro_mean=0.0,
    )
    cued_acm = _make_fake_results(
        ["K", "A"], [0.0, 0.3], n_reps=3,
        diag_corr=0.5, off_corr=0.4, a_astro_mean=0.0,
    )
    cued_snn = _make_fake_results(
        ["K", "A"], [0.0, 0.3], n_reps=3,
        diag_corr=0.5, off_corr=0.4, a_astro_mean=0.0,
    )
    v = verdict(sustained_acm, sustained_snn, cued_acm, cued_snn)
    # ACM diag=0.8, off=0.3 → sep=0.5; SNN sep=0.1 → Δsep=0.4 ≥ 0.05 → H1 PASS.
    # ACM corr=0.8, SNN corr=0.6 → Δcorr=0.2 ≥ 0.10 → H2 PASS.
    # cued ACM sep=0.1, SNN sep=0.1 → Δsep=0 < 0.05 → H3 PASS.
    assert v["H1_sustained_at_noise_0"] is True
    assert v["H2_robustness_at_noise_0_3"] is True
    assert v["H3_cued_negligible"] is True
    assert v["summary"] == "all_three_confirmed"
    assert v["consequence_1_confirmed_in_reformulated_form"] is True
    assert v["methodological_contribution"] is True


def test_verdict_none_confirmed():
    """Все три гипотезы False → none_confirmed."""
    res = _make_fake_results(
        ["K", "A"], [0.0, 0.3], n_reps=3,
        diag_corr=0.5, off_corr=0.5, a_astro_mean=0.0,
    )
    v = verdict(res, res, res, res)
    # Все равны → Δsep = 0 везде → H1 fail, H2 fail.
    # H3 — cued Δsep = 0 < 0.05 → H3 PASS.
    assert v["H3_cued_negligible"] is True
    assert v["summary"] == "H3_only"


def test_compare_protocols_interpretation():
    """sustained_acm с активными астроцитами + cued_acm с тихими →
    'sustained_required_for_astrocytes'.
    """
    sustained_acm = _make_fake_results(
        ["K"], [0.0], n_reps=2,
        diag_corr=0.8, off_corr=0.3, a_astro_mean=0.3,
    )
    sustained_snn = _make_fake_results(
        ["K"], [0.0], n_reps=2,
        diag_corr=0.6, off_corr=0.4, a_astro_mean=0.0,
    )
    cued_acm = _make_fake_results(
        ["K"], [0.0], n_reps=2,
        diag_corr=0.5, off_corr=0.4, a_astro_mean=0.0,
    )
    cued_snn = _make_fake_results(
        ["K"], [0.0], n_reps=2,
        diag_corr=0.5, off_corr=0.4, a_astro_mean=0.0,
    )
    cmp = compare_protocols(sustained_acm, sustained_snn, cued_acm, cued_snn)
    assert cmp["interpretation"] == "sustained_required_for_astrocytes"
