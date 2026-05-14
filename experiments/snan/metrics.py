"""Метрики для анализа SNAN-протокола (Этап 8 part B).

Все функции работают со структурой результата `_run_testing` из
`protocol.py`:

    {
        'per_pattern': {
            pattern_name: {
                'noise_X.XX': [{'rep': int, 'corr_with_target': float,
                                'corr_with_others': dict, ...}, ...]
            }
        },
        'config': {...},
        'wall_time_sec': float,
    }

Главные метрики:
* separability_at_noise(results, noise) — diag − off, агрегированный
  по всем парам и repetitions.
* confusion_matrix(results, noise) — N×N матрица correlations.
* robustness_curve(results_acm, results_snn) — corr vs noise level
  для двух сетей.
* verdict(sustained_acm, sustained_snn, cued_acm, cued_snn) — H1/H2/H3.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _noise_keys(results: dict[str, Any]) -> list[str]:
    """Извлечь все ключи noise_X.XX из results['per_pattern']."""
    sample_pattern = next(iter(results["per_pattern"].values()))
    return list(sample_pattern.keys())


def _pattern_names(results: dict[str, Any]) -> list[str]:
    return list(results["per_pattern"].keys())


def separability_at_noise(
    results: dict[str, Any],
    noise_level: float,
) -> dict[str, float]:
    """Для одного уровня шума: diag = mean(corr_with_target по
    паттернам и rep'ам), off = mean(corr_with_others по парам и rep'ам).

    Returns
    -------
    {'diag': float, 'off': float, 'separability': float}
    """
    nl_key = f"noise_{noise_level:.2f}"
    pattern_names = _pattern_names(results)
    diag_vals: list[float] = []
    off_vals: list[float] = []

    for pname in pattern_names:
        if nl_key not in results["per_pattern"][pname]:
            raise KeyError(
                f"noise level {noise_level} not in results "
                f"(available: {_noise_keys(results)})"
            )
        for rep_block in results["per_pattern"][pname][nl_key]:
            diag_vals.append(rep_block["corr_with_target"])
            off_vals.extend(rep_block["corr_with_others"].values())

    diag_mean = float(np.mean(diag_vals)) if diag_vals else 0.0
    off_mean = float(np.mean(off_vals)) if off_vals else 0.0
    return {
        "diag": round(diag_mean, 4),
        "off": round(off_mean, 4),
        "separability": round(diag_mean - off_mean, 4),
        "n_diag_samples": len(diag_vals),
        "n_off_samples": len(off_vals),
    }


def confusion_matrix(
    results: dict[str, Any],
    noise_level: float,
) -> dict[str, Any]:
    """N×N матрица: C[i, j] = mean correlation между recall(паттерн i)
    и imprint(паттерн j) по всем repetitions.

    Returns
    -------
    {
        'pattern_names': list[str],  # порядок строк/колонок
        'matrix': list[list[float]],  # N×N
        'noise_level': float,
    }
    """
    nl_key = f"noise_{noise_level:.2f}"
    pattern_names = _pattern_names(results)
    n = len(pattern_names)
    cm = np.zeros((n, n))

    for i, pname_recall in enumerate(pattern_names):
        rep_blocks = results["per_pattern"][pname_recall][nl_key]
        # diagonal: corr_with_target
        diag_avg = float(np.mean([rb["corr_with_target"]
                                   for rb in rep_blocks]))
        cm[i, i] = diag_avg
        # off: corr_with_others
        for j, pname_imprint in enumerate(pattern_names):
            if i == j:
                continue
            corrs = [rb["corr_with_others"][pname_imprint]
                     for rb in rep_blocks]
            cm[i, j] = float(np.mean(corrs))

    return {
        "pattern_names": pattern_names,
        "matrix": [[round(float(v), 4) for v in row] for row in cm],
        "noise_level": noise_level,
    }


def robustness_curve(
    results_acm: dict[str, Any],
    results_snn: dict[str, Any],
) -> dict[str, Any]:
    """Кривая corr_with_target vs noise_level для двух сетей (ACM и SNN).

    Возвращает mean ± std по всем (паттерн, rep) комбинациям при каждом
    уровне шума.
    """
    noise_keys = _noise_keys(results_acm)
    if noise_keys != _noise_keys(results_snn):
        raise ValueError("ACM и SNN results имеют разные noise levels")

    noise_levels = []
    corr_acm_mean = []
    corr_acm_std = []
    corr_snn_mean = []
    corr_snn_std = []
    delta_corr = []

    for nl_key in noise_keys:
        nl = float(nl_key.replace("noise_", ""))
        noise_levels.append(nl)

        acm_corrs: list[float] = []
        snn_corrs: list[float] = []
        for pname in _pattern_names(results_acm):
            for rb in results_acm["per_pattern"][pname][nl_key]:
                acm_corrs.append(rb["corr_with_target"])
            for rb in results_snn["per_pattern"][pname][nl_key]:
                snn_corrs.append(rb["corr_with_target"])
        a_mean = float(np.mean(acm_corrs)) if acm_corrs else 0.0
        a_std = float(np.std(acm_corrs)) if acm_corrs else 0.0
        s_mean = float(np.mean(snn_corrs)) if snn_corrs else 0.0
        s_std = float(np.std(snn_corrs)) if snn_corrs else 0.0
        corr_acm_mean.append(round(a_mean, 4))
        corr_acm_std.append(round(a_std, 4))
        corr_snn_mean.append(round(s_mean, 4))
        corr_snn_std.append(round(s_std, 4))
        delta_corr.append(round(a_mean - s_mean, 4))

    return {
        "noise_levels": noise_levels,
        "corr_acm_mean": corr_acm_mean,
        "corr_acm_std": corr_acm_std,
        "corr_snn_mean": corr_snn_mean,
        "corr_snn_std": corr_snn_std,
        "delta_corr_at_each_noise": delta_corr,
    }


def aggregate_separability(
    results_acm: dict[str, Any],
    results_snn: dict[str, Any],
) -> dict[str, Any]:
    """Δseparability(γ=2 vs γ=0) на каждом уровне шума."""
    noise_keys = _noise_keys(results_acm)
    out: dict[str, Any] = {
        "by_noise": {},
        "noise_levels": [],
        "delta_separability": [],
        "separability_acm": [],
        "separability_snn": [],
    }
    for nl_key in noise_keys:
        nl = float(nl_key.replace("noise_", ""))
        sep_acm = separability_at_noise(results_acm, nl)
        sep_snn = separability_at_noise(results_snn, nl)
        delta = sep_acm["separability"] - sep_snn["separability"]
        out["by_noise"][nl_key] = {
            "acm": sep_acm,
            "snn": sep_snn,
            "delta_separability": round(delta, 4),
        }
        out["noise_levels"].append(nl)
        out["delta_separability"].append(round(delta, 4))
        out["separability_acm"].append(sep_acm["separability"])
        out["separability_snn"].append(sep_snn["separability"])
    return out


def verdict(
    sustained_acm: dict[str, Any],
    sustained_snn: dict[str, Any],
    cued_acm: dict[str, Any],
    cued_snn: dict[str, Any],
    h1_threshold: float = 0.05,
    h2_threshold: float = 0.10,
    h3_threshold: float = 0.05,
) -> dict[str, Any]:
    """Итоговый verdict по 3 гипотезам (TASK §1.3 + §7).

    H1: Δsep(sustained, noise=0) ≥ h1_threshold
    H2: Δcorr(sustained, noise=0.3) ≥ h2_threshold
    H3: Δsep(cued, *) < h3_threshold для всех noise levels
    """
    # H1.
    sus_sep0_acm = separability_at_noise(sustained_acm, 0.0)["separability"]
    sus_sep0_snn = separability_at_noise(sustained_snn, 0.0)["separability"]
    delta_sep_sustained_n0 = sus_sep0_acm - sus_sep0_snn
    h1 = delta_sep_sustained_n0 >= h1_threshold

    # H2.
    rob = robustness_curve(sustained_acm, sustained_snn)
    # Найти индекс ближайшего к 0.3 noise level.
    try:
        idx_03 = rob["noise_levels"].index(0.3)
    except ValueError:
        idx_03 = min(range(len(rob["noise_levels"])),
                     key=lambda i: abs(rob["noise_levels"][i] - 0.3))
    delta_corr_n03 = rob["delta_corr_at_each_noise"][idx_03]
    h2 = delta_corr_n03 >= h2_threshold

    # H3 — cued должен быть negligible на ВСЕХ уровнях шума.
    cued_agg = aggregate_separability(cued_acm, cued_snn)
    cued_max_delta = max(cued_agg["delta_separability"]) if cued_agg["delta_separability"] else 0.0
    h3 = cued_max_delta < h3_threshold

    if h1 and h2 and h3:
        summary = "all_three_confirmed"
    elif h1 and h2 and not h3:
        summary = "H1_H2_only"
    elif h1 and not h2 and h3:
        summary = "H1_H3_only"
    elif h1 and not h2 and not h3:
        summary = "H1_only"
    elif not h1 and h3:
        summary = "H3_only"
    elif not h1 and not h2 and not h3:
        summary = "none_confirmed"
    else:
        summary = "other"

    return {
        "H1_sustained_at_noise_0": bool(h1),
        "H2_robustness_at_noise_0_3": bool(h2),
        "H3_cued_negligible": bool(h3),
        "delta_sep_sustained_at_noise_0": round(delta_sep_sustained_n0, 4),
        "delta_corr_sustained_at_noise_0_3": round(delta_corr_n03, 4),
        "max_delta_sep_cued": round(cued_max_delta, 4),
        "summary": summary,
        "consequence_1_confirmed_in_reformulated_form": bool(h1 and h2),
        "methodological_contribution": bool(h3 and (h1 or h2)),
        "thresholds": {
            "h1": h1_threshold,
            "h2": h2_threshold,
            "h3": h3_threshold,
        },
    }


def compare_protocols(
    sustained_acm: dict[str, Any],
    sustained_snn: dict[str, Any],
    cued_acm: dict[str, Any],
    cued_snn: dict[str, Any],
) -> dict[str, Any]:
    """B.5 — сравнительный анализ sustained vs cued.

    Главные выводы для главы 3 ВКР: насколько временной масштаб
    стимуляции критичен для активации астроцитов.
    """
    sus_sep_n0 = separability_at_noise(sustained_acm, 0.0)["separability"]
    cued_sep_n0 = separability_at_noise(cued_acm, 0.0)["separability"]

    rob_sus = robustness_curve(sustained_acm, sustained_snn)
    rob_cued = robustness_curve(cued_acm, cued_snn)

    try:
        i_sus = rob_sus["noise_levels"].index(0.3)
        i_cued = rob_cued["noise_levels"].index(0.3)
    except ValueError:
        i_sus = i_cued = -1

    # a_astro mean — собираем по всем (pattern, noise, rep) для ACM в
    # обоих протоколах.
    def _a_astro_agg(results):
        vals = []
        for pname, by_noise in results["per_pattern"].items():
            for nl_key, reps in by_noise.items():
                for rb in reps:
                    vals.append(rb["a_astro_mean_during_window"])
        return float(np.mean(vals)) if vals else 0.0

    a_astro_sus_acm = _a_astro_agg(sustained_acm)
    a_astro_cued_acm = _a_astro_agg(cued_acm)
    a_astro_ratio = (a_astro_sus_acm / a_astro_cued_acm
                     if a_astro_cued_acm > 1e-6
                     else float("inf"))

    if a_astro_sus_acm > 0.05 and a_astro_cued_acm < 0.01:
        interpretation = "sustained_required_for_astrocytes"
    elif a_astro_sus_acm < 0.01 and a_astro_cued_acm < 0.01:
        interpretation = "astrocytes_silent_in_both"
    elif a_astro_sus_acm > 0.05 and a_astro_cued_acm > 0.05:
        interpretation = "astrocytes_active_in_both"
    else:
        interpretation = "intermediate"

    return {
        "delta_separability_sustained_minus_cued_at_noise_0": round(
            sus_sep_n0 - cued_sep_n0, 4),
        "delta_corr_sustained_minus_cued_at_noise_0_3": round(
            (rob_sus["delta_corr_at_each_noise"][i_sus]
             - rob_cued["delta_corr_at_each_noise"][i_cued])
            if i_sus >= 0 else 0.0, 4),
        "a_astro_mean_sustained_acm": round(a_astro_sus_acm, 6),
        "a_astro_mean_cued_acm": round(a_astro_cued_acm, 6),
        "a_astro_ratio_sustained_to_cued": (
            round(a_astro_ratio, 2) if np.isfinite(a_astro_ratio) else "inf"),
        "interpretation": interpretation,
    }
