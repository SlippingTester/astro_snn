"""block2d Шаг 2 — canonical snapshot для domain_layout=block2d.

Прогоняет тот же canonical-сценарий, что генерил baseline_metrics.json
(seed=42, 40000 мс, generate_switching_input), но с
cfg["_domain_layout"]="block2d". Сохраняет 18 метрик в НОВЫЙ файл
baseline_metrics_block2d.json. Старый baseline_metrics.json (linear)
НЕ трогается.

run_canonical_layout(layout) переиспользует helpers acm_vs_snn —
используется и здесь, и в маркере regression_block2d (test_smoke).

CLI: python -m experiments.snan.gen_block2d_baseline
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from experiments.acm_vs_snn import (  # noqa: E402
    BASELINE_CFG, generate_switching_input, run_one_network,
    compute_metrics, resolve_device,
)
from utils.config import load_config  # noqa: E402

LINEAR_JSON = REPO_ROOT / "baseline_metrics.json"
BLOCK2D_JSON = REPO_ROOT / "baseline_metrics_block2d.json"
IMPL_JSON = REPO_ROOT / "results" / "etap_8_impl" / "etap_8_impl.json"


def run_canonical_layout(layout: str = "block2d", seed: int = 42,
                         device: str | None = None) -> dict[str, Any]:
    """Канонический прогон с заданным domain_layout. Структура метрик
    идентична acm_vs_snn.run_canonical.

    Parameters
    ----------
    layout : str
        Раскладка астроцитарных доменов ('block2d' или 'linear').
    seed : int
        Начальный seed для всех источников рандома.
    device : str or None
        Если задан ('cpu' или 'cuda') — override `runtime.device` в конфиге.
        Если None (default) — используется значение из конфига как было.
        Аддитивно: при device=None поведение не меняется.
    """
    config = load_config(BASELINE_CFG)
    config = copy.deepcopy(config)
    config["_domain_layout"] = layout
    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]

    # device-override: если передан явный device, перезаписать
    # runtime.device в локальной копии конфига до resolve_device.
    if device is not None:
        config.setdefault("runtime", {})["device"] = device

    device = resolve_device(config.get("runtime", {}).get("device", "auto"))
    print(f"[INFO] Using device: {device}")

    duration_ms = 40000.0
    n_steps = int(duration_ms / dt)
    stim_steps = int(10000.0 / dt)

    torch.manual_seed(seed)
    input_spikes = generate_switching_input(n_steps, n_input, dt, stim_steps)

    t0 = time.perf_counter()
    cfg_acm = copy.deepcopy(config)
    torch.manual_seed(seed)
    hist_acm, net_acm = run_one_network(cfg_acm, input_spikes, device=device)
    m_acm = compute_metrics(hist_acm, net_acm, n_exc, n_inh, n_steps, dt)

    cfg_snn = copy.deepcopy(config)
    cfg_snn["astrocytes"]["gamma"] = 0.0
    torch.manual_seed(seed)
    hist_snn, net_snn = run_one_network(cfg_snn, input_spikes, device=device)
    m_snn = compute_metrics(hist_snn, net_snn, n_exc, n_inh, n_steps, dt)
    wall = time.perf_counter() - t0

    return {"acm_snn": m_acm, "snn_baseline": m_snn,
            "wall_time_seconds": round(wall, 3)}


def main() -> int:
    print("[b2d-snap] running canonical block2d (~25 min)...",
          file=sys.stderr)
    res = run_canonical_layout("block2d", seed=42)

    linear = json.loads(LINEAR_JSON.read_text(encoding="utf-8"))
    out = {
        "experiment": "canonical_block2d_snapshot",
        "domain_layout": "block2d",
        "scenario": linear.get("scenario"),
        "seed": 42, "duration_ms": 40000, "n_steps": 400000,
        "wall_time_seconds": res["wall_time_seconds"],
        "metrics": {"acm_snn": res["acm_snn"],
                    "snn_baseline": res["snn_baseline"]},
        "note": ("Эталон для domain_layout=block2d. Отличия от linear "
                 "(baseline_metrics.json) ОЖИДАЕМЫ и принципиальны — "
                 "это смена раскладки доменов (1D→2D), НЕ повреждение."),
    }
    BLOCK2D_JSON.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Сравнение linear vs block2d по 18 метрикам.
    cmp: dict[str, Any] = {}
    for net in ("acm_snn", "snn_baseline"):
        cmp[net] = {}
        for k in linear["metrics"][net]:
            lv = linear["metrics"][net][k]
            bv = res[net][k]
            cmp[net][k] = {
                "linear": round(lv, 6), "block2d": round(bv, 6),
                "abs_diff": round(bv - lv, 6),
                "rel_diff": (round((bv - lv) / abs(lv), 4)
                             if abs(lv) > 1e-9 else None),
            }
    impl = json.loads(IMPL_JSON.read_text(encoding="utf-8")) \
        if IMPL_JSON.exists() else {}
    impl.setdefault("block2d", {})["baseline_snapshot"] = {
        "linear_vs_block2d": cmp,
        "block2d_wall_sec": res["wall_time_seconds"],
        "saved": "baseline_metrics_block2d.json",
    }
    IMPL_JSON.write_text(json.dumps(impl, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    for net in ("acm_snn", "snn_baseline"):
        print(f"[b2d-snap] {net}:", file=sys.stderr)
        for k, v in cmp[net].items():
            print(f"  {k}: lin={v['linear']} b2d={v['block2d']} "
                  f"Δ={v['abs_diff']} ({v['rel_diff']})", file=sys.stderr)
    print("[b2d-snap] DONE", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
