"""Скрипт разведки Этапа 8 (часть A).

Запускает суб-эксперименты A1–A5 и сохраняет результаты в
``results/etap_8_recon.json`` + plots в ``results/etap_8_recon/``.

A0: заглушка. Реальные подэксперименты добавляются в A1–A5.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "etap_8_recon"
RESULTS_JSON = REPO_ROOT / "results" / "etap_8_recon.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subexp",
        choices=["A1", "A2", "A3", "A4", "A5", "all"],
        default="all",
        help="Какой суб-эксперимент запустить.",
    )
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # A0: пустой результат, чтобы скрипт можно было запустить.
    existing = {}
    if RESULTS_JSON.exists():
        existing = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    existing.setdefault("_meta", {"sub_experiments_done": []})
    RESULTS_JSON.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[A0] scaffold ready. subexp={args.subexp}", file=sys.stderr)
    print(f"[A0] results dir: {RESULTS_DIR}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
