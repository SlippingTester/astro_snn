"""Тесты для experiments/snan/patterns.py.

A0: заглушки. Реальные проверки overlap < 50%, Hamming >= 12 — в A1.
"""
import pytest


def test_snan_patterns_module_imports():
    """Sanity-check: пакет experiments.snan импортируется без ошибок."""
    import experiments.snan  # noqa: F401
    import experiments.snan.patterns  # noqa: F401
