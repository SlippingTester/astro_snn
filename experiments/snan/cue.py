"""Утилиты подачи cue с шумом в SNAN-протоколе (Этап 8).

Salt-and-pepper noise — основная модель шума в Gordleeva 2024: каждый
пиксель битовой карты инвертируется с заданной вероятностью. Используется
в A4 (профиль восстановления при cue с шумом 20%) и в части B (sweep
по уровням шума).
"""
from __future__ import annotations

import numpy as np


def apply_salt_and_pepper(
    pattern: np.ndarray,
    noise_level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Случайно инвертирует ``noise_level`` долю пикселей.

    Поведение детерминировано относительно ``rng`` — для воспроизводимости
    передавайте ``np.random.default_rng(seed)``.

    Parameters
    ----------
    pattern : np.ndarray
        Битовая карта shape ``(H, W)``, dtype int / bool. Значения {0, 1}.
    noise_level : float
        Доля пикселей, которые будут инвертированы. Должна быть в [0, 1].
    rng : np.random.Generator
        Источник случайности (например, ``np.random.default_rng(42)``).

    Returns
    -------
    np.ndarray
        Зашумлённая копия паттерна (исходный не изменяется), тот же
        shape и dtype.
    """
    if not (0.0 <= noise_level <= 1.0):
        raise ValueError(f"noise_level must be in [0, 1], got {noise_level}")
    flat = pattern.flatten().copy()
    n_flip = int(round(noise_level * flat.size))
    if n_flip == 0:
        return flat.reshape(pattern.shape)
    flip_idx = rng.choice(flat.size, size=n_flip, replace=False)
    flat[flip_idx] = 1 - flat[flip_idx]
    return flat.reshape(pattern.shape)
