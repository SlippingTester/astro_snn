"""Утилиты выбора вычислительного устройства."""
from __future__ import annotations

import torch


def resolve_device(spec: str) -> torch.device:
    """Преобразует строковую спецификацию в torch.device.

    Поддерживаемые значения:
        'auto' — cuda:0, если доступна, иначе cpu.
        'cpu'  — всегда cpu.
        'cuda' / 'cuda:N' — указанная GPU; ошибка, если CUDA недоступна.

    Args:
        spec: Строка из секции runtime.device конфига.

    Returns:
        torch.device для использования через model.to(device).

    Raises:
        ValueError: при некорректной спецификации.
        RuntimeError: при запросе cuda на машине без CUDA.
    """
    if not isinstance(spec, str):
        raise ValueError(
            f"runtime.device must be a string, got {type(spec).__name__}"
        )

    spec = spec.strip().lower()

    if spec == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    if spec == 'cpu':
        return torch.device('cpu')

    if spec.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{spec}' requested, but CUDA is not available. "
                f"Use 'auto' to fall back to CPU automatically."
            )
        return torch.device(spec)

    raise ValueError(f"Unsupported device spec: '{spec}'")
