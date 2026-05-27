"""Helper for asserting actual compute device in GPU/CPU regression tests.

Использование:
    from tests._device_assert import assert_device_is, ensure_runtime_device

    @pytest.fixture
    def cfg_gpu(baseline_cfg):
        return ensure_runtime_device(baseline_cfg, "cuda")

    def test_something(cfg_gpu):
        net = build_net(cfg_gpu)
        assert_device_is(net, "cuda")  # валит за миллисекунды если CPU
        ...

Мотивация: PATCH-GPU-02a показал, что текстовых reminder-ов
«запустить на GPU/CPU» недостаточно — runtime.device='auto' молча
выбирает доступное устройство. Этот helper делает выбор явным и
проверяемым.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn


_VALID_DEVICES = frozenset({"cpu", "cuda"})


def ensure_runtime_device(cfg: dict[str, Any], device: str) -> dict[str, Any]:
    """Вернуть deep-copy cfg с runtime.device = {device}.

    Не модифицирует входной cfg in-place. Если device='cpu' и
    cuda недоступна — это не ошибка (cpu всегда доступен). Если
    device='cuda' и cuda недоступна — RuntimeError немедленно.
    """
    if device not in _VALID_DEVICES:
        raise ValueError(
            f"ensure_runtime_device: device must be one of {_VALID_DEVICES}, "
            f"got {device!r}"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "ensure_runtime_device: cuda requested but torch.cuda.is_available() "
            "returned False. Cannot run GPU test."
        )

    new_cfg = copy.deepcopy(cfg)
    new_cfg.setdefault("runtime", {})["device"] = device
    return new_cfg


def assert_device_is(module: nn.Module, expected: str) -> None:
    """Проверить, что все тензоры в `module.state_dict()` лежат на
    устройстве типа `expected` ('cpu' или 'cuda').

    Падает с понятным сообщением, перечисляя первые 5 тензоров не
    на ожидаемом устройстве. Время выполнения — миллисекунды
    (без synchronize, без аллокаций).
    """
    if expected not in _VALID_DEVICES:
        raise ValueError(
            f"assert_device_is: expected must be one of {_VALID_DEVICES}, "
            f"got {expected!r}"
        )

    misplaced: list[tuple[str, str]] = []
    for name, tensor in module.state_dict().items():
        if tensor.device.type != expected:
            misplaced.append((name, str(tensor.device)))
            if len(misplaced) >= 5:
                break

    if misplaced:
        details = "\n".join(
            f"  - {name}: on {dev}, expected {expected}"
            for name, dev in misplaced
        )
        raise AssertionError(
            f"assert_device_is: {len(misplaced)}+ tensors not on {expected!r}:\n"
            f"{details}"
        )


def assert_canonical_ran_on(device: str, stdout: str) -> None:
    """Проверить по stdout, что run_canonical напечатал ожидаемое устройство.

    Парсит строку '[INFO] Using device: {device}' и сравнивает с
    expected. Падает с понятным сообщением, если строка отсутствует
    или содержит другое устройство.

    Используется в тестах, которые гоняют run_canonical через
    pytest capsys / capfd для пост-проверки.
    """
    if device not in _VALID_DEVICES:
        raise ValueError(
            f"assert_canonical_ran_on: device must be one of {_VALID_DEVICES}, "
            f"got {device!r}"
        )

    marker = "[INFO] Using device:"
    matching_lines = [
        line.strip() for line in stdout.splitlines() if marker in line
    ]
    if not matching_lines:
        raise AssertionError(
            f"assert_canonical_ran_on: marker {marker!r} not found in stdout. "
            f"Cannot verify device. First 500 chars of stdout:\n{stdout[:500]}"
        )

    for line in matching_lines:
        # Формат: '[INFO] Using device: cuda:0' или '[INFO] Using device: cpu'
        # Берём всё после ':' и проверяем, что начинается с expected device type.
        device_str = line.split(marker, 1)[1].strip()
        if not device_str.startswith(device):
            raise AssertionError(
                f"assert_canonical_ran_on: expected device starting with "
                f"{device!r}, but run_canonical reported {device_str!r}. "
                f"Full line: {line!r}"
            )
