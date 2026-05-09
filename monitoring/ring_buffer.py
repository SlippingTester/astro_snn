"""Fixed-capacity ring buffer for streaming tensor data.

Pre-allocated тензор формы ``(capacity, *item_shape)`` + указатель записи
+ флаг полного цикла. ``push()`` использует in-place ``copy_()``,
без аллокации новой памяти после конструктора.

См. секцию «Модуль 2» в ``ТЗ_Мониторинг_Волна1.md``.
"""

from __future__ import annotations

import torch


class RingBuffer:
    """Кольцевой буфер на ``capacity`` элементов формы ``item_shape``.

    Хранит последние ``capacity`` тензоров. После заполнения новые
    вызовы ``push()`` затирают самые старые элементы.

    Parameters
    ----------
    capacity : int
        Максимальное число хранимых элементов.
    item_shape : tuple[int, ...]
        Форма одного элемента. ``()`` — скаляры.
    dtype : torch.dtype
        Тип данных. По умолчанию ``torch.float32``.
    device : torch.device | str
        Устройство буфера. По умолчанию ``"cpu"``.
    """

    def __init__(
        self,
        capacity: int,
        item_shape: tuple[int, ...] = (),
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self._capacity = capacity
        self._item_shape = tuple(item_shape)
        self._dtype = dtype
        self._device = torch.device(device)

        self._buffer = torch.zeros(
            (capacity, *self._item_shape),
            dtype=dtype,
            device=self._device,
        )
        self._write_pointer: int = 0
        self._is_full: bool = False

    def push(self, x: torch.Tensor) -> None:
        """Добавить элемент. In-place, без аллокаций после конструктора."""
        self._buffer[self._write_pointer].copy_(x)
        self._write_pointer = (self._write_pointer + 1) % self._capacity
        if self._write_pointer == 0:
            self._is_full = True

    def get_ordered(self) -> torch.Tensor:
        """Вернуть содержимое в хронологическом порядке.

        Если буфер не заполнен — последовательность от начала до текущего
        указателя записи. Если заполнен — циклически: сначала «старая»
        часть от ``write_pointer`` до конца, затем «новая» от ``0`` до
        ``write_pointer``.
        """
        if not self._is_full:
            return self._buffer[: self._write_pointer]
        return torch.cat(
            [
                self._buffer[self._write_pointer :],
                self._buffer[: self._write_pointer],
            ]
        )

    def is_full(self) -> bool:
        """``True``, если буфер заполнен (было ≥ ``capacity`` push'ей)."""
        return self._is_full

    def reset(self) -> None:
        """Сбросить буфер: pointer=0, is_full=False, данные обнулены."""
        self._buffer.zero_()
        self._write_pointer = 0
        self._is_full = False

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def item_shape(self) -> tuple[int, ...]:
        return self._item_shape

    @property
    def write_pointer(self) -> int:
        return self._write_pointer
