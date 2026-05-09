"""Online mean/variance accumulator (Welford's algorithm).

Численно устойчивое онлайн-вычисление среднего и несмещённой дисперсии
для тензоров произвольной формы. Алгоритм классический:

    update(x):
        n += 1
        delta = x - mean
        mean += delta / n
        delta2 = x - mean      # после обновления mean
        M2 += delta * delta2

См. секцию «Модуль 1» в ``ТЗ_Мониторинг_Волна1.md``.
"""

from __future__ import annotations

import torch


class WelfordAccumulator:
    """Онлайн-аккумулятор среднего и дисперсии для тензоров формы ``shape``.

    Parameters
    ----------
    shape : tuple[int, ...]
        Форма наблюдений. ``()`` — скаляр.
    device : torch.device | str
        Устройство для внутренних буферов. По умолчанию ``"cpu"``.
    dtype : torch.dtype
        Тип внутренних буферов. По умолчанию ``torch.float32``.
    """

    def __init__(
        self,
        shape: tuple[int, ...] = (),
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self._shape = tuple(shape)
        self._device = torch.device(device)
        self._dtype = dtype
        self.n: int = 0
        self.mean = torch.zeros(self._shape, dtype=dtype, device=self._device)
        self.M2 = torch.zeros(self._shape, dtype=dtype, device=self._device)

    def update(self, x: torch.Tensor) -> None:
        """Обновить статистики одним наблюдением. O(размер тензора)."""
        self.n += 1
        delta = x - self.mean
        self.mean = self.mean + delta / self.n
        delta2 = x - self.mean
        self.M2 = self.M2 + delta * delta2

    def update_batch(self, x: torch.Tensor) -> None:
        """Обновить статистики батчем (первое измерение — батч).

        Сейчас это последовательные ``update()`` для каждого элемента —
        корректно, но не оптимально. Полная векторизованная реализация
        (Чан / Welford parallel) — Волна 2 после Этапа 7 (батчирование).
        """
        # TODO(claude-code): wave-2 — proper batched Welford (Chan's algorithm).
        for i in range(x.shape[0]):
            self.update(x[i])

    @property
    def variance(self) -> torch.Tensor:
        """Несмещённая дисперсия ``M2 / (n - 1)``.

        При ``n < 2`` возвращает нулевой тензор той же формы и dtype.
        """
        if self.n < 2:
            return torch.zeros(self._shape, dtype=self._dtype, device=self._device)
        return self.M2 / (self.n - 1)

    @property
    def std(self) -> torch.Tensor:
        """Стандартное отклонение (``sqrt(variance)``)."""
        return torch.sqrt(self.variance)

    def reset(self) -> None:
        """Сброс всех накопителей в исходное состояние."""
        self.n = 0
        self.mean = torch.zeros(self._shape, dtype=self._dtype, device=self._device)
        self.M2 = torch.zeros(self._shape, dtype=self._dtype, device=self._device)

    def to_dict(self) -> dict:
        """Сериализация для HDF5: ``{n, mean, M2, shape}``."""
        return {
            "n": self.n,
            "mean": self.mean,
            "M2": self.M2,
            "shape": self._shape,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WelfordAccumulator":
        """Восстановление из снапшота."""
        mean = data["mean"]
        device = mean.device if isinstance(mean, torch.Tensor) else "cpu"
        dtype = mean.dtype if isinstance(mean, torch.Tensor) else torch.float32
        acc = cls(shape=tuple(data["shape"]), device=device, dtype=dtype)
        acc.n = int(data["n"])
        acc.mean = mean.clone() if isinstance(mean, torch.Tensor) else torch.as_tensor(mean)
        m2 = data["M2"]
        acc.M2 = m2.clone() if isinstance(m2, torch.Tensor) else torch.as_tensor(m2)
        return acc
