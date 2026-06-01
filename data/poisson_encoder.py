"""Poisson encoder for 2D images (28×28 MNIST для Этапа 9).

Конвертирует изображение [H, W] с интенсивностями [0, 255] в spike-train
длительности T_ms с частотой пропорциональной интенсивности пикселя.

Линейный lerp:
    rate(pixel) = rate_min + (intensity / 255) * (rate_max - rate_min)

Параметры по умолчанию соответствуют sweet-rank #1 калибровке
(REPORT_etap_8_impl §5.8.9): rate_max=150 Hz. Background rate_min=10 Hz
поддерживает spontaneous активность на тёмных пикселях.

Использование:
    encoder = PoissonEncoder(rate_min=10.0, rate_max=150.0, dt=0.1)
    spikes = encoder.encode(image, T_ms=50.0)  # -> (n_steps, H*W)
"""

from __future__ import annotations

import torch


class PoissonEncoder:
    """Linear-lerp Poisson encoder для 2D-изображений.

    Parameters
    ----------
    rate_min : float
        Background spike rate (Hz) для пикселя с intensity=0.
        Default 10.0 Hz — поддерживает spontaneous активность.
    rate_max : float
        Peak spike rate (Hz) для пикселя с intensity=255.
        Default 150.0 Hz — соответствует sweet-rank #1.
    dt : float
        Шаг симуляции (мс). Должен совпадать с simulation.dt
        в конфиге сети.
    """

    def __init__(
        self,
        rate_min: float = 10.0,
        rate_max: float = 150.0,
        dt: float = 0.1,
    ):
        if rate_min < 0 or rate_max < rate_min:
            raise ValueError(
                f"Invalid rate range: [{rate_min}, {rate_max}]. "
                f"Required: 0 <= rate_min <= rate_max."
            )
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.rate_min = float(rate_min)
        self.rate_max = float(rate_max)
        self.dt = float(dt)

    def encode(
        self,
        image: torch.Tensor,
        T_ms: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Закодировать изображение в spike-train.

        Parameters
        ----------
        image : torch.Tensor
            2D тензор [H, W] или 3D [B, H, W] с intensity в [0, 1] или
            [0, 255]. Автоматически нормализуется по max() если max>1.
        T_ms : float
            Длительность кодирования в миллисекундах.
        generator : torch.Generator | None
            Опциональный RNG для детерминизма.

        Returns
        -------
        spikes : torch.Tensor
            (n_steps, n_pixels) float32, значения 0/1. n_steps = T_ms/dt.
            n_pixels = H*W (или B*H*W если на входе 3D batch).
        """
        if image.dim() not in (2, 3):
            raise ValueError(
                f"Expected 2D [H,W] or 3D [B,H,W] image, got shape {tuple(image.shape)}"
            )

        # Нормализация в [0, 1]
        img = image.float()
        if img.max() > 1.5:  # heuristic: [0, 255]
            img = img / 255.0
        img = img.clamp(0.0, 1.0)

        # Lerp в rate [Hz]
        rates_hz = self.rate_min + img * (self.rate_max - self.rate_min)

        # Вероятность спайка на шаг dt
        # p_spike = rate_hz * dt / 1000 (dt в мс)
        p_spike = rates_hz * self.dt / 1000.0
        p_spike = p_spike.clamp(0.0, 1.0)  # safety

        # Flatten pixels: [H,W] -> [H*W], [B,H,W] -> [B*H*W]
        p_flat = p_spike.flatten()  # (n_pixels,)
        n_pixels = p_flat.shape[0]

        # Генерация spike-train
        n_steps = int(round(T_ms / self.dt))
        if n_steps <= 0:
            raise ValueError(f"T_ms={T_ms} с dt={self.dt} даёт {n_steps} шагов")

        # Бернуллиевская выборка: (n_steps, n_pixels) тензор 0/1
        device = image.device
        p_broadcast = p_flat.unsqueeze(0).expand(n_steps, n_pixels).to(device)

        if generator is not None:
            uniform = torch.rand(
                (n_steps, n_pixels), generator=generator, device=device
            )
        else:
            uniform = torch.rand((n_steps, n_pixels), device=device)

        spikes = (uniform < p_broadcast).float()
        return spikes
