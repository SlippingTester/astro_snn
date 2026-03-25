"""Слой синаптических связей.

Управляет матрицей весов w_base, маской связности и разделением
на E→E, E→I, I→E типы соединений. Вычисляет постсинаптические
токи на основе пресинаптических спайков и текущих эффективных весов.

Эффективные веса w_eff модулируются астроцитарным слоем:
    w_eff = w_base * (1 + γ * a_astro)
"""

import torch
import torch.nn as nn


class SynapseLayer(nn.Module):
    """Слой синаптических связей с поддержкой астроцитарной модуляции.

    Parameters
    ----------
    n_pre : int
        Количество пресинаптических нейронов.
    n_post : int
        Количество постсинаптических нейронов.
    connection_prob : float
        Вероятность наличия связи между парой нейронов.
    w_mean : float
        Среднее значение начальных весов.
    w_std : float
        Стандартное отклонение начальных весов.
    w_min : float
        Минимальный допустимый вес.
    w_max : float
        Максимальный допустимый вес.
    is_excitatory : bool
        True — возбуждающие связи (w >= 0), False — тормозные (w <= 0).
    """

    def __init__(
        self,
        n_pre: int,
        n_post: int,
        connection_prob: float = 0.2,
        w_mean: float = 0.5,
        w_std: float = 0.1,
        w_min: float = 0.0,
        w_max: float = 1.0,
        is_excitatory: bool = True,
    ) -> None:
        super().__init__()
        self.n_pre = n_pre
        self.n_post = n_post
        self.is_excitatory = is_excitatory
        self.w_min = w_min
        self.w_max = w_max

        # Базовые веса (обучаются через STDP)
        w_init = torch.normal(mean=w_mean, std=w_std, size=(n_pre, n_post))
        w_init = torch.clamp(w_init, w_min, w_max)
        self.register_buffer("w_base", w_init)

        # Маска связности (фиксируется при инициализации)
        mask = (torch.rand(n_pre, n_post) < connection_prob).float()
        self.register_buffer("mask", mask)

        # Эффективные веса (обновляются астроцитами)
        self.register_buffer("w_eff", self.w_base.clone())

    def forward(self, pre_spikes: torch.Tensor) -> torch.Tensor:
        """Вычислить постсинаптические токи.

        Parameters
        ----------
        pre_spikes : torch.Tensor
            Спайки пресинаптических нейронов, shape (n_pre,).

        Returns
        -------
        torch.Tensor
            Постсинаптические токи, shape (n_post,).
        """
        # Эффективные веса с учётом маски связности
        # w_eff * mask: где mask=0, вес обнуляется
        # Затем матричное умножение: (n_pre, n_post)^T @ (n_pre,) = (n_post,)
        return (self.w_eff * self.mask).T @ pre_spikes

    def update_effective_weights(self, modulation: torch.Tensor) -> None:
        """Обновить w_eff на основе астроцитарной модуляции.

        Parameters
        ----------
        modulation : torch.Tensor
            Коэффициенты модуляции от астроцитов, shape (n_pre, n_post).
            w_eff = w_base * modulation
        """
        self.w_eff = self.w_base * modulation

    def clamp_weights(self) -> None:
        """Ограничить веса допустимым диапазоном [w_min, w_max]."""
        self.w_base.clamp_(self.w_min, self.w_max)
        #self.w_eff.clamp_(self.w_min, self.w_max)
