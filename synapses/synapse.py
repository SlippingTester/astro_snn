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

    def __init__(self, n_pre, n_post, connection_prob=0.2,
                 w_mean=0.5, w_std=0.1,
                 w_min=0.0, w_max=1.0, is_excitatory=True,
                 tau_rise=1.0, tau_decay=5.0, dt=0.1):
        super().__init__()
        self.n_pre = n_pre
        self.n_post = n_post
        self.w_min = w_min
        self.w_max = w_max
        self.is_excitatory = is_excitatory
        self.tau_rise = tau_rise
        self.tau_decay = tau_decay
        self.dt = dt

        # --- Веса и маска (как раньше) ---
        w_init = torch.normal(mean=w_mean, std=w_std, size=(n_pre, n_post))
        w_init = torch.clamp(w_init, w_min, w_max)
        self.register_buffer("w_base", w_init)

        mask = (torch.rand(n_pre, n_post) < connection_prob).float()
        self.register_buffer("mask", mask)

        self.register_buffer("w_eff", self.w_base.clone())

        # --- НОВОЕ: буферы для AMPA/GABA кинетики ---
        # x_rise — промежуточная переменная (нарастание)
        self.register_buffer("x_rise", torch.zeros(n_post))
        # I_syn — выходной синаптический ток (затухание)
        self.register_buffer("I_syn", torch.zeros(n_post))

    def forward(self, pre_spikes: torch.Tensor) -> torch.Tensor:
        """Один шаг обновления синаптического тока с rise/decay кинетикой.

        Модель двойной экспоненты (как AMPA/GABA в CNAN [8]):
          τ_rise × dx/dt = -x + w_eff × spike
          τ_decay × dI/dt = -I + x

        Parameters
        ----------
        pre_spikes : torch.Tensor
            Пресинаптические спайки, shape (n_pre,).

        Returns
        -------
        torch.Tensor
            Синаптический ток, shape (n_post,).
        """
        # Мгновенный вклад новых спайков (как раньше)
        spike_input = (self.w_eff * self.mask).T @ pre_spikes

        # Обновление x_rise (нарастание)
        dx = (self.dt / self.tau_rise) * (-self.x_rise + spike_input)
        self.x_rise += dx

        # Обновление I_syn (затухание)
        dI = (self.dt / self.tau_decay) * (-self.I_syn + self.x_rise)
        self.I_syn += dI

        return self.I_syn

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

    def reset_state(self):
        """Сброс динамических буферов."""
        self.x_rise.zero_()
        self.I_syn.zero_()
