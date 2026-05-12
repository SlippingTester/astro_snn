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
                 tau_rise=1.0, tau_decay=5.0, dt=0.1,
                 is_modulated: bool = False):
        super().__init__()
        self.n_pre = n_pre
        self.n_post = n_post
        self.w_min = w_min
        self.w_max = w_max
        self.is_excitatory = is_excitatory
        self.tau_rise = tau_rise
        self.tau_decay = tau_decay
        self.dt = dt
        # Этап 7/B2: гибрид weights. is_modulated=True только у E→E синапса,
        # где update_effective_weights(...) применяет per-batch модуляцию от
        # астроцитов. У остальных синапсов w_eff остаётся shared (n_pre, n_post).
        self.is_modulated = is_modulated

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

    def _allocate_kinetic_buffers(self, shape: tuple[int, ...]) -> None:
        """Перевыделить x_rise / I_syn с заданным shape.

        Используется при смене batched/unbatched режима и в set_batch_size.
        """
        device = self.x_rise.device
        dtype = self.x_rise.dtype
        self.x_rise = torch.zeros(shape, device=device, dtype=dtype)
        self.I_syn = torch.zeros(shape, device=device, dtype=dtype)

    def set_batch_size(self, batch_size: int) -> None:
        """Расширить кинетические буферы до ``(batch_size, n_post)``.

        Для is_modulated=True синапса дополнительно расширяет w_eff до
        ``(batch_size, n_pre, n_post)`` копированием w_base. update_effective_weights
        затем перепишет w_eff in-place при следующем вызове из ACMSNNNetwork.
        """
        self._allocate_kinetic_buffers(shape=(batch_size, self.n_post))
        if self.is_modulated:
            self.w_eff = self.w_base.unsqueeze(0).expand(
                batch_size, -1, -1).contiguous()

    def forward(self, pre_spikes: torch.Tensor) -> torch.Tensor:
        """Один шаг обновления синаптического тока с rise/decay кинетикой.

        Модель двойной экспоненты (как AMPA/GABA в CNAN [8]):
          τ_rise × dx/dt = -x + w_eff × spike
          τ_decay × dI/dt = -I + x

        Принимает как 1D-вход ``(n_pre,)`` (legacy, бит-в-бит со старым
        кодом), так и batched ``(B, n_pre)``.

        Parameters
        ----------
        pre_spikes : torch.Tensor
            Пресинаптические спайки. Shape ``(n_pre,)`` или ``(B, n_pre)``.

        Returns
        -------
        torch.Tensor
            Синаптический ток. Shape совпадает с входом (1D или ``(B, n_post)``).
        """
        # --- Auto-promote / batched-resize ---
        was_1d = pre_spikes.dim() == 1
        if was_1d:
            if self.x_rise.dim() != 1:
                self._allocate_kinetic_buffers(shape=(self.n_post,))
        else:
            B = pre_spikes.shape[0]
            if self.x_rise.dim() == 1 or self.x_rise.shape[0] != B:
                self.set_batch_size(B)

        # --- Мгновенный вклад новых спайков ---
        if was_1d:
            # Legacy путь, бит-в-бит со старым кодом.
            # При is_modulated=True в legacy-режиме w_eff остаётся (n_pre, n_post):
            # это происходит, когда ACMSNNNetwork.step передаёт 1D input_spikes
            # и update_effective_weights получает 2D modulation. См. ниже.
            spike_input = (self.w_eff * self.mask).T @ pre_spikes
        else:
            if self.is_modulated:
                # w_eff: (B, n_pre, n_post), pre_spikes: (B, n_pre)
                spike_input = torch.einsum(
                    'bpo,bp->bo', self.w_eff * self.mask, pre_spikes)
            else:
                # w_eff: (n_pre, n_post) — shared, pre_spikes: (B, n_pre)
                spike_input = pre_spikes @ (self.w_eff * self.mask)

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
            Коэффициенты модуляции от астроцитов. Shape ``(n_pre, n_post)``
            (legacy) или ``(B, n_pre, n_post)`` (batched). Целевой w_eff
            принимает соответствующую форму.
        """
        if modulation.dim() == 2:
            # Legacy путь: w_eff (n_pre, n_post). Rebind через __setattr__
            # сохраняет register_buffer-семантику.
            self.w_eff = self.w_base * modulation
        elif modulation.dim() == 3:
            # Batched путь: w_eff (B, n_pre, n_post).
            B = modulation.shape[0]
            new_w_eff = self.w_base.unsqueeze(0) * modulation
            if (self.w_eff.dim() == 3 and self.w_eff.shape[0] == B
                    and self.w_eff.shape == new_w_eff.shape):
                self.w_eff.copy_(new_w_eff)
            else:
                self.w_eff = new_w_eff
        else:
            raise ValueError(
                f"modulation must be 2D or 3D, got dim={modulation.dim()}")

    def clamp_weights(self) -> None:
        """Ограничить веса допустимым диапазоном [w_min, w_max]."""
        self.w_base.clamp_(self.w_min, self.w_max)
        #self.w_eff.clamp_(self.w_min, self.w_max)

    def reset_state(self):
        """Сброс динамических буферов."""
        self.x_rise.zero_()
        self.I_syn.zero_()
