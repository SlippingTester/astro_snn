"""Слой LIF-нейронов (Leaky Integrate-and-Fire).

Реализует динамику мембранного потенциала:
    τ_m * dV/dt = -(V - V_rest) + R * I_syn

При V >= V_th генерируется спайк, потенциал сбрасывается до V_reset,
нейрон входит в рефрактерный период длительностью t_ref.

Два режима: возбуждающие (excitatory) и тормозные (inhibitory) нейроны,
различающиеся параметрами τ_m и t_ref.
"""

import torch
import torch.nn as nn

from typing import Any


class LIFNeuronLayer(nn.Module):
    """Слой LIF-нейронов с поддержкой E/I популяций.

    Parameters
    ----------
    n_neurons : int
        Количество нейронов в слое.
    tau_m : float
        Мембранная постоянная времени (мс).
    v_rest : float
        Потенциал покоя (мВ).
    v_threshold : float
        Порог генерации спайка (мВ).
    v_reset : float
        Потенциал сброса после спайка (мВ).
    t_ref : float
        Рефрактерный период (мс).
    r_membrane : float
        Сопротивление мембраны (МОм).
    dt : float
        Шаг интегрирования (мс).
    """

    def __init__(
        self,
        n_neurons: int,
        tau_m: float = 20.0,
        v_rest: float = -65.0,
        v_threshold: float = -50.0,
        v_reset: float = -70.0,
        t_ref: float = 5.0,
        r_membrane: float = 1.0,
        dt: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_neurons = n_neurons
        self.tau_m = tau_m
        self.v_rest = v_rest
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.t_ref = t_ref
        self.r_membrane = r_membrane
        self.dt = dt

        # Состояние нейронов (инициализируется при reset)
        self.register_buffer("v", torch.full((n_neurons,), v_rest))
        self.register_buffer("ref_counter", torch.zeros(n_neurons))

    def reset_state(self) -> None:
        """Сброс состояния всех нейронов к потенциалу покоя."""
        self.v.fill_(self.v_rest)
        self.ref_counter.zero_()

    def _allocate_state_buffers(self, shape: tuple[int, ...]) -> None:
        """Перевыделить буферы v / ref_counter с заданным shape.

        Используется при смене batched/unbatched режима и в set_batch_size.
        Rebind через ``self.v = ...`` обновляет ``self._buffers['v']``
        (см. ``nn.Module.__setattr__``), поэтому register_buffer-семантика
        и поведение ``.to(device)`` сохраняются.
        """
        device = self.v.device
        dtype = self.v.dtype
        self.v = torch.full(shape, self.v_rest, device=device, dtype=dtype)
        self.ref_counter = torch.zeros(shape, device=device, dtype=dtype)

    def set_batch_size(self, batch_size: int) -> None:
        """Расширить буферы до ``(batch_size, n_neurons)`` под batched режим.

        Вызывается автоматически в forward при 2D-входе. Может быть вызван
        внешним кодом перед явной серией batched-прогонов.
        """
        self._allocate_state_buffers(shape=(batch_size, self.n_neurons))

    def forward(self, i_syn: torch.Tensor) -> torch.Tensor:
        """Один шаг интегрирования LIF-динамики.

        Принимает как 1D-вход ``(n_neurons,)`` (legacy API, бит-в-бит со
        старым кодом), так и batched ``(B, n_neurons)``. При первом 2D-вызове
        буферы автоматически расширяются до ``(B, n_neurons)`` через
        ``set_batch_size(B)``. При обратном переходе к 1D-входу буферы
        ужимаются назад в 1D (состояние сбрасывается к ``v_rest``).

        Parameters
        ----------
        i_syn : torch.Tensor
            Суммарный синаптический ток. Shape ``(n_neurons,)`` для legacy
            API или ``(B, n_neurons)`` для batched.

        Returns
        -------
        torch.Tensor
            Бинарный тензор спайков. Shape совпадает с shape входа.
        """
        # --- Auto-promote / batched-resize ---
        # 1D-вход → буферы 1D (бит-в-бит со старым кодом).
        # 2D-вход → буферы (B, n_neurons).
        was_1d = i_syn.dim() == 1
        if was_1d:
            if self.v.dim() != 1:
                self._allocate_state_buffers(shape=(self.n_neurons,))
        else:
            B = i_syn.shape[0]
            if self.v.dim() == 1 or self.v.shape[0] != B:
                self.set_batch_size(B)

        # Шаг 1. Уменьшаем счётчик рефракторного периода
        self.ref_counter -= 1

        # Шаг 2. Кто сейчас активен? (Не в рефракторном периоде)
        active = (self.ref_counter <= 0).float()

        # Шаг 3. Обновляем V по формуле Эйлера (только для активных).
        # Все операции broadcast-совместимы: в 1D-режиме v/active/dv имеют
        # shape (n,), в batched-режиме — (B, n).
        dv = (self.dt/self.tau_m)*(-(self.v - self.v_rest) + self.r_membrane*i_syn)
        self.v += dv*active

        # Шаг 4. Проверяем кто достиг порога
        spikes = (self.v >= self.v_threshold).float()

        # Шаг 5. Сброс спайкнувших V к reset, счетчик к t_ref/dt.
        # Этап 7/B1: in-place mul_/add_ вместо rebind ``self.v = ...``.
        # Rebind в forward терял ссылки извне (history["exc_v"] копировал
        # старый объект) и был несовместим с batched буферами.
        self.v.mul_(1.0 - spikes).add_(self.v_reset * spikes)
        self.ref_counter.mul_(1.0 - spikes).add_((self.t_ref / self.dt) * spikes)

        return spikes

    def get_state(self) -> dict[str, torch.Tensor]:
        """Возвращает текущее состояние слоя для логирования."""
        return {"v": self.v.clone(), "ref_counter": self.ref_counter.clone()}
