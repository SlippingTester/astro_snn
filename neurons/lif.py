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

    def forward(self, i_syn: torch.Tensor) -> torch.Tensor:
        """Один шаг интегрирования LIF-динамики.

        Parameters
        ----------
        i_syn : torch.Tensor
            Суммарный синаптический ток, shape (n_neurons,).

        Returns
        -------
        torch.Tensor
            Бинарный тензор спайков, shape (n_neurons,).
            1.0 — нейрон сгенерировал спайк, 0.0 — нет.
        """
        # Шаг 1. Уменьшаем счётчик рефракторного периода
        self.ref_counter -= 1

        # Шаг 2. Кто сейчас активен? (Не в рефракторном периоде)
        active = (self.ref_counter <= 0).float()

        # Шаг 3. Обновляем V по формуле Эйлера (только для активных)
        dv = (self.dt/self.tau_m)*(-(self.v - self.v_rest) + self.r_membrane*i_syn)
        self.v += dv*active

        # Шаг 4. Проверяем кто достиг порога
        spikes = (self.v >= self.v_threshold).float()

        # Шаг 5. Сброс спайкнувших V к reset, счетчик к t_ref/dt
        #        сброс в нуль        к сброшеным добавляем значение reset
        self.v = self.v*(1-spikes) + self.v_reset*spikes
        self.ref_counter = self.ref_counter*(1-spikes) + (self.t_ref/self.dt)*spikes

        return spikes

    def get_state(self) -> dict[str, torch.Tensor]:
        """Возвращает текущее состояние слоя для логирования."""
        return {"v": self.v.clone(), "ref_counter": self.ref_counter.clone()}
