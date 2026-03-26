"""Правило STDP (Spike-Timing-Dependent Plasticity).

Экспоненциальное правило обучения:
    Δw = A+ * exp(-Δt / τ+)  если Δt > 0  (потенциация)
    Δw = -A- * exp(Δt / τ-)  если Δt < 0  (депрессия)

где Δt = t_post - t_pre.

Используется онлайн-реализация через трассы (traces):
    trace_pre  обновляется при каждом пресинаптическом спайке
    trace_post обновляется при каждом постсинаптическом спайке
"""

import torch
import torch.nn as nn


class STDPLearner(nn.Module):
    """Онлайн STDP с экспоненциальными трассами.

    Parameters
    ----------
    n_pre : int
        Количество пресинаптических нейронов.
    n_post : int
        Количество постсинаптических нейронов.
    a_plus : float
        Амплитуда потенциации.
    a_minus : float
        Амплитуда депрессии.
    tau_plus : float
        Временная константа потенциации (мс).
    tau_minus : float
        Временная константа депрессии (мс).
    learning_rate : float
        Скорость обучения.
    dt : float
        Шаг интегрирования (мс).
    """

    def __init__(
        self,
        n_pre: int,
        n_post: int,
        a_plus: float = 0.01,
        a_minus: float = 0.012,
        tau_plus: float = 20.0,
        tau_minus: float = 20.0,
        learning_rate: float = 0.01,
        dt: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_pre = n_pre
        self.n_post = n_post
        self.a_plus = a_plus
        self.a_minus = a_minus
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus
        self.learning_rate = learning_rate
        self.dt = dt

        # Трассы (eligibility traces)
        self.register_buffer("trace_pre", torch.zeros(n_pre))
        self.register_buffer("trace_post", torch.zeros(n_post))



    def reset_state(self) -> None:
        """Сброс трасс."""
        self.trace_pre.zero_()
        self.trace_post.zero_()

    def forward(
        self,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        w: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Один шаг обновления STDP.

        Parameters
        ----------
        pre_spikes : torch.Tensor
            Пресинаптические спайки, shape (n_pre,).
        post_spikes : torch.Tensor
            Постсинаптические спайки, shape (n_post,).
        w : torch.Tensor
            Текущие базовые веса, shape (n_pre, n_post).
        mask : torch.Tensor
            Маска связности, shape (n_pre, n_post).

        Returns
        -------
        torch.Tensor
            Обновлённые веса dw, shape (n_pre, n_post).
        """
        # Шаг 1: Затухание трасс
        self.trace_pre *= (1 - self.dt / self.tau_plus)
        self.trace_post *= (1 - self.dt / self.tau_minus)

        # Шаг 2: Потенциация — пост спайкнул, читаем трассу пре
        # outer: trace_pre (n_pre,) × post_spikes (n_post,) → (n_pre, n_post)
        dw_plus = self.a_plus * torch.outer(self.trace_pre, post_spikes)

        # Шаг 3: Депрессия — пре спайкнул, читаем трассу пост
        dw_minus = -self.a_minus * torch.outer(pre_spikes, self.trace_post)

        # Шаг 4: Обновляем трассы спайкнувших (ПОСЛЕ вычисления dw!)
        self.trace_pre = self.trace_pre * (1 - pre_spikes) + pre_spikes
        self.trace_post = self.trace_post * (1 - post_spikes) + post_spikes

        # Шаг 5: Суммарное обновление, только для существующих связей
        dw = (dw_plus + dw_minus) * mask * self.learning_rate

        return dw
