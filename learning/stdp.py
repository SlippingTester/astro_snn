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
        aggregation: str = "mean",
        learning_enabled: bool = True,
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
        # Этап 7/B4: агрегация dw по batch. "mean" обеспечивает бит-в-бит
        # при B=1 (mean по одной оси — тождественная операция) и стабильна
        # при B>1 (mini-batch SGD-семантика). "sum" — масштабирует lr на B.
        if aggregation not in ("mean", "sum"):
            raise ValueError(
                f"aggregation must be 'mean' or 'sum', got {aggregation!r}")
        self.aggregation = aggregation
        # Этап 8: флаг заморозки обучения. Default=True — бит-в-бит со
        # старым поведением (canonical regression). При False — трассы
        # обновляются как обычно, но возвращаемый dw = 0 (синапсы не
        # сдвигают w_base). Управляется через set_learning_enabled().
        self.learning_enabled = learning_enabled

        # Трассы (eligibility traces)
        self.register_buffer("trace_pre", torch.zeros(n_pre))
        self.register_buffer("trace_post", torch.zeros(n_post))



    def reset_state(self) -> None:
        """Сброс трасс."""
        self.trace_pre.zero_()
        self.trace_post.zero_()

    def set_learning_enabled(self, enabled: bool) -> None:
        """Включить/выключить обновление весов через STDP.

        При ``enabled=False`` трассы продолжают обновляться, но
        ``forward(...)`` возвращает нулевой ``dw`` — синапсы не сдвигают
        ``w_base``. Это используется в SNAN-протоколе (Этап 8) для
        замораживания плотности связей после pretrain-фазы без артефактов
        холодного старта трасс при последующем переключении обратно.
        """
        self.learning_enabled = bool(enabled)

    def _allocate_traces(self, pre_shape: tuple[int, ...],
                          post_shape: tuple[int, ...]) -> None:
        """Перевыделить trace_pre / trace_post с заданным shape.

        Используется при смене batched/unbatched режима и в set_batch_size.
        """
        device = self.trace_pre.device
        dtype = self.trace_pre.dtype
        self.trace_pre = torch.zeros(pre_shape, device=device, dtype=dtype)
        self.trace_post = torch.zeros(post_shape, device=device, dtype=dtype)

    def set_batch_size(self, batch_size: int) -> None:
        """Расширить trace-буферы до ``(batch_size, n_pre/n_post)``."""
        self._allocate_traces(
            pre_shape=(batch_size, self.n_pre),
            post_shape=(batch_size, self.n_post),
        )

    def forward(
        self,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        w: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Один шаг обновления STDP.

        Принимает 1D-входы ``(n_pre,) / (n_post,)`` (legacy, бит-в-бит со
        старым кодом) или batched ``(B, n_pre) / (B, n_post)``. В batched
        режиме outer заменяется на ``einsum('bi,bj->bij', ...)``, обновление
        dw агрегируется по batch (``.mean(dim=0)`` по умолчанию). Возврат
        всегда shared ``(n_pre, n_post)`` — то же, что у ``w_base``.

        Parameters
        ----------
        pre_spikes : torch.Tensor
            Пресинаптические спайки. Shape ``(n_pre,)`` или ``(B, n_pre)``.
        post_spikes : torch.Tensor
            Постсинаптические спайки. Shape ``(n_post,)`` или ``(B, n_post)``.
        w : torch.Tensor
            Текущие базовые веса, shape ``(n_pre, n_post)`` (shared).
        mask : torch.Tensor
            Маска связности, shape ``(n_pre, n_post)`` (shared).

        Returns
        -------
        torch.Tensor
            Обновление весов dw, shape ``(n_pre, n_post)`` (shared).
        """
        # --- Auto-promote / batched-resize ---
        was_1d = pre_spikes.dim() == 1
        if was_1d:
            if self.trace_pre.dim() != 1:
                self._allocate_traces(
                    pre_shape=(self.n_pre,), post_shape=(self.n_post,))
        else:
            B = pre_spikes.shape[0]
            if self.trace_pre.dim() == 1 or self.trace_pre.shape[0] != B:
                self.set_batch_size(B)

        # Шаг 1: Затухание трасс (ВСЕГДА — независимо от learning_enabled).
        self.trace_pre *= (1 - self.dt / self.tau_plus)
        self.trace_post *= (1 - self.dt / self.tau_minus)

        # Шаг 2-3: Потенциация / депрессия.
        # Этап 8: вычисление dw_plus/dw_minus происходит только при
        # learning_enabled=True. При False — трассы обновляются (Шаг 4),
        # но возвращаемый dw = 0, и веса не сдвигаются. Бит-в-бит порядок
        # FP-операций при learning_enabled=True сохранён.
        if was_1d:
            # Legacy путь, бит-в-бит со старым кодом.
            if self.learning_enabled:
                dw_plus = self.a_plus * torch.outer(self.trace_pre, post_spikes)
                dw_minus = -self.a_minus * torch.outer(pre_spikes, self.trace_post)
            # Шаг 4: Обновляем трассы спайкнувших (ПОСЛЕ вычисления dw!)
            self.trace_pre = self.trace_pre * (1 - pre_spikes) + pre_spikes
            self.trace_post = self.trace_post * (1 - post_spikes) + post_spikes
            # Шаг 5: Суммарное обновление, только для существующих связей.
            if self.learning_enabled:
                dw = (dw_plus + dw_minus) * mask * self.learning_rate
            else:
                dw = torch.zeros(
                    self.n_pre, self.n_post,
                    device=self.trace_pre.device, dtype=self.trace_pre.dtype,
                )
        else:
            # Batched путь: outer → einsum, агрегация по B.
            if self.learning_enabled:
                # dw_plus[b, i, j] = a_plus * trace_pre[b, i] * post_spikes[b, j]
                dw_plus = self.a_plus * torch.einsum(
                    'bi,bj->bij', self.trace_pre, post_spikes)
                # dw_minus[b, i, j] = -a_minus * pre_spikes[b, i] * trace_post[b, j]
                dw_minus = -self.a_minus * torch.einsum(
                    'bi,bj->bij', pre_spikes, self.trace_post)
            self.trace_pre = self.trace_pre * (1 - pre_spikes) + pre_spikes
            self.trace_post = self.trace_post * (1 - post_spikes) + post_spikes
            if self.learning_enabled:
                dw_batched = (dw_plus + dw_minus) * mask * self.learning_rate
                # Агрегация по batch. Цель — вернуть shared (n_pre, n_post).
                if self.aggregation == "mean":
                    dw = dw_batched.mean(dim=0)
                else:  # "sum"
                    dw = dw_batched.sum(dim=0)
            else:
                dw = torch.zeros(
                    self.n_pre, self.n_post,
                    device=self.trace_pre.device, dtype=self.trace_pre.dtype,
                )

        return dw
