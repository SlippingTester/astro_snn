"""Слой астроцитов с Ca²⁺-динамикой и механизмом модуляции.

Каждый астроцит покрывает пространственный домен из 4×4 нейронов,
мониторит их спайковую активность и модулирует синаптические веса
в своём домене. Соседние астроциты связаны gap junctions.

Динамика кальция:
    τ_a * d[Ca²⁺]/dt = -([Ca²⁺] - [Ca²⁺]_base) + α * S_pre + J_gap

Модуляция:
    w_eff = w_base * (1 + γ * a_astro)
    a_astro = H([Ca²⁺] - [Ca²⁺]_thr)  или  σ([Ca²⁺] - [Ca²⁺]_thr)
"""

import torch
import torch.nn as nn


class AstrocyteLayer(nn.Module):
    """Слой астроцитов с пространственными доменами.

    Parameters
    ----------
    n_excitatory : int
        Количество возбуждающих нейронов, покрываемых астроцитами.
    domain_size : int
        Сторона квадратного домена (4 → домен 4×4 = 16 нейронов).
    tau_ca : float
        Постоянная времени Ca²⁺-динамики (мс). Обычно ~3000 мс (3 сек).
    ca_base : float
        Базальная концентрация кальция.
    ca_threshold : float
        Порог активации астроцита.
    alpha : float
        Чувствительность к нейронной активности.
    gamma : float
        Коэффициент силы модуляции (1–3).
    g_gap : float
        Проводимость gap junctions.
    use_sigmoid : bool
        Использовать сигмоиду вместо функции Хевисайда.
    sigmoid_slope : float
        Крутизна сигмоиды.
    dt : float
        Шаг интегрирования (мс).
    """

    def __init__(
        self,
        n_excitatory: int = 256,
        domain_size: int = 4,
        tau_ca: float = 3000.0,
        ca_base: float = 0.05,
        ca_threshold: float = 0.3,
        alpha: float = 0.1,
        gamma: float = 2.0,
        g_gap: float = 0.05,
        use_sigmoid: bool = False,
        sigmoid_slope: float = 10.0,
        dt: float = 0.1,
    ) -> None:
        super().__init__()
        self.domain_size = domain_size
        self.tau_ca = tau_ca
        self.ca_base = ca_base
        self.ca_threshold = ca_threshold
        self.alpha = alpha
        self.gamma = gamma
        self.g_gap = g_gap
        self.use_sigmoid = use_sigmoid
        self.sigmoid_slope = sigmoid_slope
        self.dt = dt

        # Количество астроцитов: ceil(n_excitatory / domain_size²)
        neurons_per_domain = domain_size * domain_size
        self.n_astrocytes = (n_excitatory + neurons_per_domain - 1) // neurons_per_domain

        # Состояние: концентрация Ca²⁺ для каждого астроцита
        self.register_buffer("ca", torch.full((self.n_astrocytes,), ca_base))

        # Карта принадлежности: neuron_idx → astrocyte_idx
        domain_map = torch.arange(n_excitatory) // neurons_per_domain
        domain_map = torch.clamp(domain_map, max=self.n_astrocytes - 1)
        self.register_buffer("domain_map", domain_map)

    def reset_state(self) -> None:
        """Сброс Ca²⁺ к базальному уровню."""
        self.ca.fill_(self.ca_base)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        """Один шаг обновления Ca²⁺-динамики.

        Parameters
        ----------
        spikes : torch.Tensor
            Спайки возбуждающих нейронов, shape (n_excitatory,).

        Returns
        -------
        torch.Tensor
            Активация астроцитов a_astro, shape (n_astrocytes,).
        """
        raise NotImplementedError("Реализация в День 3")

    def compute_modulation(self) -> torch.Tensor:
        """Рассчитать коэффициенты модуляции для каждого нейрона.

        Returns
        -------
        torch.Tensor
            Модуляция (1 + γ * a_astro) для каждого нейрона,
            shape (n_excitatory,).
        """
        raise NotImplementedError("Реализация в День 3")

    def _gap_junction_current(self) -> torch.Tensor:
        """Вычислить ток через gap junctions от соседних астроцитов.

        J_gap_i = g_gap * Σ_j ([Ca²⁺]_j - [Ca²⁺]_i)

        Returns
        -------
        torch.Tensor
            Ток gap junctions для каждого астроцита, shape (n_astrocytes,).
        """
        raise NotImplementedError("Реализация в День 3")

    def get_state(self) -> dict[str, torch.Tensor]:
        """Текущее состояние для логирования."""
        return {"ca": self.ca.clone()}
