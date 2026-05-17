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
import math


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
        dynamic_gap: bool = False,
        g_max: float = 0.05,
        k_half: float = 0.1,
        overlap_sigma: float = 0.0,
        use_mgluR: bool = False,
        tau_rise_ms: float = 500.0,
        tau_decay_ms: float = 2000.0,
        gap_form: str = "linear_denom",
        domain_layout: str = "linear",
    ) -> None:
        super().__init__()
        # Этап 6: валидация функциональной формы gap junction gating.
        # "linear_denom" — авторская форма из НИР (Кудрин, эксп. 5.4):
        #     g_eff = g_max / (1 + Ca²/k_half), половина при Ca = √k_half.
        # "hill_n2" — Hill n=2 (биохимически: двухсайтовое связывание CaM):
        #     g_eff = g_max / (1 + Ca²/k_half²), половина при Ca = k_half.
        if gap_form not in ("linear_denom", "hill_n2"):
            raise ValueError(
                f"Unknown gap_form: {gap_form!r}. "
                f"Expected 'linear_denom' or 'hill_n2'."
            )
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
        self.dynamic_gap = dynamic_gap
        self.g_max = g_max
        self.k_half = k_half
        self.gap_form = gap_form
        self.use_mgluR = use_mgluR
        self.tau_rise_ms = tau_rise_ms
        self.tau_decay_ms = tau_decay_ms
        self.domain_layout = domain_layout

        # Количество астроцитов: ceil(n_excitatory / domain_size²)
        neurons_per_domain = domain_size * domain_size
        self.n_astrocytes = (n_excitatory + neurons_per_domain - 1) // neurons_per_domain

        # Состояние: концентрация Ca²⁺ для каждого астроцита
        self.register_buffer("ca", torch.full((self.n_astrocytes,), ca_base))

        # Постоянный буфер для аккумуляции спайков по доменам
        # (используется в forward, обнуляется in-place каждый шаг).
        # Полезен на GPU: исключает аллокацию в hot-path.
        self.register_buffer(
            "domain_input",
            torch.zeros(self.n_astrocytes),
        )

        # === ПЕРЕКРЫТИЕ ДОМЕНОВ ===
        self.use_overlap = overlap_sigma > 0

        if self.use_overlap:
            # Гауссово перекрытие: каждый нейрон принадлежит
            # нескольким доменам с весами по Гауссу от расстояния
            domain_weights = torch.zeros(n_excitatory, self.n_astrocytes)
            for j in range(self.n_astrocytes):
                center = (j + 0.5) * neurons_per_domain
                for i in range(n_excitatory):
                    dist = abs(i - center) / neurons_per_domain
                    domain_weights[i, j] = math.exp(
                        -dist ** 2 / (2 * overlap_sigma ** 2)
                    )
            # Нормализация: сумма весов каждого нейрона = 1
            domain_weights = domain_weights / domain_weights.sum(
                dim=1, keepdim=True
            )
            self.register_buffer("domain_weights", domain_weights)
        else:
            # Без перекрытия — domain_map.
            # Этап 8 (PATCH block2d): domain_layout="block2d" режет exc
            # на 2D-квадраты 4×4 решётки 16×16, согласованные с adj
            # (которая уже 2D). Default "linear" — БИТ-В-БИТ старое
            # (arange//16). Устраняет конфаунд 1D-домены / 2D-вход.
            if self.domain_layout == "block2d":
                side = int(round(n_excitatory ** 0.5))      # 16 для 256
                dside = int(round(self.n_astrocytes ** 0.5))  # 4 для 16
                if side * side != n_excitatory or \
                        dside * dside != self.n_astrocytes:
                    raise ValueError(
                        f"block2d requires square n_exc/n_astro; "
                        f"got n_exc={n_excitatory}, "
                        f"n_astro={self.n_astrocytes}")
                block = side // dside                        # 4
                domain_map = torch.empty(n_excitatory, dtype=torch.long)
                for idx in range(n_excitatory):
                    ei, ej = idx // side, idx % side
                    di, dj = ei // block, ej // block
                    domain_map[idx] = di * dside + dj
                domain_map = torch.clamp(
                    domain_map, max=self.n_astrocytes - 1)
            else:  # "linear" — БИТ-В-БИТ старое
                domain_map = torch.arange(n_excitatory) // neurons_per_domain
                domain_map = torch.clamp(
                    domain_map, max=self.n_astrocytes - 1)
            self.register_buffer("domain_map", domain_map)

        # Матрица соседства для gap junctions (4-связность в 2D сетке)
        grid_size = int(self.n_astrocytes ** 0.5)
        adj = torch.zeros(self.n_astrocytes, self.n_astrocytes)
        for i in range(self.n_astrocytes):
            row, col = i // grid_size, i % grid_size
            if row > 0:                 adj[i, i - grid_size] = 1.0  # сосед сверху
            if row < grid_size - 1:     adj[i, i + grid_size] = 1.0  # сосед снизу
            if col > 0:                 adj[i, i - 1] = 1.0  # сосед слева
            if col < grid_size - 1:     adj[i, i + 1] = 1.0  # сосед справа
        self.register_buffer("adj", adj)
        self.register_buffer("degree", adj.sum(dim=1))  # кол-во соседей у каждого
        self.register_buffer("a_astro", torch.zeros(self.n_astrocytes))

        # === Этап 5: mGluR-кинетика ===
        # Дополнительный буфер rise-переменной двойной экспоненты. Регистрируем
        # только при use_mgluR=True, чтобы не плодить нулевой тензор в рантайме
        # экспериментов НИР, читающих default_config2.yaml (use_mgluR=false).
        if use_mgluR:
            self.register_buffer(
                "x_rise",
                torch.zeros(self.n_astrocytes),
            )

    def reset_state(self) -> None:
        self.ca.fill_(self.ca_base)
        self.a_astro.zero_()
        if self.use_mgluR:
            self.x_rise.zero_()

    def _allocate_state_buffers(self, shape: tuple[int, ...]) -> None:
        """Перевыделить ca / a_astro / domain_input / x_rise с заданным shape.

        ``shape`` — либо ``(n_astrocytes,)`` (legacy), либо
        ``(B, n_astrocytes)`` (batched). Rebind через ``self.ca = ...``
        обновляет ``self._buffers['ca']`` через ``nn.Module.__setattr__``,
        поэтому register_buffer-семантика и поведение ``.to(device)``
        сохраняются.
        """
        device = self.ca.device
        dtype = self.ca.dtype
        self.ca = torch.full(shape, self.ca_base, device=device, dtype=dtype)
        self.a_astro = torch.zeros(shape, device=device, dtype=dtype)
        self.domain_input = torch.zeros(shape, device=device, dtype=dtype)
        if self.use_mgluR:
            self.x_rise = torch.zeros(shape, device=device, dtype=dtype)

    def set_batch_size(self, batch_size: int) -> None:
        """Расширить буферы до ``(batch_size, n_astrocytes)``."""
        self._allocate_state_buffers(
            shape=(batch_size, self.n_astrocytes))

    def _update_mgluR(self) -> torch.Tensor:
        """Двойная экспонента mGluR-каскада, нормированная в [0, 1].

        Источник возбуждения — бинарный сигнал «Ca²⁺ ≥ порога» (тот же, что
        в Heaviside-варианте). Отличие — в кинетике отклика: мгновенная
        функция заменена на двойную экспоненту с константами τ_rise (быстрая
        фаза подъёма) и τ_decay (медленный спад).

        Уравнения (явный Эйлер с нормировкой 1/(τ_rise·τ_decay)):
            x_rise(t+dt) = x_rise(t)·(1 − dt/τ_rise) + source(t)·dt
            a_astro(t+dt) = a_astro(t)·(1 − dt/τ_decay)
                          + x_rise(t+dt) · dt / (τ_rise · τ_decay)

        Стационарное решение при source ≡ 1:
            x_steady = τ_rise · source = τ_rise
            a_steady = x_steady · τ_decay / (τ_rise · τ_decay) = source = 1

        То есть `a_astro ∈ [0, 1]` — биологически осмысленная огибающая,
        совместимая с прежней Heaviside-веткой по диапазону. Это отличает
        реализацию от исходной формулы TASK v2 §B1.3, где a_astro в стационаре
        стремился к τ_decay (≈ 2000), вызывая численный взрыв w_eff.

        Численная устойчивость: при dt = 0.1 мс и τ ∈ {500, 2000} мс
        отношение dt/τ ∈ {2e-4, 5e-5} — запас 4 порядка от границы
        стабильности явного Эйлера.

        Returns
        -------
        torch.Tensor
            Новое значение ``a_astro``, форма (n_astrocytes,).
        """
        source = (self.ca >= self.ca_threshold).float()
        # x_rise обновляется in-place в зарегистрированный buffer
        self.x_rise.mul_(1.0 - self.dt / self.tau_rise_ms).add_(source * self.dt)
        # a_astro: rebind-стиль (по согласованию с существующими ветками)
        a_new = (
            self.a_astro * (1.0 - self.dt / self.tau_decay_ms)
            + self.x_rise * self.dt / (self.tau_rise_ms * self.tau_decay_ms)
        )
        return a_new

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        """Один шаг обновления Ca²⁺-динамики.

        Принимает как 1D-вход ``(n_excitatory,)`` (legacy, бит-в-бит со
        старым кодом), так и batched ``(B, n_excitatory)``.

        Parameters
        ----------
        spikes : torch.Tensor
            Спайки возбуждающих нейронов. Shape ``(n_excitatory,)`` или
            ``(B, n_excitatory)``.

        Returns
        -------
        torch.Tensor
            Активация астроцитов ``a_astro``. Shape ``(n_astrocytes,)``
            (1D-вход) или ``(B, n_astrocytes)`` (batched).
        """
        # --- Auto-promote / batched-resize ---
        was_1d = spikes.dim() == 1
        if was_1d:
            if self.ca.dim() != 1:
                self._allocate_state_buffers(shape=(self.n_astrocytes,))
        else:
            B = spikes.shape[0]
            if self.ca.dim() == 1 or self.ca.shape[0] != B:
                self.set_batch_size(B)

        # Шаг 1: Подсчёт спайков в каждом домене
        if self.use_overlap:
            if was_1d:
                # Legacy: [n_exc] @ [n_exc, n_astro] = [n_astro]
                domain_input = spikes.float() @ self.domain_weights
            else:
                # Batched: [B, n_exc] @ [n_exc, n_astro] = [B, n_astro]
                domain_input = spikes.float() @ self.domain_weights
        else:
            # scatter_add суммирует спайки по индексам из domain_map.
            # In-place обнуление + scatter_add по постоянному buffer'у.
            self.domain_input.zero_()
            if was_1d:
                # Legacy: domain_map (n_exc,), spikes (n_exc,), result (n_astro,)
                self.domain_input.scatter_add_(0, self.domain_map, spikes)
            else:
                # Batched: расширяем domain_map до (B, n_exc), scatter_add по dim=1.
                B = spikes.shape[0]
                domain_map_b = self.domain_map.unsqueeze(0).expand(B, -1)
                self.domain_input.scatter_add_(1, domain_map_b, spikes)
            domain_input = self.domain_input

        # Шаг 2: Ток от gap junctions (связь с соседями)
        j_gap = self._gap_junction_current()

        # Шаг 3: Обновление Ca²⁺ по Эйлеру
        d_ca = (self.dt / self.tau_ca) * (
                -(self.ca - self.ca_base)  # утечка к базальному уровню
                + self.alpha * domain_input  # вклад спайков домена
                + j_gap  # вклад от соседей
        )
        self.ca += d_ca

        # Шаг 4: Вычисление активации (один раз, сохраняем)
        # Порядок ветвей: mGluR > sigmoid > Heaviside. Если включён mGluR,
        # остальные опции игнорируются (двухтаймскейльная кинетика —
        # независимая физика модели, см. Этап 5 ВКР).
        if self.use_mgluR:
            a_new = self._update_mgluR()
            # .copy_() в зарегистрированный buffer — улучшение по принципу
            # Этапа 2 (без аллокации и rebind атрибута Module._buffers).
            # Существующие ветки sigmoid/Heaviside остаются с rebind: их
            # не трогаем (запрет «попутных» оптимизаций).
            self.a_astro.copy_(a_new)
        elif self.use_sigmoid:
            self.a_astro = torch.sigmoid(self.sigmoid_slope * (self.ca - self.ca_threshold))
        else:
            self.a_astro = (self.ca >= self.ca_threshold).float()

        return self.a_astro

    def compute_modulation(self) -> torch.Tensor:
        """Рассчитать коэффициенты модуляции для каждого нейрона.

        Returns
        -------
        torch.Tensor
            Модуляция ``(1 + γ * a_astro)``. Shape ``(n_excitatory,)``
            (legacy 1D-режим) или ``(B, n_excitatory)`` (batched).
        """
        if self.use_overlap:
            if self.a_astro.dim() == 1:
                # Legacy: [n_exc, n_astro] @ [n_astro] = [n_exc]
                weighted_activation = self.domain_weights @ self.a_astro
            else:
                # Batched: [B, n_astro] @ [n_astro, n_exc] = [B, n_exc]
                weighted_activation = self.a_astro @ self.domain_weights.T
            return 1.0 + self.gamma * weighted_activation
        else:
            if self.a_astro.dim() == 1:
                return 1.0 + self.gamma * self.a_astro[self.domain_map]
            else:
                # Batched: индексация по последней оси, broadcast по B.
                return 1.0 + self.gamma * self.a_astro[:, self.domain_map]

    def _gap_junction_current(self) -> torch.Tensor:
        """Вычислить ток через gap junctions от соседних астроцитов.

        ``J_gap_i = Σ_j adj_ij · g_ij · ([Ca²⁺]_j - [Ca²⁺]_i)``

        Returns
        -------
        torch.Tensor
            Ток gap junctions. Shape ``(n_astrocytes,)`` (legacy 1D)
            или ``(B, n_astrocytes)`` (batched).
        """
        batched = self.ca.dim() > 1
        if self.dynamic_gap:
            # Проводимость падает с ростом Ca²⁺. Форма выбирается через
            # self.gap_form (см. __init__ — валидация значения там).
            if self.gap_form == "linear_denom":
                # НИР-форма: полунасыщение при Ca = √k_half
                g_eff = self.g_max / (1.0 + (self.ca ** 2) / self.k_half)
            else:  # "hill_n2" — гарантировано __init__ ValueError
                # Hill n=2: полунасыщение при Ca = k_half
                g_eff = self.g_max / (1.0 + (self.ca ** 2) / (self.k_half ** 2))
            if not batched:
                # Legacy путь: бит-в-бит со старым кодом.
                g_matrix = 0.5 * (g_eff.unsqueeze(0) + g_eff.unsqueeze(1))
                diff = self.ca.unsqueeze(0) - self.ca.unsqueeze(1)  # diff[i,j] = Ca_j - Ca_i
                current = (self.adj * g_matrix * diff).sum(dim=1)
            else:
                # Batched: g_eff (B, N), ca (B, N).
                # g_matrix[b,i,j] = 0.5 * (g_eff[b,i] + g_eff[b,j])
                g_matrix = 0.5 * (
                    g_eff.unsqueeze(2) + g_eff.unsqueeze(1))  # (B, N, N)
                # diff[b,i,j] = Ca[b,j] - Ca[b,i]
                diff = self.ca.unsqueeze(1) - self.ca.unsqueeze(2)  # (B, N, N)
                current = (self.adj.unsqueeze(0) * g_matrix * diff).sum(dim=2)
            return current
        else:
            if not batched:
                # Legacy путь, бит-в-бит со старым кодом.
                return self.g_gap * (self.adj @ self.ca - self.degree * self.ca)
            else:
                # Batched: ca (B, N), adj (N, N). adj @ ca покомпонентно нельзя,
                # используем ca @ adj.T → (B, N) @ (N, N) = (B, N).
                return self.g_gap * (
                    self.ca @ self.adj.T - self.degree * self.ca)

    def get_state(self) -> dict[str, torch.Tensor]:
        """Текущее состояние для логирования."""
        return {"ca": self.ca.clone(), "a_astro": self.a_astro.clone()}

