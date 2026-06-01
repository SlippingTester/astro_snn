"""ACM-SNN: Astrocyte-Contextual Modulation Spiking Neural Network.

Объединяющий класс, реализующий полный пайплайн:
    1. Входные токи → LIF-нейроны (E + I) → спайки
    2. Спайки → синапсы (w_eff) → постсинаптические токи
    3. Спайки → астроциты → обновление Ca²⁺ → пересчёт w_eff
    4. Спайки → STDP → обновление w_base
"""

from typing import Any

import torch
import torch.nn as nn

from neurons.lif import LIFNeuronLayer
from synapses.synapse import SynapseLayer
from astrocytes.astrocyte import AstrocyteLayer
from learning.stdp import STDPLearner
from monitoring.monitor import NetworkMonitor
from utils.config import load_config, get_nested


class ACMSNNNetwork(nn.Module):
    """Полная сеть ACM-SNN.

    Parameters
    ----------
    config : dict | None
        Словарь конфигурации. Если None — загружается default_config.yaml.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else load_config()

        cfg = self.config
        dt = get_nested(cfg, "simulation", "dt", default=0.1)

        # --- Архитектура ---
        n_exc = get_nested(cfg, "architecture", "n_excitatory", default=256)
        n_inh = get_nested(cfg, "architecture", "n_inhibitory", default=64)
        n_input = get_nested(cfg, "architecture", "n_input", default=64)

        self.n_exc = n_exc
        self.n_inh = n_inh
        self.n_input = n_input

        # --- Нейронные слои ---
        exc_params = get_nested(cfg, "neurons", "excitatory", default={})
        inh_params = get_nested(cfg, "neurons", "inhibitory", default={})



        self.exc_neurons = LIFNeuronLayer(
            n_neurons=n_exc,
            tau_m=exc_params.get("tau_m", 20.0),
            v_rest=exc_params.get("v_rest", -65.0),
            v_threshold=exc_params.get("v_threshold", -50.0),
            v_reset=exc_params.get("v_reset", -70.0),
            t_ref=exc_params.get("t_ref", 5.0),
            r_membrane=exc_params.get("r_membrane", 1.0),
            dt=dt,
        )

        self.inh_neurons = LIFNeuronLayer(
            n_neurons=n_inh,
            tau_m=inh_params.get("tau_m", 10.0),
            v_rest=inh_params.get("v_rest", -65.0),
            v_threshold=inh_params.get("v_threshold", -50.0),
            v_reset=inh_params.get("v_reset", -70.0),
            t_ref=inh_params.get("t_ref", 2.0),
            r_membrane=inh_params.get("r_membrane", 1.0),
            dt=dt,
        )

        # --- Синаптические связи ---
        conn_prob = get_nested(cfg, "architecture", "connection_prob", default=0.2)
        syn_cfg = get_nested(cfg, "synapses", default={})
        # Читаем tau из конфига
        ampa_rise = cfg["synapses"]["ampa"]["tau_rise"]
        ampa_decay = cfg["synapses"]["ampa"]["tau_decay"]
        gaba_rise = cfg["synapses"]["gaba"]["tau_rise"]
        gaba_decay = cfg["synapses"]["gaba"]["tau_decay"]


        # Input → Excitatory
        # Входные синапсы — сильные, полная связность
        self.syn_input_exc = SynapseLayer(
            n_pre=n_input, n_post=n_exc,
            connection_prob=1.0,
            w_mean=2.0, w_std=0.3,
            w_min=0.0, w_max=4.0,
            is_excitatory=True,
            tau_rise=ampa_rise, tau_decay=ampa_decay, dt=dt,
        )


        # Excitatory → Excitatory (рекуррентные).
        # Этап 7/B2: единственный синапс с per-batch w_eff под астроцитарную
        # модуляцию (is_modulated=True). У остальных синапсов w_eff остаётся
        # shared (n_pre, n_post) и не зависит от элемента батча.
        self.syn_exc_exc = SynapseLayer(
            n_pre=n_exc, n_post=n_exc,
            connection_prob=conn_prob,
            w_mean=syn_cfg.get("w_exc_mean", 0.5),
            w_std=syn_cfg.get("w_exc_std", 0.1),
            is_excitatory=True,
            tau_rise=ampa_rise, tau_decay=ampa_decay, dt=dt,
            is_modulated=True,
        )

        # Excitatory → Inhibitory
        self.syn_exc_inh = SynapseLayer(
            n_pre=n_exc, n_post=n_inh,
            connection_prob=conn_prob,
            w_mean=2.0, w_std=0.3,
            w_min=0.0, w_max=4.0,
            is_excitatory=True,
            tau_rise=ampa_rise, tau_decay=ampa_decay, dt=dt,
        )

        # Inhibitory → Excitatory
        self.syn_inh_exc = SynapseLayer(
            n_pre=n_inh, n_post=n_exc,
            connection_prob=conn_prob,
            w_mean=2.5, w_std=0.3,
            w_min=0.0, w_max=5.0,
            is_excitatory=False,
            tau_rise=gaba_rise, tau_decay=gaba_decay, dt=dt,
        )

        # Входные синапсы → тормозные (feedforward inhibition)
        self.syn_input_inh = SynapseLayer(
            n_pre=n_input, n_post=n_inh,
            connection_prob=1.0,
            w_mean=2.0, w_std=0.3,
            w_min=0.0, w_max=4.0,
            is_excitatory=True,
            tau_rise=ampa_rise, tau_decay=ampa_decay, dt=dt,
        )

        # Поддержка override входных весов для parameter sweep.
        # Этап 7/B0: in-place .copy_() в зарегистрированные буферы
        # (w_base, w_eff, mask регистрируются через register_buffer в SynapseLayer).
        # Старая форма с nn.Parameter(...) перебиндивала имя поверх buffer-а
        # и роняла register_buffer-семантику (.to(device) не двигал w_eff).
        if "_override_input_w_mean" in cfg:
            override_w = cfg["_override_input_w_mean"]
            w_init = torch.normal(mean=override_w, std=0.3,
                                  size=(n_input, n_exc))
            w_init = torch.clamp(w_init, 0.0, max(4.0, override_w + 1.0))
            self.syn_input_exc.w_base.copy_(w_init)
            self.syn_input_exc.w_eff.copy_(w_init)
        # Override входных весов для I (parameter sweep)
        if "_override_input_inh_w_mean" in cfg:
            override_w = cfg["_override_input_inh_w_mean"]
            w_init = torch.normal(mean=override_w, std=0.3,
                                  size=(n_input, n_inh))
            w_init = torch.clamp(w_init, 0.0, max(4.0, override_w + 1.0))
            self.syn_input_inh.w_base.copy_(w_init)
            self.syn_input_inh.w_eff.copy_(w_init)

        # Override conn_prob входных синапсов (для тестов STDP)
        if "_override_input_conn_prob" in cfg:
            cp = cfg["_override_input_conn_prob"]
            # Пересоздаём маски с новой связностью
            mask_exc = (torch.rand(n_input, n_exc) < cp).float()
            self.syn_input_exc.mask.copy_(mask_exc)
            mask_inh = (torch.rand(n_input, n_inh) < cp).float()
            self.syn_input_inh.mask.copy_(mask_inh)

        # Топографический вход: каждый пиксель → пространственно смежный блок
        # нейронов. Требует квадратных n_input и n_exc с целым масштабом
        # exc_side / in_side. Пример: 784 → 3136 (28×28 → 56×56, scale=2).
        # Применяется после _override_input_conn_prob, заменяет маску.
        if cfg.get("_override_input_topographic", False):
            in_side = int(round(n_input ** 0.5))
            exc_side = int(round(n_exc ** 0.5))
            if in_side * in_side != n_input or exc_side * exc_side != n_exc:
                raise ValueError(
                    f"_override_input_topographic requires square n_input/n_exc; "
                    f"got n_input={n_input}, n_exc={n_exc}")
            scale = exc_side // in_side
            if scale * in_side != exc_side:
                raise ValueError(
                    f"_override_input_topographic requires exc_side divisible by "
                    f"in_side; got in_side={in_side}, exc_side={exc_side}")
            mask_exc = torch.zeros(n_input, n_exc)
            for pi in range(in_side):
                for pj in range(in_side):
                    inp = pi * in_side + pj
                    for a in range(scale):
                        for b in range(scale):
                            mask_exc[inp,
                                     (pi * scale + a) * exc_side
                                     + (pj * scale + b)] = 1.0
            self.syn_input_exc.mask.copy_(mask_exc)
            # Inh: 1:1 если n_input == n_inh, иначе оставляем как есть
            if n_input == n_inh:
                self.syn_input_inh.mask.copy_(torch.eye(n_input, n_inh))

        # Override-ключи для рекуррентных весов (PATCH-CL-01).
        # Используются в parameter sweep (experiments/cl_sweep.py) для поиска
        # physiological operating point на масштабированной сети
        # (784+3136+784 для MNIST 28×28). Default values захардкожены в
        # SynapseLayer-ах выше; override применяется in-place к w_base и w_eff.
        # Для несимметричных синапсов (sign_inh_exc — GABA, отрицательный
        # вклад в ток через is_excitatory=False) override меняет ТОЛЬКО
        # амплитуду; знак определяется в SynapseLayer.forward.

        if "_override_w_exc_exc" in cfg:
            override_w = cfg["_override_w_exc_exc"]
            w_init = torch.normal(mean=override_w, std=0.1,
                                  size=(n_exc, n_exc))
            w_init = torch.clamp(w_init, 0.0, max(1.0, override_w + 0.5))
            self.syn_exc_exc.w_base.copy_(w_init)
            self.syn_exc_exc.w_eff.copy_(w_init)

        if "_override_w_exc_inh" in cfg:
            override_w = cfg["_override_w_exc_inh"]
            w_init = torch.normal(mean=override_w, std=0.3,
                                  size=(n_exc, n_inh))
            w_init = torch.clamp(w_init, 0.0, max(4.0, override_w + 1.0))
            self.syn_exc_inh.w_base.copy_(w_init)
            self.syn_exc_inh.w_eff.copy_(w_init)

        if "_override_w_inh_exc" in cfg:
            override_w = cfg["_override_w_inh_exc"]
            w_init = torch.normal(mean=override_w, std=0.3,
                                  size=(n_inh, n_exc))
            w_init = torch.clamp(w_init, 0.0, max(5.0, override_w + 1.0))
            self.syn_inh_exc.w_base.copy_(w_init)
            self.syn_inh_exc.w_eff.copy_(w_init)

        # Этап 8: direct Poisson injection (PATCH_direct_poisson, изолир.
        # флагом). Без флага self._direct_poisson=False → step() идёт
        # бит-в-бит старым путём (input-синапсы). При флаге input-синапсы
        # НЕ используются, Poisson-событие пикселя даёт прямой скачок ΔV=a
        # 4 topographic exc + 1 topographic inh. Геометрия как
        # PATCH_topographic (exc 1:4, inh 1:1).
        self._direct_poisson = (cfg.get("_input_mode") == "direct_poisson")
        if self._direct_poisson:
            self._dp_amp = float(cfg.get("_direct_poisson_amp", 8.0))
            # Поддерживаем произвольную квадратную архитектуру (legacy 64/256/64
            # и новую 784/3136/784). Требование: n_input и n_exc — квадраты,
            # exc_side делится на in_side без остатка, n_inh == n_input (1:1).
            in_side = int(round(n_input ** 0.5))
            exc_side = int(round(n_exc ** 0.5))
            if in_side * in_side != n_input or exc_side * exc_side != n_exc:
                raise ValueError(
                    f"direct_poisson requires square n_input/n_exc; "
                    f"got n_input={n_input}, n_exc={n_exc}")
            scale = exc_side // in_side
            if scale * in_side != exc_side:
                raise ValueError(
                    f"direct_poisson requires exc_side divisible by in_side; "
                    f"got in_side={in_side}, exc_side={exc_side}")
            # Топографическая маска exc 1:scale² (каждый пиксель → блок scale×scale)
            dp_me = torch.zeros(n_input, n_exc)
            for pi in range(in_side):
                for pj in range(in_side):
                    inp = pi * in_side + pj
                    for a in range(scale):
                        for b in range(scale):
                            dp_me[inp,
                                  (pi * scale + a) * exc_side
                                  + (pj * scale + b)] = 1.0
            self.register_buffer("_dp_mask_exc", dp_me)
            # Inh: 1:1 если n_inh == n_input, иначе eye обрезается/дополняется
            self.register_buffer("_dp_mask_inh", torch.eye(n_input, n_inh))
            # ΔV=a за шаг ⇒ вклад i_inject: a = (dt/τ_m)·R·i ⇒
            # i = a·τ_m/(dt·R). coef = τ_m/(dt·R), умножается на a и
            # на бинарный счётчик событий-источников нейрона.
            ex_tau = exc_params.get("tau_m", 20.0)
            ex_r = exc_params.get("r_membrane", 1.0)
            in_tau = inh_params.get("tau_m", 10.0)
            in_r = inh_params.get("r_membrane", 1.0)
            self._dp_coef_exc = self._dp_amp * ex_tau / (dt * ex_r)
            self._dp_coef_inh = self._dp_amp * in_tau / (dt * in_r)

        # --- Астроциты ---
        astro_cfg = get_nested(cfg, "astrocytes", default={})
        domain_size = get_nested(cfg, "architecture", "astrocyte_domain_size", default=4)
        # Этап 5: mGluR-секция (fail-safe дефолт — выключено).
        mgluR_cfg = get_nested(cfg, "mgluR", default={})

        self.astrocytes = AstrocyteLayer(
            n_excitatory=n_exc,
            domain_size=domain_size,
            tau_ca=astro_cfg.get("tau_ca", 3000.0),
            ca_base=astro_cfg.get("ca_base", 0.05),
            ca_threshold=astro_cfg.get("ca_threshold", 0.3),
            alpha=astro_cfg.get("alpha", 0.1),
            gamma=astro_cfg.get("gamma", 2.0),
            g_gap=get_nested(astro_cfg, "gap_junction", "g_gap", default=0.05),
            dynamic_gap=get_nested(astro_cfg, "gap_junction", "dynamic_gap", default=False),
            g_max=get_nested(astro_cfg, "gap_junction", "g_gap", default=0.05),
            k_half=get_nested(astro_cfg, "gap_junction", "k_half", default=0.1),
            use_sigmoid=astro_cfg.get("use_sigmoid", False),
            sigmoid_slope=astro_cfg.get("sigmoid_slope", 10.0),
            dt=dt,
            overlap_sigma=astro_cfg.get("overlap_sigma", 0.0),
            use_mgluR=mgluR_cfg.get("use_mgluR", False),
            tau_rise_ms=mgluR_cfg.get("tau_rise_ms", 500.0),
            tau_decay_ms=mgluR_cfg.get("tau_decay_ms", 2000.0),
            gap_form=get_nested(astro_cfg, "gap_junction", "gap_form", default="linear_denom"),
            domain_layout=cfg.get("_domain_layout", "linear"),
        )

        # --- STDP ---
        stdp_cfg = get_nested(cfg, "stdp", default={})

        self.stdp_ee = STDPLearner(
            n_pre=n_exc, n_post=n_exc,
            a_plus=stdp_cfg.get("a_plus", 0.01),
            a_minus=stdp_cfg.get("a_minus", 0.012),
            tau_plus=stdp_cfg.get("tau_plus", 20.0),
            tau_minus=stdp_cfg.get("tau_minus", 20.0),
            learning_rate=stdp_cfg.get("learning_rate", 0.01),
            dt=dt,
        )

        # --- Буферы для предыдущих спайков (рекуррентные связи) ---
        self.register_buffer("exc_spikes_prev", torch.zeros(n_exc))
        self.register_buffer("inh_spikes_prev", torch.zeros(n_inh))

        # --- Этап 1.5: счётчик шагов и текущая фаза для мониторинга ---
        # _step_counter — буфер (long), передаётся в monitor.update() как
        # тензор; .item() выполняется только внутри update() при enabled=True.
        self.register_buffer("_step_counter", torch.zeros(1, dtype=torch.long))
        self._current_phase: str = "unknown"

        # --- Этап 1.5: мониторинг. По умолчанию enabled=False (нулевой overhead). ---
        self.monitor = NetworkMonitor(self.config)

        # --- Убираем аутапсы в E→E (Заметка 4) ---
        self.syn_exc_exc.mask.fill_diagonal_(0.0)

    def reset(self):
        self.exc_neurons.reset_state()
        self.inh_neurons.reset_state()
        self.astrocytes.reset_state()
        self.stdp_ee.reset_state()
        # НОВОЕ: сбрасываем синаптические токи
        self.syn_input_exc.reset_state()
        self.syn_input_inh.reset_state()
        self.syn_exc_exc.reset_state()
        self.syn_exc_inh.reset_state()
        self.syn_inh_exc.reset_state()
        # Этап 1.5: счётчик шагов и фаза.
        self._step_counter.zero_()
        self._current_phase = "unknown"
        # Этап 7/B5: сбрасываем prev-спайковые буферы. fill_(0)/zero_()
        # работает в любом shape — batched буферы остаются batched.
        self.exc_spikes_prev.zero_()
        self.inh_spikes_prev.zero_()

    def _allocate_prev_spike_buffers(
            self, exc_shape: tuple[int, ...],
            inh_shape: tuple[int, ...]) -> None:
        """Перевыделить exc_spikes_prev / inh_spikes_prev с заданным shape.

        Этап 7/B5: используется при смене batched/unbatched режима и в
        set_batch_size. Rebind через __setattr__ обновляет ``_buffers``.
        """
        device = self.exc_spikes_prev.device
        dtype = self.exc_spikes_prev.dtype
        self.exc_spikes_prev = torch.zeros(exc_shape, device=device, dtype=dtype)
        self.inh_spikes_prev = torch.zeros(inh_shape, device=device, dtype=dtype)

    def set_batch_size(self, batch_size: int) -> None:
        """Перевести сеть в batched режим с указанным размером батча.

        Расширяет prev-спайковые буферы и пробрасывает set_batch_size во
        все sub-modules (LIF E/I, 5 синапсов, AstrocyteLayer, STDPLearner).
        ``_step_counter`` остаётся ``(1,)`` long — это глобальный счётчик
        симуляционного шага, не зависящий от элемента батча.
        """
        self._allocate_prev_spike_buffers(
            exc_shape=(batch_size, self.n_exc),
            inh_shape=(batch_size, self.n_inh),
        )
        self.exc_neurons.set_batch_size(batch_size)
        self.inh_neurons.set_batch_size(batch_size)
        self.astrocytes.set_batch_size(batch_size)
        self.stdp_ee.set_batch_size(batch_size)
        for syn in (self.syn_input_exc, self.syn_input_inh,
                    self.syn_exc_exc, self.syn_exc_inh, self.syn_inh_exc):
            syn.set_batch_size(batch_size)

    def set_phase(self, name: str) -> None:
        """Пометить начало новой фазы эксперимента.

        Записывает событие ``phase_start:<name>`` в ``self.monitor.events``,
        если монитор уже создан. ``.item()`` для получения номера шага —
        одна синхронизация на смену фазы (фазы меняются редко).
        """
        self._current_phase = name
        if hasattr(self, "monitor"):
            self.monitor.mark_event(
                f"phase_start:{name}",
                int(self._step_counter.item()),
            )

    def set_gamma(self, value: float) -> None:
        """Установить силу астроцитарной модуляции (γ).

        Этап 8 part B (TASK §2.2): метод-обёртка для удобного переключения
        между ACM-SNN (γ=2) и SNN baseline (γ=0) без правки конфига.
        Не вызывается в default-pathway → бит-в-бит совместимо с baseline.

        ``astrocytes.gamma`` хранится как Python float (не tensor) — см.
        ``AstrocyteLayer.__init__:87``. Защитный isinstance оставлен на
        случай, если в будущем ``gamma`` будет переведён в register_buffer
        (например, ради ``.to(device)`` или batched-режима).
        """
        gamma_attr = self.astrocytes.gamma
        if isinstance(gamma_attr, torch.Tensor):
            self.astrocytes.gamma.fill_(float(value))
        else:
            self.astrocytes.gamma = float(value)

    def step(
            self,
            input_spikes: torch.Tensor,
            learn: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Один временной шаг симуляции.

        Принимает как 1D-вход ``(n_input,)`` (legacy API, бит-в-бит со
        старым кодом), так и batched ``(B, n_input)``. При первом 2D-вызове
        prev-спайковые буферы и буферы всех sub-modules авто-расширяются
        до ``(B, ...)`` через ``set_batch_size(B)``. При возврате к 1D
        prev-буферы ужимаются обратно (sub-modules авто-сужаются через
        свои forward).

        Parameters
        ----------
        input_spikes : torch.Tensor
            Входные спайки. Shape ``(n_input,)`` или ``(B, n_input)``.
        learn : bool
            Применять ли STDP-обучение на этом шаге.

        Returns
        -------
        dict[str, torch.Tensor]
            Словарь с ключами: 'exc_spikes', 'inh_spikes',
            'exc_v', 'ca', 'w_eff_mean'.
        """
        # === Auto-promote / batched-resize. ===
        # Этап 7/B5: 1D-вход → legacy путь (бит-в-бит). 2D-вход → batched.
        was_1d = input_spikes.dim() == 1
        if was_1d:
            if self.exc_spikes_prev.dim() != 1:
                self._allocate_prev_spike_buffers(
                    exc_shape=(self.n_exc,),
                    inh_shape=(self.n_inh,),
                )
        else:
            B = input_spikes.shape[0]
            if (self.exc_spikes_prev.dim() == 1
                    or self.exc_spikes_prev.shape[0] != B):
                self.set_batch_size(B)

        # === 0. Этап 1.5: счётчик шагов для мониторинга. ===
        # In-place: буфер ``_step_counter`` (1,)-long. Без .item().
        # Этап 7/B5: глобальный счётчик симуляционного шага — не зависит от B.
        self._step_counter += 1

        # === 1. Собираем токи для возбуждающих нейронов ===
        if self._direct_poisson:
            # input-синапсы НЕ используются: прямая инъекция в мембрану.
            # input_spikes (n_input,) Poisson-события @ topo-маска →
            # бинарный счётчик источников на нейрон × i_inject-коэф.
            inj_exc = (input_spikes @ self._dp_mask_exc) * self._dp_coef_exc
            inj_inh = (input_spikes @ self._dp_mask_inh) * self._dp_coef_inh
            i_exc = (
                    inj_exc
                    + self.syn_exc_exc.forward(self.exc_spikes_prev)
                    - self.syn_inh_exc.forward(self.inh_spikes_prev)
            )
            exc_spikes = self.exc_neurons.forward(i_exc)
            i_inh = (
                    self.syn_exc_inh.forward(exc_spikes)
                    + inj_inh
            )
        else:
            i_exc = (
                    self.syn_input_exc.forward(input_spikes)  # от входа
                    + self.syn_exc_exc.forward(self.exc_spikes_prev)  # рекуррентные E→E
                    - self.syn_inh_exc.forward(self.inh_spikes_prev)  # тормозные I→E (минус!)
            )

            # === 2. Обновляем возбуждающие нейроны ===
            exc_spikes = self.exc_neurons.forward(i_exc)

            # === 3. Собираем токи для тормозных нейронов ===
            i_inh = (
                    self.syn_exc_inh.forward(exc_spikes)
                    + self.syn_input_inh.forward(input_spikes)  # feedforward inhibition
            )

        # === 4. Обновляем тормозные нейроны ===
        inh_spikes = self.inh_neurons.forward(i_inh)

        # === 5. Астроциты: обновить Ca²⁺ и пересчитать w_eff ===
        self.astrocytes.forward(exc_spikes)
        modulation = self.astrocytes.compute_modulation()
        # Развернуть вектор модуляции в матрицу для E→E синапсов.
        # Этап 7/B5: в batched режиме modulation (B, n_exc) разворачивается
        # в (B, n_exc, n_exc); legacy 1D остаётся (n_exc, n_exc) бит-в-бит.
        if modulation.dim() == 1:
            mod_matrix = modulation.unsqueeze(1).expand_as(self.syn_exc_exc.w_base)
        else:
            mod_matrix = modulation.unsqueeze(1).expand(-1, self.n_exc, -1)
        self.syn_exc_exc.update_effective_weights(mod_matrix)

        # === 6. STDP: обновить базовые веса E→E ===
        if learn:
            dw = self.stdp_ee.forward(
                pre_spikes=exc_spikes,
                post_spikes=exc_spikes,
                w=self.syn_exc_exc.w_base,
                mask=self.syn_exc_exc.mask,
            )
            self.syn_exc_exc.w_base += dw
            self.syn_exc_exc.clamp_weights()

        # === 7. Сохраняем спайки для следующего шага ===
        # In-place .copy_() в зарегистрированный buffer (см. __init__ L199-200):
        # без аллокации нового тензора и без rebind атрибута Module._buffers.
        self.exc_spikes_prev.copy_(exc_spikes)
        self.inh_spikes_prev.copy_(inh_spikes)

        # === 8. Этап 1.5: мониторинг. ===
        # При monitoring.enabled=False — ранний return внутри update(),
        # нулевой overhead. step передаётся как тензор: .item() выполняется
        # только при enabled=True (одна синхронизация на шаг).
        self.monitor.update({
            "exc_spikes": exc_spikes,
            "inh_spikes": inh_spikes,
            "exc_v": self.exc_neurons.v,
            "ca": self.astrocytes.ca,
            "a_astro": self.astrocytes.a_astro,
            "w_eff": self.syn_exc_exc.w_eff,
            "w_base": self.syn_exc_exc.w_base,
            "step_tensor": self._step_counter,
            "phase": self._current_phase,
        })

        return {
            "exc_spikes": exc_spikes,
            "inh_spikes": inh_spikes,
            # .clone() обязателен: LIFNeuronLayer.forward L94 делает self.v += dv*active
            # in-place. Без клона все элементы history["exc_v"] после цикла указывали бы
            # на финальное состояние буфера. Per-step аллокация снимается на Этапе 4
            # через pre-allocated history.
            "exc_v": self.exc_neurons.v.clone(),
            # .clone() обязателен: AstrocyteLayer.forward L164 делает self.ca += d_ca
            # in-place. Аналогично exc_v.
            "ca": self.astrocytes.ca.clone(),
            "w_eff_mean": self.syn_exc_exc.w_eff.mean(),  # 0-d тензор, .item() отложен в run()
        }

    def run(
        self,
        input_spikes: torch.Tensor,
        learn: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Прогнать полную последовательность входов.

        Parameters
        ----------
        input_spikes : torch.Tensor
            Входная последовательность, shape (n_steps, n_input).
        learn : bool
            Применять ли STDP-обучение.

        Returns
        -------
        dict[str, torch.Tensor]
            Записи: 'exc_spikes' shape (n_steps, n_exc),
            'inh_spikes' shape (n_steps, n_inh),
            'ca' shape (n_steps, n_astrocytes), и т.д.
        """
        self.reset()

        n_steps = input_spikes.shape[0]
        history = {
            "exc_spikes": [],
            "inh_spikes": [],
            "exc_v": [],
            "ca": [],
            "w_eff_mean": [],
        }

        for t in range(n_steps):
            result = self.step(input_spikes[t], learn=learn)

            history["exc_spikes"].append(result["exc_spikes"])
            history["inh_spikes"].append(result["inh_spikes"])
            history["exc_v"].append(result["exc_v"])
            history["ca"].append(result["ca"])
            history["w_eff_mean"].append(result["w_eff_mean"])

        # Конвертация скалярных тензоров w_eff_mean в Python-float после цикла.
        # Один torch.stack + один .tolist() вместо n_steps синхронизаций .item()
        # в hot-path step(). Публичный API history["w_eff_mean"] остаётся list[float]
        # (см. потребители в tests/test_integration*.py и experiments/param_sweep*.py).
        history["w_eff_mean"] = torch.stack(history["w_eff_mean"]).tolist()

        # Преобразуем списки тензоров в стопки для удобства анализа
        history["exc_spikes"] = torch.stack(history["exc_spikes"])  # (n_steps, n_exc)
        history["inh_spikes"] = torch.stack(history["inh_spikes"])  # (n_steps, n_inh)
        history["exc_v"] = torch.stack(history["exc_v"])  # (n_steps, n_exc)
        history["ca"] = torch.stack(history["ca"])  # (n_steps, n_astro)

        return history
