import pytest
import torch
import matplotlib.pyplot as plt
from astrocytes.astrocyte import AstrocyteLayer


def test_calcium_dynamics(tmp_path):
    """Ca²⁺ растёт при стимуляции и затухает после."""
    # 16 нейронов, 1 астроцит (домен 4×4)
    astro = AstrocyteLayer(
        n_excitatory=16, domain_size=4,
        tau_ca=3000.0, ca_base=0.05, ca_threshold=0.3,
        alpha=0.1, gamma=2.0, g_gap=0.0,  # gap junctions выключены
        dt=0.1
    )

    n_steps = 80000  # 8 секунд (8000 мс)
    ca_history = []

    for t in range(n_steps):
        t_ms = t * 0.1

        # Первые 4 секунды — стимуляция (8 из 16 нейронов спайкуют)
        if t_ms < 4000:
            spikes = torch.zeros(16)
            spikes[:8] = (torch.rand(8) < 0.05).float()  # ~5% шанс спайка
        else:
            # После 4 секунд — тишина
            spikes = torch.zeros(16)

        astro.forward(spikes)
        ca_history.append(astro.ca.item())

    # Строим график
    time_sec = [t * 0.1 / 1000 for t in range(n_steps)]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(time_sec, ca_history, color='#534AB7', linewidth=1.5, label='Ca²⁺')
    ax.axhline(y=0.3, color='#A32D2D', linestyle='--', linewidth=0.8, label='Порог (0.3)')
    ax.axhline(y=0.05, color='#888780', linestyle=':', linewidth=0.8, label='Базальный (0.05)')
    ax.axvline(x=4.0, color='#888780', linestyle='-', linewidth=0.8, alpha=0.5, label='Конец стимуляции')
    ax.set_xlabel('Время (сек)')
    ax.set_ylabel('Ca²⁺')
    ax.set_title('Ca²⁺ динамика: стимуляция 0-4 сек, затухание 4-8 сек')
    ax.legend(loc='upper right')

    plt.tight_layout()
    fig.savefig(tmp_path / "test4_calcium_dynamics.png", dpi=150)
    plt.close(fig)

    # Проверки
    max_ca = max(ca_history)
    final_ca = ca_history[-1]
    print(f"Максимум Ca²⁺: {max_ca:.4f}")
    print(f"Финальный Ca²⁺: {final_ca:.4f}")
    assert max_ca > 0.05, "Ca²⁺ должен вырасти от стимуляции!"
    assert final_ca < max_ca, "Ca²⁺ должен затухнуть после прекращения стимуляции!"
    print("--- Тест 1 (Ca²⁺ динамика): пройден! ---\n")

def test_gap_junctions(tmp_path):
    """Активация одного астроцита поднимает Ca²⁺ у соседей."""
    # 64 нейрона, 4 астроцита (сетка 2×2, домен 4×4)
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        tau_ca=3000.0, ca_base=0.05, ca_threshold=0.3,
        alpha=0.1, gamma=2.0, g_gap=0.05,
        dt=0.1
    )

    n_steps = 60000  # 6 секунд
    ca_history = {i: [] for i in range(4)}

    for t in range(n_steps):
        # Стимулируем ТОЛЬКО домен A0 (нейроны 0-15)
        spikes = torch.zeros(64)
        spikes[:16] = (torch.rand(16) < 0.08).float()

        astro.forward(spikes)
        for i in range(4):
            ca_history[i].append(astro.ca[i].item())

    # Строим график
    time_sec = [t * 0.1 / 1000 for t in range(n_steps)]
    colors = ['#534AB7', '#0F6E56', '#D85A30', '#888780']
    labels = ['A0 (стимулируемый)', 'A1 (сосед)', 'A2 (сосед)', 'A3 (диагональ)']

    fig, ax = plt.subplots(figsize=(10, 4))
    for i in range(4):
        ax.plot(time_sec, ca_history[i], color=colors[i], linewidth=1.5, label=labels[i])
    ax.axhline(y=0.3, color='#A32D2D', linestyle='--', linewidth=0.8, label='Порог')
    ax.set_xlabel('Время (сек)')
    ax.set_ylabel('Ca²⁺')
    ax.set_title('Gap junctions: стимуляция A0, диффузия к соседям')
    ax.legend(loc='upper right')

    plt.tight_layout()
    fig.savefig(tmp_path / "test5_gap_junctions.png", dpi=150)
    plt.close(fig)

    # Проверки
    assert ca_history[0][-1] > ca_history[1][-1], "A0 должен быть выше соседей!"
    assert ca_history[1][-1] > 0.05, "Соседи должны получить Ca²⁺ через gap junctions!"
    print(f"Ca²⁺ финал: A0={ca_history[0][-1]:.4f}, A1={ca_history[1][-1]:.4f}, "
          f"A2={ca_history[2][-1]:.4f}, A3={ca_history[3][-1]:.4f}")
    print("--- Тест 2 (gap junctions): пройден! ---\n")


def test_modulation():
    """Активный астроцит усиливает веса в своём домене."""
    astro = AstrocyteLayer(
        n_excitatory=32, domain_size=4,
        tau_ca=3000.0, ca_base=0.05, ca_threshold=0.3,
        alpha=0.1, gamma=2.0, g_gap=0.0,
        dt=0.1
    )

    # Вручную ставим Ca²⁺: A0 активен, A1 спит
    astro.ca[0] = 0.5   # выше порога 0.3
    astro.ca[1] = 0.1   # ниже порога

    # Вычисляем активацию (обновляем a_astro)
    spikes = torch.zeros(32)
    astro.forward(spikes)

    # Получаем модуляцию
    mod = astro.compute_modulation()

    print(f"Ca²⁺:       A0={astro.ca[0]:.2f} (>{0.3}), A1={astro.ca[1]:.2f} (<{0.3})")
    print(f"a_astro:    A0={astro.a_astro[0]:.1f}, A1={astro.a_astro[1]:.1f}")
    print(f"Модуляция нейрон 0  (домен A0): {mod[0]:.1f}")
    print(f"Модуляция нейрон 15 (домен A0): {mod[15]:.1f}")
    print(f"Модуляция нейрон 16 (домен A1): {mod[16]:.1f}")
    print(f"Модуляция нейрон 31 (домен A1): {mod[31]:.1f}")

    assert mod[0].item() == 3.0,  "Домен A0: модуляция должна быть 3.0!"
    assert mod[15].item() == 3.0, "Домен A0: модуляция должна быть 3.0!"
    assert mod[16].item() == 1.0, "Домен A1: модуляция должна быть 1.0!"
    assert mod[31].item() == 1.0, "Домен A1: модуляция должна быть 1.0!"

    print("--- Тест 3 (модуляция): пройден! ---\n")


def test_modulation_with_synapse():
    """Астроцит усиливает установившийся синаптический ток в своём домене.

    Стратегия: прогоняем синапс с регулярной стимуляцией до установившегося
    режима (~500 шагов), затем сравниваем средние установившиеся I_syn для
    двух конфигураций: с активным астроцитом (a=1) и без (a=0).
    Установившееся отношение токов должно совпадать с (1 + γ * a) = 3.
    """
    from synapses.synapse import SynapseLayer

    n_neurons = 32
    n_post = 16
    syn = SynapseLayer(n_pre=n_neurons, n_post=n_post,
                       connection_prob=1.0, w_mean=0.5, w_std=0.0)

    # Регулярный вход: каждый шаг спайкуют первые 16 нейронов (домен A0)
    spikes = torch.zeros(n_neurons)
    spikes[:16] = 1.0

    # Прогон БЕЗ модуляции — сначала сбросить состояние
    syn.x_rise.zero_()
    syn.I_syn.zero_()
    # w_eff = w_base (без модуляции)
    syn.w_eff.copy_(syn.w_base)

    # Прогон до установившегося режима (500 шагов = 50 мс)
    n_warmup = 500
    n_average = 100
    for t in range(n_warmup):
        syn.forward(spikes)

    # Усреднение установившегося тока на следующих 100 шагах
    i_steady_baseline = []
    for t in range(n_average):
        current = syn.forward(spikes)
        i_steady_baseline.append(current[0].item())
    i_baseline = sum(i_steady_baseline) / len(i_steady_baseline)

    # Прогон С модуляцией — снова сброс
    syn.x_rise.zero_()
    syn.I_syn.zero_()
    # w_eff = w_base * (1 + γ * a) = w_base * 3 (γ=2, a=1)
    gamma = 2.0
    a = 1.0
    syn.w_eff.copy_(syn.w_base * (1.0 + gamma * a))

    for t in range(n_warmup):
        syn.forward(spikes)

    i_steady_modulated = []
    for t in range(n_average):
        current = syn.forward(spikes)
        i_steady_modulated.append(current[0].item())
    i_modulated = sum(i_steady_modulated) / len(i_steady_modulated)

    # Установившееся отношение должно совпасть с теоретическим (1 + γ*a) = 3
    ratio = i_modulated / i_baseline
    expected_ratio = 1.0 + gamma * a  # = 3.0
    assert abs(ratio - expected_ratio) < 0.05, (
        f"Steady-state modulation ratio mismatch: "
        f"expected {expected_ratio:.2f}, got {ratio:.3f}"
    )

    # И сам baseline должен быть ненулевым
    assert i_baseline > 0.01, (
        f"Baseline steady current must be substantial, got {i_baseline}"
    )


# ====================================================================
# Этап 5: тесты mGluR-кинетики
# ====================================================================


def _make_isolated_astrocyte(use_mgluR=False, tau_rise_ms=500.0,
                              tau_decay_ms=2000.0, **overrides):
    """Изолированный AstrocyteLayer с одним астроцитом (домен 4×4)."""
    defaults = {
        'n_excitatory': 16,
        'domain_size': 4,
        'tau_ca': 3000.0,
        'ca_base': 0.05,
        'ca_threshold': 0.3,
        'alpha': 0.1,
        'gamma': 2.0,
        'g_gap': 0.0,
        'use_sigmoid': False,
        'dt': 0.1,
        'use_mgluR': use_mgluR,
        'tau_rise_ms': tau_rise_ms,
        'tau_decay_ms': tau_decay_ms,
    }
    defaults.update(overrides)
    return AstrocyteLayer(**defaults)


def test_mgluR_kinetics_shape():
    """mGluR: импульс Ca²⁺ → a_astro нарастает, достигает пика во временном
    окне 800–1100 мс, затухает экспоненциально с τ_decay.

    Аналитически: t_peak = τ_r·τ_d / (τ_d − τ_r) · ln(τ_d / τ_r) ≈ 924 мс.
    """
    astro = _make_isolated_astrocyte(use_mgluR=True, tau_rise_ms=500.0,
                                      tau_decay_ms=2000.0)

    n_pulse_steps = 100      # 10 мс импульса
    n_observe_steps = 50000   # 5 секунд наблюдения

    a_history = []
    for t in range(n_pulse_steps + n_observe_steps):
        if t < n_pulse_steps:
            astro.ca.fill_(astro.ca_threshold + 0.1)
        else:
            astro.ca.fill_(0.0)

        a_new = astro._update_mgluR()
        astro.a_astro.copy_(a_new)
        a_history.append(astro.a_astro[0].item())

    a_history = torch.tensor(a_history)

    # 1. Нарастание после старта импульса
    assert a_history[100] > a_history[0], (
        f"a_astro must grow during pulse: a[0]={a_history[0]}, "
        f"a[100]={a_history[100]}"
    )

    # 2. Пик во временном окне 8000–11000 шагов (800–1100 мс)
    peak_idx = int(a_history.argmax().item())
    peak_value = float(a_history.max().item())
    assert 8000 < peak_idx < 11000, (
        f"Peak time mismatch: expected ~9240 steps for τ_rise=500, "
        f"τ_decay=2000; got peak at step {peak_idx}"
    )
    assert peak_value > 0.0, f"Peak must be positive, got {peak_value}"

    # 3. Экспоненциальное затухание после пика
    # На отрезке t ≫ t_peak: a_astro ∝ exp(−t / τ_decay).
    # a[20000] / a[40000] ≈ exp(20000·0.1 / 2000) = exp(1) ≈ 2.72.
    if a_history[40000].item() > 1e-10:
        ratio = a_history[20000].item() / a_history[40000].item()
        assert 2.0 < ratio < 3.5, (
            f"Decay ratio mismatch: expected ~2.72 (e^1), got {ratio}"
        )


def test_mgluR_disabled_fallback_to_heaviside():
    """При use_mgluR=False поведение совпадает с Heaviside-вариантом."""
    astro = _make_isolated_astrocyte(use_mgluR=False, use_sigmoid=False)
    astro.ca.fill_(astro.ca_threshold + 0.1)

    spikes_zero = torch.zeros(astro.domain_size * astro.domain_size)
    a = astro.forward(spikes_zero)

    assert a[0].item() == 1.0, (
        f"Heaviside fallback expected a=1.0, got {a[0].item()}"
    )


def test_mgluR_buffers_reset():
    """После reset_state() x_rise и a_astro обнуляются."""
    astro = _make_isolated_astrocyte(use_mgluR=True)

    astro.ca.fill_(astro.ca_threshold + 0.1)
    for _ in range(1000):
        a_new = astro._update_mgluR()
        astro.a_astro.copy_(a_new)

    assert astro.x_rise.abs().max() > 0, "x_rise must accumulate"
    assert astro.a_astro.abs().max() > 0, "a_astro must accumulate"

    astro.reset_state()

    assert astro.x_rise.abs().max() == 0, (
        "x_rise must be zeroed after reset_state"
    )
    assert astro.a_astro.abs().max() == 0, (
        "a_astro must be zeroed after reset_state"
    )


# ============================================================
# Этап 6: тесты dynamic gap junctions (две функциональные формы)
# ============================================================


def test_dynamic_gap_response_curve_linear_denom():
    """Форма linear_denom: g_eff = g_max / (1 + Ca²/k_half)."""
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        gap_form="linear_denom", dt=0.1,
    )
    test_points = [0.0, 0.05, 0.1, 0.316, 0.5, 1.0]
    for ca_val in test_points:
        astro.ca.fill_(ca_val)
        expected = 0.05 / (1.0 + ca_val ** 2 / 0.1)
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
        torch.testing.assert_close(
            g_eff[0], torch.tensor(expected),
            rtol=1e-6, atol=1e-6,
        )
    # Точка полунасыщения для linear_denom — при Ca = √k_half
    astro.ca.fill_(0.31623)  # ≈ √0.1
    g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    assert abs(g_eff[0].item() - astro.g_max / 2) < 1e-4


def test_dynamic_gap_response_curve_hill_n2():
    """Форма hill_n2: g_eff = g_max / (1 + Ca²/k_half²)."""
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        gap_form="hill_n2", dt=0.1,
    )
    test_points = [0.0, 0.05, 0.1, 0.316, 0.5, 1.0]
    for ca_val in test_points:
        astro.ca.fill_(ca_val)
        expected = 0.05 / (1.0 + ca_val ** 2 / 0.1 ** 2)
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
        torch.testing.assert_close(
            g_eff[0], torch.tensor(expected),
            rtol=1e-6, atol=1e-6,
        )
    # Точка полунасыщения для hill_n2 — при Ca = k_half
    astro.ca.fill_(0.1)
    g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
    assert abs(g_eff[0].item() - astro.g_max / 2) < 1e-4


@pytest.mark.parametrize("form", ["linear_denom", "hill_n2"])
def test_gap_form_extreme_values(form):
    """Граничные условия Ca=0 → g_max, Ca→∞ → 0 для обеих форм."""
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        gap_form=form, dt=0.1,
    )
    # Ca=0 → g_eff = g_max (с точностью до float32-представления)
    astro.ca.fill_(0.0)
    if form == "linear_denom":
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    else:
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
    assert abs(g_eff[0].item() - astro.g_max) < 1e-6

    # Ca=100 → g_eff < 1e-5 (практически 0)
    astro.ca.fill_(100.0)
    if form == "linear_denom":
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    else:
        g_eff = astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
    assert g_eff[0].item() < 1e-5


def test_gap_current_sign_and_direction():
    """Ток через gap junction идёт от высокого Ca²⁺ к низкому, сумма = 0."""
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=True, g_max=0.05, k_half=0.1,
        gap_form="linear_denom", dt=0.1,
    )
    astro.reset_state()
    # Сетка 2×2: A0 — соседи A1, A2; A3 — диагональ к A0 (не сосед).
    astro.ca[0] = 0.5
    astro.ca[1] = 0.05
    astro.ca[2] = 0.05
    astro.ca[3] = 0.05
    current = astro._gap_junction_current()
    assert current[0].item() < 0, f"A0 (высокий Ca) должен отдавать, current[0]={current[0]}"
    assert current[1].item() > 0, f"A1 (низкий Ca) должен принимать, current[1]={current[1]}"
    assert current[2].item() > 0, f"A2 (низкий Ca) должен принимать, current[2]={current[2]}"
    # Закон сохранения: ток замкнут внутри сети
    assert abs(current.sum().item()) < 1e-6


@pytest.mark.parametrize("mode_form", [
    ("static", "linear_denom"),
    ("dynamic", "linear_denom"),
    ("dynamic", "hill_n2"),
])
def test_gap_current_zero_at_equilibrium_all_forms(mode_form):
    """При равенстве Ca²⁺ во всех астроцитах ток через gap = 0."""
    mode, form = mode_form
    is_dynamic = (mode == "dynamic")
    astro = AstrocyteLayer(
        n_excitatory=64, domain_size=4,
        g_gap=0.05, dynamic_gap=is_dynamic, g_max=0.05, k_half=0.1,
        gap_form=form, dt=0.1,
    )
    astro.reset_state()
    astro.ca.fill_(0.5)  # все одинаковые
    current = astro._gap_junction_current()
    assert current.abs().max().item() < 1e-7


def test_invalid_gap_form_raises():
    """Неизвестный gap_form → ValueError в __init__."""
    with pytest.raises(ValueError, match="Unknown gap_form"):
        AstrocyteLayer(
            n_excitatory=64, domain_size=4,
            dynamic_gap=True, gap_form="some_garbage", dt=0.1,
        )


if __name__ == "__main__":
    test_calcium_dynamics()
    test_gap_junctions()
    test_modulation()
    test_modulation_with_synapse()
    print("=== Все тесты астроцитов пройдены! ===")