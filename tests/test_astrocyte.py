import torch
import matplotlib.pyplot as plt
from astrocytes.astrocyte import AstrocyteLayer


def test_calcium_dynamics():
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
    plt.savefig('../results/test4_calcium_dynamics.png', dpi=150)
    plt.show()

    # Проверки
    max_ca = max(ca_history)
    final_ca = ca_history[-1]
    print(f"Максимум Ca²⁺: {max_ca:.4f}")
    print(f"Финальный Ca²⁺: {final_ca:.4f}")
    assert max_ca > 0.05, "Ca²⁺ должен вырасти от стимуляции!"
    assert final_ca < max_ca, "Ca²⁺ должен затухнуть после прекращения стимуляции!"
    print("--- Тест 1 (Ca²⁺ динамика): пройден! ---\n")

def test_gap_junctions():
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
    plt.savefig('../results/test5_gap_junctions.png', dpi=150)
    plt.show()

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
    """Тест 4: Астроцит усиливает ток через синапс в своём домене."""
    # TODO(claude-code): ожидание `i_after / i_before == 3.0` неверно для
    # текущей AMPA/GABA-кинетики SynapseLayer — реальное соотношение ≈ 4.88
    # из-за переходного процесса между двумя вызовами forward. Починить в
    # Этапе 1: либо проверять стационарный отклик, либо считать ожидание
    # из закрытой формулы.
    from synapses.synapse import SynapseLayer

    # 32 нейрона, 2 астроцита (домен 4x4=16)
    n_neurons = 32
    astro = AstrocyteLayer(n_excitatory=n_neurons, domain_size=4,
                           gamma=2.0, ca_threshold=0.3, dt=0.1)
    syn = SynapseLayer(n_pre=n_neurons, n_post=n_neurons,
                       connection_prob=1.0, w_mean=0.5, w_std=0.0)

    # Спайки: первые 16 нейронов (домен A0) спайкуют
    spikes = torch.zeros(n_neurons)
    spikes[:16] = 1.0

    # --- ДО модуляции: w_eff = w_base ---
    current_before = syn.forward(spikes)
    # Ток для нейрона 0 (домен A0): сумма весов от 16 спайкнувших
    i_before = current_before[0].item()

    # --- Активируем астроцит A0 ---
    astro.ca[0] = 0.5   # выше порога 0.3
    astro.ca[1] = 0.05  # ниже порога

    # Пересчитываем активацию (обычно это делает forward, но мы вручную поставили Ca)
    astro.a_astro = (astro.ca >= astro.ca_threshold).float()

    modulation = astro.compute_modulation()
    print(f"Модуляция нейрон 0  (домен A0): {modulation[0].item():.1f}")
    print(f"Модуляция нейрон 16 (домен A1): {modulation[16].item():.1f}")

    # --- Обновляем эффективные веса ---
    # Нужна матрица модуляции (n_pre, n_post)
    # Модуляция применяется к пресинаптическим нейронам
    mod_matrix = modulation.unsqueeze(1).expand_as(syn.w_base)
    syn.update_effective_weights(mod_matrix)

    # --- ПОСЛЕ модуляции ---
    current_after = syn.forward(spikes)
    i_after = current_after[0].item()

    print(f"\nТок до модуляции:    {i_before:.2f}")
    print(f"Ток после модуляции: {i_after:.2f}")
    print(f"Усиление:            {i_after / i_before:.1f}x")

    assert i_after > i_before, "Ток должен вырасти после модуляции!"
    assert abs(i_after / i_before - 3.0) < 0.1, \
        f"Ожидалось усиление ~3x, получено {i_after / i_before:.2f}x"

    print("\n--- Тест 4 (модуляция + синапс): пройден! ---\n")


if __name__ == "__main__":
    test_calcium_dynamics()
    test_gap_junctions()
    test_modulation()
    test_modulation_with_synapse()
    print("=== Все тесты астроцитов пройдены! ===")