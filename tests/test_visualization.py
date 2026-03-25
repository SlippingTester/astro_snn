"""Задача 2.4: Визуальные тесты нейронных компонентов."""

import torch
import matplotlib.pyplot as plt
from neurons.lif import LIFNeuronLayer
from synapses.synapse import SynapseLayer


def test_single_neuron_vt():
    """Тест 1: V(t) одиночного нейрона под постоянным током."""
    neuron = LIFNeuronLayer(n_neurons=1, tau_m=20.0, dt=0.1)

    n_steps = 2000  # 200 мс
    current = torch.tensor([18.0])  # постоянный ток

    # Записываем историю
    v_history = []
    spike_times = []

    for t in range(n_steps):
        spike = neuron.forward(current)
        v_history.append(neuron.v.item())
        if spike.item() > 0:
            spike_times.append(t * 0.1)

    # Строим график
    time_ms = [t * 0.1 for t in range(n_steps)]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(time_ms, v_history, color='#0F6E56', linewidth=1.2, label='V(t)')
    ax.axhline(y=-50.0, color='#A32D2D', linestyle='--', linewidth=0.8, label='V_threshold')
    ax.axhline(y=-65.0, color='#888780', linestyle=':', linewidth=0.8, label='V_rest')

    # Отмечаем спайки вертикальными линиями
    for st in spike_times:
        ax.axvline(x=st, color='#A32D2D', linewidth=0.5, alpha=0.5)

    ax.set_xlabel('Время (мс)')
    ax.set_ylabel('V (мВ)')
    ax.set_title(f'LIF нейрон: постоянный ток I={current.item()}, '
                 f'{len(spike_times)} спайков за {n_steps * 0.1:.0f} мс')
    ax.legend(loc='upper right')
    ax.set_xlim(0, n_steps * 0.1)

    plt.tight_layout()
    plt.savefig('../results/test1_single_neuron_vt.png', dpi=150)
    plt.show()
    print(f"Спайков: {len(spike_times)}, первый в {spike_times[0]:.1f} мс")
    print("--- Тест 1 сохранён: results/test1_single_neuron_vt.png ---\n")


def test_population_raster():
    """Тест 2: Raster plot — 50 нейронов с разным входным током."""
    n_neurons = 50
    neuron = LIFNeuronLayer(n_neurons=n_neurons, tau_m=20.0, dt=0.1)

    n_steps = 3000  # 300 мс

    # Каждому нейрону — свой ток (от слабого к сильному)
    currents = torch.linspace(10.0, 25.0, n_neurons)

    # Собираем спайки
    spike_record = []  # список (время, номер_нейрона)

    for t in range(n_steps):
        spikes = neuron.forward(currents)
        spike_indices = torch.where(spikes > 0)[0]
        for idx in spike_indices:
            spike_record.append((t * 0.1, idx.item()))

    # Строим raster plot
    if spike_record:
        times, indices = zip(*spike_record)
    else:
        times, indices = [], []

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(times, indices, s=4, color='#0F6E56', marker='|', linewidths=1.0)
    ax.set_xlabel('Время (мс)')
    ax.set_ylabel('Номер нейрона')
    ax.set_title(f'Raster plot: {n_neurons} нейронов, ток от {currents[0]:.0f} до {currents[-1]:.0f}')
    ax.set_xlim(0, n_steps * 0.1)
    ax.set_ylim(-1, n_neurons)

    plt.tight_layout()
    plt.savefig('../results/test2_raster_plot.png', dpi=150)
    plt.show()
    print(f"Всего спайков: {len(spike_record)}")
    print("--- Тест 2 сохранён: results/test2_raster_plot.png ---\n")


def test_synapse_chain():
    """Тест 3: Синхронный залп пре-нейронов → спайк пост-нейрона."""
    n_pre = 30
    pre = LIFNeuronLayer(n_neurons=n_pre, tau_m=20.0, dt=0.1)
    post = LIFNeuronLayer(n_neurons=1, tau_m=20.0, dt=0.1)
    syn = SynapseLayer(n_pre=n_pre, n_post=1, connection_prob=1.0,
                       w_mean=100.0, w_std=0.0, w_max=100.0)

    n_steps = 2000
    # Одинаковый ток → все спайкуют ОДНОВРЕМЕННО (синхронный залп)
    pre_currents = torch.full((n_pre,), 18.0)

    v_post_hist = []
    pre_spike_counts = []
    post_spike_times = []

    for t in range(n_steps):
        pre_spikes = pre.forward(pre_currents)
        syn_current = syn.forward(pre_spikes)
        post_spike = post.forward(syn_current)

        v_post_hist.append(post.v.item())
        pre_spike_counts.append(pre_spikes.sum().item())

        if post_spike.item() > 0:
            post_spike_times.append(t * 0.1)

    # Строим два графика
    time_ms = [t * 0.1 for t in range(n_steps)]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.bar(time_ms, pre_spike_counts, width=0.15, color='#0F6E56', alpha=0.8)
    ax1.set_ylabel('Пре-спайков')
    ax1.set_title(f'Синхронный залп: {n_pre} пре-нейронов → 1 пост-нейрон '
                  f'({len(post_spike_times)} пост-спайков)')

    ax2.plot(time_ms, v_post_hist, color='#534AB7', linewidth=1)
    ax2.axhline(y=-50, color='#A32D2D', linestyle='--', linewidth=0.8, label='V_threshold')
    ax2.axhline(y=-65, color='#888780', linestyle=':', linewidth=0.8, label='V_rest')
    for st in post_spike_times:
        ax2.axvline(x=st, color='#A32D2D', linewidth=0.5, alpha=0.5)
    ax2.set_ylabel('V пост (мВ)')
    ax2.set_xlabel('Время (мс)')
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig('../results/test3_synapse_chain.png', dpi=150)
    plt.show()
    print(f"Пост-спайков: {len(post_spike_times)}")
    print("--- Тест 3 сохранён: results/test3_synapse_chain.png ---\n")


if __name__ == "__main__":
    test_single_neuron_vt()
    test_population_raster()
    test_synapse_chain()
    print("=== Все визуальные тесты Дня 2 пройдены! ===")
