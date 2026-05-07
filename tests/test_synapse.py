import torch
from neurons.lif import LIFNeuronLayer
from synapses.synapse import SynapseLayer


def test_synapse_forward():
    """Спайк пресинаптического нейрона создаёт ток у постсинаптического."""
    # TODO(claude-code): outdated expectation for instantaneous synapse,
    # SynapseLayer теперь использует двойную экспоненту AMPA/GABA, поэтому
    # один шаг forward даёт I_syn = (dt/tau_rise)*(dt/tau_decay)*w = 0.001,
    # а не 0.5. Починить ожидания в Этапе 1.
    # 2 пресинаптических → 3 постсинаптических, все связаны
    syn = SynapseLayer(n_pre=2, n_post=3, connection_prob=1.0,
                       w_mean=0.5, w_std=0.0)  # w_std=0 → все веса ровно 0.5

    # Первый нейрон спайкнул, второй нет
    spikes = torch.tensor([1.0, 0.0])
    current = syn.forward(spikes)

    print(f"Спайки: {spikes.tolist()}")
    print(f"Токи:   {current.tolist()}")

    # Каждый постсинаптический должен получить 0.5 (от первого нейрона)
    assert torch.allclose(current, torch.tensor([0.5, 0.5, 0.5])), \
        f"Ожидалось [0.5, 0.5, 0.5], получено {current.tolist()}"

    print("--- Тест forward: пройден! ---\n")


def test_synapse_mask():
    """Маска обнуляет отсутствующие связи."""
    # TODO(claude-code): outdated expectation for instantaneous synapse —
    # см. test_synapse_forward, та же причина (AMPA/GABA-кинетика).
    # Починить в Этапе 1.
    syn = SynapseLayer(n_pre=2, n_post=2, connection_prob=1.0,
                       w_mean=1.0, w_std=0.0)

    # Вручную убираем связь [0, 1]
    syn.mask[0, 1] = 0.0

    spikes = torch.tensor([1.0, 0.0])
    current = syn.forward(spikes)

    print(f"Маска:\n{syn.mask}")
    print(f"Токи: {current.tolist()}")

    # Нейрон 0 получает ток (связь [0,0] есть), нейрон 1 — нет (связь [0,1] убрана)
    assert current[0].item() == 1.0, "Нейрон 0 должен получить ток"
    assert current[1].item() == 0.0, "Нейрон 1 не должен получить ток (маска=0)"

    print("--- Тест mask: пройден! ---\n")


def test_synapse_with_lif():
    """Синапс + нейрон: спайк вызывает рост V у постсинаптического."""
    syn = SynapseLayer(n_pre=1, n_post=1, connection_prob=1.0,
                       w_mean=50.0, w_std=0.0)  # сильная связь
    post = LIFNeuronLayer(n_neurons=1, dt=0.1)

    # Подаём один спайк через синапс
    spike = torch.tensor([1.0])
    current = syn.forward(spike)

    v_before = post.v.item()
    post.forward(current)
    v_after = post.v.item()

    print(f"V до:    {v_before:.10f} мВ")
    print(f"Ток:     {current.item():.2f}")
    print(f"V после: {v_after:.10f} мВ")

    assert v_after > v_before, "V должен вырасти после получения тока!"

    print("--- Тест synapse + LIF: пройден! ---\n")


if __name__ == "__main__":
    test_synapse_forward()
    test_synapse_mask()
    test_synapse_with_lif()
    print("=== Все тесты задачи 2.3 пройдены! ===")