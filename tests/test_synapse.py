import torch
from neurons.lif import LIFNeuronLayer
from synapses.synapse import SynapseLayer


def test_synapse_forward():
    """AMPA-кинетика: ток нарастает, достигает пика во временном окне,
    согласующемся с τ_rise=1мс и τ_decay=5мс, после пика затухает
    экспоненциально.

    Аналитический пик двойной экспоненты:
        t_peak = τ_rise * τ_decay / (τ_decay - τ_rise) * ln(τ_decay / τ_rise)
              ≈ 1 * 5 / 4 * ln(5) ≈ 2.01 мс ≈ 20 шагов при dt=0.1 мс.
    """
    syn = SynapseLayer(n_pre=2, n_post=3, connection_prob=1.0,
                       w_mean=0.5, w_std=0.0)

    # Один спайк только в момент t=0, дальше — тишина
    spike_at_zero = torch.tensor([1.0, 0.0])
    silence = torch.tensor([0.0, 0.0])

    # Запускаем на 200 шагов (20 мс)
    n_steps = 200
    currents = []
    for t in range(n_steps):
        if t == 0:
            current = syn.forward(spike_at_zero)
        else:
            current = syn.forward(silence)
        currents.append(current[0].item())

    currents = torch.tensor(currents)

    # 1. Ток неотрицателен и нарастает в начале
    assert currents[0] >= 0, f"Initial current must be ≥0, got {currents[0]}"
    assert currents[5] > currents[0], (
        f"Current must grow in rising phase: c[0]={currents[0]}, c[5]={currents[5]}"
    )

    # 2. Есть отчётливый пик. Численно для w=0.5, dt=0.1 мс, τ_rise=1, τ_decay=5
    # пик ≈ 0.0068 (унитарный g_peak ≈ 0.014 умножается на w). Порог 0.005 —
    # консервативно выше уровня шума и ниже численного пика для baseline.
    peak_idx = currents.argmax().item()
    peak_value = currents.max().item()
    assert peak_value > 0.005, f"Peak must be substantial, got {peak_value}"

    # 3. Пик во временном окне 10–35 шагов (1–3.5 мс)
    assert 10 < peak_idx < 35, (
        f"Peak time mismatch: expected ~20 steps for τ_rise=1, τ_decay=5; "
        f"got peak at step {peak_idx}"
    )

    # 4. После пика — экспоненциальное затухание с τ_decay=5 мс
    # На большом отрезке t >> t_peak: current ∝ exp(-t/τ_decay)
    # currents[100] / currents[150] ≈ exp(50*0.1/5) = exp(1) ≈ 2.72
    if currents[150] > 1e-6:
        ratio = currents[100].item() / currents[150].item()
        assert 2.0 < ratio < 3.5, (
            f"Decay ratio mismatch: expected ~2.72 (e^1), got {ratio}"
        )

    # 5. Все три постсинаптических получают одинаковый ток (одна связь, w_std=0)
    final_currents = syn.forward(silence)
    assert torch.allclose(final_currents, final_currents[0].expand_as(final_currents)), (
        "All post-synaptic neurons receive identical current with uniform weights"
    )


def test_synapse_mask():
    """Маска связности: связи с нулевой маской дают ноль тока в любой
    момент, остальные следуют форме двойной экспоненты."""
    syn = SynapseLayer(n_pre=2, n_post=2, connection_prob=1.0,
                       w_mean=1.0, w_std=0.0)

    # Вручную убираем связь [0, 1]
    syn.mask[0, 1] = 0.0

    spike = torch.tensor([1.0, 0.0])
    silence = torch.tensor([0.0, 0.0])

    # Прогоняем 200 шагов
    n_steps = 200
    currents_post0 = []
    currents_post1 = []
    for t in range(n_steps):
        if t == 0:
            current = syn.forward(spike)
        else:
            current = syn.forward(silence)
        currents_post0.append(current[0].item())
        currents_post1.append(current[1].item())

    # Постсинаптический 1 не должен получить тока никогда (маска=0)
    max_current_post1 = max(currents_post1)
    assert max_current_post1 == 0.0, (
        f"Post-synaptic 1 has masked connection, must receive 0 current, "
        f"got max={max_current_post1}"
    )

    # Постсинаптический 0 должен получить ток с формой двойной экспоненты
    max_current_post0 = max(currents_post0)
    assert max_current_post0 > 0.01, (
        f"Post-synaptic 0 must receive substantial current, got max={max_current_post0}"
    )

    # Проверка пика во временном окне (см. test_synapse_forward)
    peak_idx = torch.tensor(currents_post0).argmax().item()
    assert 10 < peak_idx < 35, (
        f"Peak time mismatch: expected ~20 steps, got {peak_idx}"
    )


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