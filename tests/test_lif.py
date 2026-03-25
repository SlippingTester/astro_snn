import torch
from neurons.lif import LIFNeuronLayer


def test_ei_difference():
    """Тормозной нейрон должен спайкнуть раньше и чаще."""
    # Создаём по одному нейрону каждого типа
    exc = LIFNeuronLayer(n_neurons=1, tau_m=20.0, t_ref=5.0, dt=0.1)
    inh = LIFNeuronLayer(n_neurons=1, tau_m=10.0, t_ref=2.0, dt=0.1)

    # Одинаковый постоянный ток
    current = torch.tensor([50.0])

    # Прогоняем 1000 шагов (= 100 мс)
    exc_spike_times = []
    inh_spike_times = []

    for t in range(1000):
        t_ms = t * 0.1

        exc_spike = exc.forward(current)
        inh_spike = inh.forward(current)

        if exc_spike.item() > 0:
            exc_spike_times.append(t_ms)
        if inh_spike.item() > 0:
            inh_spike_times.append(t_ms)

    # Проверка 1: тормозной спайкнул раньше
    first_exc = exc_spike_times[0]
    first_inh = inh_spike_times[0]
    print(f"Первый спайк E: {first_exc:.1f} мс")
    print(f"Первый спайк I: {first_inh:.1f} мс")
    assert first_inh < first_exc, "I должен спайкнуть раньше E!"

    # Проверка 2: тормозной спайкует чаще
    print(f"Спайков E за 100 мс: {len(exc_spike_times)}")
    print(f"Спайков I за 100 мс: {len(inh_spike_times)}")
    assert len(inh_spike_times) > len(exc_spike_times), "I должен спайкать чаще E!"

    print("\n--- Тест 2.2 пройден! ---")


if __name__ == "__main__":
    test_ei_difference()
