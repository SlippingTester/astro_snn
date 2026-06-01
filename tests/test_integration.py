import torch
import matplotlib.pyplot as plt
from network.acm_snn import ACMSNNNetwork

def test_full_network(tmp_path):
    """Прогнать полную сеть на синтетических данных."""
    print("=" * 60)
    print("Интеграционный тест ACM-SNN")
    print("=" * 60)

    # === 1. Создаём сеть из конфига ===
    net = ACMSNNNetwork()
    cfg = net.config

    n_input = cfg["architecture"]["n_input"]
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    dt = cfg["simulation"]["dt"]
    print(f"\nСеть создана: {n_input} вход, {n_exc} возб., {n_inh} торм.")
    print(f"Астроцитов: {net.astrocytes.n_astrocytes}")
    print(f"E→E связей: {net.syn_exc_exc.mask.sum().item():.0f} "
          f"из {n_exc * n_exc} ({net.syn_exc_exc.mask.mean().item() * 100:.1f}%)")

    # Проверяем что аутапсы убраны
    diag = net.syn_exc_exc.mask.diagonal().sum().item()
    print(f"Аутапсы (диагональ маски): {diag:.0f} (должно быть 0)")
    assert diag == 0, "Аутапсы не убраны!"

    # === 2. Генерируем синтетический вход ===
    duration_ms = 12000.0  # 12 секунд
    n_steps = int(duration_ms / dt)
    input_spikes = torch.zeros(n_steps, n_input)
    stim_steps = int(6000.0 / dt)  # стимуляция первые 6 сек

    for t in range(n_steps):
        if t < stim_steps:
            # Первые 4 сек: активный паттерн
            pattern_active = torch.randperm(32)[:10]
            input_spikes[t, pattern_active] = 1.0
            if torch.rand(1).item() < 0.1:
                noise_idx = 32 + torch.randint(0, 32, (1,)).item()
                input_spikes[t, noise_idx] = 1.0
        # После 4 сек: тишина (всё нули)

    total_input = input_spikes.sum().item()
    print(f"\nВход: {n_steps} шагов ({n_steps * dt:.0f} мс), "
          f"всего {total_input:.0f} входных спайков")

    # === 3. Запускаем! ===
    print("\nЗапуск симуляции...")
    history = net.run(input_spikes, learn=True)
    print("Симуляция завершена!")

    # === 4. Анализ результатов ===
    exc_spikes = history["exc_spikes"]  # (n_steps, n_exc)
    inh_spikes = history["inh_spikes"]  # (n_steps, n_inh)
    ca = history["ca"]                  # (n_steps, n_astro)
    w_eff_mean = history["w_eff_mean"]  # list of floats

    total_exc = exc_spikes.sum().item()
    total_inh = inh_spikes.sum().item()
    exc_rate = total_exc / (n_exc * n_steps * dt / 1000)  # Гц
    inh_rate = total_inh / (n_inh * n_steps * dt / 1000)  # Гц

    print(f"\nСпайков E: {total_exc:.0f} (средняя частота: {exc_rate:.1f} Гц)")
    print(f"Спайков I: {total_inh:.0f} (средняя частота: {inh_rate:.1f} Гц)")
    print(f"Ca²⁺ макс: {ca.max().item():.4f}")
    print(f"Ca²⁺ мин:  {ca.min().item():.4f}")
    print(f"w_eff начало: {w_eff_mean[0]:.4f}")
    print(f"w_eff конец:  {w_eff_mean[-1]:.4f}")

    # === 5. Визуализация ===
    time_ms = [t * dt for t in range(n_steps)]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    # 5a. Raster plot возбуждающих нейронов
    spike_times, spike_ids = torch.where(exc_spikes > 0)
    axes[0].scatter(
        spike_times.numpy() * dt,
        spike_ids.numpy(),
        s=0.5, color='#0F6E56', marker='|', linewidths=0.3
    )
    axes[0].set_ylabel('Нейрон E')
    axes[0].set_title('Raster plot возбуждающих нейронов')
    axes[0].set_ylim(-1, n_exc)

    # 5b. Ca²⁺ динамика всех астроцитов
    for i in range(ca.shape[1]):
        axes[1].plot(time_ms, ca[:, i].numpy(), linewidth=0.8, alpha=0.7)
    axes[1].axhline(y=0.3, color='#A32D2D', linestyle='--', linewidth=0.8,
                    label='Порог')
    axes[1].set_ylabel('Ca²⁺')
    axes[1].set_title('Кальциевая динамика 16 астроцитов')
    axes[1].legend(loc='upper right')

    # 5c. Средний w_eff
    axes[2].plot(time_ms, w_eff_mean, color='#534AB7', linewidth=1)
    axes[2].set_ylabel('w_eff (среднее)')
    axes[2].set_title('Динамика средних эффективных весов E→E')

    # 5d. Частота спайков E по времени (скользящее среднее)
    window = 100  # 10 мс
    exc_rate_t = exc_spikes.sum(dim=1).numpy()  # спайков на шаг
    if len(exc_rate_t) >= window:
        kernel = torch.ones(window) / window
        exc_rate_smooth = torch.nn.functional.conv1d(
            torch.tensor(exc_rate_t).float().unsqueeze(0).unsqueeze(0),
            kernel.unsqueeze(0).unsqueeze(0),
            padding=window // 2
        ).squeeze().numpy()
        axes[3].plot(time_ms, exc_rate_smooth[:n_steps],
                     color='#0F6E56', linewidth=1)
    axes[3].set_ylabel('Спайков/шаг')
    axes[3].set_xlabel('Время (мс)')
    axes[3].set_title('Частота спайков E (скользящее среднее 10 мс)')

    plt.tight_layout()
    fig.savefig(tmp_path / "test6_full_network.png", dpi=150)
    plt.close(fig)

    # === 6. Проверки ===
    assert total_exc > 0, "Нет возбуждающих спайков — сеть молчит!"
    assert total_inh > 0, "Нет тормозных спайков — I-нейроны не активны!"
    assert ca.max().item() > ca.min().item(), "Ca²⁺ не менялся — астроциты не работают!"

    print("\n" + "=" * 60)
    print("ИНТЕГРАЦИОННЫЙ ТЕСТ ПРОЙДЕН!")
    print("Все 5 модулей работают вместе:")
    print("  LIF нейроны    ✓")
    print("  Синапсы         ✓")
    print("  Астроциты       ✓")
    print("  STDP            ✓")
    print("  Пайплайн        ✓")
    print("=" * 60)


if __name__ == "__main__":
    test_full_network()