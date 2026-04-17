"""Ночное обучение: длительный прогон с переключением паттернов."""

import torch
import yaml
import time
import matplotlib.pyplot as plt
from pathlib import Path
from network.acm_snn import ACMSNNNetwork


def main():
    print("=" * 60)
    print("НОЧНОЕ ОБУЧЕНИЕ: 10 минут симуляции")
    print("=" * 60)

    config_path = Path("../configs/default_config2.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]

    # === Параметры ===
    pattern_duration_ms = 10000.0  # 10 сек на паттерн
    n_cycles = 50                    # 50 циклов по 2 паттерна
    pause_ms = 5000.0               # 5 сек тишина между циклами

    # Общая длительность
    cycle_ms = 2 * pattern_duration_ms + pause_ms  # 25 сек на цикл
    total_ms = n_cycles * cycle_ms                   # 225 сек = 3.75 мин
    n_steps = int(total_ms / dt)

    print(f"Длительность: {total_ms / 1000:.0f} сек ({total_ms / 60000:.1f} мин)")
    print(f"Циклов: {n_cycles} (каждый: A 10с → B 10с → тишина 5с)")
    print(f"Шагов: {n_steps}")

    # === Генерация входа: циклический A → B → тишина ===
    p_pattern = 50.0 * dt / 1000
    p_noise = 10.0 * dt / 1000

    print("Генерация входных спайков...")
    torch.manual_seed(42)
    input_spikes = torch.zeros(n_steps, n_input)

    steps_pattern = int(pattern_duration_ms / dt)
    steps_pause = int(pause_ms / dt)
    steps_cycle = 2 * steps_pattern + steps_pause

    for t in range(n_steps):
        cycle_pos = t % steps_cycle

        if cycle_pos < steps_pattern:
            # Паттерн A
            input_spikes[t, :32] = (torch.rand(32) < p_pattern).float()
            input_spikes[t, 32:] = (torch.rand(32) < p_noise).float()
        elif cycle_pos < 2 * steps_pattern:
            # Паттерн B
            input_spikes[t, 32:] = (torch.rand(32) < p_pattern).float()
            input_spikes[t, :32] = (torch.rand(32) < p_noise).float()
        # else: тишина

    total_input = input_spikes.sum().item()
    print(f"Входных спайков: {total_input:.0f}")

    # === Создаём сеть ===
    torch.manual_seed(42)
    net = ACMSNNNetwork(config)

    # Сохраняем начальные веса
    w_base_initial = net.syn_exc_exc.w_base.detach().clone()

    # === Запуск с промежуточным логированием ===
    print(f"\nЗапуск симуляции...")
    start_time = time.time()

    # Запускаем блоками по 1 цикл, чтобы логировать прогресс
    all_exc_spikes = []
    all_ca = []
    all_w_eff = []
    w_base_snapshots = {"cycle_0": w_base_initial.clone()}

    cursor = 0
    for cycle in range(n_cycles):
        cycle_start = cursor
        cycle_end = min(cursor + steps_cycle, n_steps)
        chunk = input_spikes[cycle_start:cycle_end]

        if cycle == 0:
            net.reset()

        # Прогоняем шаг за шагом (без reset между циклами!)
        for t in range(chunk.shape[0]):
            result = net.step(chunk[t], learn=True)
            all_exc_spikes.append(result["exc_spikes"])
            all_ca.append(result["ca"])
            all_w_eff.append(result["w_eff_mean"])

        cursor = cycle_end

        # Снимок весов после каждого цикла
        w_base_snapshots[f"cycle_{cycle + 1}"] = net.syn_exc_exc.w_base.detach().clone()

        elapsed = time.time() - start_time
        w_now = net.syn_exc_exc.w_base.mean().item()
        ca_now = net.astrocytes.ca.max().item()
        e_count = sum(s.sum().item() for s in all_exc_spikes[cycle_start // 1:])

        print(f"  Цикл {cycle + 1}/{n_cycles} | "
              f"время: {elapsed:.0f}с | "
              f"w_base: {w_now:.6f} | "
              f"Ca²⁺: {ca_now:.4f}")

    total_time = time.time() - start_time
    print(f"\nСимуляция завершена за {total_time:.0f} сек ({total_time / 60:.1f} мин)")

    # === Сохраняем результаты ===
    exc_spikes = torch.stack(all_exc_spikes)
    ca_history = torch.stack(all_ca)

    save_data = {
        "exc_spikes": exc_spikes,
        "ca_history": ca_history,
        "w_eff_mean": all_w_eff,
        "w_base_initial": w_base_initial,
        "w_base_final": net.syn_exc_exc.w_base.detach().clone(),
        "w_base_snapshots": w_base_snapshots,
        "mask": net.syn_exc_exc.mask.clone(),
        "domain_map": net.astrocytes.domain_map.clone(),
        "config": config,
        "total_time_sec": total_time,
    }

    save_path = Path("../results/overnight_model.pt")
    torch.save(save_data, save_path)
    print(f"Модель сохранена: {save_path}")

    # === Графики ===
    time_ms = [t * dt for t in range(len(all_w_eff))]

    fig, axes = plt.subplots(3, 1, figsize=(16, 10))
    fig.suptitle(f'Ночное обучение: {n_cycles} циклов A→B→∅ '
                 f'({total_ms / 1000:.0f} сек)', fontsize=14)

    # w_eff
    axes[0].plot(time_ms, all_w_eff, color='#534AB7', linewidth=0.8)
    axes[0].set_ylabel('w_eff (среднее)')
    axes[0].set_title('Эффективные веса E→E')

    # Ca²⁺ (каждый 100-й шаг для скорости)
    step = 100
    ca_sparse = ca_history[::step]
    time_sparse = [t * dt * step for t in range(ca_sparse.shape[0])]
    for i in range(ca_sparse.shape[1]):
        axes[1].plot(time_sparse, ca_sparse[:, i].numpy(),
                     linewidth=0.5, alpha=0.5, color='#534AB7')
    axes[1].axhline(y=0.3, color='#A32D2D', linestyle='--', linewidth=0.8)
    axes[1].set_ylabel('Ca²⁺')
    axes[1].set_title('Кальциевая динамика')

    # w_base: начало vs конец
    w_init = w_base_initial[net.syn_exc_exc.mask.bool()].numpy()
    w_final = net.syn_exc_exc.w_base.detach()[net.syn_exc_exc.mask.bool()].numpy()
    axes[2].hist(w_init, bins=60, alpha=0.6, color='#888780', label='Начальные')
    axes[2].hist(w_final, bins=60, alpha=0.6, color='#534AB7', label='После обучения')
    axes[2].axvline(x=w_init.mean(), color='#888780', linestyle='--', linewidth=1)
    axes[2].axvline(x=w_final.mean(), color='#534AB7', linestyle='--', linewidth=1)
    axes[2].set_xlabel('w_base')
    axes[2].set_ylabel('Кол-во связей')
    axes[2].set_title(f'Распределение весов: начало ({w_init.mean():.4f}) vs '
                      f'конец ({w_final.mean():.4f})')
    axes[2].legend()

    # Границы циклов
    for ax in axes[:2]:
        for c in range(n_cycles + 1):
            ax.axvline(x=c * cycle_ms, color='gray', linestyle='--',
                       linewidth=0.3, alpha=0.5)

    plt.tight_layout()
    plt.savefig('../results/overnight_training.png', dpi=150)
    plt.show()

    # === Финальная статистика ===
    print("\n" + "=" * 60)
    print("ИТОГИ НОЧНОГО ОБУЧЕНИЯ")
    print("=" * 60)
    print(f"  Длительность:      {total_ms / 1000:.0f} сек ({n_cycles} циклов)")
    print(f"  Время вычислений:  {total_time:.0f} сек ({total_time / 60:.1f} мин)")
    print(f"  w_base начало:     {w_init.mean():.6f} ± {w_init.std():.6f}")
    print(f"  w_base конец:      {w_final.mean():.6f} ± {w_final.std():.6f}")
    print(f"  Δw_base среднее:   {w_final.mean() - w_init.mean():.6f}")
    print(f"  Δw_base std:       {w_final.std() - w_init.std():.6f}")


if __name__ == "__main__":
    main()