"""Sanity-check для CL-конфига 28×28 (PATCH-CL-00).

Прогоняет 10 случайных MNIST-образцов через ACM-SNN с конфигом
configs/cl_mnist_28.yaml. Без STDP, без readout. Цель — установить
работоспособность 3136-нейронной сети и оценить wall-time.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_sanity --device cpu
    .venv\\Scripts\\python.exe -m experiments.cl_sanity --device cuda

Выводит:
    - Wall-time на 10 samples × 50 ms.
    - Per-sample mean wall-time.
    - VRAM peak (только cuda).
    - Активности: exc/inh rates (Hz), Ca²⁺ mean, w_eff range.
    - Sanity: NaN/Inf checks, mask consistency.

Отклонения от PATCH-CL-00 §1.4:
    - LIFNeuronLayer не имеет атрибута `.spikes`; вместо
      `model.exc_neurons.spikes` используется `model.exc_spikes_prev`,
      буфер, в который step() копирует свежие спайки (acm_snn.py:456).
      Bit-exact те же значения, без отдельной аллокации.
    - Аккумуляция спайков идёт в тензор на устройстве, .item() — один
      раз на sample, иначе 200 step × 2 = 400 GPU↔CPU sync на sample
      артефактно раздуют GPU wall-time.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

# --- Ensure repo root on sys.path ---
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder


def load_mnist_samples(n_samples: int = 10, seed: int = 42) -> torch.Tensor:
    """Загрузить n случайных MNIST-образцов через torchvision.

    Возвращает (n_samples, 28, 28) float32 [0, 1].
    Скачивает MNIST в data/mnist_raw/ если не загружен.
    """
    try:
        from torchvision import datasets, transforms
    except ImportError:
        print("[ERROR] torchvision не установлен. "
              "Установи: pip install torchvision --index-url "
              "https://download.pytorch.org/whl/cu128")
        sys.exit(1)

    transform = transforms.Compose([transforms.ToTensor()])  # -> [0,1] float
    mnist_dir = REPO_ROOT / "data" / "mnist_raw"
    mnist_dir.mkdir(parents=True, exist_ok=True)
    dataset = datasets.MNIST(
        root=str(mnist_dir), train=True, download=True, transform=transform
    )

    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=rng)[:n_samples].tolist()

    images = []
    for idx in indices:
        img, _ = dataset[idx]
        images.append(img.squeeze(0))  # remove channel dim -> (28, 28)
    return torch.stack(images)  # (n_samples, 28, 28)


def main():
    parser = argparse.ArgumentParser(description="CL sanity-check (28x28)")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Target compute device",
    )
    parser.add_argument(
        "--config",
        default="configs/cl_mnist_28.yaml",
        help="Path to YAML config",
    )
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--t-per-sample", type=float, default=50.0,
                        help="Длительность одного sample (мс)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # --- Загрузка конфига ---
    config_path = REPO_ROOT / args.config
    if not config_path.exists():
        print(f"[ERROR] Config not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = args.device
    cfg["monitoring"]["enabled"] = False  # sanity = no monitoring

    print(f"[INFO] Device:    {args.device}")
    print(f"[INFO] Config:    {args.config}")
    print(f"[INFO] n_input:   {cfg['architecture']['n_input']}")
    print(f"[INFO] n_exc:     {cfg['architecture']['n_excitatory']}")
    print(f"[INFO] n_inh:     {cfg['architecture']['n_inhibitory']}")
    print(f"[INFO] domain:    {cfg['architecture']['astrocyte_domain_size']}")
    print(f"[INFO] override_cp: {cfg.get('_override_input_conn_prob', 'N/A')}")
    print(f"[INFO] override_w:  {cfg.get('_override_input_w_mean', 'N/A')}")

    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("[ERROR] cuda requested but torch.cuda.is_available() = False")
            sys.exit(1)
        torch.cuda.reset_peak_memory_stats()

    # --- Постройка модели ---
    print("\n[INFO] Building network...")
    torch.manual_seed(args.seed)
    t_build_0 = time.perf_counter()
    model = ACMSNNNetwork(cfg).to(args.device)
    model.eval()
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_build = time.perf_counter() - t_build_0
    print(f"[INFO] Build time: {t_build:.3f} s")

    # --- Sanity на тензорах модели ---
    print("\n=== Pre-run sanity ===")
    n_input = cfg["architecture"]["n_input"]
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    assert model.syn_input_exc.mask.shape == (n_input, n_exc), \
        f"syn_input_exc mask shape {model.syn_input_exc.mask.shape} != ({n_input}, {n_exc})"
    assert model.syn_input_inh.mask.shape == (n_input, n_inh), \
        f"syn_input_inh mask shape {model.syn_input_inh.mask.shape} != ({n_input}, {n_inh})"

    actual_cp_exc = (model.syn_input_exc.mask.sum() / model.syn_input_exc.mask.numel()).item()
    actual_cp_inh = (model.syn_input_inh.mask.sum() / model.syn_input_inh.mask.numel()).item()
    w_input_exc = model.syn_input_exc.w_base[model.syn_input_exc.mask > 0]
    w_input_inh = model.syn_input_inh.w_base[model.syn_input_inh.mask > 0]
    print(f"  actual conn_prob (E): {actual_cp_exc:.4f} (target 0.25)")
    print(f"  actual conn_prob (I): {actual_cp_inh:.4f} (target 0.25)")
    print(f"  w_input_exc mean: {w_input_exc.mean().item():.4f} (target 2.8)")
    print(f"  w_input_inh mean: {w_input_inh.mean().item():.4f} (target 2.8)")
    print(f"  n_astrocytes: {model.astrocytes.n_astrocytes}")
    assert model.astrocytes.n_astrocytes == n_exc // (cfg['architecture']['astrocyte_domain_size'] ** 2), \
        f"n_astrocytes mismatch"

    # --- VRAM перед прогоном ---
    if args.device == "cuda":
        mem_after_build = torch.cuda.memory_allocated() / 1024**2
        print(f"  VRAM allocated after build: {mem_after_build:.1f} MiB")

    # --- Загрузка MNIST ---
    print("\n[INFO] Loading MNIST samples...")
    images = load_mnist_samples(args.n_samples, seed=args.seed)
    print(f"  Loaded: {tuple(images.shape)}, dtype={images.dtype}")
    print(f"  Range: [{images.min().item():.3f}, {images.max().item():.3f}]")
    print(f"  Mean intensity: {images.mean().item():.3f} "
          f"(MNIST natural density ~0.13)")

    # --- Encoder ---
    encoder = PoissonEncoder(
        rate_min=10.0, rate_max=150.0,
        dt=cfg["simulation"]["dt"],
    )

    # --- Прогон 10 sample ---
    print(f"\n=== Running {args.n_samples} samples x {args.t_per_sample} ms ===")
    model.reset()
    rng_input = torch.Generator(device="cpu").manual_seed(args.seed + 1)

    wall_per_sample = []
    total_spikes_exc = 0.0
    total_spikes_inh = 0.0

    for i in range(args.n_samples):
        # Encode на CPU (генерация Poisson), потом move to device
        spikes_in = encoder.encode(images[i], T_ms=args.t_per_sample, generator=rng_input)
        spikes_in = spikes_in.to(args.device)
        n_steps = spikes_in.shape[0]

        # Per-sample accumulators на target device: один .item() в конце
        # sample, чтобы не дёргать GPU↔CPU sync 400 раз/sample.
        spikes_exc_acc = torch.zeros((), device=args.device)
        spikes_inh_acc = torch.zeros((), device=args.device)

        if args.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            for t in range(n_steps):
                model.step(spikes_in[t], learn=False)
                # exc_spikes_prev / inh_spikes_prev — буферы, в которые
                # step() копирует свежие спайки (acm_snn.py:456-457).
                # Bit-exact те же значения, что step() вернул.
                spikes_exc_acc += model.exc_spikes_prev.sum()
                spikes_inh_acc += model.inh_spikes_prev.sum()

        if args.device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        wall_per_sample.append(t1 - t0)
        total_spikes_exc += spikes_exc_acc.item()
        total_spikes_inh += spikes_inh_acc.item()
        print(f"  sample {i+1}/{args.n_samples}: {t1-t0:.3f} s")

    # --- Финальные активности ---
    print("\n=== Post-run state ===")
    final_v_exc = model.exc_neurons.v.mean().item()
    final_v_inh = model.inh_neurons.v.mean().item()
    final_ca = model.astrocytes.ca.mean().item()
    final_ca_max = model.astrocytes.ca.max().item()
    final_a_astro = model.astrocytes.a_astro.mean().item()
    w_eff_min = model.syn_exc_exc.w_eff.min().item()
    w_eff_max = model.syn_exc_exc.w_eff.max().item()

    print(f"  exc v mean:       {final_v_exc:.3f} mV")
    print(f"  inh v mean:       {final_v_inh:.3f} mV")
    print(f"  ca mean:          {final_ca:.4f}")
    print(f"  ca max:           {final_ca_max:.4f}")
    print(f"  a_astro mean:     {final_a_astro:.4f}")
    print(f"  w_eff (E->E) min: {w_eff_min:.4f}")
    print(f"  w_eff (E->E) max: {w_eff_max:.4f}")

    # Rate (Hz) расчёт
    total_steps = args.n_samples * int(round(args.t_per_sample / cfg["simulation"]["dt"]))
    total_time_ms = args.n_samples * args.t_per_sample
    rate_exc = total_spikes_exc / (n_exc * total_time_ms / 1000.0)
    rate_inh = total_spikes_inh / (n_inh * total_time_ms / 1000.0)
    print(f"  exc rate (Hz):    {rate_exc:.2f}")
    print(f"  inh rate (Hz):    {rate_inh:.2f}")

    # --- NaN/Inf check ---
    for name, t in model.state_dict().items():
        if torch.isnan(t).any():
            print(f"  [WARN] NaN in {name}")
        if torch.isinf(t).any():
            print(f"  [WARN] Inf in {name}")

    # --- Wall-time summary ---
    print("\n=== Wall-time summary ===")
    total_wall = sum(wall_per_sample)
    mean_wall = total_wall / args.n_samples
    print(f"  Total: {total_wall:.3f} s for {args.n_samples} samples")
    print(f"  Mean per sample: {mean_wall:.3f} s ({mean_wall*1000:.0f} ms)")
    print(f"  Per step: {mean_wall * 1000 / int(round(args.t_per_sample / cfg['simulation']['dt'])):.3f} ms")

    # Extrapolation
    print("\n=== Extrapolation to full Split-MNIST ===")
    samples_per_task = 6000   # 5000 train + 1000 test
    n_tasks = 5
    total_samples = samples_per_task * n_tasks
    # Real experiment runs at 20 ms per sample, not 50 ms (sanity uses 50ms)
    real_t_per_sample = 20.0
    scale = real_t_per_sample / args.t_per_sample  # 20/50 = 0.4
    est_full = total_samples * mean_wall * scale
    print(f"  Estimated full run (5 tasks x {samples_per_task} samples x 20 ms): "
          f"{est_full:.0f} s = {est_full/3600:.2f} h")
    print(f"  For ACM + baseline (2 configs): {2*est_full/3600:.2f} h")

    # --- VRAM peak ---
    if args.device == "cuda":
        mem_peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"\n  VRAM peak: {mem_peak:.1f} MiB ({mem_peak/1024:.2f} GiB)")

    print("\n=== Sanity check complete ===")


if __name__ == "__main__":
    main()
