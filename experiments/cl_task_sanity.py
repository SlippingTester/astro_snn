"""CL sanity для 1 task (digits 0,1) на кандидате #10 с STDP включённым.

Сценарий:
    1. Загрузить cl_mnist_28_sweet.yaml.
    2. Построить ACMSNNNetwork, .to(cuda).
    3. Warm-up phase: 50 samples из task 0 × 20мс = 1000мс, learn=False.
    4. Train phase: 1000 samples × 100мс, learn=True, spike-counts записываются.
    5. Test phase: 200 samples × 100мс, learn=False, spike-counts записываются.
    6. Fit LinearReadout на train spike-counts → predict на test → accuracy.
    7. Печать sanity-метрик: physiology, K, w_eff distribution, accuracy.

Snapshot Ca/a_astro/w_eff каждые 100 samples — для эволюции в графиках ВКР.

Запуск:
    .venv\\Scripts\\python.exe -m experiments.cl_task_sanity --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder
from data.mnist_split import SplitMNIST
from learning.readout import LinearReadout


# --- Параметры sanity ---
TASK_ID = 0                    # digits 0, 1
N_TRAIN = 1000
N_TEST = 200
N_WARMUP_SAMPLES = 50
T_WARMUP_PER_SAMPLE_MS = 20.0
T_ACTIVE_MS = 100.0
SEED = 42
SNAPSHOT_EVERY_N_SAMPLES = 100  # для эволюции

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"


def plot_wb_dist(wb: np.ndarray, stage: str, plots_dir: Path) -> None:
    nonzero = wb[wb > 1e-6]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(nonzero, bins=60, color="steelblue", alpha=0.8, edgecolor="none")
    ax.axvline(nonzero.mean(), color="red", lw=1.5,
               label=f"mean={nonzero.mean():.4f}")
    ax.axvline(np.median(nonzero), color="orange", lw=1.5, linestyle="--",
               label=f"median={np.median(nonzero):.4f}")
    ax.set_xlabel("w_base")
    ax.set_ylabel("count")
    ax.set_title(f"w_base distribution — {stage}  "
                 f"(n_nonzero={len(nonzero)}, std={nonzero.std():.5f})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(plots_dir / f"wb_dist_{stage}.png", dpi=80)
    plt.close(fig)


def encode_and_run(
    model,
    encoder,
    image: torch.Tensor,
    T_ms: float,
    device: str,
    learn: bool,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Прогнать один MNIST-образец через сеть.

    Returns
    -------
    spike_counts_exc : (n_exc,) tensor
        Сумма exc спайков за T_ms (на CPU).
    spike_counts_inh : (n_inh,) tensor
        Сумма inh спайков за T_ms (на CPU).
    """
    spikes_in = encoder.encode(image, T_ms=T_ms, generator=rng).to(device)
    n_steps = spikes_in.shape[0]

    counts_exc = torch.zeros_like(model.exc_neurons.v)
    counts_inh = torch.zeros_like(model.inh_neurons.v)

    with torch.no_grad():
        for t in range(n_steps):
            model.step(spikes_in[t], learn=learn)
            counts_exc += model.exc_spikes_prev
            counts_inh += model.inh_spikes_prev

    return counts_exc.detach().cpu(), counts_inh.detach().cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="configs/cl_mnist_28_sweet.yaml")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Override astrocytes.gamma (e.g. 0.0 for SNN baseline)")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Override astrocytes.alpha (Ca2+ gain per spike)")
    parser.add_argument("--domain-layout", default=None, choices=["linear", "block2d"],
                        help="Override _domain_layout (linear or block2d)")
    parser.add_argument("--topographic", action="store_true",
                        help="Topographic input: each pixel -> spatially aligned neuron block")
    parser.add_argument("--direct-poisson", action="store_true",
                        help="Direct current injection (topographic, no syn layer)")
    parser.add_argument("--dp-amp", type=float, default=8.0,
                        help="ΔV amplitude per spike for direct_poisson mode (default 8.0)")
    parser.add_argument("--out-name", default="cl_task_sanity.json",
                        help="Output JSON filename inside results/etap_cl/")
    parser.add_argument("--n-train", type=int, default=N_TRAIN,
                        help="Training samples (default 1000; set smaller for quick probe)")
    parser.add_argument("--n-test", type=int, default=N_TEST,
                        help="Test samples (default 200)")
    parser.add_argument("--w-exc-exc", type=float, default=None,
                        help="Override E->E weight mean (e.g. 0.5; default from config)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override STDP learning rate (e.g. 0.1)")
    parser.add_argument("--plot-wb", action="store_true",
                        help="Save w_base distribution histograms at each snapshot")
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    if not cfg_path.exists():
        print(f"[ERROR] Config not found: {cfg_path}")
        sys.exit(1)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = args.device

    # CLI overrides
    if args.gamma is not None:
        cfg["astrocytes"]["gamma"] = args.gamma
    if args.alpha is not None:
        cfg["astrocytes"]["alpha"] = args.alpha
    if args.domain_layout is not None:
        cfg["_domain_layout"] = args.domain_layout
    if args.topographic:
        cfg["_override_input_topographic"] = True
        # Топографический вход несовместим с random sparse mask
        cfg.pop("_override_input_conn_prob", None)
    if args.w_exc_exc is not None:
        cfg["_override_w_exc_exc"] = args.w_exc_exc
    if args.lr is not None:
        cfg["stdp"]["learning_rate"] = args.lr
    if args.direct_poisson:
        cfg["_input_mode"] = "direct_poisson"
        cfg["_direct_poisson_amp"] = args.dp_amp
        # direct_poisson не использует input-синапсы — убираем override-ключи
        cfg.pop("_override_input_conn_prob", None)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] cuda requested but not available")
        sys.exit(1)

    gamma_eff  = cfg["astrocytes"]["gamma"]
    alpha_eff  = cfg["astrocytes"]["alpha"]
    layout_eff = cfg.get("_domain_layout", "linear")

    # --- Печать config параметров ---
    print(f"[INFO] === PATCH-CL-02 sanity ===")
    print(f"[INFO] Device:           {args.device}")
    print(f"[INFO] Task ID:          {TASK_ID} (digits {[0,1]})")
    print(f"[INFO] gamma:            {gamma_eff}  ({'ACM-SNN' if gamma_eff > 0 else 'SNN baseline'})")
    print(f"[INFO] alpha:            {alpha_eff}")
    print(f"[INFO] domain_layout:    {layout_eff}")
    if args.direct_poisson:
        input_mode_str = f"direct_poisson (amp={args.dp_amp})"
    elif args.topographic:
        input_mode_str = "topographic (1:scale^2)"
    else:
        input_mode_str = "random sparse (cp=0.1)"
    print(f"[INFO] input_mode:       {input_mode_str}")
    print(f"[INFO] w_exc_exc mean:   {cfg.get('_override_w_exc_exc', '(config default 0.1)')}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plots_dir = RESULTS_DIR / args.out_name.replace(".json", "_plots")
    if args.plot_wb:
        plots_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] plots_dir:        {plots_dir}")
    print(f"[INFO] n_train:          {args.n_train}")
    print(f"[INFO] n_test:           {args.n_test}")
    print(f"[INFO] warm-up:          {N_WARMUP_SAMPLES} x {T_WARMUP_PER_SAMPLE_MS} ms")
    print(f"[INFO] T_active:         {T_ACTIVE_MS} ms per sample")
    print(f"[INFO] STDP learning_rate: {cfg['stdp']['learning_rate']}")
    print(f"[INFO] out_name:         {args.out_name}")
    print()

    # --- Построение сети ---
    print("[INFO] Building network...")
    torch.manual_seed(SEED)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_build_0 = time.perf_counter()
    model = ACMSNNNetwork(cfg).to(args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_build = time.perf_counter() - t_build_0
    print(f"[INFO] Build time: {t_build:.2f} s")

    # --- Sanity на overrides ---
    w_in = model.syn_input_exc.w_base[model.syn_input_exc.mask > 0].mean().item()
    w_ie = model.syn_inh_exc.w_base.mean().item()
    w_ee = model.syn_exc_exc.w_base.mean().item()
    cp_in = (model.syn_input_exc.mask.sum() / model.syn_input_exc.mask.numel()).item()
    print(f"[INFO] Verified overrides:")
    print(f"  w_input mean: {w_in:.3f}  (target 2.0)")
    print(f"  w_inh_exc mean: {w_ie:.3f}  (target 0.25)")
    print(f"  w_exc_exc mean: {w_ee:.3f}  (target 0.10)")
    print(f"  input cp: {cp_in:.3f}  (target 0.10)")
    print()

    # --- Load MNIST ---
    print("[INFO] Loading Split-MNIST...")
    splits = SplitMNIST(
        n_train_per_task=args.n_train, n_test_per_task=args.n_test, seed=SEED
    )
    warmup_imgs = splits.get_warmup(TASK_ID, N_WARMUP_SAMPLES)
    train_imgs, train_labels = splits.get_train(TASK_ID)
    test_imgs, test_labels = splits.get_test(TASK_ID)
    print(f"  Warmup imgs:  {warmup_imgs.shape}")
    print(f"  Train imgs:   {train_imgs.shape}, labels in {sorted(set(train_labels.tolist()))}")
    print(f"  Test imgs:    {test_imgs.shape}, labels in {sorted(set(test_labels.tolist()))}")
    print()

    # --- Encoder ---
    encoder = PoissonEncoder(
        rate_min=10.0, rate_max=115.0, dt=cfg["simulation"]["dt"]
    )

    # --- Reset state ОДИН раз в начале ---
    model.reset()
    rng_input = torch.Generator(device="cpu").manual_seed(SEED + 1)

    # --- Telemetry containers ---
    snapshots = []  # list of dicts с эволюцией

    def snapshot(stage: str, sample_idx: int):
        ca = model.astrocytes.ca.detach().cpu()
        a  = model.astrocytes.a_astro.detach().cpu()
        we = model.syn_exc_exc.w_eff.detach().cpu()
        wb = model.syn_exc_exc.w_base.detach().cpu()
        snapshots.append({
            "stage": stage,
            "sample_idx": sample_idx,
            "ca_mean": ca.mean().item(),
            "ca_max": ca.max().item(),
            "ca_min": ca.min().item(),
            "a_astro_mean": a.mean().item(),
            "a_astro_max": a.max().item(),
            "n_active_domains": int((ca >= cfg["astrocytes"]["ca_threshold"]).sum().item()),
            "w_eff_mean": we.mean().item(),
            "w_eff_std": we.std().item(),
            "w_eff_min": we.min().item(),
            "w_eff_max": we.max().item(),
            "w_base_mean": wb.mean().item(),
            "w_base_std": wb.std().item(),
            "w_base_min": wb.min().item(),
            "w_base_max": wb.max().item(),
        })

    # === WARM-UP ===
    print("=== Phase 1: WARM-UP (50 samples x 20ms, learn=False) ===")
    t_wu_start = time.perf_counter()
    model.eval()
    for i in range(N_WARMUP_SAMPLES):
        _ = encode_and_run(
            model, encoder, warmup_imgs[i], T_WARMUP_PER_SAMPLE_MS,
            args.device, learn=False, rng=rng_input
        )
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_wu = time.perf_counter() - t_wu_start
    snapshot("after_warmup", -1)
    s = snapshots[-1]
    print(f"  Wall: {t_wu:.2f} s")
    print(f"  ca_mean={s['ca_mean']:.3f}, a_astro_max={s['a_astro_max']:.3f}, "
          f"n_active_dom={s['n_active_domains']}/196")
    if args.plot_wb:
        plot_wb_dist(model.syn_exc_exc.w_base.detach().cpu().numpy().ravel(),
                     "0000_warmup", plots_dir)
    print()

    # === TRAIN ===
    print(f"=== Phase 2: TRAIN ({args.n_train} samples x {T_ACTIVE_MS}ms, learn=True) ===")
    train_counts = []
    total_inh_train_spikes = 0.0
    t_train_start = time.perf_counter()
    for i in range(args.n_train):
        ce, ci = encode_and_run(
            model, encoder, train_imgs[i], T_ACTIVE_MS,
            args.device, learn=True, rng=rng_input
        )
        train_counts.append(ce.numpy())
        total_inh_train_spikes += ci.sum().item()
        # Адаптивный schedule: каждые 10 для первых 100, каждые 100 после
        do_snap = ((i < 100 and (i + 1) % 10 == 0) or
                   (i >= 100 and (i + 1) % 100 == 0))
        if do_snap:
            snapshot(f"train_{i+1}", i)
            s = snapshots[-1]
            elapsed = time.perf_counter() - t_train_start
            eta = elapsed * (args.n_train - i - 1) / (i + 1)
            print(f"  [{i+1:4d}/{args.n_train}] elapsed {elapsed/60:.1f}m ETA {eta/60:.1f}m | "
                  f"ca={s['ca_mean']:.3f}, a_max={s['a_astro_max']:.3f}, "
                  f"K_dom={s['n_active_domains']}/196, "
                  f"wb_std={s['w_base_std']:.5f}, wb_max={s['w_base_max']:.4f}, "
                  f"we_std={s['w_eff_std']:.3f}")
            if args.plot_wb:
                plot_wb_dist(model.syn_exc_exc.w_base.detach().cpu().numpy().ravel(),
                             f"{i+1:04d}_train", plots_dir)
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_train = time.perf_counter() - t_train_start
    print(f"  Wall: {t_train/60:.2f} min")
    print()

    # === TEST ===
    print(f"=== Phase 3: TEST ({args.n_test} samples x {T_ACTIVE_MS}ms, learn=False) ===")
    test_counts = []
    total_inh_test_spikes = 0.0
    t_test_start = time.perf_counter()
    model.eval()
    for i in range(args.n_test):
        ce, ci = encode_and_run(
            model, encoder, test_imgs[i], T_ACTIVE_MS,
            args.device, learn=False, rng=rng_input
        )
        test_counts.append(ce.numpy())
        total_inh_test_spikes += ci.sum().item()
    if args.device == "cuda":
        torch.cuda.synchronize()
    t_test = time.perf_counter() - t_test_start
    snapshot("after_test", args.n_train + args.n_test - 1)
    if args.plot_wb:
        plot_wb_dist(model.syn_exc_exc.w_base.detach().cpu().numpy().ravel(),
                     f"{args.n_train + args.n_test:04d}_after_test", plots_dir)
    print(f"  Wall: {t_test/60:.2f} min")
    print()

    # === READOUT ===
    print("=== Phase 4: READOUT (logistic regression) ===")
    X_train = np.array(train_counts)
    X_test = np.array(test_counts)
    y_train = train_labels.numpy()
    y_test = test_labels.numpy()

    print(f"  X_train shape: {X_train.shape}, range: [{X_train.min():.1f}, {X_train.max():.1f}]")
    print(f"  X_test shape:  {X_test.shape}")
    print(f"  Mean train counts: {X_train.mean():.2f} spikes/neuron per sample")

    train_var = X_train.var(axis=0).mean()
    print(f"  Mean per-neuron variance: {train_var:.3f}")

    t_readout_start = time.perf_counter()
    readout = LinearReadout(C=1.0, max_iter=1000)
    readout.fit(X_train, y_train)
    accuracy_train = readout.score(X_train, y_train)
    accuracy_test = readout.score(X_test, y_test)
    t_readout = time.perf_counter() - t_readout_start
    cm = readout.confusion_matrix(X_test, y_test)

    print(f"  Wall (readout): {t_readout:.2f} s")
    print(f"  Train accuracy: {accuracy_train:.4f}")
    print(f"  Test accuracy:  {accuracy_test:.4f}")
    print(f"  Confusion matrix:")
    print(f"    {cm}")
    print()

    # --- Final sanity ---
    print("=== Final sanity checks ===")
    has_nan = False
    for name, t in model.state_dict().items():
        if torch.isnan(t).any() or torch.isinf(t).any():
            has_nan = True
            print(f"  [WARN] NaN/Inf in {name}")
    print(f"  NaN/Inf check: {'FAIL' if has_nan else 'PASS'}")

    final_exc_v = model.exc_neurons.v.mean().item()
    final_inh_v = model.inh_neurons.v.mean().item()
    final_we_max  = model.syn_exc_exc.w_eff.max().item()
    final_we_min  = model.syn_exc_exc.w_eff.min().item()
    final_wb      = model.syn_exc_exc.w_base.detach().cpu()
    final_wb_mean = final_wb.mean().item()
    final_wb_std  = final_wb.std().item()
    final_wb_max  = final_wb.max().item()
    print(f"  Final exc_v mean: {final_exc_v:.2f} mV")
    print(f"  Final inh_v mean: {final_inh_v:.2f} mV")
    print(f"  Final w_eff (E->E) range: [{final_we_min:.4f}, {final_we_max:.4f}]")
    print(f"  Final w_base (E->E): mean={final_wb_mean:.4f}  std={final_wb_std:.4f}  max={final_wb_max:.4f}")

    total_train_spikes = sum(c.sum() for c in train_counts)
    total_test_spikes = sum(c.sum() for c in test_counts)
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    train_rate = total_train_spikes / (n_exc * args.n_train * T_ACTIVE_MS / 1000.0)
    test_rate  = total_test_spikes  / (n_exc * args.n_test  * T_ACTIVE_MS / 1000.0)
    inh_train_rate = total_inh_train_spikes / (n_inh * args.n_train * T_ACTIVE_MS / 1000.0)
    inh_test_rate  = total_inh_test_spikes  / (n_inh * args.n_test  * T_ACTIVE_MS / 1000.0)
    print(f"  Mean exc_rate (train): {train_rate:.2f} Hz")
    print(f"  Mean exc_rate (test):  {test_rate:.2f} Hz")
    print(f"  Mean inh_rate (train): {inh_train_rate:.2f} Hz")
    print(f"  Mean inh_rate (test):  {inh_test_rate:.2f} Hz")

    if args.device == "cuda":
        mem_peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  VRAM peak: {mem_peak:.1f} MiB")

    # --- Сохранение ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / args.out_name
    payload = {
        "task_id": TASK_ID,
        "config": str(args.config),
        "gamma": gamma_eff,
        "alpha": alpha_eff,
        "domain_layout": layout_eff,
        "n_train": args.n_train,
        "n_test": args.n_test,
        "accuracy_train": accuracy_train,
        "accuracy_test": accuracy_test,
        "confusion_matrix": cm.tolist(),
        "wall_time": {
            "build_s": t_build,
            "warmup_s": t_wu,
            "train_min": t_train / 60,
            "test_min": t_test / 60,
            "readout_s": t_readout,
        },
        "final_state": {
            "exc_v_mean": final_exc_v,
            "inh_v_mean": final_inh_v,
            "w_eff_min": final_we_min,
            "w_eff_max": final_we_max,
            "w_base_mean": final_wb_mean,
            "w_base_std": final_wb_std,
            "w_base_max": final_wb_max,
            "train_rate_hz": train_rate,
            "test_rate_hz": test_rate,
            "inh_train_rate_hz": inh_train_rate,
            "inh_test_rate_hz": inh_test_rate,
            "has_nan_inf": has_nan,
        },
        "verified_overrides": {
            "w_input_mean": w_in,
            "w_inh_exc_mean": w_ie,
            "w_exc_exc_mean": w_ee,
            "input_cp": cp_in,
        },
        "snapshots": snapshots,
    }
    class _NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            import numpy as np
            if isinstance(obj, (np.floating, np.integer)):
                return obj.item()
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, cls=_NumpyEncoder)
    print(f"\n[INFO] Saved: {out_path}")

    # --- PASS/FAIL Summary ---
    print()
    print("=" * 50)
    print("PASS/FAIL SUMMARY")
    print("=" * 50)
    checks = [
        ("NaN/Inf",             not has_nan),
        ("exc_rate in [5,50]",  5 <= train_rate <= 50),
        ("w_eff in [0, 1.5]",   0 <= final_we_min and final_we_max <= 1.5),
        ("Test accuracy > 70%", accuracy_test > 0.70),
        ("v_exc_min > -100",    final_exc_v > -100),
    ]
    n_pass = sum(1 for _, p in checks if p)
    for name, p in checks:
        print(f"  [{'PASS' if p else 'FAIL'}] {name}")
    print(f"\n  Overall: {n_pass}/{len(checks)} hard checks passed")


if __name__ == "__main__":
    main()
