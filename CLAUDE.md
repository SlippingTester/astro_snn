# CLAUDE.md — Project context for Claude Code

## Project at a glance

This repository implements **ACM-SNN** (Astrocyte-Contextual Modulation Spiking
Neural Network) — a biologically plausible spiking neural network with explicit
astrocyte-mediated synaptic modulation.

The project is the codebase for **ВКР Кудрина Ф. Г.** (group 5130901/20103),
SPbPU, Institute of Computer Science and Cybersecurity. Topic: «Разработка
биологически правдоподобной нейронной сети с астроцитарной модуляцией».
Supervisor: **Бендерская Е. Н.** (Ph.D., Associate Professor, ВШКТиИС ИКНК).
Norm-control consultant: **Новопашенный А. Г.**

The defence date in the signed assignment is 21.05.2026; the actual defence is
22.06.2026.

**Central research question.** Does astrocyte-mediated modulation give a real
functional advantage in spiking networks, or is it a biological detail without
practical significance?

**Main hypothesis.** Astrocyte modulation of synaptic weights is an effective
mechanism for context retention in non-stationary environments (continual
learning, event-based data, low-shot learning), and a biologically plausible
implementation matches or exceeds classical SNN baselines without astrocytes.

For the full hypothesis and three testable consequences see
`Гипотеза_ВКР_Кудрин.md`.

---

## What ACM-SNN is

A spiking network composed of:

- **LIF neurons**, split into excitatory (E, ~80%) and inhibitory (I, ~20%)
  populations with separate membrane time constants and refractory periods.
- **AMPA / GABA synapses** with double-exponential kinetics
  (τ_rise = 1 ms, τ_decay = 5 ms for AMPA, τ_decay = 10 ms for GABA).
- **Astrocyte layer** organised as a 2D grid of domains, each domain covering
  4×4 = 16 excitatory neurons. Each astrocyte tracks Ca²⁺ concentration with
  τ_a = 3000 ms and is coupled to its 4-connected neighbours via gap junctions.
- **STDP learning** for E→E recurrent weights via online exponential traces
  (no autograd).

Core modulation rule:
`w_eff = w_base * (1 + γ * a_astro)`,
where `a_astro` is a thresholded function of `[Ca²⁺]` (Heaviside or sigmoid),
and γ controls modulation strength.

The two time scales (neurons in milliseconds, astrocytes in seconds) are the
distinguishing feature of the architecture.

---

## Repository structure

The exact tree will be confirmed after Этап 0 (baseline reconnaissance). The
expected package layout, inferred from imports in `network/acm_snn.py`:

```
astro_snn/
├── neurons/
│   └── lif.py              # LIFNeuronLayer (E or I population)
├── synapses/
│   └── synapse.py          # SynapseLayer with AMPA/GABA kinetics
├── astrocytes/
│   └── astrocyte.py        # AstrocyteLayer (Ca²⁺, domains, gap junctions)
├── learning/
│   └── stdp.py             # STDPLearner via exponential traces
├── network/
│   └── acm_snn.py          # ACMSNNNetwork — full step pipeline
├── utils/
│   └── config.py           # YAML loader and nested getter
├── configs/
│   └── default_config2.yaml
├── experiments/            # standalone experiment scripts (НИР series 5.x)
├── tests/                  # pytest unit and integration tests
└── results/                # generated artifacts (gitignored)
```

If the actual tree diverges, update this section as part of the next task
that touches it.

---

## Tech stack and conventions

**Language and runtime.** Python ≥ 3.10. PyTorch as the only tensor framework;
**no SNN libraries** (snnTorch, Norse, BindsNET, etc.) — custom implementation
is a deliberate design choice, see `Отчёт_НИР_Кудрин_5130901_20103.pdf`.

**Allowed third-party dependencies** (per ВКР assignment, item 6):
PyTorch, CUDA / cuDNN runtime, NumPy, matplotlib, PyYAML, h5py, torchvision,
Tonic (for DvsGesture), pytest. **Do not introduce new dependencies without
asking.**

**Module conventions.**

- Each component is a `torch.nn.Module` subclass.
- All persistent state lives in `register_buffer(...)` so that `.to(device)`
  moves everything coherently.
- Every layer exposes `reset_state()` and `forward(...)`.
- Configuration is read from YAML, never hard-coded inside layer constructors.
  (Note: `network/acm_snn.py` currently hard-codes input synapse weights —
  this is technical debt to be addressed when touching that file.)
- One file → one primary class. Helpers and small dataclasses can co-locate.
- No `torch.autograd` for STDP or astrocyte updates. All weight changes are
  explicit tensor arithmetic on `register_buffer` tensors.
- Numerical integration: explicit Euler with fixed `dt = 0.1 ms`.

**Naming.** English identifiers in code. Russian only in user-facing strings,
docstrings that quote ВКР terminology, and report files.

---

## Hard rules (do not break without explicit confirmation)

1. **Do not break baseline reproducibility.** Every change must keep the smoke
   test from Этап 0 passing within 1e-6 on CPU. If a change unavoidably alters
   numerics, the new baseline must be approved before merging.
2. **Do not remove or rename public methods** of `LIFNeuronLayer`,
   `SynapseLayer`, `AstrocyteLayer`, `STDPLearner`, `ACMSNNNetwork` without
   updating every call site and the corresponding tests.
3. **Do not add new dependencies** beyond the list above.
4. **Do not import any SNN library.**
5. **Do not use `torch.autograd`** for plasticity or astrocyte updates.
6. **Do not commit generated artifacts** (`results/`, `*.h5`, `*.png`, model
   checkpoints) — keep them gitignored.
7. **Do not silently fix bugs found in passing.** If you spot a defect outside
   the current task, leave a `# TODO(claude-code): ...` comment and report it
   in the task summary; do not fold the fix into an unrelated change.

---

## Known landmines (from the migration plan)

These are documented in `План_внедрения_изменений_ACM-SNN__1_.md` and must be
addressed in the order below. Touching any of them outside the corresponding
stage is forbidden.

1. **Device-agnosticism is broken.** Several tensors are created on CPU
   implicitly inside `forward()` paths. Fixed in Этап 1.
2. **Python loop over time steps** in `ACMSNNNetwork.run()`. Architectural
   issue affecting GPU performance; addressed in Этап 4 onwards.
3. **`.item()` and `.clone()` calls in the hot path** force CUDA stream
   synchronisation. Fixed in Этап 2.
4. **No batch dimension** on any tensor. Required for parallel runs and
   continual learning experiments; introduced in Этап 7.
5. **`torch.outer` in STDP** is not batchable. Replaced with
   `torch.einsum('bi,bj->bij', ...)` in Этап 7.

---

## Document map

Operational documents (read these first when planning):

- `План_внедрения_изменений_ACM-SNN__1_.md` — full migration plan
  (Этапы 0–11.5), single source of truth for stage scope and ordering.
- `Гипотеза_ВКР_Кудрин.md` — main hypothesis and three testable consequences.
- `ТЗ_Мониторинг_Волна1.md` — detailed spec for the monitoring module
  (Этап 1.5). Place this file in the repo root if not already there.

Reference documents (read when context-specific questions arise):

- `experiments_full.md` — full journal of НИР experiments 5.0–5.6 with
  hypotheses, parameters, and results.
- `Отчёт_НИР_Кудрин_5130901_20103.pdf` — final НИР report; authoritative
  source for the baseline architecture description.
- `NIR_LOGS_2.pdf` — day-by-day НИР work log; useful for understanding why
  specific parameter values were chosen.
- `ККР_Кудрин_5130901_20103.pdf` — earlier course work; literature review
  and conceptual framework.
- `Задание_ВКР_Кудрин_ФГ.pdf` — signed ВКР assignment.

External literature in the project (PDFs):
Giaume 2010 (gap junctions), Gong 2024 (contextual guidance), Gordleeva 2025
(SNAN / situational memory), Murphy-Royal 2023 (astrocyte conceptual
framework), Nazari 2020 (CNAN), Peracchia 2004 (chemical gating), Shen et al.
(astrocyte-enabled SNN for LLM).

---

## Baseline parameters (from `configs/default_config2.yaml`)

Architecture: `n_excitatory = 256`, `n_inhibitory = 64`, `n_input = 64`,
`connection_prob = 0.2`, `astrocyte_domain_size = 4` (→ 16 astrocytes).

Excitatory neurons: `τ_m = 20 ms`, `V_rest = -65 mV`, `V_th = -50 mV`,
`V_reset = -70 mV`, `t_ref = 5 ms`, `R = 60 MΩ`.

Inhibitory neurons: `τ_m = 10 ms`, `t_ref = 2 ms`, `R = 30 MΩ`.

Synapses: AMPA `τ_rise = 1 ms`, `τ_decay = 5 ms`; GABA `τ_decay = 10 ms`.
E→E base weights drawn from `N(0.5, 0.1)`, clamped to `[0, 1]`.
Input weights are hard-coded at `w_mean = 2.0`, `w_max = 4.0`, full
connectivity (this is technical debt, see «Module conventions»).

Astrocytes: `τ_a = 3000 ms`, `Ca_base = 0.05`, `Ca_thr = 0.3`, `α = 10`,
`γ = 2.0`. Gap junctions: `g_gap = 0.05`, dynamic gap disabled by default.

STDP: symmetric, `A+ = A- = 0.01`, `τ+ = τ- = 20 ms`, `lr = 0.01`,
`w ∈ [0, 1]`.

Simulation: `dt = 0.1 ms`, default duration `500 ms`, `seed = 42`.

---

## НИР baseline metrics (frozen targets for regression)

Concrete numbers must be re-confirmed and stored in
`baseline_metrics.json` during Этап 0. Until then, the reference values
from the НИР report are:

| Metric | ACM-SNN (γ=2) | SNN baseline (γ=0) |
|---|---|---|
| E spike rate | 25.9 Hz | 17.2 Hz |
| I spike rate | 43.9 Hz | 31.6 Hz |
| Ca²⁺ max | 0.526 | 0.332 |
| `w_eff` range | 0.5 → 1.5 | 0.4995 → 0.5001 |
| Mean `w_base` | 0.4945 | 0.4969 |

Reference scenario: pattern A (10 s) → pattern B (10 s) → pattern A (10 s) →
silence (10 s), Poisson input 50 Hz, seed = 42.

These values come from эксперимент 5.2 in `experiments_full.md` and are the
target for the regression smoke test introduced in Этап 0.

---

## Working process

Work is organised in stages defined by
`План_внедрения_изменений_ACM-SNN__1_.md`. For each stage:

1. The stage receives a dedicated `TASK_*.md` file in the repo root.
2. The task file specifies goal, inputs, deliverables, acceptance criteria,
   and out-of-scope items.
3. All work happens in branch `gpu-migration` (or a stage-specific branch
   off it), never directly on `main`.
4. The smoke test from Этап 0 must pass on every commit that touches the
   simulation core.
5. On stage completion: a written report (in Russian, see below) is added as
   `REPORT_<stage>.md` in the repo root, summarising what was done, what was
   skipped and why, what tests were added, and what regressions were observed.
6. Nothing is merged into `main` without explicit confirmation from the
   student.

---

## Communication and reports

**Code, identifiers, docstrings, commit messages, branch names** — English.

**User-facing communication, task reports, PR descriptions, comments in
issues, README updates, the `REPORT_*.md` files** — **Russian**. These are
read by the student and the supervisor and must be in their working
language.

When in doubt, ask before deciding. Brevity is valued; long monologues are
not. If a task description is ambiguous, request clarification before
acting — do not guess.

---

*Last updated: May 2026. Update on every completed stage.*
