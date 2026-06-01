# PATCH-DVS-00 — Orientation (Часть 1)

**Дата:** 2026-05-29  
**HEAD:** `ebe464ac101d9b89fd83005dd2ad3bde72a36da7`  
**Ветка:** `gpu-migration` (рабочее дерево чистое)

---

## 1.1 ACMSNNNetwork.__init__ — direct_poisson

Файл `network/acm_snn.py:235-279`.

**Триггер:** `self._direct_poisson = (cfg.get("_input_mode") == "direct_poisson")`.

**Топография `_dp_mask_exc` (строки 247-268):**
- Жёсткое требование: `n_input` и `n_exc` — квадраты, `exc_side % in_side == 0`.
- `scale = exc_side // in_side` — сколько exc на один пиксель.
- Маска `(n_input, n_exc)`: каждый input-нейрон `(pi, pj)` подключён к блоку
  `scale × scale` exc-нейронов, размещённых в позиции `(pi*scale + a, pj*scale + b)`.
  Это **1:scale²** топография.

**`_dp_mask_inh` (строка 270):**
- `torch.eye(n_input, n_inh)`. **Жёстко 1:1**, если `n_inh == n_input` —
  получается диагональная матрица. Если `n_inh ≠ n_input`, `torch.eye(a,b)`
  обрежет/дополнит нулями. Канонически: `n_inh == n_input`.

**Коэффициенты (строки 274-279):**
- `_dp_coef_exc = amp · tau_m_exc / (dt · R_exc)` — поправка для
  `ΔV = a` за шаг через инжекцию тока.
- `_dp_coef_inh = amp · tau_m_inh / (dt · R_inh)`.
- Читает `neurons.excitatory.tau_m`, `r_membrane`, `neurons.inhibitory.*`,
  и `_direct_poisson_amp` (default 8.0).

**`reset()` (строка 339):** не трогает веса/маски. Сбрасывает `v`, `ref_counter`,
синаптические токи всех 5 синапсов, Ca/a_astro/x_rise астроцитов, STDP traces,
`exc_spikes_prev`/`inh_spikes_prev` в zero, `_step_counter` в ноль.

**`set_batch_size(B)` (строки 371-389):** пересоздаёт `exc_spikes_prev`/
`inh_spikes_prev` с shape `(B, n_neurons)`, делегирует `set_batch_size(B)`
во все sub-modules (LIF E/I, AstrocyteLayer, STDPLearner, все 5 SynapseLayer).

---

## 1.2 SynapseLayer (`synapses/synapse.py`)

- **Веса плотные `(n_pre, n_post)`** независимо от `connection_prob`.
  `connection_prob` влияет только на бинарную маску, накладываемую при step.
- `syn_exc_exc.is_modulated=True` (строка 105 в `acm_snn.py`).
- В **batched** режиме (`set_batch_size`):
  - При `is_modulated=True` (только `syn_exc_exc`): `w_eff` расширяется до
    `(B, n_pre, n_post)`. **Главный VRAM-драйвер.**
  - При `is_modulated=False` (остальные): `w_eff` shared `(n_pre, n_post)`,
    кинетические буферы `I_syn`, `x_rise` расширены до `(B, n_post)`.

---

## 1.3 configs/baseline.yaml — актуальные ключи

```yaml
runtime.device: 'auto'
simulation.dt: 0.1
simulation.duration: 500.0
architecture.n_excitatory: 256
architecture.n_inhibitory: 64
architecture.n_input: 64
architecture.connection_prob: 0.2
architecture.astrocyte_domain_size: 4
neurons.excitatory: { tau_m: 20, v_rest: -65, v_threshold: -50,
                     v_reset: -70, t_ref: 5, r_membrane: 60 }
neurons.inhibitory: { tau_m: 10, v_rest: -65, v_threshold: -50,
                     v_reset: -70, t_ref: 2, r_membrane: 30 }
synapses: { w_exc_mean: 0.5, w_exc_std: 0.1,
            ampa: {tau_rise:1, tau_decay:5},
            gaba: {tau_rise:1, tau_decay:10} }
astrocytes: { tau_ca:3000, ca_base:0.05, ca_threshold:0.3,
              alpha:10, gamma:2,
              use_sigmoid:false, overlap_sigma:0,
              gap_junction:{enabled:true, g_gap:0.05,
                            dynamic_gap:true, k_half:0.1,
                            gap_form:linear_denom} }
mgluR: { use_mgluR: true, tau_rise_ms:500, tau_decay_ms:2000 }
stdp:  { a_plus:0.01, a_minus:0.01, tau_plus:20, tau_minus:20,
         learning_rate:0.01 }
_override_input_conn_prob: 0.8  # legacy от 5.2v3
```

---

## 1.4 Канонический способ построения сети на GPU

Из `experiments/cl_full_run.py:205-256`:

```python
cfg["runtime"]["device"] = args.device
# (опционально) cfg["astrocytes"]["gamma"] = ...
torch.manual_seed(SEED)
model = ACMSNNNetwork(cfg).to(args.device)
# CL-серия НЕ использует set_batch_size — работа в 1D-режиме.
```

Recon в Части 5 использует **тот же конструктор**, а `set_batch_size(B)`
вызывает только когда B>1 (тестируем batched путь).

---

## 1.5 Доступ к спайкам

`step()` пишет в `model.exc_spikes_prev` / `model.inh_spikes_prev`
(буферы, регистрируются в `__init__` строки 324-325 как
`register_buffer(...)`). После `step()` спайки читаются именно отсюда.
`model.exc_neurons.spikes` / `model.inh_neurons.spikes` — внутреннее
состояние LIF-слоя, **не для внешнего чтения**.

---

## КРИТИЧНЫЕ ВЫВОДЫ ДЛЯ ДИЗАЙНА

### Жёсткие ограничения direct_poisson
1. `n_input` и `n_exc` — **квадраты**.
2. `exc_side % in_side == 0` (целочисленный масштаб).
3. `n_inh == n_input` для корректной 1:1 inhibition.

### Импликации для DVS128 (sensor 128×128, 2 polarity)
- **1-канальный вариант (объединение ON/OFF):** n_input = res². Все три
  ограничения соблюдаются. **Используется в recon Части 5.**
- **2-канальный вариант (ON+OFF):** n_input = 2·res². При res=32 → 2048,
  res=64 → 8192. **Не квадрат.** Требует одного из:
  - правки `direct_poisson` под прямоугольный вход (production change);
  - двух временных слайдов (ON-фрейм, OFF-фрейм поочерёдно);
  - конкатенации в неоптимальный квадрат (например res²×2 → но это не квадрат).
- **Фиксация:** 2-канальный путь — открытый вопрос дизайна, не блокирует
  recon. Решение принимается после изучения encoding-плотностей (Часть 4).

### Топография при res=128 (натив)
- n_input = 128² = 16384, in_side=128. Допустимые n_exc: 16384 (×1, exc_side=128),
  65536 (×2, exc_side=256). При 65536 — массивная VRAM-нагрузка (банально
  4 GB на syn_exc_exc.w_base в float32). Recon Часть 5 это эмпирически проверит.

### Замечание о VRAM в batched is_modulated
- `syn_exc_exc.w_eff` при `B=8`, `n_exc=4096`: 8×4096×4096×4 = **0.5 GB**.
- При `B=8`, `n_exc=16384`: 8×16384×16384×4 = **8 GB** ← OOM.
- При `B=1`, `n_exc=16384`: 16384²×4 = **1 GB**. Доступно.

Это эмпирически перепроверяется в Части 5.
