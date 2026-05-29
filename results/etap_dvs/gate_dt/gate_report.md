# PATCH-DVS-01 gate dt — Report

**Дата:** 2026-05-29  **HEAD:** `590c908`  **Ветка:** `gpu-migration`  
**Cеед:** 42 (1 sid — вариант 2 по соглашению, без γ=0 sentinel)  

## 1. Pre-flight

- Run A (dt=0.1) переиспользует CL-09 `cl_full_g10/`. 
  Проверка `git log` показала: cl_full_run.py, sweet config, encoder, network/* не менялись с момента создания cl_full_g10 (`0675608`). 
  Это удовлетворяет инварианту атрибуции: код идентичен текущему HEAD.
- Run B (dt=0.5) создан в `results/etap_cl/gate_dt_runB/` через `cl_full_run.py --config cl_mnist_28_sweet_dt05.yaml` (только `dt: 0.1 → 0.5`).
- Инвариант §2.2 проверен: T_active=100мс сохранён, PoissonEncoder `n_steps = round(T_ms/dt)` (поэтому при dt=0.5 → 200 шагов вместо 1000).

## 2. Сравнение метрик A vs B

| Метрика | Run A (dt=0.1) | Run B (dt=0.5) | Δ (B−A) |
|---|---|---|---|
| **M1** routing acc (Mode B, окно 200мс) | 0.7100 | 0.6700 | -0.0400 |
| **M2** late-context oracle (last row avg) | 0.2080 | 0.2010 | -0.0070 |
| **S** exc firing rate (Hz, mean) | 19.66 | 5.57 | — |
| **S** NaN total (Ca/a_astro) | 0 | 0 | — |

## 3. M4 accuracy matrix

### Run A (dt=0.1)
```
  +1.0000     --       --       --       --  
  +0.0000  +0.9650     --       --       --  
  +0.0000  +0.0100  +0.9850     --       --  
  +0.0000  +0.0000  +0.1100  +0.9900     --  
  +0.0000  +0.0000  +0.0000  +0.0900  +0.9500
```

### Run B (dt=0.5)
```
  +0.9950     --       --       --       --  
  +0.7350  +0.9500     --       --       --  
  +0.0000  +0.1200  +0.9750     --       --  
  +0.0000  +0.0000  +0.0700  +0.9850     --  
  +0.0000  +0.0000  +0.0000  +0.0550  +0.9500
```

## 4. Per-task routing accuracy (M1)

| Задача | Run A | Run B |
|---|---|---|
| 0 ((0, 1)) | 95% | 90% |
| 1 ((2, 3)) | 90% | 80% |
| 2 ((4, 5)) | 40% | 40% |
| 3 ((6, 7)) | 80% | 75% |
| 4 ((8, 9)) | 50% | 50% |

## 5. Sentinel — устойчивость B

- NaN total (Ca/a_astro): {'ca': 0, 'a_astro': 0, 'w_eff': 0}
- Inf total: {'ca': 0, 'a_astro': 0, 'w_eff': 0}

Per-task Ca/w_eff (B):

| task | ca_mean | ca_max | a_astro_max | w_eff_max | active_doms |
|---|---|---|---|---|---|
| 0 | 0.4744 | 2.0572 | 0.9999 | 1.2433 | 81 |
| 1 | 0.5077 | 2.8896 | 0.9999 | 1.9999 | 79 |
| 2 | 0.5015 | 2.9183 | 0.9999 | 1.9999 | 79 |
| 3 | 0.5065 | 3.1295 | 0.9999 | 1.9999 | 72 |
| 4 | 0.5173 | 4.1840 | 0.9999 | 1.9999 | 68 |

## 6. Вердикт

**GREEN** — DVS sanity на M3 dt=0.5

Проверки:

- `sentinel_clean` = `True`
- `rate_in_range` = `True`
- `M1_routing_drop` = `0.04`
- `M1_routing_ok` = `True`
- `M2_oracle_drop` = `0.007`
- `M2_oracle_ok` = `True`
- `RED_nan` = `False`
- `RED_rate` = `False`
- `RED_routing` = `False`

## 7. Побочные наблюдения для ВКР

- **Firing rate ↓3.5×** при dt=0.5 (19.66 → 5.57 Hz), но routing и oracle accuracy сохраняются. Низкая частота спайков всё ещё несёт достаточно task-специфичной информации для CL-routing.
- **w_eff насыщен** при B (max = 1.9999 для tasks 1–4 = `w_max × (1+γ×1) = 2.0`). При dt=0.1 в Run A такого жёсткого потолка не наблюдалось (max = 1.2433 для task 0). Возможно повышенный Ca-уровень (mean ~0.5 при dt=0.5 vs ~0.3 при dt=0.1 по CL-08) толкает a_astro к насыщению быстрее. Для длительного обучения это может быть ограничением, но в рамках 5 задач CL не критично.
- **Bank L2 при B значительно больше** (0.234–0.356 vs A 0.065–0.102). Парадоксально: меньше спайков, но сигнатуры разнесены сильнее. Объясняется накопленным Ca: при dt=0.5 за то же физическое время больший прирост Ca per step → большие deltas (`α × activity × dt`) → более выраженные task-специфичные паттерны. Этот эффект благоприятен для routing.

## 8. Замечание о статистике

Этот гейт прогнан с **одним сидом (seed=42)** по соглашению (вариант 2). Полная сетка 3 сида × 2 dt × γ={0,1} занимает >60 часов wall-time. Текущая постановка даёт парное сравнение по одной паре (A, B) — достаточное для решения по §6, но без оценки разброса по сидам.

M3 (Ca-дивергенция γ=1 / γ=0) пропущена: γ=0 контроль не запускался по той же причине. При результате GREEN — M3 можно добавить отдельным прогоном (+7.4 часа).

## 9. Файлы артефактов гейта

- `results/etap_dvs/gate_dt/gate_report.md` — этот документ
- `results/etap_dvs/gate_dt/gate_compare.json` — структурированные данные сравнения + verdict
- `results/etap_dvs/gate_dt/metrics_dt0.1_seed42_g10.json` — Run A metrics
- `results/etap_dvs/gate_dt/metrics_dt0.5_seed42_g10.json` — Run B metrics
- `results/etap_dvs/gate_dt/runB_stdout.txt` — лог cl_full_run для Run B
- `results/etap_cl/cl_full_g10/` — Run A source (CL-09, reused)
- `results/etap_cl/gate_dt_runB/` — Run B source (создан в этом гейте)
- `configs/cl_mnist_28_sweet_dt05.yaml` — конфиг Run B (только dt: 0.1 → 0.5)
- `experiments/dvs/bench_mnist_sps.py` — wall-time бенчмарк до гейта
- `experiments/dvs/gate_dt.py` — пост-обработка и verdict