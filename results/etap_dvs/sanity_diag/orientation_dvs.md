# PATCH-DVS-02 — Orientation (§1)

**Дата:** 2026-05-29  
**HEAD на старте:** `fcf1be6` (после PATCH-DVS-01 gate dt GREEN)

---

## 1.1 Формат `data/dvs_npz/` и `metadata.json`

**Структура каталога** (создано PATCH-DVS-00):

```
data/dvs_npz/
├── train/g_NNNNN_<user>_<light>_c<CC>.npz   (1176 файлов)
├── test/g_NNNNN_<user>_<light>_c<CC>.npz    (288 файлов)
├── metadata.json
└── gesture_mapping.csv
```

**Каждый `.npz`** содержит 4 массива одинаковой длины:

| Ключ | Dtype | Описание |
|---|---|---|
| `x` | `uint8`  | пиксель по горизонтали (0–127) |
| `y` | `uint8`  | пиксель по вертикали (0–127) |
| `p` | `uint8`  | полярность (0 = OFF / 1 = ON) |
| `t` | `int64`  | timestamp в **микросекундах**, `t[0] = 0` (нормировано на начало жеста) |

**Пример (g_00000_user01_fluorescent_c01.npz):**

```
x.shape   = (213025,)   uint8
t[0]      = 26 (мкс)
t[-1]     = 8209263 (мкс) ≈ 8.21 сек длительность
```

**metadata.json** — массивы `train` и `test`, каждая запись:

```json
{
  "path": "train/g_00000_user01_fluorescent_c01.npz",
  "class": 1,
  "user": "user01",
  "light": "fluorescent",
  "duration_us": 5044470,
  "n_events": 152341
}
```

`sensor` = `[128, 128, 2]` (W, H, polarity).

## 1.2 `direct_poisson`-маска (чтение из `network/acm_snn.py:241-279`)

**Требования** (жёсткие, иначе ValueError):

- `n_input` — квадрат
- `n_exc` — квадрат
- `exc_side % in_side == 0` (целочисленный масштаб)
- `n_inh == n_input` (для корректной 1:1 inhibition через `torch.eye`)

**Sanity конфиг (n_input=4096, n_exc=4096):**

- `in_side = sqrt(4096) = 64`
- `exc_side = sqrt(4096) = 64`
- `scale = 64 / 64 = 1` → **1:1 топография** (каждый пиксель → ровно 1 exc-нейрон)

`_dp_mask_exc` shape = `(n_input, n_exc) = (4096, 4096)` — единичная матрица
с топографической перенумерацией: `dp_mask[i, j] = 1` если `j == i` при
прямом mapping.

`_dp_mask_inh` shape = `(n_input, n_inh) = (4096, 4096)` — `torch.eye(4096, 4096)`.

**Формула** (`acm_snn.py:278-279`):

```python
self._dp_coef_exc = self._dp_amp * ex_tau / (dt * ex_r)
self._dp_coef_inh = self._dp_amp * in_tau / (dt * in_r)
```

При `_direct_poisson_amp=18.0`, `tau_m_exc=20`, `r=60`, `dt=0.5`:  
`_dp_coef_exc = 18 * 20 / (0.5 * 60) = 12.0`

При `tau_m_inh=10`, `r=30`, `dt=0.5`:  
`_dp_coef_inh = 18 * 10 / (0.5 * 30) = 12.0`

> **Импликация для 2ch:** `n_input = 2·res² = 8192` — не квадрат при res=64.
> 2ch вход через `direct_poisson` невозможен без правки production. В sanity
> 2ch только как входная статистика (§5).

## 1.3 Построение сети + `step()` с `learn=False`

**Канонический путь** (как в `cl_full_run.py:256`):

```python
torch.manual_seed(SEED)
model = ACMSNNNetwork(cfg).to(args.device)
# model.step(input_spikes, learn=False) — без STDP
```

**Проверено по коду** (`network/acm_snn.py` `step()`):

- При `learn=False` STDP не вызывается (skip `stdp_ee.update(...)`).
- **Ca/mGluR обновляются всегда** — независимо от STDP. Это `astrocytes.step()`
  внутри которого `update_calcium` и `update_a_astro` (mGluR) вызываются на
  каждом шаге через `domain_input` от exc-спайков.
- `w_eff` обновляется на каждом шаге через `update_effective_weights(...)`.
- Это означает: при `learn=False` `w_base` остаётся **строго неизменным**,
  но `w_eff = w_base * (1 + γ * a_astro)` всё ещё меняется и может насыщаться
  у потолка 2.0 если `a_astro → 1`.

**Sanity использует** именно эту схему: создание сети как в `cl_full_run.py`,
без `set_batch_size()` (B=1 sequential), `learn=False` всегда.

---

## Импликации для дизайна sanity

1. **Encoder**: каждое событие `(x, y, p, t)` → bin-frame. Downsample 128→64 через `x//2, y//2`. 1ch combined: бинарная маска активных пикселей.
2. **direct_poisson**: вход в `step()` — бинарный тензор `(n_input,) = (4096,)`. Внутри `acm_snn.step()` он умножается на `_dp_coef_exc` и идёт прямо в нейроны (бит-в-бит как `cl_full_run.py`).
3. **Hold steps**: один bin = 20мс / 0.5 = 40 шагов `step()` подряд с одним и тем же входным кадром.
4. **B=1** (без batching) для простоты sanity-теста.
