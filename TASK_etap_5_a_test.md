# TASK: Этап 5 (продолжение) — A_test-эксперимент: функциональная проверка mGluR

**Стадия плана:** Этап 5, дополнительный эксперимент после части B (см.
`План_внедрения_изменений-ACM-SNN (1).md`).
**Длительность:** ~2.5 часа активной работы + ~75–90 минут CPU на прогоны.
**Ветка:** `gpu-migration` (продолжение работы после Этапа 5 части B).
**Контекст:** см. `CLAUDE.md`, `REPORT_etap_5.md`,
`scripts/etap_5_mgluR_analysis.py`, `Гипотеза_ВКР_Кудрин.md`.

---

## Зачем этот эксперимент

После Этапа 5 части B mGluR-кинетика реализована и качественно
проверена: на phase portrait наблюдается ожидаемая гистерезисная
петля `(Ca²⁺, a_astro)`, на PSTH виден отложенный отклик на onset
фазы. Это **качественные** наблюдения работы механизма.

Однако численные различия с Heaviside-вариантом на canonical
40-секундном сценарии **скромные** (E-rate -5%, w_eff_max -0.04%, остальные
метрики < 1%). Эти изменения не отвечают на главный вопрос гипотезы
ВКР: **даёт ли mGluR функциональное преимущество в задаче удержания
контекста**.

Этот эксперимент — короткое количественное измерение этого
преимущества через свип по длине паузы между обучением и тестом.

**Аналитическое предсказание.** Если mGluR работает как ожидается,
с τ_decay = 2000 мс, то остаточная активация астроцита в момент
тестового стимула должна затухать как `exp(-Δt/τ_decay)`:

```
silence = 3 сек:  a_residual ≈ exp(-3000/2000)  ≈ 0.22  → сильный эффект
silence = 6 сек:  a_residual ≈ exp(-6000/2000)  ≈ 0.05  → умеренный эффект
silence = 10 сек: a_residual ≈ exp(-10000/2000) ≈ 0.007 → почти нулевой
```

Если измеренная зависимость согласуется с этой формулой — это
сильнейший аргумент в пользу того, что mGluR работает **по теории**,
не случайно.

---

## Что измеряем

Сценарий из 4 фаз с переменной длиной паузы:

```
Фаза 0 — warm-up         (5 сек):                  silence, прогрев
Фаза 1 — pattern_A       (10 сек):                 обучение
Фаза 2 — silence         (3 / 6 / 10 сек):         пауза, mGluR забывает экспоненциально
Фаза 3 — pattern_A_test  (10 сек):                 тест на знакомый паттерн
```

Длительность всего сценария: 28 / 31 / 35 секунд. Шесть прогонов:
3 длины паузы × 2 конфигурации (mGluR / Heaviside).

**Три метрики на каждый прогон:**

1. **`time_to_90pct_weff_phase3_ms`** — время от onset фазы 3 до
   достижения `w_eff_mean ≥ 1.45` (фиксированный порог = 90% от
   теоретического плато 1.5). Если за 10 секунд фазы 3 порог не
   достигнут — записать `null` и фактически достигнутое значение
   `w_eff_max_in_phase3`.
2. **`a_astro_at_onset_phase3`** — среднее `a_astro` по астроцитам в
   момент `t = phase_3_start` (последний шаг фазы 2, до начала
   стимуляции). Это и есть прямое измерение «остаточной памяти».
   Должно совпадать с теоретическим `exp(-silence_ms/τ_decay)` для
   mGluR и быть ровно `0` для Heaviside.
3. **`e_rate_first_2s_phase3` / `e_rate_first_2s_phase1`** — отношение
   средних E-rate в первые 2 секунды фазы 3 и фазы 1. Если mGluR
   помнит — отношение **больше единицы** (быстрее восстанавливается
   активность).

---

## Жёсткие границы скоупа

**Что меняется:**
- `scripts/etap_5_a_test.py` — новый скрипт эксперимента;
- `results/etap_5_a_test/` — JSON-результат и графики;
- `REPORT_etap_5.md` — добавление новой секции «A_test эксперимент»
  с интерпретацией;
- `.gitignore` — exception для `results/etap_5_a_test/*.png` и
  `*.json`, но **не** для `*.h5` (если будут).

**Что НЕ меняется:**
- `astrocytes/astrocyte.py` — никаких правок mGluR-кинетики;
- `network/acm_snn.py` — никаких правок;
- `configs/*.yaml` — никаких правок;
- `tests/*` — никаких правок;
- `baseline_metrics.json` и `baseline_metrics_premgluR.json` —
  не трогаются;
- никакого батчирования, никакого GPU.

**Принцип сбора данных.** Сбор истории через `step()`-цикл напрямую,
**как в `scripts/etap_5_mgluR_analysis.py`**, не через `NetworkMonitor`
(это уже обсуждено в B4 предыдущего отчёта — RingBuffer слишком
маленький для полного прогона).

---

## Структура работы — один шаг исполнения

В отличие от Этапов 0–5, разведка здесь **не нужна**: эксперимент
изолированный, не трогает существующий код, использует уже знакомый
паттерн `scripts/etap_5_mgluR_analysis.py`. Один атомарный коммит.

---

## Шаг B1 — Скрипт эксперимента

### Файл: `scripts/etap_5_a_test.py`

**Структура скрипта:**

```python
"""A_test эксперимент: функциональная проверка mGluR через свип паузы.

Сценарий: warm-up(5s) → pattern_A(10s) → silence(D) → pattern_A_test(10s),
где D ∈ {3, 6, 10} сек.

Каждая длина паузы прогоняется в двух конфигурациях: mGluR (use_mgluR=True)
и Heaviside (use_mgluR=False, fallback на текущую ветку). Все остальные
параметры — из configs/baseline.yaml.

Цель — измерить, насколько остаточная активация астроцита (a_astro в
момент onset фазы 3) и скорость восстановления w_eff в фазе 3 зависят
от типа кинетики и длины паузы.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from utils.config import load_config
from network.acm_snn import ACMSNNNetwork

OUT_DIR = Path("results/etap_5_a_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Параметры эксперимента ---
SILENCE_DURATIONS_S = [3, 6, 10]
CONFIGURATIONS = ["mgluR", "heaviside"]
SEED = 42
DT_MS = 0.1

WARMUP_S = 5.0
PATTERN_A_S = 10.0
PHASE_3_S = 10.0
W_EFF_THRESHOLD = 1.45  # 90% от теоретического плато 1.5
E_RATE_WINDOW_S = 2.0   # окно для усреднения E-rate в начале фазы

# --- Аналитическое предсказание ---
TAU_DECAY_MS = 2000.0  # из configs/baseline.yaml
def theoretical_a_residual(silence_s: float) -> float:
    return float(np.exp(-silence_s * 1000.0 / TAU_DECAY_MS))


def build_input_stream(...):
    """Сборка входного потока спайков для всех 4 фаз.

    Использовать тот же Пуассоновский генератор и параметры, что в
    experiments/acm_vs_snn.py для канонического pattern_A. Для silence —
    нулевой вход (без фонового шума, чтобы изолировать эффект памяти).
    Для pattern_A_test — тот же pattern_A, но другой seed Пуассона
    (чтобы это был тестовый прогон, а не повтор обучающих спайков).
    """
    # Реализация по образцу experiments/acm_vs_snn.py.
    # Длительности: warmup + pattern_A + silence + phase_3.
    # ...
    pass


def run_single_experiment(silence_s: float, use_mgluR: bool) -> dict:
    """Один прогон с заданной длиной паузы и типом кинетики.

    Returns dict с тремя метриками + полные истории w_eff_mean(t) и
    a_astro_mean(t) для построения графиков.
    """
    # Загружаем конфиг и форсим тип кинетики
    config = load_config("configs/baseline.yaml")
    config["mgluR"]["use_mgluR"] = use_mgluR
    config["monitoring"]["enabled"] = False  # сбор через цикл, не монитор

    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config)

    n_steps_warmup = int(WARMUP_S * 1000 / DT_MS)
    n_steps_pattern_A = int(PATTERN_A_S * 1000 / DT_MS)
    n_steps_silence = int(silence_s * 1000 / DT_MS)
    n_steps_phase_3 = int(PHASE_3_S * 1000 / DT_MS)
    n_steps_total = n_steps_warmup + n_steps_pattern_A + n_steps_silence + n_steps_phase_3

    # Подготовка входов и помешка фаз
    input_stream = build_input_stream(...)  # форма (n_steps_total, n_input)
    phase_starts = {
        "warmup": 0,
        "pattern_A": n_steps_warmup,
        "silence": n_steps_warmup + n_steps_pattern_A,
        "phase_3": n_steps_warmup + n_steps_pattern_A + n_steps_silence,
    }

    # Прогон с прямым сбором
    w_eff_history = np.zeros(n_steps_total, dtype=np.float32)
    a_astro_history = np.zeros(n_steps_total, dtype=np.float32)
    e_spikes_history = np.zeros(n_steps_total, dtype=np.int32)

    for t in range(n_steps_total):
        if t == phase_starts["pattern_A"]:
            net.set_phase("pattern_A")
        elif t == phase_starts["silence"]:
            net.set_phase("silence")
        elif t == phase_starts["phase_3"]:
            net.set_phase("pattern_A_test")

        state = net.step(input_stream[t], learn=True)

        # Сбор метрик
        w_eff_history[t] = float(net.syn_exc_exc.w_eff.mean().item())
        a_astro_history[t] = float(net.astrocytes.a_astro.mean().item())
        e_spikes_history[t] = int(state["exc_spikes"].sum().item())

    # --- Метрики ---
    phase_3_start = phase_starts["phase_3"]
    phase_1_start = phase_starts["pattern_A"]
    n_window = int(E_RATE_WINDOW_S * 1000 / DT_MS)

    # Метрика 2: a_astro в onset фазы 3 (последний шаг фазы 2)
    a_astro_at_onset = float(a_astro_history[phase_3_start - 1])

    # Метрика 1: время до 1.45 в фазе 3
    w_eff_phase_3 = w_eff_history[phase_3_start : phase_3_start + n_steps_phase_3]
    above_threshold = np.where(w_eff_phase_3 >= W_EFF_THRESHOLD)[0]
    if len(above_threshold) > 0:
        time_to_90pct_ms = float(above_threshold[0] * DT_MS)
        threshold_reached = True
    else:
        time_to_90pct_ms = None
        threshold_reached = False
    w_eff_max_in_phase3 = float(w_eff_phase_3.max())

    # Метрика 3: отношение E-rate в первых 2 сек фазы 3 vs фазы 1
    e_rate_phase_3_first_2s = float(
        e_spikes_history[phase_3_start : phase_3_start + n_window].sum()
        / (n_window * DT_MS / 1000.0)
        / config["architecture"]["n_excitatory"]
    )
    e_rate_phase_1_first_2s = float(
        e_spikes_history[phase_1_start : phase_1_start + n_window].sum()
        / (n_window * DT_MS / 1000.0)
        / config["architecture"]["n_excitatory"]
    )
    e_rate_ratio = (
        e_rate_phase_3_first_2s / e_rate_phase_1_first_2s
        if e_rate_phase_1_first_2s > 0 else None
    )

    return {
        "metrics": {
            "time_to_90pct_weff_phase3_ms": time_to_90pct_ms,
            "threshold_reached": threshold_reached,
            "w_eff_max_in_phase3": w_eff_max_in_phase3,
            "a_astro_at_onset_phase3": a_astro_at_onset,
            "a_astro_theoretical": theoretical_a_residual(silence_s) if use_mgluR else 0.0,
            "e_rate_phase_3_first_2s_hz": e_rate_phase_3_first_2s,
            "e_rate_phase_1_first_2s_hz": e_rate_phase_1_first_2s,
            "e_rate_ratio": e_rate_ratio,
        },
        "histories": {
            "w_eff_history": w_eff_history,
            "a_astro_history": a_astro_history,
            "phase_starts": phase_starts,
        },
    }


def main():
    results = {}
    histories = {}

    for silence_s in SILENCE_DURATIONS_S:
        results[f"silence_{silence_s}s"] = {}
        histories[f"silence_{silence_s}s"] = {}
        for cfg_name in CONFIGURATIONS:
            use_mgluR = (cfg_name == "mgluR")
            print(f"\n=== silence={silence_s}s, config={cfg_name} ===")
            t0 = time.time()
            result = run_single_experiment(silence_s, use_mgluR)
            elapsed = time.time() - t0
            print(f"  wall_time: {elapsed:.1f}s")
            for k, v in result["metrics"].items():
                print(f"  {k}: {v}")
            results[f"silence_{silence_s}s"][cfg_name] = {
                **result["metrics"],
                "wall_time_s": elapsed,
            }
            histories[f"silence_{silence_s}s"][cfg_name] = result["histories"]

    # --- Сохранение JSON ---
    with open(OUT_DIR / "a_test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, allow_nan=True)
    print(f"\nResults saved: {OUT_DIR / 'a_test_results.json'}")

    # --- Графики ---
    plot_silence_vs_metric(results, OUT_DIR)
    plot_psth_per_silence(histories, OUT_DIR)
    plot_a_astro_decay(results, OUT_DIR)
    print(f"Plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
```

### Графики

**Файл `plot_silence_vs_metric.png`** — главная иллюстрация:

- Ось X: длина паузы (3, 6, 10 сек);
- Ось Y слева: `time_to_90pct_weff_phase3_ms` (две кривые: mGluR и Heaviside);
- Если для какой-то длины `threshold_reached=False` — отметить точку
  специально (например, треугольник вверху графика с подписью «not reached»);
- Заголовок: «Время восстановления отклика vs длина паузы».

**Файл `plot_psth_per_silence_<D>s.png`** — три файла, по одному на длину
паузы. Каждый показывает фазу 3 (10 секунд после onset) с двумя кривыми
`w_eff_mean(t)` (mGluR vs Heaviside), плюс горизонтальная пунктирная
линия на 1.45.

**Файл `plot_a_astro_decay.png`** — проверка теоретической модели:

- Ось X: длина паузы;
- Ось Y: `a_astro_at_onset_phase3` для mGluR;
- Чёрная пунктирная кривая: `theoretical_a_residual(silence_s) = exp(-silence/τ_decay)`;
- Если три точки лежат на пунктирной кривой — модель подтверждена.

### Замечание про `set_phase()`

Метод `ACMSNNNetwork.set_phase(name)` уже существует (Этап 1.5). Он
пишет событие в monitor, но если `monitoring.enabled=False`, это
безвредный no-op.

### Замечание про входной поток

В `experiments/acm_vs_snn.py` уже реализован Пуассоновский генератор
для pattern_A, pattern_B, silence. Импортировать helper-функции
оттуда, **не переписывать** генерацию входов. Если в `acm_vs_snn.py`
нет вынесенного helper'а — выделить минимально (1–2 функции) и
импортировать.

Для pattern_A_test использовать **тот же pattern_A**, но другой
seed для Пуассона (например, `seed + 100`), чтобы это был тестовый
прогон, а не повтор обучающих спайков.

---

## Шаг B2 — Расширение `REPORT_etap_5.md`

В существующий `REPORT_etap_5.md` добавить **новую секцию** в самом
конце (после «Готовность к Этапу 6»):

```markdown
---

## A_test эксперимент — функциональная проверка mGluR

После завершения основной части Этапа 5 проведён дополнительный
эксперимент для количественной оценки функционального преимущества
mGluR в задаче удержания контекста (см. `scripts/etap_5_a_test.py`).

### Сценарий

Четыре фазы: warm-up (5с) → pattern_A (10с) → silence (3/6/10с) →
pattern_A_test (10с). Шесть прогонов: 3 длины паузы × 2 конфигурации
(mGluR / Heaviside), seed=42.

### Результаты

| silence | metric                          | mGluR  | Heaviside | Δ       |
|---------|---------------------------------|--------|-----------|---------|
| 3 сек   | time_to_90pct_weff_phase3_ms    | ...    | ...       | ...     |
| 3 сек   | a_astro_at_onset_phase3         | ...    | 0.000     | ...     |
| 3 сек   | a_astro_theoretical_exp(-3/2)   | 0.223  | —         | —       |
| 3 сек   | e_rate_ratio (phase3/phase1)    | ...    | ...       | ...     |
| 6 сек   | time_to_90pct_weff_phase3_ms    | ...    | ...       | ...     |
| 6 сек   | a_astro_at_onset_phase3         | ...    | 0.000     | ...     |
| 6 сек   | a_astro_theoretical_exp(-6/2)   | 0.050  | —         | —       |
| 6 сек   | e_rate_ratio (phase3/phase1)    | ...    | ...       | ...     |
| 10 сек  | time_to_90pct_weff_phase3_ms    | ...    | ...       | ...     |
| 10 сек  | a_astro_at_onset_phase3         | ...    | 0.000     | ...     |
| 10 сек  | a_astro_theoretical_exp(-10/2)  | 0.007  | —         | —       |
| 10 сек  | e_rate_ratio (phase3/phase1)    | ...    | ...       | ...     |

### Главные наблюдения

#### Согласие с теоретической моделью

(Сравнение наблюдаемого `a_astro_at_onset` с теоретическим
`exp(-Δt/τ_decay)`. Если значения совпадают в пределах 5–10% — модель
подтверждена. Если расходятся — обсудить почему.)

![](results/etap_5_a_test/plot_a_astro_decay.png)

#### Функциональное преимущество

(Сравнение `time_to_90pct_weff_phase3_ms` для mGluR vs Heaviside.
Положительная разница в пользу mGluR — функциональное преимущество
есть. Никакой разницы — нет, обсудить почему.)

![](results/etap_5_a_test/plot_silence_vs_metric.png)

#### Зависимость от длины паузы

(Если для silence=3 сек преимущество есть, а для silence=10 сек нет —
это согласуется с теорией: при паузе 10 сек ≈ 5τ_decay активация уже
затухла. Если же преимущество есть на всех длинах паузы — что-то
работает не как ожидалось, обсудить.)

### Связь с гипотезой ВКР

Если согласие с теоретической моделью обнаружено — это **прямое
количественное подтверждение** того, что mGluR-каскад работает по
ожидаемому биофизическому принципу. Если функциональное преимущество
обнаружено для коротких пауз (3 сек) и затухает для длинных (10 сек) —
это **прямое подтверждение** части main-гипотезы ВКР: «след контекста
переживает прекращение стимуляции на время порядка астроцитарных
констант».

(Если результаты другие — записать честно. Негативный результат тоже
ценен и войдёт в текст ВКР как направление для дальнейших
исследований.)

### Файлы

- `scripts/etap_5_a_test.py` — скрипт эксперимента;
- `results/etap_5_a_test/a_test_results.json` — численные метрики;
- `results/etap_5_a_test/plot_silence_vs_metric.png` — главная иллюстрация;
- `results/etap_5_a_test/plot_a_astro_decay.png` — проверка модели;
- `results/etap_5_a_test/plot_psth_per_silence_*s.png` — три PSTH-плота.
```

---

## Шаг B3 — `.gitignore` и коммит

### B3.1 — `.gitignore` exception

Добавить в `.gitignore` после существующего блока для `etap_5_mgluR`:

```gitignore
# Этап 5 A_test — графики и численные результаты для главы 3 ВКР
!results/etap_5_a_test/
results/etap_5_a_test/*.h5
```

PNG и JSON попадают в индекс git, HDF5 (если будет) — нет.

### B3.2 — Атомарный коммит

```
etap-5: add A_test experiment for functional mGluR validation
```

В теле коммита (на английском):
- `scripts/etap_5_a_test.py`: 6-run sweep over silence_duration ∈ {3, 6, 10} s
  × {mGluR, Heaviside}, measures three metrics: time-to-90%-w_eff in
  phase 3, residual a_astro at phase 3 onset, E-rate ratio phase 3/phase 1.
- Direct step()-loop data collection (NetworkMonitor RingBuffer is too
  small for full 28-35s runs).
- `results/etap_5_a_test/`: JSON results + 5 figures
  (silence_vs_metric, a_astro_decay, three PSTHs).
- `REPORT_etap_5.md`: new section "A_test эксперимент" with results
  table and interpretation.
- `.gitignore`: exception for `results/etap_5_a_test/{*.png,*.json}`.

---

## Что НЕ делать

Категорически:

- не править `astrocytes/astrocyte.py`, `network/acm_snn.py`, конфиги,
  тесты, `baseline_metrics.json`;
- не вводить sweep по `τ_rise` или `τ_decay` (это работа главы 4 ВКР);
- не делать прогоны на других `seed` (только seed=42);
- не делать прогоны без `learn=True` (отключение STDP — отдельный
  вопрос исследования);
- не использовать `NetworkMonitor` для сбора истории (см. почему — в
  отчёте Этапа 5);
- не делать `git push`, не сливать в `main`;
- не делать «попутных» оптимизаций;
- не запускать `pytest -m regression` (этот эксперимент не должен
  ничего регрессить — он не трогает код).

Допустимые правки:

- создание `scripts/etap_5_a_test.py`;
- создание `results/etap_5_a_test/` и его наполнения;
- расширение `REPORT_etap_5.md`;
- обновление `.gitignore`.

---

## Критерии приёмки

- [ ] `scripts/etap_5_a_test.py` создан и выполняется без ошибок;
- [ ] 6 прогонов завершились (3 длины × 2 конфигурации);
- [ ] `results/etap_5_a_test/a_test_results.json` содержит все 6
      результатов с тремя метриками каждый;
- [ ] `results/etap_5_a_test/plot_silence_vs_metric.png` создан;
- [ ] `results/etap_5_a_test/plot_a_astro_decay.png` создан;
- [ ] `results/etap_5_a_test/plot_psth_per_silence_*s.png` — три файла;
- [ ] `REPORT_etap_5.md` расширен новой секцией с заполненной
      таблицей и интерпретацией всех трёх метрик;
- [ ] `.gitignore` обновлён;
- [ ] один атомарный коммит создан;
- [ ] push не сделан.

---

## Если что-то пошло не так

Любая из ситуаций ниже — **повод остановиться и сообщить пользователю**:

- helper'ы для генерации pattern_A в `experiments/acm_vs_snn.py`
  не выделены и их выделение требует существенной правки —
  обсудить, где провести границу между «выделить helper» и
  «скопировать минимум»;
- какой-то прогон даёт `nan` или `inf` — численная нестабильность,
  разбираться;
- для Heaviside `a_astro_at_onset_phase3` не равно 0 — это сигнал, что
  где-то есть утечка состояния; разбираться;
- для всех трёх длин паузы `time_to_90pct_weff_phase3_ms` идентично
  для mGluR и Heaviside (с точностью 1e-3) — что-то не так в
  изоляции эксперимента; разбираться;
- наблюдаемое `a_astro_at_onset_phase3` радикально расходится с
  теоретическим (на порядок и более) — нужно разбираться, не баг ли
  это в нормировке mGluR-уравнений;
- больше 4 рабочих часов потрачено — обсудить;
- внутренние конфликты в задании.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения.
Все изменения требований идут через пользователя в чат.*
