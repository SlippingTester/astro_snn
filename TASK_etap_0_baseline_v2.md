# TASK: Этап 0 — Подготовка и фиксация baseline (v2, часть B)

**Стадия плана:** Этап 0, часть B (см. `План_внедрения_изменений_ACM-SNN__1_.md`).
**Версия:** v2 — переписано после выполнения части A и анализа отчёта `REPORT_etap_0_recon.md`.
**Длительность:** 1 рабочий день (включая ~25–30 мин чистого прогона на CPU).
**Ветка:** `gpu-migration` (создаётся в шаге 1 от `feature_dynamic_synapse`).
**Контекст:** см. `CLAUDE.md` в корне репозитория.

---

## Что изменилось в v2 относительно исходного задания

После выполнения части A (разведки) обнаружились следующие факты, потребовавшие пересмотра задания:

1. **Текущий код не соответствует НИР-таблице 4.3.** В `default_config2.yaml`
   стоят параметры эксп. 5.2v3 (`alpha=10`, симметричный STDP), а в
   `acm_vs_snn.py` зашиты дополнительные override'ы 5.2v3 (`conn_prob=0.8`,
   `use_sigmoid=true`, `dynamic_gap=true`). Числа `25.9 / 17.2 / 0.526 /
   0.332` из таблицы 4.3 НИР воспроизводятся **другим** конфигом, которого
   в репозитории сейчас нет.
2. **Решение пользователя:** baseline эксперимента — это эволюционировавшая
   конфигурация со следующими параметрами: `alpha=10`, `input_conn_prob=0.8`,
   `use_sigmoid=false` (Хевисайд), `overlap_sigma=0.0` (перекрытие доменов
   выключено), `dynamic_gap=true`. Сравнение с НИР-таблицей 4.3
   **исключается** из задания. Числа НИР остаются историческим референсом
   для текста ВКР, но не являются регрессионной мишенью.
3. **Базовая ветка для ветвления — `feature_dynamic_synapse`**, а не `main`
   (см. часть A, раздел 7). Содержательное состояние кода соответствует
   именно `feature_dynamic_synapse`.
4. **Все override'ы из `acm_vs_snn.py` переезжают в YAML.** В скрипте
   остаётся только различие `gamma=2.0` (ACM-SNN) vs `gamma=0.0`
   (SNN baseline).
5. **Дополнительный шаг — уборка индекса git.** В индексе сейчас лежат
   ~44 PNG из `results/` и `results_archive/`, а также `__pycache__/`.
   После добавления `.gitignore` это надо удалить из индекса (но не с диска)
   отдельным коммитом до baseline-коммита.
6. **Реальные провалы тестов — не правим в Этапе 0.** 3 теста
   (`test_synapse_forward`, `test_synapse_mask`, `test_modulation_with_synapse`)
   провалены из-за устаревших ожиданий мгновенного синапса. Помечаем
   `# TODO(claude-code)` в коде, упоминаем в отчёте, не правим.

---

## Цели части B

1. Подготовить ветку `gpu-migration` от `feature_dynamic_synapse`.
2. Положить в репозиторий ключевые документы.
3. Создать `configs/baseline.yaml` с зафиксированной целевой конфигурацией.
4. Привести `experiments/acm_vs_snn.py` к виду «читает baseline.yaml,
   override только `gamma` для контрольной сети».
5. Зафиксировать численный baseline в `baseline_metrics.json`.
6. Создать регрессионные тесты двух уровней.
7. Прибраться в индексе git и подготовить инфраструктуру воспроизводимости.

---

## Шаг 1 — Ветка

- Текущая локальная ветка: `feature_dynamic_synapse` (подтверждено в части A).
- Создать `gpu-migration` от `feature_dynamic_synapse`:
  ```bash
  git checkout feature_dynamic_synapse
  git pull --ff-only            # подтянуть, если есть отставание от origin
  git checkout -b gpu-migration
  ```
- Все последующие коммиты — на `gpu-migration`.
- В `main` ничего не сливается без явного указания пользователя.
- В `REPORT_etap_0.md` явно зафиксировать: «`gpu-migration` создана от
  `feature_dynamic_synapse@<sha>`, который содержит коммиты A, B, C сверх
  `main`».

---

## Шаг 2 — Документы в репозитории

В корне репозитория должны лежать (untracked → tracked) следующие файлы:

| Файл | Текущее состояние (по части A) | Действие |
|------|-------------------------------|----------|
| `CLAUDE.md` | untracked, лежит в корне | `git add` |
| `ТЗ_Мониторинг_Волна1.md` | untracked, лежит в корне | `git add` |
| `План_внедрения_изменений_ACM-SNN (1).md` | untracked | `git add`. Имя файла оставить как есть (пробелы и скобки), не переименовывать. |
| `documents/` | untracked, целая директория | `git add documents/` (вся директория целиком, рекурсивно) |
| `TASK_etap_0_baseline.md` (старая версия) | untracked | **не добавлять**. Оставить только локально. |
| `TASK_etap_0_baseline_v2.md` (этот документ) | untracked | `git add` |

Если содержимое какого-то файла отличается от свежего, переданного пользователем — **не перезаписывать молча**, отметить расхождение в `REPORT_etap_0.md` и спросить.

---

## Шаг 3 — `.gitignore` и уборка индекса

### 3.1. Создать `.gitignore` в корне репозитория

Минимальный набор:

```gitignore
# Python
__pycache__/
*.pyc
*.pyo

# Virtual environments
.venv/
venv/
env/

# IDE
.idea/
.vscode/

# OS
.DS_Store
Thumbs.db

# Project artifacts
results/
results_archive/
*.h5
*.png
*.svg
*.pdf
*.pt
*.pth
*.npz

# pytest
.pytest_cache/

# Build
*.egg-info/
build/
dist/

# Claude
.claude/
```

**Исключение:** `baseline_metrics.json` лежит в индексе git, не в `.gitignore`.

### 3.2. Удалить из индекса то, что туда попало случайно

После создания `.gitignore` — выполнить:

```bash
git rm -r --cached results/ results_archive/ __pycache__/ .pytest_cache/ .claude/ 2>/dev/null || true
# найти любые забытые .pyc файлы
git ls-files | grep -E '\.(pyc|pyo)$' | xargs -r git rm --cached 2>/dev/null || true
```

Флаг `--cached` означает: удалить из индекса git, **оставить на диске**. Это
безопасно, файлы не теряются, просто перестают отслеживаться.

### 3.3. Атомарный коммит

```
chore: add .gitignore and untrack generated artifacts
```

В теле коммита перечислить, какие пути убраны из индекса и сколько примерно
файлов это затронуло.

**Это первый коммит на ветке `gpu-migration`.** Документы из шага 2
коммитятся отдельным коммитом до или после — на твоё усмотрение, но **не в
один коммит с .gitignore-уборкой**.

---

## Шаг 4 — `requirements.txt`

Текущий файл (подтверждено в части A) валиден и достаточен:

```
torch>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
pyyaml>=6.0
h5py>=3.8.0
pytest>=7.0.0
```

Действие: **не трогать**. Если его не оказалось в индексе git — добавить.

---

## Шаг 5 — Создать `configs/baseline.yaml`

### 5.1. Содержание

Скопировать `configs/default_config2.yaml` в `configs/baseline.yaml` и
**внести ровно эти отличия**:

| Ключ | `default_config2.yaml` | `baseline.yaml` |
|------|------------------------|-----------------|
| `astrocytes.use_sigmoid` | `true` | **`false`** |
| `astrocytes.overlap_sigma` | `0.0` (если присутствует) | **`0.0`** (явно) |
| `astrocytes.gap_junction.dynamic_gap` | `false` | **`true`** |
| `_override_input_conn_prob` (новый ключ верхнего уровня) | (отсутствует) | **`0.8`** |

Все остальные ключи — оставить точно такими, какие они в `default_config2.yaml`.

В начало файла добавить YAML-комментарий-шапку:

```yaml
# Baseline configuration for the canonical ACM-SNN experiment.
#
# Этот конфиг — эталон, от которого пляшут все будущие эксперименты.
# Любые модификации требуют явного решения и обновления baseline_metrics.json.
#
# Отличия от configs/default_config2.yaml:
#   - astrocytes.use_sigmoid:           false  (Хевисайд вместо сигмоиды)
#   - astrocytes.overlap_sigma:           0.0  (перекрытие доменов выключено)
#   - astrocytes.gap_junction.dynamic_gap: true (динамическая проводимость
#                                                gap junctions)
#   - _override_input_conn_prob:          0.8  (плотный вход, как в
#                                                эксп. 5.2v3 НИР)
#
# Параметры выбраны на Этапе 0 преддипломной практики как «эволюционная
# точка отсчёта»: они отражают актуальное состояние модели после серии
# экспериментов 5.x НИР, а не оригинальную конфигурацию эксп. 5.2.
```

### 5.2. Проверить, как `_override_input_conn_prob` фактически считывается

Прежде чем класть `_override_input_conn_prob: 0.8` в YAML, **обязательно
проверить**, как сейчас этот override попадает в `ACMSNNNetwork`:

- посмотреть `network/acm_snn.py` строки 138–162 (где обрабатываются
  override'ы);
- определить, читаются ли override'ы как ключи словаря `config` или как
  атрибуты объекта (`network._override_input_conn_prob = ...`);
- если они читаются как ключи словаря — всё ок, конфиг с
  `_override_input_conn_prob: 0.8` сработает «из коробки»;
- если они читаются как атрибуты объекта — после создания сети в
  `experiments/acm_vs_snn.py` придётся оставить минимальный блок:
  ```python
  override = config.get('_override_input_conn_prob')
  if override is not None:
      network._override_input_conn_prob = override
  ```
  Этот блок — компромисс с текущим архитектурным долгом, не правка
  поведения.

В отчёте `REPORT_etap_0.md` явно зафиксировать выбранный путь.

---

## Шаг 6 — Поправить `experiments/acm_vs_snn.py`

### 6.1. Что должно остаться

После правки скрипт должен:

1. читать конфиг через `load_config('configs/baseline.yaml')`;
2. фиксировать seed (`torch.manual_seed`) перед каждой инстанциацией сети,
   как сейчас;
3. создавать ACM-SNN из baseline-конфига **без правок**;
4. создавать SNN baseline из baseline-конфига с **единственным** override:
   `cfg_snn['astrocytes']['gamma'] = 0.0`;
5. запускать обе сети на одинаковом входе по сценарию A→B→A→silence
   (10s каждая фаза, Пуассоновский вход 50 Гц);
6. сохранять метрики обеих сетей в `baseline_metrics.json` (см. шаг 7).

### 6.2. Что нужно убрать

Все эти строки удаляются:

```python
base_config["_override_input_conn_prob"] = 0.8         # переехало в YAML
base_config["astrocytes"]["use_sigmoid"] = True        # в YAML стоит false
cfg_acm["astrocytes"]["gap_junction"]["dynamic_gap"] = True   # в YAML true
cfg_snn["astrocytes"]["gap_junction"]["dynamic_gap"] = True   # в YAML true
cfg_acm["astrocytes"]["gamma"] = 2.0                          # в YAML 2.0
```

### 6.3. Что нужно добавить

После прогона обеих сетей — блок сохранения в JSON:

```python
import json
import hashlib
import sys
import platform
import subprocess

def _file_sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()

def _git_sha():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True
        ).strip()
    except Exception:
        return 'unknown'

baseline = {
    "experiment": "baseline_v1_acm_vs_snn",
    "scenario": "pattern_A_10s -> pattern_B_10s -> pattern_A_10s -> silence_10s",
    "input_type": "poisson_50Hz",
    "config_path": "configs/baseline.yaml",
    "config_sha256": _file_sha256("../configs/baseline.yaml"),
    "git_commit": _git_sha(),
    "python_version": sys.version.split()[0],
    "torch_version": torch.__version__,
    "platform": platform.platform(),
    "seed": 42,
    "duration_ms": 40000,
    "n_steps": 400000,
    "wall_time_seconds": round(t_end - t_start, 3),
    "metrics": {
        "acm_snn": {
            "e_rate_hz": float(e_rate_acm),
            "i_rate_hz": float(i_rate_acm),
            "ca_max": float(ca_max_acm),
            "ca_mean_steady": float(ca_mean_steady_acm),
            "w_eff_min": float(w_eff_min_acm),
            "w_eff_max": float(w_eff_max_acm),
            "w_eff_amplitude": float(w_eff_max_acm - w_eff_min_acm),
            "w_base_mean": float(w_base_mean_acm),
            "w_base_std": float(w_base_std_acm),
        },
        "snn_baseline": {
            # точно те же поля
        },
    },
}
out_path = Path("../baseline_metrics.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(baseline, f, indent=2, ensure_ascii=False)
print(f"Saved baseline to {out_path.resolve()}")
```

Где-то в скрипте до этого должны быть собраны переменные:

- `e_rate_acm` / `e_rate_snn` — средняя частота спайков E-нейронов за весь
  прогон, Гц;
- `i_rate_acm` / `i_rate_snn` — то же для I-нейронов;
- `ca_max_acm` / `ca_max_snn` — максимум `[Ca²⁺]` за весь прогон,
  усреднённый по астроцитам;
- `ca_mean_steady_acm` / `ca_mean_steady_snn` — среднее `[Ca²⁺]` в окне
  «установившийся режим» (последние 5 секунд активной фазы, до начала
  silence);
- `w_eff_min_acm` / `w_eff_max_acm` — минимум и максимум среднего `w_eff`
  по сети за весь прогон;
- `w_base_mean_acm` / `w_base_std_acm` — финальное среднее и std `w_base`
  E→E связей.

Если каких-то из этих величин в скрипте сейчас нет — **добавить инструментирование**
без изменения алгоритма. Все вычисления на пост-обработке существующих
тензоров `history`, никаких новых вызовов `forward()`.

### 6.4. Время прогона и проверка детерминизма

После правки — выполнить **три прогона подряд** с одним seed=42:

```bash
cd experiments && \
python acm_vs_snn.py && \
mv ../baseline_metrics.json ../baseline_metrics_run1.json && \
python acm_vs_snn.py && \
mv ../baseline_metrics.json ../baseline_metrics_run2.json && \
python acm_vs_snn.py && \
mv ../baseline_metrics.json ../baseline_metrics_run3.json
```

Сравнить попарно файлы `run1`, `run2`, `run3` (по полю `metrics`,
исключая `wall_time_seconds`, `git_commit` и любые временные поля):

```python
import json
m1 = json.load(open("baseline_metrics_run1.json"))["metrics"]
m2 = json.load(open("baseline_metrics_run2.json"))["metrics"]
m3 = json.load(open("baseline_metrics_run3.json"))["metrics"]

for net in ("acm_snn", "snn_baseline"):
    for key in m1[net]:
        v1, v2, v3 = m1[net][key], m2[net][key], m3[net][key]
        max_diff = max(abs(v1-v2), abs(v2-v3), abs(v1-v3))
        assert max_diff < 1e-9, f"{net}.{key}: max_diff={max_diff}"

print("OK: all three runs identical within 1e-9")
```

**Если расхождение есть** — это означает недетерминизм. Возможные причины:

- где-то используется `torch.rand` без явного seed-восстановления между
  ACM и SNN прогонами в одном скрипте;
- numpy-операции с не-зафиксированным seed;
- недетерминизм самого PyTorch (хеш-таблицы, atomic операции).

В таком случае — **остановиться и сообщить пользователю**. Не сохранять
финальный `baseline_metrics.json` до устранения причины.

После трёх успешных идентичных прогонов: оставить `baseline_metrics_run1.json`
как `baseline_metrics.json`, удалить run2/run3.

---

## Шаг 7 — `tests/test_smoke.py`

Создать новый файл `tests/test_smoke.py` с двумя тестами:

### 7.1. `test_fast_smoke`

```python
import pytest
import torch
from utils.config import load_config
from network.acm_snn import ACMSNNNetwork

@pytest.mark.smoke
def test_fast_smoke():
    """Быстрая регрессия — 1000 шагов, ~2 секунды на CPU."""
    torch.manual_seed(42)
    config = load_config("configs/baseline.yaml")
    net = ACMSNNNetwork(config)

    # Симулируем 1000 шагов с детерминированным входом
    n_input = config["network"]["n_input"]
    input_spikes = torch.zeros(1000, n_input)
    # Подаём периодические спайки на первый нейрон входа
    input_spikes[::10, 0] = 1.0

    history = net.run(input_spikes, learn=True)

    # Эталоны зафиксированы по результатам первого прогона на
    # gpu-migration после Этапа 0. Все значения в float32.
    EXPECTED_V_FIRST_10 = [<заполнить после первого прогона>]
    EXPECTED_TOTAL_SPIKES_E = <заполнить после первого прогона>
    EXPECTED_W_EFF_MEAN = <заполнить после первого прогона>

    v0 = history["exc_v"][:, 0][:10].tolist()
    for i, (got, want) in enumerate(zip(v0, EXPECTED_V_FIRST_10)):
        assert abs(got - want) < 1e-6, f"v[0][{i}] mismatch: got={got}, want={want}"

    total_spikes_e = int(history["exc_spikes"].sum().item())
    assert total_spikes_e == EXPECTED_TOTAL_SPIKES_E, \
        f"total exc spikes: got={total_spikes_e}, want={EXPECTED_TOTAL_SPIKES_E}"

    w_eff_mean = float(history["w_eff_mean"][-1])
    assert abs(w_eff_mean - EXPECTED_W_EFF_MEAN) < 1e-6
```

**Заполнение эталонов:** прогнать тест один раз без assert'ов (закомментировав их),
записать значения, вписать в код, раскомментировать assert'ы, проверить, что тест проходит.

### 7.2. `test_full_regression`

```python
import json
from pathlib import Path
import pytest
import torch
from utils.config import load_config

@pytest.mark.regression
@pytest.mark.slow
def test_full_regression():
    """Полная регрессия — прогон acm_vs_snn.py и сравнение с baseline_metrics.json.
    
    Время выполнения: ~25–30 минут на CPU. Запускается явно: pytest -m regression.
    """
    baseline_path = Path("baseline_metrics.json")
    assert baseline_path.exists(), "baseline_metrics.json missing — run experiments/acm_vs_snn.py first"
    
    expected = json.loads(baseline_path.read_text())["metrics"]
    
    # Прогнать canonical experiment как импорт и собрать метрики.
    # Реализация: вынести из acm_vs_snn.py чистую функцию `run_canonical()`
    # которая возвращает dict с метриками. В __main__ блоке скрипта
    # эта функция вызывается и результат пишется в JSON.
    from experiments.acm_vs_snn import run_canonical
    
    actual = run_canonical(seed=42)
    
    TOLERANCE = 1e-6
    for net in ("acm_snn", "snn_baseline"):
        for key in expected[net]:
            v_exp = expected[net][key]
            v_act = actual[net][key]
            diff = abs(v_act - v_exp)
            rel = diff / max(abs(v_exp), 1e-12)
            assert diff < TOLERANCE or rel < TOLERANCE, \
                f"{net}.{key}: expected={v_exp}, actual={v_act}, diff={diff}, rel={rel}"
```

**Замечание про рефакторинг `acm_vs_snn.py`.** Тест требует, чтобы из
скрипта можно было импортировать функцию `run_canonical(seed) -> dict`.
Это требует минимальной реструктуризации: тело `__main__`-блока
завернуть в функцию `run_canonical(seed=42)`, возвращающую `dict` с
теми же полями, что в `baseline_metrics.json`. Графики и сохранение в
JSON — оставить под `if __name__ == "__main__":`. Это ровно тот
рефакторинг, который **разрешён** на Этапе 0, потому что не меняет
поведения симуляции.

---

## Шаг 8 — `pytest.ini` в корне репозитория

```ini
[pytest]
markers =
    smoke: fast regression tests, run on every commit (~5 sec)
    regression: full numerical regression, run before merging (~25 min)
    slow: long-running tests, excluded by default

addopts = -m "not regression and not slow"

testpaths = tests

# Чтобы относительные пути в тестах работали из корня
rootdir = .
```

Поведение:

- `pytest tests/` — гонит все тесты, кроме `regression` и `slow`. По умолчанию
  это smoke + остальные unit-тесты, где они проходят.
- `pytest tests/test_smoke.py -m smoke` — только fast smoke.
- `pytest tests/test_smoke.py -m regression` — только полная регрессия.
- `pytest tests/test_smoke.py -m "smoke or regression"` — оба теста.

---

## Шаг 9 — Прогон всего и подтверждение

Выполнить в строгом порядке:

```bash
# 1. Smoke-тест должен пройти быстро
pytest tests/test_smoke.py -m smoke -v --tb=short
# Ожидание: 1 passed, время < 5 секунд

# 2. Все остальные unit-тесты (без regression и slow)
# Ожидаются 3 «реальных» провала в test_synapse и test_astrocyte —
# это pre-existing условие, не правим. Все остальные должны пройти.
pytest tests/ -v --tb=short

# 3. Полный регресс — отдельно
pytest tests/test_smoke.py -m regression -v --tb=short
# Ожидание: 1 passed, время ~25–30 минут
```

Если шаги 1 или 3 проваливаются — **остановиться, сообщить пользователю**.
Шаг 2 может провалиться на 3 конкретных тестах (см. отчёт A) — это
ожидаемо.

---

## Шаг 10 — Атомарные коммиты

Все коммиты на ветке `gpu-migration`, push **не делаем**.

| Коммит | Сообщение | Что включает |
|--------|-----------|--------------|
| 1 | `chore: add .gitignore and untrack generated artifacts` | `.gitignore`, удаление из индекса `results/`, `results_archive/`, `__pycache__/`, `.pytest_cache/`, `.claude/` |
| 2 | `docs: add project documents and CLAUDE.md` | `CLAUDE.md`, `ТЗ_Мониторинг_Волна1.md`, `План_внедрения_изменений_ACM-SNN (1).md`, `documents/` целиком, `TASK_etap_0_baseline_v2.md` |
| 3 | `etap-0: introduce baseline.yaml and refactor canonical experiment` | `configs/baseline.yaml`, изменения в `experiments/acm_vs_snn.py` (читает baseline, exposed `run_canonical`), `requirements.txt` (если был не в индексе) |
| 4 | `etap-0: freeze baseline metrics and add regression tests` | `baseline_metrics.json`, `tests/test_smoke.py`, `pytest.ini` |
| 5 | `docs: add etap-0 completion report` | `REPORT_etap_0.md` |

Все сообщения коммитов — на английском, в imperative mood, первая строка ≤ 72 символов. Тело коммита может содержать русский текст в bullet-списке изменений.

---

## Шаг 11 — `REPORT_etap_0.md`

Положить в корень репозитория `REPORT_etap_0.md` на русском по структуре:

```markdown
# Отчёт по выполнению Этапа 0 (часть B)

## Что сделано
- [x] Создана ветка `gpu-migration` от `feature_dynamic_synapse@<sha>`
- [x] Документы добавлены в индекс git: ...
- [x] `.gitignore` создан, индекс почищен
- [x] `configs/baseline.yaml` создан, отличия от default_config2: ...
- [x] `experiments/acm_vs_snn.py` рефакторён: ...
- [x] `baseline_metrics.json` зафиксирован
- [x] `tests/test_smoke.py` создан с двумя тестами
- [x] `pytest.ini` создан
- [x] Все тесты прогнаны

## Канонический эксперимент

- Скрипт: `experiments/acm_vs_snn.py`
- Конфиг: `configs/baseline.yaml`
- Время прогона: <wall_time_seconds> сек
- Сценарий: A→B→A→silence, 10 секунд каждая фаза, Пуассон 50 Гц, seed=42

## Метрики baseline

| Метрика | ACM-SNN | SNN baseline |
|---------|---------|--------------|
| E rate, Hz | ... | ... |
| I rate, Hz | ... | ... |
| Ca²⁺ max | ... | ... |
| Ca²⁺ steady | ... | ... |
| w_eff range | ...→... | ...→... |
| w_base mean ± std | ... | ... |

## Проверка детерминизма

Три прогона подряд с seed=42: максимальное расхождение по всем метрикам — < 1e-9.

## Тесты

- `tests/test_smoke.py::test_fast_smoke`: <время> сек, PASS
- `tests/test_smoke.py::test_full_regression`: <время> сек, PASS
- `pytest tests/`: <X passed, Y failed> (Y = 3 ожидаемых pre-existing провала)

## Найденные дефекты (TODO для следующих этапов)

| Файл, строка | Проблема | TODO-комментарий | Этап решения |
|---|---|---|---|
| ... | ... | ... | ... |

## Решение по `_override_input_conn_prob`

(описать, как фактически считывается override — из dict или через
атрибут — и как реализовано в скрипте)

## Что НЕ сделано и почему

- 3 «реальных» провала в `test_synapse.py` и `test_astrocyte.py` —
  устаревшие ожидания мгновенного синапса. Помечены `# TODO(claude-code)`,
  будут починены в Этапе 1.
- 7 «инфраструктурных» провалов на `FileNotFoundError` — некритично,
  тесты алгоритмически проходят, падает только сохранение PNG.
- ... (другие случаи, если были)

## Готовность к Этапу 1

(да / нет / условно — с пояснением)
```

---

## Что НЕ делать в части B

Категорически:

- не править логику симуляции (нейроны, синапсы, астроциты, STDP, сетевой пайплайн);
- не чинить device-зависимость (это Этап 1);
- не убирать `.item()` из горячего пути (это Этап 2);
- не вводить батчи (это Этап 7);
- не добавлять зависимости вне списка из `CLAUDE.md`;
- не делать `git push`;
- не сливать в `main`;
- не править устаревшие тесты в `tests/test_synapse.py`, `tests/test_astrocyte.py`,
  `tests/test_integration*.py`, `tests/test_visualization.py` — оставить как есть,
  пометить TODO;
- не удалять с диска `results/` и `results_archive/` — только из индекса git;
- не менять числовое поведение — все правки `acm_vs_snn.py` должны быть
  семантически эквивалентны (вынос override'ов в YAML, рефакторинг
  `__main__` в функцию).

Допустимые правки в production-коде:

- **только** правки, требуемые шагом 5.2 (если `_override_input_conn_prob`
  читается через атрибут, а не словарь — оставить минимальный мостик в
  `acm_vs_snn.py`);
- добавление инструментирования в `acm_vs_snn.py` для сбора метрик
  (вычисления на пост-обработке тензоров `history`, без новых вызовов
  `forward()`);
- маркирование 3 устаревших тестов комментариями `# TODO(claude-code):
  outdated expectation for instantaneous synapse, fix in Этап 1`.

---

## Критерии приёмки

Часть B считается принятой, когда:

- [ ] ветка `gpu-migration` создана от `feature_dynamic_synapse` и активна;
- [ ] `CLAUDE.md`, `ТЗ_Мониторинг_Волна1.md`, `План_внедрения_изменений`,
      `documents/`, `TASK_etap_0_baseline_v2.md` лежат в индексе git;
- [ ] `.gitignore` создан и включает заявленный набор;
- [ ] `results/`, `results_archive/`, `__pycache__/`, `.pytest_cache/`, `.claude/`
      удалены из индекса git (но остались на диске);
- [ ] `requirements.txt` существует в индексе и валиден;
- [ ] `configs/baseline.yaml` создан с заявленными отличиями от
      `default_config2.yaml`;
- [ ] `experiments/acm_vs_snn.py` читает `configs/baseline.yaml`, override'ы
      убраны, единственный остающийся override — `gamma=0.0` для SNN baseline;
- [ ] из `acm_vs_snn.py` экспортируется `run_canonical(seed) -> dict`;
- [ ] `baseline_metrics.json` лежит в корне с заявленной структурой и заполненными числами;
- [ ] три прогона канонического эксперимента дали идентичные результаты
      (расхождение `< 1e-9`);
- [ ] `tests/test_smoke.py` существует с двумя тестами и правильными маркерами;
- [ ] эталоны в `test_fast_smoke` заполнены конкретными числами;
- [ ] `pytest.ini` создан;
- [ ] `pytest tests/test_smoke.py -m smoke` проходит за < 5 секунд;
- [ ] `pytest tests/test_smoke.py -m regression` проходит;
- [ ] 5 атомарных коммитов созданы согласно шагу 10, push не сделан;
- [ ] `REPORT_etap_0.md` лежит в индексе git, на русском, по структуре из шага 11;
- [ ] в отчёте явно описано, как фактически считывается
      `_override_input_conn_prob` (из dict или атрибут).

---

## Если что-то пошло не так

Любая из ситуаций ниже — **повод остановиться и сообщить пользователю**:

- ветка `feature_dynamic_synapse` не существует локально или отстала от origin;
- `_override_input_conn_prob` не считывается ни как ключ словаря, ни через
  атрибут — то есть текущая реализация требует более серьёзной
  модификации кода для поддержки этого override через YAML;
- три прогона с одним seed дают разные результаты, и источник недетерминизма
  не локализуется за час работы;
- любой из обязательных pytest-прогонов (`smoke`, `regression`) падает не из-за
  отсутствия импорта, а из-за реального assertion error;
- в индексе git обнаружены файлы, удаление которых может сломать что-то
  важное (например, `results_archive/` содержит исторические артефакты НИР,
  на которые ссылается ВКР);
- внутренние конфликты в задании.

В любом из этих случаев — отчёт в чат, остановка, ожидание указаний.

---

*Документ создан: май 2026 г. Не модифицировать в процессе выполнения. Все
изменения требований идут через пользователя в чат.*
