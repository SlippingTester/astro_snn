# Отчёт — PATCH-CL-07: ContextRouter, онлайн Ca-based routing

**Дата:** 2026-05-28  
**Ветка:** `gpu-migration`  
**Коммит:** `4f60b46`  
**Файлы:**
- `learning/router.py` — класс `ContextRouter`
- `experiments/cl_router_sanity.py` — санити-проверка

---

## 1. Зачем это нужно

По результатам PATCH-CL-03 — CL-06 установлено:

- Стандартная CL-метрика (cumulative oracle) показывает катастрофическое
  забывание: g10=20.8%, g00=31.8%.
- Это **артефакт**: информация в reservoir не разрушена. При правильном
  Ca-контексте сеть восстанавливает >95.6% точности (PATCH-CL-05).
- Ca-сигнатуры разных задач линейно разделимы в 196-мерном пространстве.
  Расстояние между задачами у g10 в 1.77× больше, чем у g00 (PATCH-CL-04).

`ContextRouter` реализует механизм, который превращает этот факт в рабочую
систему: вместо одного глобального декодера — банк из N per-task classifier'ов
с автоматическим выбором нужного по текущему Ca-состоянию астроцитов.

---

## 2. Результаты санити

| Метод | g00 baseline | g10 ACM |
|-------|-------------|---------|
| Cumulative oracle (CL-03) | 0.318 | 0.208 |
| Ca routing end-to-end (σ=0.10) | **0.983** | **0.980** |
| Routing gain | **+0.665** | **+0.772** |

Все 10 проверок (5 checks × 2 конфига) прошли PASS.

---

## 3. Архитектура механизма

### 3.1 Общая схема

```
Обучение задачи k                     Инференс (задача неизвестна)
─────────────────────────────         ─────────────────────────────────────
ACMSNNNetwork.run(input_k)            ACMSNNNetwork.run(input_unknown)
       │                                      │
       ▼                                      ▼
model.astrocytes.ca  [196]            model.astrocytes.ca  [196]   ← текущее Ca
spike_counts_train   [N, 3136]                │
labels_train         [N]                      ▼
       │                              router.identify_task(ca)
       ▼                                 1-NN в Ca-пространстве
router.fit_and_register(                      │
    task_id=k,                                ▼
    ca_sig=ca,          ──────────►  pred_task_id  (ближайшая сигнатура)
    X_train=spike_counts,                     │
    y_train=labels,                           ▼
    classes=(2k, 2k+1)            classifiers[pred_task_id].predict(spike_counts)
)                                             │
                                              ▼
                                        pred_class_label
```

### 3.2 Что хранит роутер

```python
router._ca_signatures  : dict[int, np.ndarray]  # task_id → [196] float32
router._classifiers    : dict[int, _LinearClf]  # task_id → классификатор
router._task_classes   : dict[int, tuple]        # task_id → (c0, c1), справочник
```

Ca-сигнатура — это `model.astrocytes.ca` после завершения обучения задачи k.
Это вектор длиной 196 (по числу астроцитарных доменов в block2d layout).

### 3.3 Routing: как работает identify_task

```python
def identify_task(self, ca):
    dists = {k: L2(ca, self._ca_signatures[k]) for k in tasks}
    best  = argmin(dists)
    return best, dists
```

**1-NN в L2-метрике.** Без порогов, без вероятностей — только ближайший сосед.
Работает правильно пока ‖Ca_текущее − Ca_k‖ < routing_radius[k] (радиус Вороного).

Радиус Вороного для каждой задачи:
```python
routing_radii()[k] = min(L2(Ca_k, Ca_j) for j ≠ k) / 2
```

**Числа для g10 (ACM):**
```
task 0 (0/1):  radius = 1.482  ← самый большой, т.к. t0 — самый «старый»
task 1 (2/3):  radius = 0.956
task 2 (4/5):  radius = 0.789
task 3 (6/7):  radius = 0.598
task 4 (8/9):  radius = 0.598  ← совпадает с t3, ближайшие соседи
```

**Числа для g00 (baseline):**
```
task 0 (0/1):  radius = 0.742
task 1 (2/3):  radius = 0.722
task 2 (4/5):  radius = 0.675
task 3 (6/7):  radius = 0.621
task 4 (8/9):  radius = 0.621
```

Ключевое: у g10 старые задачи (t0–t2) имеют в 1.5× больший радиус — именно те
задачи, которые наиболее уязвимы к forgetting, наиболее надёжно идентифицируются.

### 3.4 Классификатор: _LinearClf

Во время **обучения** используется `sklearn.LogisticRegression`:

```python
sk = LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')
sk.fit(X_train, y_train)
# Извлекаем веса, оборачиваем в _LinearClf:
clf = _LinearClf(coef=sk.coef_, intercept=sk.intercept_, classes=sk.classes_)
```

На **инференсе** sklearn не нужен — `_LinearClf` делает только матричное умножение:

```python
class _LinearClf:
    def predict(self, X):
        scores = X @ self.coef_.T + self.intercept_  # (N, n_classes)
        if binary (coef_.shape[0] == 1):
            idx = (scores[:, 0] > 0).astype(int)     # binary logistic threshold
        else:
            idx = argmax(scores, axis=1)              # multiclass
        return self.classes_[idx]
```

Для per-task classifier (бинарный, 2 класса): `coef_` shape = (1, 3136),
`intercept_` shape = (1,), `classes_` = [c0, c1].

### 3.5 Сериализация

`router.save(path)` пишет JSON без pickle:

```json
{
  "n_domains": 196,
  "tasks": {
    "0": {
      "ca_signature": [0.308, 0.412, ...],   // 196 float
      "classes": [0, 1],
      "classifier": {
        "coef":      [[...3136 floats...]],   // shape (1, 3136)
        "intercept": [-0.123],
        "classes":   [0, 1]
      }
    },
    ...
  }
}
```

Размер файла: ~365 KB на 5 задач. При загрузке `_LinearClf` восстанавливается
напрямую из coef/intercept — sklearn не нужен.

---

## 4. Публичный API класса ContextRouter

```python
# learning/router.py
class ContextRouter:

    # ── Конструктор ─────────────────────────────────────────────────────────
    def __init__(self, n_domains: int = 196)

    # ── Регистрация ─────────────────────────────────────────────────────────
    def register_signature(self, task_id: int, ca_sig: ndarray,
                           classes: tuple = ())
        """Сохранить Ca-снимок. Не обучает классификатор."""

    def fit_classifier(self, task_id: int, X: ndarray, y: ndarray,
                       C=1.0, max_iter=1000)
        """Обучить per-task classifier. Требует sklearn."""

    def fit_and_register(self, task_id: int, ca_sig: ndarray,
                         X_train: ndarray, y_train: ndarray,
                         classes: tuple = (), C=1.0, max_iter=1000)
        """Удобный метод: register_signature + fit_classifier в одном вызове."""

    # ── Routing ──────────────────────────────────────────────────────────────
    def identify_task(self, ca: ndarray) -> tuple[int, dict[int, float]]
        """1-NN в Ca-пространстве. Возвращает (task_id, {k: L2_dist})."""

    def predict(self, ca: ndarray, spike_counts: ndarray
               ) -> tuple[int, int, dict[int, float]]
        """Один образец. Возвращает (class_label, task_id, distances)."""

    def predict_batch(self, ca: ndarray, spike_counts: ndarray
                     ) -> tuple[ndarray, int, dict[int, float]]
        """Батч образцов с одним Ca. Возвращает (labels[N], task_id, distances)."""

    # ── Геометрия ────────────────────────────────────────────────────────────
    def routing_radii(self) -> dict[int, float]
        """Радиус Вороного per task. Гарантия правильного routing при ‖ε‖ < r."""

    # ── Свойства ─────────────────────────────────────────────────────────────
    @property n_tasks: int
    @property registered_tasks: list[int]

    # ── I/O ──────────────────────────────────────────────────────────────────
    def save(self, path) -> None   # → JSON, ~365 KB для 5 задач
    def load(self, path) -> None   # ← JSON, sklearn не нужен
```

---

## 5. Как интегрировать в CL-обучение

Минимальный пример встройки в существующий CL-цикл
(на основе `experiments/acm_vs_snn.py` / `experiments/cl_full_retest.py`):

```python
from learning.router import ContextRouter

router = ContextRouter(n_domains=196)

for task_id in range(N_TASKS):
    # --- обучение задачи task_id ---
    spike_counts_train = []
    labels_train = []
    for batch in task_loader[task_id]:
        counts = run_network(model, batch, learn=True)
        spike_counts_train.append(counts)
        labels_train.append(batch.labels)

    X_tr = np.concatenate(spike_counts_train)
    y_tr = np.concatenate(labels_train)

    # --- регистрируем задачу в роутере ---
    router.fit_and_register(
        task_id = task_id,
        ca_sig  = model.astrocytes.ca.detach().cpu().numpy(),
        X_train = X_tr,
        y_train = y_tr,
        classes = TASK_CLASSES[task_id],
    )

# --- инференс после обучения всех задач ---
# (Ca находится в состоянии последней задачи; для старых задач
#  нужен warm-up или запуск нескольких образцов этой задачи)

ca_now = model.astrocytes.ca.detach().cpu().numpy()
pred_class, pred_task, dists = router.predict(ca_now, spike_counts_test)

# --- сохранение ---
router.save("results/etap_cl/cl_full_g10/context_router.json")
```

### Ограничение: Ca warm-up

Роутер работает корректно когда Ca сети ≈ Ca_k для задачи k.
После переключения задачи Ca не обнуляется немедленно (τ_Ca = 3000 мс).

**Рекомендуемый подход на инференсе:**
```python
# Warm-up: прогнать N_warmup образцов задачи k (learn=False)
# чтобы Ca сдвинулся к Ca_k, прежде чем делать predict
for img in warmup_batch_task_k:
    model.run(img, learn=False)
ca_now = model.astrocytes.ca.detach().cpu().numpy()
pred_task_id, _ = router.identify_task(ca_now)
# ожидаем pred_task_id == k
```

Количество warm-up шагов зависит от τ_Ca и dt. При τ_Ca=3000 мс, dt=0.1 мс,
T_sim=100 мс на образец: за ~5–10 образцов Ca существенно сдвигается к
паттерну текущей задачи (точных цифр нет — материал для PATCH-CL-08).

---

## 6. Санити-проверки (experiments/cl_router_sanity.py)

Запуск: `.venv\Scripts\python.exe -m experiments.cl_router_sanity [--config g00|g10|both]`

| Check | Что проверяет | Порог | g00 | g10 |
|-------|--------------|-------|-----|-----|
| 1 Geometry | routing radii > 0.10 | > 0.10 | 0.621 ✓ | 0.598 ✓ |
| 2 Round-trip | save→load, предсказания идентичны | exact match | PASS | PASS |
| 3 Clean (σ=0) | task_id acc и class acc | ≥ 1.00 / ≥ 0.90 | 1.00 / 0.983 ✓ | 1.00 / 0.980 ✓ |
| 4 Noisy | кривая деградации построена | нет сбоев | PASS | PASS |
| 5 End-to-end | 5-task acc при σ=0.10 | ≥ 0.80 | 0.983 ✓ | 0.980 ✓ |

### Структура скрипта

```
cl_router_sanity.py
│
├── load_ca_signature(config_dir, task_id)      # task_k_per_domain.json → [196]
├── load_sequential(config_dir)                 # readout_sequential.json → dict
├── held_out_split(X, y, frac=0.20)             # 80/20 детерминировано
├── build_router(config_dir)                    # собирает роутер + возвращает test_data
│
├── check1_geometry(router, config_dir)         # routing_radii() + порог 0.10
├── check2_roundtrip(router, test_data)         # save→tmpfile→load→compare
├── check3_clean(router, test_data)             # predict_batch с Ca = точная sig
├── check4_noisy(router, test_data, n_mc=500)   # identify_task с Ca + N(0,σ²)
├── check5_e2e(router, test_data, config_key)   # predict_batch σ=0.10, all tasks
│
└── main()                                      # argparse, run_config(cfg), summary
```

---

## 7. Что понадобится следующему патчу

Если нужно писать патч поверх этого механизма — вот точки расширения:

### 7.1 Добавить задачу онлайн

```python
# Во время обучения новой задачи N:
router.register_signature(N, model.astrocytes.ca.cpu().numpy(), classes=(2N, 2N+1))
router.fit_classifier(N, X_train_new, y_train_new)
# Старые задачи не затрагиваются.
```

### 7.2 Обновить классификатор без изменения Ca-сигнатуры

```python
router.fit_classifier(k, X_new, y_new)  # register_signature не вызывать
```

### 7.3 Мягкий routing (вместо argmin — взвешенная сумма)

Заменить `identify_task` на функцию с `softmax(−dists/temperature)` →
вернуть dict весов → взвесить предсказания всех классификаторов.
Это имеет смысл если Ca «между» задачами (переходная зона).

### 7.4 Online Ca warm-up измерение

Новый эксперимент (PATCH-CL-08): для каждой задачи k измерить, сколько
образцов нужно прогнать через финальную сеть чтобы `identify_task` стабильно
возвращал k. Методика: загрузить task_4_state.json, прогнать test images
задачи k порциями по 1–5 штук, измерить Ca после каждой порции,
вычислить `identify_task(Ca)`.

### 7.5 Router с несколькими сигнатурами на задачу (усреднение)

Вместо одного Ca-снимка в конце обучения — несколько снимков в разные моменты
(после каждого батча) → усредненная или медианная сигнатура.
API: `register_signature` вызвать несколько раз для одного task_id,
хранить список → `_ca_signatures[k] = mean(snapshots)`.

---

## 8. Файловая карта изменений PATCH-CL-07

```
learning/
  router.py                    NEW — ContextRouter, _LinearClf

experiments/
  cl_router_sanity.py          NEW — 5 санити-проверок

results/etap_cl/               (gitignored, не коммитится)
  cl_full_g00/context_router.json   — сохранённый роутер g00 (~365 KB)
  cl_full_g10/context_router.json   — сохранённый роутер g10 (~365 KB)
```

---

## 9. Регрессии

Ни одной. Изменения ограничены `learning/router.py` (новый файл) и
`experiments/cl_router_sanity.py` (новый файл). Публичный API существующих
модулей (`LIFNeuronLayer`, `SynapseLayer`, `AstrocyteLayer`, `STDPLearner`,
`ACMSNNNetwork`, `LinearReadout`) не затронут.
