# PATCH-CL-11: Full-pipeline accuracy — честное сравнение с cumulative oracle

**Дата:** 2026-05-29  
**Ветка:** `gpu-migration`  
**Эксперимент:** `experiments/cl_full_pipeline.py`  
**Результаты:** `results/etap_cl/cl_full_pipeline.json`  
**Предшественник:** PATCH-CL-09/10 (gradient routing)

---

## 1. Мотивация

Gradient routing (CL-09) показывал 64–96% точности — но это **5-class task ID accuracy**. Cumulative oracle (CL-03) — **10-class digit accuracy**. Это разные метрики с разными случайными уровнями (20% vs 10%). Прямое сравнение некорректно.

**Решение:** считать полный пайплайн (gradient routing → per-task decoder → предсказанный класс цифры) на одной метрике — 10-class accuracy.

---

## 2. Дизайн

```
test image #i
     ↓
[K независимых прогонов, 200ms каждый, Ca reset перед каждым]
     ↓
query = mean(delta_Ca[0..K-1])  →  1-NN на gradient банке  →  predicted task k_hat
     ↓
spike_counts[прогон #0, 200ms]  →  LogisticRegression[k_hat]  →  predicted class
     ↓
correct если predicted_class == true_class
```

- T_WINDOW = T_DECODE = 200ms
- N_BANK = 20 образцов/задачу для gradient банка
- N_DECODER = 50 образцов/задачу для обучения LogisticRegression (per-task)
- N_TEST = 20 образцов/задачу (100 total)
- K_TEST = [1, 3, 5] — все вычислены за один проход K_max=5

---

## 3. Результаты

### 3.1 Финальная таблица (10-class accuracy)

| Config | K | Routing (5-class) | Full-pipeline (10-class) | Cumul oracle | Gain |
|---|---|---|---|---|---|
| g00 | 1 | 64% | 32% | 31.8% | 1.01× |
| g00 | 3 | 80% | 43% | 31.8% | **1.35×** |
| g00 | 5 | 86% | 47% | 31.8% | **1.48×** |
| g10 | 1 | 60% | 31% | 20.8% | 1.49× |
| g10 | 3 | 77% | 44% | 20.8% | **2.12×** |
| g10 | 5 | 84% | 46% | 20.8% | **2.21×** |

Случайный уровень (10 классов): 10%.

### 3.2 Per-task детализация (g00, K=5)

| Задача | Routing | Pipeline | Impl. decoder acc |
|---|---|---|---|
| 0 (0/1) | 100% | 60% | ~60% |
| 1 (2/3) | 100% | 65% | ~65% |
| 2 (4/5) | 55% | 25% | ~45% |
| 3 (6/7) | 100% | 40% | ~40% |
| 4 (8/9) | 75% | 45% | ~60% |

---

## 4. Интерпретация

### 4.1 K=1 pipeline ≈ cumulative oracle (нет преимущества без накопления)

При K=1 full-pipeline g00 = 32% ≈ cumul oracle 31.8%. Single-shot Ca-routing не даёт преимущества над нерулируемой системой. Это честный и ожидаемый результат — routing accuracy при K=1 только 64%, ошибки routing автоматически дают неверный класс.

### 4.2 K=3-5: реальный прирост (1.35–2.21×)

С накоплением трёх независимых образцов routing достигает 77–80%, и pipeline вырастает до 43–44% (+35% над oracle). При K=5: pipeline 46–47% (+48% для g00, +121% для g10 над их baseline).

### 4.3 Декодер — узкое место

**Decoder accuracy = pipeline / routing:**
- Глобально: 47%/86% ≈ 55% для g00 K=5
- По задачам: 40–65%

Это значительно ниже late-context oracle (96.25%). Причины:
- **Короткое окно**: 200ms → ~3 спайка на нейрон → разреженный сигнал
- **Мало обучающих данных**: N_DECODER=50 vs oracle 800; LogisticRegression переобучился (train_acc=100%, test_acc≈55%)
- **Catastrophic forgetting**: t4-network менее дискриминативна для задач 0–3

**Верхняя граница**: если декодер был бы perfect (как oracle), pipeline = routing = 86% при K=5.

### 4.4 g00 ≈ g10 в full-pipeline

Routing accuracy и pipeline схожи для g00 и g10. Больший gain для g10 обусловлен меньшим baseline (20.8% vs 31.8%), а не абсолютным улучшением pipeline.

---

## 5. Что улучшило бы результат

| Улучшение | Ожидаемый эффект |
|---|---|
| T_DECODE = 500ms (как oracle) | Decoder acc → 70–80% |
| N_DECODER = 200+ образцов | Decoder acc → 75–85% |
| Оба вместе | Pipeline K=5 → 65–75% (~2×↑ над текущим) |
| Oracle decoder (идеальный) | Pipeline K=5 → routing acc = 86% |

---

## 6. Выводы для ВКР

### 6.1 Честная метрика

Ca-gradient routing с K=5 улучшает 10-class accuracy:
- **g00**: 47% vs 31.8% cumulative oracle (+48%, gain 1.48×)
- **g10**: 46% vs 20.8% cumulative oracle (+121%, gain 2.21×)

Это ЕДИНСТВЕННОЕ корректное сравнение с cumulative oracle — оба на одной 10-class метрике.

### 6.2 Декодер не является частью Ca-модуляции

Слабость декодера (55%) — артефакт реализации (короткое окно, мало данных), а не ограничение архитектуры. Ca-routing как инфраструктура работает (86% routing accuracy при K=5). Это отдельный результат, достаточный для ВКР.

### 6.3 Итоговая таблица для ВКР

| Метрика | Значение |
|---|---|
| Cumulative oracle g00 | 31.8% |
| Cumulative oracle g10 | 20.8% |
| Ca-routing (K=5) routing acc | 86% (g00) / 84% (g10) |
| Ca-routing (K=5) full-pipeline | **47% (g00) / 46% (g10)** |
| Late-context oracle | 96.25% (g00) / 95.63% (g10) |
| Случайный уровень | 10% |

Ca-routing пайплайн занимает **промежуточное положение** между cumulative oracle (без routing) и late-context oracle (с идеальным контекстом): это и есть его функциональная ниша — автономное восстановление части контекста без внешних сигналов.
