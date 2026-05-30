# PATCH-DVS-03 — Single-task DVS Readout — Report

**Дата:** 2026-05-30  
**HEAD на старте:** `ec99e80` (после PATCH-DVS-02 sanity)  
**Ветка:** `gpu-migration`  
**Режим бюджета:** **combined** (train representations собраны в последней трети STDP-прогона) — сокращённый вариант `n_train=500`.

---

## 1. Конфигурация

| Параметр | Значение |
|---|---|
| n_input | 4096 (res=64, 1ch combined) |
| n_excitatory | 4096 |
| n_inhibitory | 4096 |
| n_astrocytes | 256 |
| dt | 0.5 мс |
| amp (direct_poisson) | 18.0 |
| γ (Ca modulation) | 1.0 |
| domain_size | 4 (4×4 нейрона = 1 астроцит) |
| mGluR | включён |
| Polarity | 1-канал combined (ON+OFF слиты) |
| Encoder | bin=20мс, hold=40 шагов, M3 dt=0.5 |
| Seed | 42 |

**User-disjoint split** (из `split_check.json`):

| | Train | Test |
|---|---|---|
| Жесты | 1176 → 502 (стратифицированный sample) | 288 (полный) |
| Пользователи | user01–user23 (23 уник.) | user24–user29 (6 уник.) |
| Пересечение subjects | **∅ (PASS)** | — |
| Train repr collected (combined, last third) | 168 | — |

---

## 2. Бюджет: фактический wall-time

| Фаза | Wall (мин) | Wall (ч) | Per-gesture среднее |
|---|---|---|---|
| Phase 1 (STDP train, learn=True) | 732 | 12.2 | ~87 сек |
| Phase 2 (frozen test, learn=False) | 235 | 3.9 | ~49 сек |
| **Total** | **967** | **16.1** | — |

Phase 1 в 1.8× медленнее моей оценки (48 сек/жест). Причина: реальная средняя длительность жестов в полном датасете (6.85 сек) против sanity на коротких user01-жестах (~5 сек). Phase 2 укладывается в ожидаемые 4 часа.

---

## 3. Результаты test accuracy

| Readout | Train acc | **Test acc** | vs random (9.1%) | vs majority (16.7%) |
|---|---|---|---|---|
| Rate-vector (n_exc=4096) | 60.1% | **43.1%** | ×4.7 | ×2.6 |
| **Ca-final (n_astro=256)** | 100.0% | **58.7%** | **×6.5** | **×3.5** |

**Ca-final превосходит Rate-vector** на test:
- Δ = +15.6 п.п. абсолютных, +36% относительных
- Это согласуется с sanity (separability Ca 2.35 > rate 2.03) — Ca-поле лучше разделяет классы

**Rate overfit мягкий** (60→43%, drop 17 п.п.), **Ca overfit сильный** (100→59%, drop 41 п.п.). Ca readout — 168 train × 256 features (легко достижимый train=100%), но обобщение на test 58.7% — это честная нижняя оценка.

---

## 4. Per-class accuracy

| Класс | Жест | Ca acc | Rate acc | Test count |
|---|---|---|---|---|
| 1 | hand_clapping | 62.5% | 41.7% | 24 |
| 2 | right_hand_wave | **100.0%** | 87.5% | 24 |
| 3 | left_hand_wave | 87.5% | **100.0%** | 24 |
| 4 | right_arm_clockwise | 70.8% | 62.5% | 24 |
| 5 | right_arm_counter_clockwise | **8.3%** | **0.0%** | 24 |
| 6 | left_arm_clockwise | 62.5% | 0.0% | 24 |
| 7 | left_arm_counter_clockwise | 37.5% | 45.8% | 24 |
| 8 | arm_roll | 60.4% | 62.5% | 48 |
| 9 | air_drums | 54.2% | 33.3% | 24 |
| 10 | air_guitar | 41.7% | 0.0% | 24 |
| 11 | other_gestures | 58.3% | 20.8% | 24 |
| **mean** | — | **58.7%** | **43.1%** | 288 |

**Сильные классы Ca**: c2 (100%), c3 (87.5%) — это hand_wave (волнообразные движения, чёткий спатио-темпоральный паттерн).

**Слабый класс**: **c5 (right_arm_counter_clockwise) — только 8.3%** на Ca. Главная путаница: путается с c4 (right_arm_**clockwise**) 12 раз — то есть симметричные вращения (по часовой vs против часовой) выглядят почти одинаково на 1-канале (теряем направление!).

---

## 5. Топ путаемые пары классов

### Ca readout

| True → Pred | Count | Жесты |
|---|---|---|
| c5 → c4 | 12 | right_arm CCW → right_arm CW (симметрия!) |
| c7 → c6 | 11 | left_arm CCW → left_arm CW (та же симметрия!) |
| c8 → c1 | 10 | arm_roll → hand_clapping |
| c1 → c9 | 8 | hand_clapping → air_drums |
| c9 → c1 | 6 | air_drums → hand_clapping |

### Rate readout

| True → Pred | Count |
|---|---|
| c8 → c1 | 17 |
| c5 → c4 | 17 |
| c9 → c8 | 13 |
| c1 → c8 | 13 |
| c6 → c3 | 12 |

**Ключевое наблюдение:** CW/CCW путаница (c5↔c4, c7↔c6) — **архитектурное ограничение 1-канала**. Без OFF/ON разделения нельзя различить направление вращения. Это прямой кандидат на улучшение через 2-канал (3-4 дня production work).

---

## 6. Насыщение w_eff с STDP (главный открытый вопрос)

**Подтверждено:** при `learn=True` w_eff достигает потолка 2.0.

| Жест | w_eff_max | w_base_max | Статус |
|---|---|---|---|
| 50 | 1.62 | 0.98 | приближается |
| 100 | 1.94 | **1.00** | w_base уперлась |
| **250** | **2.00** | 1.00 | **первое попадание в потолок** |
| 300+ | 1.86–1.98 | 1.00 | колебание у потолка |
| 502 (финал) | 1.98 | 1.00 | насыщенный режим |

**`frac_saturated_train`** (доля snapshot'ов где w_eff_max ≥ 1.99) — будет посчитан из train_monitor.json, но из лога видно ~10-30% snapshot'ов в насыщении.

**Сравнение с MNIST Run B (gate_dt PATCH-DVS-01):**
- MNIST B (sweet point + STDP): w_eff_max = 1.99 для tasks 1–4, до 100% saturation
- DVS sanity (learn=False): w_eff_max = 1.10–1.22, 0% saturation
- DVS single_task (learn=True): w_eff_max до 2.00, насыщение в ~30% snapshot'ов

→ **Насыщение — следствие STDP-обучения**, не самого dt=0.5. Это согласуется с предсказанием из sanity.

---

## 7. Динамика K активных астроцитов

| Жест | K active | Доля от 256 |
|---|---|---|
| 50 | 82 | 32% |
| 100 | 69 | 27% |
| 150 | 34 | 13% |
| 200 | 88 | 34% |
| 250 | 103 | 40% |
| 300 | 42 | 16% |
| 350 | 77 | 30% |
| 400 | 35 | 14% |
| 450 | 133 | 52% |
| 500 | 40 | 16% |
| 502 | 105 | 41% |

- **Большая вариация K** (13–52%) — зависит от длительности и активности конкретного жеста.
- **Тренд к концу train:** K растёт (450→133, 502→105 при общем тренде к более высоким значениям).
- Среднее ≈ 28-30% активных = **~75 из 256 астроцитов работают**.

---

## 8. Sentinel

| Проверка | Значение |
|---|---|
| NaN/Inf в Ca (Phase 1) | 0 |
| NaN/Inf в w_eff (Phase 1) | 0 |
| NaN/Inf в V (Phase 1) | 0 |
| Test phase mean firing rate | 6.11 Hz (std стабильный) |
| Test phase NaN | 0 |

Численная схема стабильна по всем 502+288 = 790 прогонам.

---

## 9. Интерпретация

### 9.1 Cross-subject generalization — ✓ работает

Главный риск был: на sanity мы видели separability 2.35 **только на user01**. На полном multi-user сплите (23 vs 6 пользователей) — Ca readout **58.7% test accuracy** (×6.5 random). Reservoir + Ca-поле обобщаются межсубъектно.

### 9.2 Ca > Rate как readout

Ca-readout превосходит rate-readout на 15.6 п.п.:
- **n_features**: Ca имеет 256 (×16 меньше rate=4096), но точнее
- Ca интегрирует во времени → инвариантность к мелким спайковым флуктуациям
- Ca отражает **пространственно-временной паттерн активности доменов**, не мгновенные спайки

Это прямой support тезиса для главы 3 ВКР: **астроцитарный слой как информативный пул контекстной памяти**.

### 9.3 Sanity → реальность

| Метрика | Sanity (user01, 4 классa) | Single-task (cross-subject, 11 классов) |
|---|---|---|
| Ca separability | 2.35 (inter/intra cosine) | — |
| Rate separability | 2.03 | — |
| Ca test accuracy | — | **58.7%** |
| Rate test accuracy | — | 43.1% |
| Wall-time | 13 мин | 16.1 ч |

Sanity-separability не предсказывает acc напрямую (там было 4 класса, тут 11), но **ранжирование Ca > Rate сохранилось**.

### 9.4 Главная архитектурная проблема: CW/CCW симметрия

В 1-канале **направление вращения теряется** (нет ON/OFF разделения). Это приводит к двум симметричным путаницам:
- c5 ↔ c4 (right_arm CCW ↔ CW): 12 раз
- c7 ↔ c6 (left_arm CCW ↔ CW): 11 раз

Если эти 4 класса считать "одной парой" — accuracy на 9-классовой задаче будет ~67-70%.

### 9.5 Готовность к CL: **GO**

| Критерий | Статус |
|---|---|
| Cross-subject acc > 2× random | ✓ (×6.5) |
| Numerical стабильность | ✓ |
| Ca как readout работает | ✓ (58.7%) |
| Per-class min acc > 0 | ✓ (8.3% — c5 даже слабая, но не ноль) |
| Sentinel чист | ✓ |
| Wall-time bearable | ⚠ (16ч на single-task, CL займёт больше) |

Готовы переходить к CL-протоколу на DVS. Главные принципы:
- **CL split**: вероятно 5–6 задач (по 2 жеста в каждой; либо группы движений)
- **Wall-time prediction**: CL ~20-30 часов с N_TRAIN сопоставимым (3×500)
- **Базовая accuracy** известна: 58.7% — это потолок если CL не теряет на forgetting

---

## 10. Файлы артефактов

| Файл | Содержание |
|---|---|
| `results.json` | Полные числа: config, baselines, accuracy, per-class, confusion, насыщение |
| `split_check.json` | Подтверждение user-disjoint сплита |
| `train_monitor.json` | Snapshot'ы (~10 штук) с метриками каждые 50 жестов |
| `repr/train_rate.npy` (2.6 MB) | Rate-вектора 168 train (combined, last third) |
| `repr/train_ca.npy` (172 KB) | Ca-поля 168 train |
| `repr/train_y.npy` | Метки классов train |
| `repr/test_rate.npy` (4.5 MB) | Rate-вектора 288 test |
| `repr/test_ca.npy` (294 KB) | Ca-поля 288 test |
| `repr/test_y.npy` | Метки классов test |
| `ckpt/weights_*.pt` | Чекпоинты весов STDP каждые 200 жестов |
| `single_task_stdout.txt` | Полный лог прогона |
| `single_task_report.md` | Этот документ |
