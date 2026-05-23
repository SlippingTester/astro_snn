# PATCH — Direct Poisson Injection (вариант B), topographic 1:4

**СТАТУС: УСЛОВНЫЙ / НАГОТОВЕ.**

Этот патч запускается ТОЛЬКО если параллельная проверка sweet-точек
(Claude Code, top-точки на всех 7 паттернах) **НЕ найдёт** точку,
активирующую 5-7 паттернов без лавины при текущей синаптической
архитектуре. Если хорошая точка найдена — Этап 8 закрывается БЕЗ
этого патча. Если не найдена — этот патч идёт следующим как финальный
архитектурный тест.

**Контекст:** 6 предыдущих подтверждений + topographic-через-синапс
(фаза 0 fail: 1 синапс/exc → сеть мертва). Идея: убрать слабую
input-синаптическую прослойку, подавать Poisson-драйв **прямо в
мембрану** exc/inh нейронов (вариант B). Сохраняет спайковую
стохастику, убирает проблему «один синапс структурно недостаточен».

**Решения студента (зафиксированы ранее):**
- Вариант B (Poisson прямо в нейрон, НЕ постоянный DC-ток)
- Топология сохраняется: topographic 1:4 для exc + 1:1 для inh
- 8×8 паттерны НЕ переделываются
- В ВКР описывается как сознательный переход к Gordleeva-style
  direct-injection архитектуре для проверки гипотезы в референсных
  условиях (НЕ как продолжение исходной ACM-SNN)

**Принцип отката:** direct-injection — отдельный режим через
конфиг-флаг. `baseline.yaml` и canonical pathway не трогаются.
Откат = не использовать флаг.

---

## R.0 — Расчётная база (из анализа на реальных параметрах LIF)

Exc-нейрон (baseline): v_rest=−65, v_th=−50, нужно ΔV=15 мВ;
τ_m=20мс, R=60МОм, t_ref=5мс, dt=0.1мс.

Приближённая модель среднего потенциала при Poisson-импульсах
амплитуды `a` (мВ) и частоты `rate` (Гц):
```
V_ss ≈ v_rest + a · τ_m · rate / 1000
```
Для ΔV_ss ∈ [15, 21] мВ (спайкинг ~15-20 Гц):
- **rate=110 Гц → a ≈ 6.8–9.5 мВ**
- rate=150 Гц → a ≈ 5.0–7.0 мВ

**Оговорка:** модель НЕ учитывает reset(−70)/refractory(5мс)/
рекуррент E→E. Reset+refractory тянут нужное `a` ВВЕРХ, рекуррент —
ВНИЗ. Точное значение — только эмпирически (фаза 0a).

---

## R.1 — Геометрия (как в PATCH_topographic, без изменений)

```
Пиксель (pi,pj), pi,pj∈[0,8) → input_idx = pi*8+pj
Exc 256 = 16×16. Inh 64 = 8×8. Астро-домен = 4×4 exc.

Topographic exc 1:4: пиксель (pi,pj) → 4 exc: (2pi+a,2pj+b)·, a,b∈{0,1}
                     exc_idx = (2pi+a)*16 + (2pj+b)
Topographic inh 1:1: пиксель (pi,pj) → inh_idx = pi*8+pj
Баланс домена: 16 exc + 4 inh = 4:1 ✅
```

**ВАЖНО (из geometry_note прошлого fail):** `domain_map` в
`astrocyte.py` линейный (`arange//16`), НЕ 4×4 блок. Для корректной
проверки локализации `expected_active_domains` вычислять через
**фактический** `domain_map` из astrocyte.py, не через идеальную
4×4-геометрию. Сначала прочитать реальный domain_map, потом строить
expected.

---

## R.2 — Реализация (минимальная правка, изолированная флагом)

### Конфиг-флаг
```yaml
_input_mode: "direct_poisson"   # отсутствие = старое поведение (синапсы)
_direct_poisson_amp: <float>    # амплитуда импульса a (мВ), задаётся в фазе 0a
```

### Механизм (в acm_snn.py / шаг интеграции)

При `_input_mode == "direct_poisson"`:
- input-синапсы `syn_input_exc`, `syn_input_inh` **не используются**
  (их вклад в i_syn обнуляется)
- На каждом шаге dt: для каждого активного пикселя генерируется
  Poisson-событие с вероятностью `rate*dt/1000`
- Событие пикселя (pi,pj) → **прямой скачок мембранного потенциала**
  `+a` мВ для:
  - его 4 topographic exc-нейронов
  - его 1 topographic inh-нейрона
- Неактивные пиксели → inactive_rate (фоновый низкий, те же 4+1 цели)
- Прямой скачок V реализуется как добавка к i_syn, эквивалентная
  ΔV=a: из `dv=(dt/τ_m)·(−(v−v_rest)+R·i_syn)` скачок ΔV=a за один
  шаг требует вклад `i_syn_inject = a·τ_m/(dt·R)` в этот шаг.
  (Либо прямое `v += a` для целевых нейронов на шаге события —
  выбрать реализацию, эквивалентную по динамике; задокументировать.)

**Точные имена буферов/способ инъекции — уточнить по коду
(lif.py forward, как i_syn складывается). Реализация должна быть
бит-в-бит нейтральной при отсутствии флага.**

### Юнит-тесты `tests/test_direct_poisson.py`
- `test_flag_off_regression_unaffected()` — без флага i_syn не меняется (smoke)
- `test_active_pixel_targets_4exc_1inh()` — событие пикселя бьёт ровно 4 exc + 1 inh
- `test_amp_produces_expected_dv()` — одиночное событие даёт ΔV≈a на цели
- `test_topographic_mapping_correct()` — pixel→exc/inh индексы по R.1

### Регрессия
`pytest -m regression` после правки — бит-в-бит (флаг не активен в
canonical). Если падает — правка задела default pathway, откат.

---

## R.3 — ФАЗА 0a: Калибровка амплитуды `a` (stop)

**Цель:** эмпирически найти `a`, при котором mean_exc ∈ [15,20] Гц
(аналитика приближённа, нужна проверка).

**Sweep:** a ∈ {4, 6, 8, 10, 12} мВ, фикс rate=110, паттерн X,
γ=2, STDP off, cue 10с, warmup 2с, window [6000,10000].

**JSON `directpoi.phase0a_calib`:** per a → mean_exc, mean_inh,
n_active, ca_max, a_astro_mean.

**Выбор:** `a*` = значение с mean_exc ближе всего к 17.5 Гц,
при условии mean_exc ∈ [12, 25]. Если ни одно a не даёт mean_exc в
[12,25] — расширить sweep (a ∈ {2,3,...,16}) ОДИН раз, либо STOP.

**Plot:** `directpoi_phase0a.png` — mean_exc(a), n_active(a),
ca_max(a), пороги.

**Бюджет:** 5 × 13с ≈ ~8 мин wall + правка/тесты ~25 мин.

**STOP.** Доложить sweep + выбранное `a*`. Без подтверждения —
не идти в 0b.

---

## R.4 — ФАЗА 0b: Sanity + локализация на a* (stop)

**Цель:** при найденном `a*` — работает ли сеть и **локализована**
ли активация (соответствует ли геометрии topographic).

**1 run:** паттерн X, a=a*, rate=110, γ=2, прочее как 0a.

**Замер:** mean_exc, mean_inh, n_active, a_astro_per_domain(16),
corr_astro_exc, **expected_active_domains** (через фактический
domain_map!), jaccard(observed, expected).

**JSON `directpoi.phase0b_sanity`** + plot `directpoi_phase0b.png`
(a_astro spatial / expected / X pattern).

**Критерии:**
- PASS: mean_exc∈[12,25], n_active∈[2,10], jaccard>0.5
- FAIL → STOP, откат, фиксируем результат (direct injection не
  даёт локализации — bottleneck глубже входа)

**Бюджет:** ~6 мин.

**STOP.**

---

## R.5 — ФАЗА 1: Spatial specificity X/A/0 (stop)

**Цель:** разные паттерны (разная density 23/34/50%) → разные
домены? Density-инвариантность, которой не было ни в одной
предыдущей конфигурации.

**3 runs:** X, A, 0; a=a*, rate=110, γ=2, без pretrain.

**Замер per pattern:** n_active, a_astro_per_domain,
expected (через domain_map), jaccard(obs,exp).
**Aggregate:** jaccard_XA/X0/A0, pearson_XA/X0/A0 (между a_astro).

**JSON `directpoi.phase1_spatial`** + plot 3×2.

**Критерии PASS:**
- Каждый паттерн n_active ∈ [2,12] (НЕ 0, НЕ 16 для всех трёх)
- jaccard(obs,exp) > 0.5 все три (геометрия предсказывает)
- jaccard между паттернами < 0.7 (разные паттерны → разные домены)

**STOP.** FAIL → откат, фиксируем. PASS → фаза 2.

**Бюджет:** ~6 мин.

---

## R.6 — ФАЗА 2: Δsep mini-test (финальный stop)

1. **Pretrain** direct-injection: 3 паттерна (X,A,0) ×150×200мс,
   shuffled, γ=0, STDP on, a=a*, rate=110. Сохранить w_base, imprints.
   (STDP действует на рекуррентные E→E — input теперь не синапс,
   но рекуррент остаётся обучаемым.)
2. **Post-pretrain drift:** n_active per pattern после pretrain.
3. **Δsep:** γ∈{0,2} × 3 паттерна × 2 reps, recall в [6000,10000],
   corr_target, corr_others.

**JSON `directpoi.phase2`:** pretrain stats, post drift,
delta_sep (sep_acm, sep_snn, delta, per pattern).

**Verdict:**
```json
"directpoi_verdict": {
  "result": "positive" | "inverted" | "neutral",
  "delta_sep_agg": <f>,
  "delta_sep_per_pattern": {"X","A","0"},
  "spatial_specificity_confirmed": <bool>,
  "chosen_amp": <a*>,
  "summary":
    - "direct_injection_rescues_consequence_1"  (Δsep>=+0.05)
    - "direct_injection_neutral"                (-0.02<Δsep<0.05)
    - "direct_injection_inverted_too"           (Δsep<=-0.02)
}
```

**Plots:** drift, delta_sep, a_astro_layout (X/A/0 post γ=2).

**Бюджет:** pretrain ~22мин + drift ~6мин + Δsep ~26мин ≈ ~55 мин.

**STOP — финал Этапа 8.**

---

## R.7 — Полный порядок и бюджет

```
[0] Правка acm_snn.py + тесты + регрессия     ~25 мин
[0a] Калибровка a                              ~8 мин  → STOP
[0b] Sanity+локализация на a*                  ~6 мин  → STOP
[1] Spatial specificity X/A/0                  ~6 мин  → STOP
[2] Δsep mini + verdict                        ~55 мин → STOP финал
```
**Worst case (все PASS): ~1.5-2 ч + правка. Любой FAIL → ранний откат.**

---

## R.8 — Чего НЕ делать

- НЕ трогать `baseline.yaml`/canonical (флаг изолирует)
- НЕ менять рекуррентные E→E/E→I/I→E (намеренно случайные —
  изолируем вклад ТОЛЬКО входной архитектуры)
- НЕ менять γ(0/2), ca_threshold, tau_ca, alpha, STDP-параметры
- НЕ переделывать паттерны (8×8)
- НЕ делать push в main
- FAIL на любой фазе → **откат, НЕ подкрутка**. Отрицательный
  результат («direct injection не спасает → bottleneck в
  рекуррентной бистабильности, не во входе») — валиден и ожидаем.

---

## R.9 — Коммиты

```
1. etap-8-impl: direct poisson injection mode + tests + regression
2. etap-8-impl: directpoi phase 0a amplitude calibration   [STOP]
3. etap-8-impl: directpoi phase 0b sanity+localization      [STOP]
4. etap-8-impl: directpoi phase 1 spatial specificity       [STOP]
5. etap-8-impl: directpoi phase 2 delta_sep + verdict        [STOP финал]
```

---

## R.10 — Чекпоинты

Каждый STOP — отчёт 8-10 строк: числа фазы, PASS/FAIL, выбранное a*
(после 0a), готовность к следующей фазе / необходимость отката.

Финал: directpoi_verdict + место в общей картине. Если `positive` —
вход БЫЛ bottleneck, это переворачивает Этап 8 (обсуждаем полный
прогон). Если `neutral`/`inverted` — финальное (7-е) подтверждение,
bottleneck в рекуррентной динамике, Этап 8 закрывается окончательно.

---

## R.11 — Финализация Этапа 8 (после этого патча, в любом исходе)

Дописать REPORT_etap_8_impl.md разделами: B.5, Pilot Revive,
Mini-sweep, bistability sweep, PSV, mini-B.3 v4, topographic (fail),
direct-injection (этот). Обновить выводы: N подтверждений,
уточнённое следствие 1 (Gordleeva-scale сеть необходима),
методологический вклад (картирование границ применимости механизма).
Финальная регрессия `pytest -m regression`.

---

*PATCH direct Poisson injection (вариант B). УСЛОВНЫЙ — запуск
только если проверка sweet-точек не нашла рабочую точку. Финальный
архитектурный тест Этапа 8, изолирован флагом, полный откат возможен.*
