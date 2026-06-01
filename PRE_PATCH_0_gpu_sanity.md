# PRE-PATCH 0 — GPU Sanity Check (RTX 5060 Ti, Blackwell)

> **Тип:** Pre-patch, не вносит изменений в код проекта.
> **Цель:** проверить, что torch видит карту, версии совместимы со
> sm_120 (Blackwell), и базовые операции работают.
> **Stop-чекпоинт:** не требуется (read-only sanity check).
> **Длительность:** ~1 минута wall.

---

## 1. Контекст

Студент перенёс репозиторий ACM-SNN на машину с **RTX 5060 Ti 8 ГБ**
(архитектура Blackwell, compute capability sm_120). Ветка
`gpu-migration` уже опубликована.

**Риск №1, который надо закрыть до Фазы 0:** Blackwell-карты
поддерживаются только начиная с PyTorch 2.7+ (CUDA 12.8+). Более
старые сборки либо не видят карту, либо падают с ошибкой
"no kernel image is available for execution on the device".

**Риск №2:** для детерминистской регрессии нам нужна работоспособная
GPU-реализация `scatter_add` — она используется в агрегации спайков
по астроцитарным доменам (block2d).

---

## 2. Что выполнить

Из корня репозитория (любая директория, где `python` указывает на
тот же интерпретатор, что используется в проекте):

```bash
python - <<'EOF'
import torch, sys, platform
print("=== ENV ===")
print(f"Python:       {sys.version.split()[0]}")
print(f"Platform:     {platform.platform()}")
print(f"torch:        {torch.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
print(f"cuDNN:        {torch.backends.cudnn.version()}")
print(f"CUDA avail:   {torch.cuda.is_available()}")
print(f"Device count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"Device 0:     {torch.cuda.get_device_name(0)}")
    cap = torch.cuda.get_device_capability(0)
    print(f"Compute cap:  sm_{cap[0]}{cap[1]}")
    props = torch.cuda.get_device_properties(0)
    print(f"VRAM total:   {props.total_memory / 1024**3:.2f} GiB")
    print(f"Arch list:    {torch.cuda.get_arch_list()}")

    print("=== SMOKE ===")
    try:
        x = torch.randn(1024, 1024, device='cuda')
        y = x @ x.T
        torch.cuda.synchronize()
        print(f"matmul 1024x1024 on cuda: OK, y.sum()={y.sum().item():.4f}")
    except Exception as e:
        print(f"matmul FAILED: {type(e).__name__}: {e}")

    # scatter_add — используется в per-domain агрегации спайков (block2d)
    try:
        src = torch.randn(256, device='cuda')
        idx = torch.randint(0, 16, (256,), device='cuda')
        out = torch.zeros(16, device='cuda')
        out.scatter_add_(0, idx, src)
        torch.cuda.synchronize()
        print(f"scatter_add on cuda: OK, out.sum()={out.sum().item():.4f}")
    except Exception as e:
        print(f"scatter_add FAILED: {type(e).__name__}: {e}")

    # index_add — альтернативный путь агрегации
    try:
        target = torch.zeros(16, device='cuda')
        src2 = torch.randn(256, device='cuda')
        idx2 = torch.randint(0, 16, (256,), device='cuda')
        target.index_add_(0, idx2, src2)
        torch.cuda.synchronize()
        print(f"index_add on cuda: OK, target.sum()={target.sum().item():.4f}")
    except Exception as e:
        print(f"index_add FAILED: {type(e).__name__}: {e}")

print("=== nvidia-smi ===")
import subprocess
try:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.free',
         '--format=csv,noheader'],
        text=True
    )
    print(out.strip())
except Exception as e:
    print(f"nvidia-smi failed: {e}")
EOF
```

---

## 3. Что прислать в ответ

Полный stdout-вывод команды. Ничего интерпретировать не нужно — я
сам пройдусь по чеклисту:

- [ ] `torch.__version__` ≥ 2.7
- [ ] `torch.version.cuda` ≥ 12.8
- [ ] `CUDA avail = True`
- [ ] `Device 0` показывает RTX 5060 Ti
- [ ] `Compute cap = sm_120`
- [ ] `sm_120` присутствует в `Arch list`
- [ ] `VRAM total ≈ 8 GiB`, `memory.free` ≥ 7 GiB
- [ ] `matmul ... OK`
- [ ] `scatter_add ... OK`
- [ ] `index_add ... OK`

---

## 4. Что делать дальше (зависит от результата)

**Если всё зелёное** → перехожу к написанию **PATCH-GPU-01**: Фаза 0
(smoke baseline на cuda) + Фаза 1A (single-step регрессия с
порогом 1e-6).

**Если torch старый / sm_120 нет в arch_list** → отдельный pre-patch
на апгрейд окружения. Pin-команда будет вида
`pip install torch --index-url https://download.pytorch.org/whl/cu128`,
но точную версию определю по факту вывода.

**Если scatter_add / index_add падают** → перепланируем стратегию
детерминизма. Возможно, придётся ограничить регрессию single-step
уровнем (Фаза 1A) и для накопленных метрик принять более мягкий
порог.

---

## 5. Чего НЕ делать

- **Не** запускать `pytest`, не запускать `acm_snn.py` — это сделаем
  в следующем PATCH с явным stop-чекпоинтом.
- **Не** трогать `baseline.yaml` и `device.py` — для этого тоже
  будет отдельный PATCH.
- **Не** мержить `gpu-migration` в main.
