"""PATCH-DVS-00 Часть 5: оркестратор VRAM/wall-time замеров.

Каждый замер — отдельный subprocess (изолированный CUDA-контекст),
чтобы OOM в одном замере не «загрязнял» состояние для последующих.
Использует experiments/dvs/recon_memory_one.py.

Ограничения direct_poisson:
  - n_input = res², n_exc = exc_side², exc_side % res == 0, n_inh = res²
  - 1-канальная полярность (квадратный n_input)

ВНИМАНИЕ для будущих агентов: после OOM CUDA-state в текущем процессе
не восстанавливается полностью (наблюдалось OOM+SIGSEGV даже на меньших
конфигах). Поэтому каждый замер — отдельный процесс.
"""
import json
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent.parent
PY   = ROOT / ".venv" / "Scripts" / "python.exe"
ONE  = ROOT / "experiments" / "dvs" / "recon_memory_one.py"

DENSITY = 0.10
AMP     = 18.0

# (label, res, n_exc, B)
GRID = [
    # R-sub: фикс n_exc=4096 (64²), B=8
    ("R",        32,  4096,  8),
    ("R",        64,  4096,  8),
    ("R-extra",  128, 16384, 1),

    # N-sub: фикс res=64 (n_input=4096), варьируем n_exc, B
    ("N",        64,  4096,  1),
    # ("N",      64,  4096,  8) — совпадает с R при res=64 (один раз)
    ("N",        64,  4096,  32),
    ("N",        64,  16384, 1),
    ("N",        64,  16384, 8),
    ("N",        64,  16384, 32),
]


def run_one(res: int, n_exc: int, B: int, density: float) -> dict:
    cmd = [str(PY), str(ONE),
           "--res",      str(res),
           "--n-exc",    str(n_exc),
           "--B",        str(B),
           "--density",  str(density)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=300, encoding="utf-8")
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "res": res, "n_exc": n_exc, "B": B}

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()

    if proc.returncode != 0:
        return {"status": "CRASH",
                "returncode": proc.returncode,
                "res": res, "n_exc": n_exc, "B": B,
                "stdout": out[-500:],
                "stderr": err[-500:]}

    # Берём последнюю строку как JSON
    for line in reversed(out.splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {"status": "PARSE_ERR",
            "res": res, "n_exc": n_exc, "B": B,
            "stdout": out[-500:]}


def main():
    results = {"density_used": DENSITY, "amp": AMP, "measurements": []}
    for label, res, n_exc, B in GRID:
        print(f"\n>>> [{label}] res={res} n_exc={n_exc} B={B} ...",
              flush=True)
        m = run_one(res, n_exc, B, DENSITY)
        m["subgrid"] = label
        results["measurements"].append(m)
        st = m.get("status", "?")
        peak = m.get("peak_mem_gb", "-")
        sps  = m.get("steps_per_sec", "-")
        print(f"    status={st}  peak={peak} GB  sps={sps}", flush=True)

    OUT = ROOT / "results" / "etap_dvs" / "recon" / "memory_report.json"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[OK] {OUT}")


if __name__ == "__main__":
    main()
