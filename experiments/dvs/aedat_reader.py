"""Лёгкий парсер AEDAT 3.1 RAW для DVS128 PolarityEvents.

Спецификация: https://inivation.gitlab.io/inivation-docs/Software%20user%20guides/AEDAT_file_formats.html

Структура:
  HEADER: текстовая, кончается `#!END-HEADER\\r\\n`
  Затем блоки PacketHeader (28 байт) + N×PolarityEvent (8 байт):
    PacketHeader:
      eventType         uint16
      eventSource       uint16
      eventSize         int32   (всегда 8 для PolarityEvent)
      eventTSOffset     int32
      eventTSOverflow   int32
      eventCapacity     int32
      eventNumber       int32
      eventValid        int32
    PolarityEvent:
      data       uint32  [bits: x (12..22) | y (2..11) | polarity (1) | valid (0)]
      timestamp  int32   (микросекунды)

DVS128 sensor: 128×128, polarity = 0 (OFF) или 1 (ON).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


# Битовое распределение PolarityEvent для DVS128 (определено эмпирически
# на реальных файлах IBM DVS Gesture):
#   bit 0      valid
#   bit 1      polarity (0=OFF, 1=ON)
#   bits 2-8   y       (7 бит, 0..127)
#   bits 9-16  reserved
#   bits 17-23 x       (7 бит, 0..127)
#   bits 24-31 reserved
Y_SHIFT = 2
Y_MASK = 0x7F         # 7 бит
X_SHIFT = 17
X_MASK = 0x7F         # 7 бит
POL_SHIFT = 1
POL_MASK = 0x1


def parse_aedat31(path: str | Path) -> dict[str, np.ndarray]:
    """Распарсить .aedat файл AEDAT 3.1 RAW format с PolarityEvents.

    Returns:
        dict с ключами 'x', 'y', 'p', 't' — все 1D numpy массивы одинаковой
        длины. t — uint32 (микросекунды). x,y — uint16. p — uint8.
    """
    path = Path(path)
    raw = path.read_bytes()

    # Найти конец header'а
    marker = b"#!END-HEADER\r\n"
    pos = raw.find(marker)
    if pos < 0:
        raise ValueError(f"AEDAT END-HEADER not found in {path}")
    pos += len(marker)

    body = raw[pos:]
    # Парсим все пакеты PolarityEvent
    xs, ys, ps, ts = [], [], [], []

    offset = 0
    while offset + 28 <= len(body):
        # PacketHeader (28 байт)
        # eventType:uint16 eventSource:uint16 eventSize:int32 eventTSOffset:int32
        # eventTSOverflow:int32 eventCapacity:int32 eventNumber:int32 eventValid:int32
        ph = np.frombuffer(body, dtype="<i4", count=7, offset=offset)
        # ph[0] = eventType+eventSource (32 бит вместе) — переинтерпретируем
        ev_type = np.frombuffer(body, dtype="<u2", count=1, offset=offset)[0]
        ev_size = ph[1]
        ev_number = ph[5]
        offset += 28

        if ev_type != 1:  # 1 = PolarityEvent
            # Skip non-polarity packet
            offset += ev_size * ev_number
            continue
        if ev_size != 8:
            raise ValueError(
                f"Unexpected PolarityEvent size: {ev_size} in {path}")
        if ev_number <= 0:
            continue

        # Тело пакета: ev_number × (data uint32, timestamp int32)
        chunk = np.frombuffer(body, dtype="<u4",
                              count=ev_number * 2, offset=offset)
        offset += 8 * ev_number

        data = chunk[0::2]
        timestamp = chunk[1::2].astype(np.int64)

        x = ((data >> X_SHIFT) & X_MASK).astype(np.uint16)
        y = ((data >> Y_SHIFT) & Y_MASK).astype(np.uint16)
        p = ((data >> POL_SHIFT) & POL_MASK).astype(np.uint8)

        xs.append(x)
        ys.append(y)
        ps.append(p)
        ts.append(timestamp)

    if not xs:
        return {
            "x": np.empty(0, dtype=np.uint16),
            "y": np.empty(0, dtype=np.uint16),
            "p": np.empty(0, dtype=np.uint8),
            "t": np.empty(0, dtype=np.int64),
        }

    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "p": np.concatenate(ps),
        "t": np.concatenate(ts),
    }


if __name__ == "__main__":
    # Smoke test
    import sys
    import time

    test = Path("data/DvsGesture/DvsGesture/DvsGesture/user01_fluorescent.aedat")
    if not test.exists():
        print(f"missing: {test}")
        sys.exit(1)

    t0 = time.perf_counter()
    ev = parse_aedat31(test)
    dt = time.perf_counter() - t0

    n = len(ev["x"])
    print(f"file: {test.name}")
    print(f"  parsed {n:,} events in {dt:.2f}s ({n/dt/1e6:.1f}M ev/s)")
    print(f"  x range:  [{ev['x'].min()}, {ev['x'].max()}]")
    print(f"  y range:  [{ev['y'].min()}, {ev['y'].max()}]")
    print(f"  p unique: {sorted(set(ev['p'].tolist()[:10000]))}")
    print(f"  t range:  [{ev['t'].min()}, {ev['t'].max()}]  "
          f"({(ev['t'].max()-ev['t'].min())/1e6:.1f}s)")
    print(f"  first 5 events:")
    for i in range(5):
        print(f"    x={ev['x'][i]} y={ev['y'][i]} p={ev['p'][i]} t={ev['t'][i]}")
