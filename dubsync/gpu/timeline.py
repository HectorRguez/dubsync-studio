"""Timeline of what the single GPU did when (feeds `gantt_events` in `metrics.json`)."""

from __future__ import annotations

import subprocess
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator


def _nvidia_smi_used_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return round(float(out.splitlines()[0].strip()) / 1024.0, 2)
    except Exception:
        return 0.0


class GanttRecorder:
    """Thread-safe recorder of GPU load, compute, and unload spans."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._events: list[dict[str, Any]] = []

    def reset(self) -> None:
        with self._lock:
            self._t0 = time.monotonic()
            self._events.clear()

    @contextmanager
    def span(
        self, *, stage: str, sub_stage: str, engine: str, phase: str, meta: dict[str, Any] | None = None
    ) -> Iterator[None]:
        start_s = time.monotonic() - self._t0
        try:
            yield
        finally:
            end_s = time.monotonic() - self._t0
            event = {
                "stage": stage,
                "sub_stage": sub_stage,
                "engine": engine,
                "phase": phase,
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "duration_s": round(max(0.0, end_s - start_s), 3),
                "vram_gb": _nvidia_smi_used_gb(),
                "meta": dict(meta or {}),
            }
            with self._lock:
                self._events.append(event)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)
