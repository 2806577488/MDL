"""Resource measurement helpers for Phase 0D (CPU-only; no torch needed)."""

from __future__ import annotations

import ctypes
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import numpy as np


@contextmanager
def stopwatch():
    t0 = time.perf_counter_ns()
    box = {"ns": 0}
    try:
        yield box
    finally:
        box["ns"] = time.perf_counter_ns() - t0


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory_bytes() -> dict:
    """Current/peak process working set (Windows) or maxrss (POSIX fallback)."""
    if os.name == "nt":
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        try:
            from ctypes import wintypes as w

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = w.HANDLE
            handle = k32.GetCurrentProcess()
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [w.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), w.DWORD]
            fn.restype = w.BOOL
            ok = fn(handle, ctypes.byref(counters), ctypes.sizeof(counters))
            if not ok:
                return {"available": False}
            return {
                "available": True,
                "working_set_bytes": int(counters.WorkingSetSize),
                "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
            }
        except Exception:
            return {"available": False}
    try:
        import resource

        return {"available": True, "peak_working_set_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}
    except Exception:
        return {"available": False}


def summarize_ns(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(a)),
        "total_ms": round(float(a.sum() / 1e6), 4),
        "mean_ms": round(float(a.mean() / 1e6), 5),
        "median_ms": round(float(np.median(a) / 1e6), 5),
        "p95_ms": round(float(np.percentile(a, 95) / 1e6), 5),
        "min_ms": round(float(a.min() / 1e6), 5),
        "max_ms": round(float(a.max() / 1e6), 5),
    }


def time_callable(fn: Callable, repeats: int = 1, warmup: int = 0):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - t0)
    return summarize_ns(times)


def format_bytes(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"
