"""Measurement helpers: latency percentiles and a GPU memory sampler.

GPU memory is read through NVML (the library behind `nvidia-smi`), so it
counts every process on the GPU. That matters for vLLM, which runs in a
separate server process that torch.cuda in *this* process cannot see.
"""

from __future__ import annotations

import threading
import time

import numpy as np


def summarize_latencies(latencies_s: list[float], prefix: str = "latency") -> dict:
    """p50 / p95 / mean in milliseconds. Empty input gives NaNs."""
    if not latencies_s:
        nan = float("nan")
        return {f"{prefix}_p50_ms": nan, f"{prefix}_p95_ms": nan, f"{prefix}_mean_ms": nan}
    arr = np.asarray(latencies_s, dtype=float) * 1000.0
    return {
        f"{prefix}_p50_ms": float(np.percentile(arr, 50)),
        f"{prefix}_p95_ms": float(np.percentile(arr, 95)),
        f"{prefix}_mean_ms": float(arr.mean()),
    }


class GpuMemorySampler:
    """Polls device-wide used memory in a background thread and keeps the peak.

    Usage:
        with GpuMemorySampler() as mem:
            run_workload()
        print(mem.peak_mib)
    """

    def __init__(self, device_index: int = 0, interval_s: float = 0.05):
        self.device_index = device_index
        self.interval_s = interval_s
        self.peak_mib = float("nan")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = None
        self._nvml = None

    def _read_used_mib(self) -> float:
        info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        return info.used / 2**20

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, self._read_used_mib())
            time.sleep(self.interval_s)

    def __enter__(self) -> "GpuMemorySampler":
        try:
            import pynvml  # provided by the nvidia-ml-py package
        except ImportError:  # no NVML: leave peak as NaN rather than crash a run
            return self
        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        self.peak_mib = self._read_used_mib()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self.peak_mib = max(self.peak_mib, self._read_used_mib())
            self._nvml.nvmlShutdown()


def gpu_name() -> str:
    try:
        import pynvml

        pynvml.nvmlInit()
        name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
        pynvml.nvmlShutdown()
        return name.decode() if isinstance(name, bytes) else name
    except Exception:
        return "unknown"
