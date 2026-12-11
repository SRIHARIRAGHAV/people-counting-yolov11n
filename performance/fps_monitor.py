"""Processing, inference, capture FPS and latency monitoring."""

from __future__ import annotations

import time
from collections import deque
from typing import Optional


class FPSMonitor:
    """Lightweight rolling performance measurements."""

    def __init__(self, log_interval_seconds: float = 5.0):
        self.log_interval_seconds = max(0.1, float(log_interval_seconds))
        self._capture_times = deque(maxlen=120)
        self._processing_times = deque(maxlen=120)
        self._display_times = deque(maxlen=120)
        self._inference_times = deque(maxlen=120)
        self._tracking_times = deque(maxlen=120)
        self._tracking_latencies = deque(maxlen=120)
        self._inference_latencies = deque(maxlen=120)
        self._processing_latencies = deque(maxlen=120)
        self._counting_latencies = deque(maxlen=120)
        self._last_log = time.monotonic()
        self.capture_fps_value = 0.0
        self._cpu_percent = 0.0
        self._memory_rss_mib = 0.0
        try:
            import psutil
            self._process = psutil.Process()
        except (ImportError, Exception):
            self._process = None
        self._resource_sample_count = 0
        self._resource_cpu_total = 0.0
        self._resource_memory_total = 0.0
        self._resource_log_interval = 5.0
        self._last_resource_sample = 0.0

    @staticmethod
    def _fps(samples: deque[float]) -> float:
        if len(samples) < 2:
            return 0.0
        elapsed = samples[-1] - samples[0]
        return (len(samples) - 1) / elapsed if elapsed > 0 else 0.0

    def capture_frame(self) -> None:
        self._capture_times.append(time.monotonic())

    def record_capture_fps(self, capture_fps: float) -> None:
        self.capture_fps_value = max(0.0, float(capture_fps))

    def record_processing(self, elapsed_seconds: float) -> None:
        self._processing_times.append(time.monotonic())
        self._processing_latencies.append(max(0.0, float(elapsed_seconds)))

    def record_display(self) -> None:
        self._display_times.append(time.monotonic())

    def record_inference(self, elapsed_seconds: float) -> None:
        self._inference_times.append(time.monotonic())
        self._inference_latencies.append(max(0.0, float(elapsed_seconds)))

    def record_tracking(self, elapsed_seconds: float) -> None:
        self._tracking_times.append(time.monotonic())
        self._tracking_latencies.append(max(0.0, float(elapsed_seconds)))

    def record_counting(self, elapsed_seconds: float) -> None:
        self._counting_latencies.append(max(0.0, float(elapsed_seconds)))

    def configure_resource_monitoring(self, interval_seconds: float = 5.0) -> None:
        self._resource_log_interval = max(0.1, float(interval_seconds))

    def sample_resources(self) -> None:
        if self._process is None:
            return
        now = time.monotonic()
        if (
            self._last_resource_sample > 0
            and now - self._last_resource_sample < self._resource_log_interval
        ):
            return
        self._last_resource_sample = now
        try:
            cpu = float(self._process.cpu_percent(interval=None))
            memory = float(self._process.memory_info().rss) / (1024.0 * 1024.0)
        except Exception:
            return
        self._cpu_percent = cpu
        self._memory_rss_mib = memory
        self._resource_sample_count += 1
        self._resource_cpu_total += cpu
        self._resource_memory_total += memory

    def average_cpu_percent(self) -> float:
        if self._resource_sample_count == 0:
            return self._cpu_percent
        return self._resource_cpu_total / self._resource_sample_count

    def average_memory_rss_mib(self) -> float:
        if self._resource_sample_count == 0:
            return self._memory_rss_mib
        return self._resource_memory_total / self._resource_sample_count

    def cpu_percent(self) -> float:
        return self._cpu_percent

    def memory_rss_mib(self) -> float:
        return self._memory_rss_mib

    def capture_fps(self) -> float:
        return self.capture_fps_value if self.capture_fps_value > 0 else self._fps(self._capture_times)

    def processing_fps(self) -> float:
        return self._fps(self._processing_times)

    def display_fps(self) -> float:
        return self._fps(self._display_times)

    def inference_fps(self) -> float:
        return self._fps(self._inference_times)

    def tracking_fps(self) -> float:
        return self._fps(self._tracking_times)

    def average_inference_latency_ms(self) -> float:
        if not self._inference_latencies:
            return 0.0
        return sum(self._inference_latencies) / len(self._inference_latencies) * 1000.0

    def average_tracking_latency_ms(self) -> float:
        if not self._tracking_latencies:
            return 0.0
        return sum(self._tracking_latencies) / len(self._tracking_latencies) * 1000.0

    def average_processing_latency_ms(self) -> float:
        if not self._processing_latencies:
            return 0.0
        return sum(self._processing_latencies) / len(self._processing_latencies) * 1000.0

    def average_counting_latency_ms(self) -> float:
        if not self._counting_latencies:
            return 0.0
        return sum(self._counting_latencies) / len(self._counting_latencies) * 1000.0

    def should_log(self) -> bool:
        now = time.monotonic()
        if now - self._last_log >= self.log_interval_seconds:
            self._last_log = now
            return True
        return False

    def snapshot(self) -> dict[str, float]:
        return {
            "capture_fps": self.capture_fps(),
            "processing_fps": self.processing_fps(),
            "display_fps": self.display_fps(),
            "inference_fps": self.inference_fps(),
            "average_inference_latency_ms": self.average_inference_latency_ms(),
            "tracking_fps": self.tracking_fps(),
            "average_tracking_latency_ms": self.average_tracking_latency_ms(),
            "average_processing_latency_ms": self.average_processing_latency_ms(),
            "average_counting_latency_ms": self.average_counting_latency_ms(),
            "cpu_percent": self.cpu_percent(),
            "average_cpu_percent": self.average_cpu_percent(),
            "memory_rss_mib": self.memory_rss_mib(),
            "average_memory_rss_mib": self.average_memory_rss_mib(),
        }
