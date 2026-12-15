"""Callable interface for dashboard and application integration."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional


class CountingAPI:
    """Read-only structured snapshot and event access."""

    def __init__(
        self,
        line_counter: Any,
        fps_monitor: Optional[Any] = None,
        device: str = "cpu",
        unique_counter = None
    ):
        self.line_counter = line_counter
        self.fps_monitor = fps_monitor
        self.device = device
        self.unique_counter = unique_counter

    def get_snapshot(self, active_tracks: int = 0) -> dict[str, Any]:
        processing_fps = 0.0
        inference_fps = 0.0
        if self.fps_monitor is not None:
            processing_fps = float(self.fps_monitor.processing_fps())
            inference_fps = float(self.fps_monitor.inference_fps())
        return {
            "camera_id": getattr(
                getattr(self.line_counter, "occupancy", None),
                "camera_id",
                "camera_01",
            ),
            "total_entries": int(self.line_counter.total_entries),
            "total_exits": int(self.line_counter.total_exits),
            "current_occupancy": int(self.line_counter.current_occupancy),
            "active_tracks": int(active_tracks),
            "session_entries": int(
                getattr(self.line_counter, "session_entries", 0)
            ),
            "session_exits": int(
                getattr(self.line_counter, "session_exits", 0)
            ),
            "processing_fps": processing_fps,
            "inference_fps": inference_fps,
            "device": self.device,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def get_events(self) -> list[dict[str, Any]]:
        return list(self.line_counter.events)

    def get_latest_event(self) -> Optional[dict[str, Any]]:
        events = self.get_events_api()
        if not events:
            return None
        return dict(events[0])

    def get_events_api(self) -> list[dict[str, Any]]:
        if hasattr(self.line_counter, "occupancy"):
            return self.line_counter.occupancy.events()
        return self.get_events()

    def get_cameras(self) -> list[dict[str, Any]]:
        camera_id = getattr(
            getattr(self.line_counter, "occupancy", None),
            "camera_id",
            "camera_01",
        )
        return [{"camera_id": camera_id, "active": True}]

    def get_health(self) -> dict[str, Any]:
        snapshot = self.get_snapshot()
        return {
            "status": "ok",
            "timestamp": snapshot["timestamp"],
            "model": "YOLO11n",
            "device": self.device,
        }

    def get_performance(self) -> dict[str, Any]:
        snapshot = self.get_snapshot()
        snapshot.update(
            {
                "average_inference_latency_ms":
                    float(
                        getattr(self.fps_monitor, "average_inference_latency_ms", lambda: 0.0)()
                    ),
                "average_tracking_latency_ms":
                    float(
                        getattr(self.fps_monitor, "average_tracking_latency_ms", lambda: 0.0)()
                    ),
                "average_processing_latency_ms":
                    float(
                        getattr(self.fps_monitor, "average_processing_latency_ms", lambda: 0.0)()
                    ),
                "tracking_fps":
                    float(
                        getattr(self.fps_monitor, "tracking_fps", lambda: 0.0)()
                    ),
                "cpu_percent":
                    float(getattr(self.fps_monitor, "cpu_percent", lambda: 0.0)()),
                "average_cpu_percent":
                    float(
                        getattr(self.fps_monitor, "average_cpu_percent", lambda: 0.0)()
                    ),
                "memory_rss_mib":
                    float(getattr(self.fps_monitor, "memory_rss_mib", lambda: 0.0)()),
                "average_memory_rss_mib":
                    float(
                        getattr(self.fps_monitor, "average_memory_rss_mib", lambda: 0.0)()
                    ),
            }
        )
        return snapshot

    def create_app(self) -> Any:
        try:
            from fastapi import FastAPI
        except ImportError as exc:
            raise RuntimeError(
                "FastAPI is optional; install fastapi and uvicorn manually to enable the REST API."
            ) from exc

        app = FastAPI(title="People Counting API")

        @app.get("/api/occupancy")
        def occupancy() -> dict[str, Any]:
            return self.get_snapshot()

        @app.get("/api/events")
        def events() -> list[dict[str, Any]]:
            return self.get_events_api()

        @app.get("/api/cameras")
        def cameras() -> list[dict[str, Any]]:
            return self.get_cameras()

        @app.get("/api/health")
        def health() -> dict[str, Any]:
            return self.get_health()

        @app.get("/api/performance")
        def performance() -> dict[str, Any]:
            return self.get_performance()

        return app

    def start_server(self, host: str = "127.0.0.1", port: int = 8000) -> Optional[Any]:
        try:
            import uvicorn
        except ImportError:
            raise RuntimeError(
                "uvicorn is required for the optional REST API; install it manually."
            )
        app = self.create_app()
        import threading

        thread = threading.Thread(
            target=uvicorn.run,
            kwargs={"app": app, "host": host, "port": int(port), "log_level": "warning"},
            daemon=True,
        )
        thread.start()
        return thread
