"""Fixed-width terminal dashboard layouts and live rendering."""

from __future__ import annotations

import atexit
from collections import deque
from datetime import datetime
from email.mime import message
import logging
import os
import shutil
import sys
import threading
import time
from typing import Any, Iterator, Optional, TextIO


DASHBOARD_WIDTH = 72
FULL_DASHBOARD_HEIGHT = 50
COMPACT_DASHBOARD_HEIGHT = 14
_ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004


def _enable_windows_vt(stream: TextIO) -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt

        if hasattr(stream, "fileno"):
            handle = msvcrt.get_osfhandle(stream.fileno())
            if handle not in (None, -1):
                kernel32 = ctypes.windll.kernel32
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                    return bool(kernel32.SetConsoleMode(
                        handle,
                        mode.value | _ENABLE_VIRTUAL_TERMINAL_PROCESSING,
                    ))
        os.system("")
        return True
    except Exception:
        try:
            os.system("")
        except Exception:
            pass
        return False


def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _truncate(value: Any, length: int) -> str:
    text = _text(value).replace("\r", " ").replace("\n", " ")
    return text if len(text) <= length else text[:length]


def _box_row(text: str = "", width: int = DASHBOARD_WIDTH) -> str:
    content_width = width - 4
    return "║ " + _truncate(text, content_width).ljust(content_width) + " ║"


def _center_row(text: str, width: int = DASHBOARD_WIDTH) -> str:
    content_width = width - 4
    text = _truncate(text, content_width)
    left = max(0, (content_width - len(text)) // 2)
    right = content_width - left - len(text)
    return "║ " + (" " * left) + text + (" " * right) + " ║"


def _active_ids(state: dict) -> list[int]:
    ids: set[int] = set()
    for track_id in state.get("active_ids", []):
        try:
            track_id_int = int(track_id)
        except (TypeError, ValueError):
            continue
        if track_id_int >= 0:
            ids.add(track_id_int)
    return sorted(ids)


def _progress_text(state: dict) -> str:
    total = state.get("total_frames")
    processed = int(state.get("processed_frames", 0) or 0)
    if total is None or int(total) <= 0:
        return "N/A"
    return f"{processed / int(total) * 100:.2f}%"


def build_dashboard_lines(state: dict, width: int = DASHBOARD_WIDTH) -> list[str]:
    """Build the fixed 72-column full dashboard."""
    width = 72
    border = "╔" + ("═" * (width - 2)) + "╗"
    section = "╠" + ("═" * (width - 2)) + "╣"
    bottom = "╚" + ("═" * (width - 2)) + "╝"

    status = _text(state.get("status"), "PROCESSING").upper()
    source_name = _text(state.get("source_name"), "-")
    source_type = _text(state.get("source_type"), "-").upper()
    resolution = f"{int(state.get('width', 0) or 0)} x {int(state.get('height', 0) or 0)}"
    source_fps = state.get("source_fps")
    source_fps_text = f"{float(source_fps):.2f}" if source_fps is not None and float(source_fps) > 0 else "N/A"
    processing_fps = float(state.get("processing_fps", 0.0) or 0.0)
    total = state.get("total_frames")
    total_text = str(int(total)) if total is not None and int(total) > 0 else "N/A"
    captured = int(state.get("captured_frames", 0) or 0)
    processed = int(state.get("processed_frames", 0) or 0)
    active_ids = _active_ids(state)

    recent_events = state.get("recent_events", [])
    if isinstance(recent_events, str):
        recent_events = [recent_events]
    recent_events = list(recent_events)[-3:]

    lines = [
        border,
        _center_row("PEOPLE COUNTING SYSTEM"),
        _center_row("LIVE MONITORING DASHBOARD"),
        section,
        _box_row("SOURCE"),
        _box_row(f"{'Camera/Video':<18}: {source_name}"),
        _box_row(f"{'Input Type':<18}: {source_type}"),
        _box_row(f"{'Status':<18}: {status}"),
        _box_row(f"{'Resolution':<18}: {resolution}"),
        _box_row(f"{'Source FPS':<18}: {source_fps_text}"),
        _box_row(f"{'Processing FPS':<18}: {processing_fps:.2f}"),
        section,
        _center_row("PEOPLE COUNTING STATISTICS"),
        section,
        _box_row(f"{'Total Unique Track IDs':<30}: {int(state.get('total_unique_people', 0) or 0)}"),
        _box_row(f"Today's Entries{'':<15}: {int(state.get('today_entries', state.get('total_entries', 0)) or 0)}"),
        _box_row(f"Today's Exits{'':<17}: {int(state.get('today_exits', state.get('total_exits', 0)) or 0)}"),
        _box_row(f"{'Current Occupancy':<30}: {int(state.get('current_occupancy', 0) or 0)}"),
        _box_row(f"{'Currently Active Persons':<30}: {len(active_ids)}"),
        _box_row(f"{'Reporting Date':<30}: {_text(state.get('reporting_date'), 'N/A')}"),
        _box_row(f"{'Daily Reset':<30}: {_text(state.get('reset_time'), '12:00 AM')}"),
        _box_row(f"{'Timezone':<30}: {_text(state.get('timezone'), 'Asia/Kolkata')}"),
        section,
        _center_row("ACTIVE TRACKED PERSONS"),
        section,
        _box_row(f"{'Track ID':<15}{'Status':<20}{'Last Detection'}"),
        _box_row("-" * 68),
    ]

    if not active_ids:
        active_rows = ["No active persons"]
    elif len(active_ids) <= 5:
        active_rows = [str(track_id) for track_id in active_ids]
    else:
        active_rows = [str(track_id) for track_id in active_ids[:4]]
        active_rows.append(f"+{len(active_ids) - 4} more")

    for index in range(5):
        value = active_rows[index] if index < len(active_rows) else ""
        if value.startswith("+"):
            row = f"{value:<15}{'':<20}{'':<33}"
        elif value == "No active persons":
            row = "No active persons"
        elif value:
            row = f"{value:<15}{'ACTIVE':<20}{'Current frame':<33}"
        else:
            row = ""
        lines.append(_box_row(row))

    lines.extend([
        _box_row("-" * 68),
        _box_row(f"Total Active Persons: {len(active_ids)}"),
        section,
        _center_row("VIDEO PROCESSING"),
        section,
        _box_row(f"{'Captured Frames':<20}: {captured} / {total_text}"),
        _box_row(f"{'Processed Frames':<20}: {processed} / {total_text}"),
        _box_row(f"{'Progress':<20}: {_progress_text(state)}"),
        _box_row(f"{'Recording':<20}: {'ENABLED' if state.get('recording') else 'DISABLED'}"),
        section,
        _center_row("RECENT EVENTS"),
        section,
    ])
    for index in range(3):
        event = recent_events[index] if index < len(recent_events) else ""
        lines.append(_box_row(_truncate(event, 68)))
    lines.extend([
        section,
        _box_row(f"Last Updated: {datetime.now().strftime('%H:%M:%S')}"),
        bottom,
    ])
    if len(lines) != FULL_DASHBOARD_HEIGHT:
        raise RuntimeError(f"Full dashboard height changed: expected {FULL_DASHBOARD_HEIGHT}, got {len(lines)}")
    return [line[:72].ljust(72) for line in lines]


def build_compact_lines(state: dict, width: int = 72) -> list[str]:
    """Build a fixed 14-line boxed dashboard for short terminals."""
    width = 72
    border = "╔" + ("═" * (width - 2)) + "╗"
    section = "╠" + ("═" * (width - 2)) + "╣"
    bottom = "╚" + ("═" * (width - 2)) + "╝"

    status = _text(state.get("status"), "PROCESSING").upper()
    source_name = _text(state.get("source_name"), "-")
    source_type = _text(state.get("source_type"), "-").upper()
    resolution = f"{int(state.get('width', 0) or 0)} x {int(state.get('height', 0) or 0)}"
    source_fps = state.get("source_fps")
    source_fps_text = f"{float(source_fps):.2f}" if source_fps is not None and float(source_fps) > 0 else "N/A"
    processing_fps = float(state.get("processing_fps", 0.0) or 0.0)
    active_ids = _active_ids(state)
    total = state.get("total_frames")
    total_text = str(int(total)) if total is not None and int(total) > 0 else "N/A"
    captured = int(state.get("captured_frames", 0) or 0)
    processed = int(state.get("processed_frames", 0) or 0)

    if not active_ids:
        active_ids_text = "None"
    elif len(active_ids) <= 8:
        active_ids_text = ", ".join(str(track_id) for track_id in active_ids)
    else:
        active_ids_text = ", ".join(str(track_id) for track_id in active_ids[:8]) + f" (+{len(active_ids) - 8} more)"

    recent_events = state.get("recent_events", [])
    latest_event = recent_events[-1] if recent_events else ""
    lines = [
        border,
        _center_row("PEOPLE COUNTING SYSTEM - LIVE"),
        section,
        _box_row(f"{'Source':<10}: {source_name} | {'Status':<6}: {status}"),
        _box_row(f"{'Type':<10}: {source_type} | {'Resolution':<10}: {resolution}"),
        _box_row(f"{'Source FPS':<12}: {source_fps_text} | {'Proc FPS':<8}: {processing_fps:.2f}"),
        _box_row(f"{'Unique':<8}: {int(state.get('total_unique_people', 0) or 0)} | {'Today In':<8}: {int(state.get('today_entries', state.get('total_entries', 0)) or 0)} | {'Today Out':<9}: {int(state.get('today_exits', state.get('total_exits', 0)) or 0)}"),
        _box_row(f"{'Occupancy':<10}: {int(state.get('current_occupancy', 0) or 0)} | {'Active':<6}: {len(active_ids)}"),
        _box_row(
            f"Reporting Date: {_text(state.get('reporting_date'), 'N/A')} | "
            f"Daily Reset: {_text(state.get('reset_time'), '12:00 AM')}"
        ),
        _box_row(f"IDs: {active_ids_text}"),
        _box_row(f"Frames: c {captured} / p {processed} / t {total_text} | {_progress_text(state)}"),
        _box_row(f"Recording: {'ENABLED' if state.get('recording') else 'DISABLED'} | Event: {_truncate(latest_event, 32)}"),
        _box_row(
            f"Timezone: {_text(state.get('timezone'), 'Asia/Kolkata')} | "
            f"Last Updated: {datetime.now().strftime('%H:%M:%S')}"
        ),
        bottom,
    ]
    if len(lines) != COMPACT_DASHBOARD_HEIGHT:
        raise RuntimeError("Compact dashboard height changed")
    return [line[:width].ljust(width) for line in lines]


def build_minimal_line(state: dict, cols: int) -> str:
    status = _text(state.get("status"), "PROCESSING").upper()
    progress = _progress_text(state)
    processed = int(state.get("processed_frames", 0) or 0)
    total = state.get("total_frames")
    total_text = str(int(total)) if total is not None and int(total) > 0 else "N/A"
    entries = int(state.get("today_entries", state.get("total_entries", 0)) or 0)
    exits = int(state.get("today_exits", state.get("total_exits", 0)) or 0)
    occupancy = int(state.get("current_occupancy", 0) or 0)
    active = len(_active_ids(state))
    fps = float(state.get("processing_fps", 0.0) or 0.0)
    line = f"[{status}] {progress} | {processed}/{total_text} | today in {entries} out {exits} | occ {occupancy} | active {active} | {fps:.1f} fps"
    return line[: max(0, cols - 1)]


def choose_layout(rows: int, cols: int, is_tty: bool) -> str:
    if not is_tty:
        return "fallback"
    if rows >= FULL_DASHBOARD_HEIGHT + 1 and cols >= 74:
        return "full"
    if rows >= COMPACT_DASHBOARD_HEIGHT + 1 and cols >= 74:
        return "compact"
    return "minimal"


def fallback_decision(
    is_tty: bool,
    columns: int,
    rows: int,
    required_width: int = 74,
    required_height: int = 38,
) -> tuple[bool, str]:
    del required_width, required_height
    if not is_tty:
        return False, "stdout is not a TTY"
    if columns < 74:
        return False, f"Terminal too small: need 74 columns, have {columns} columns."
    return True, ""


class TerminalOutput:
    """Adaptive fixed-layout terminal renderer."""

    def __init__(self, fallback_interval_seconds: float = 5.0) -> None:
        self.lock = threading.RLock()
        self._stream: Optional[TextIO] = None
        self._running = False
        self._ansi_enabled = False
        self._layout = "fallback"
        self._fallback_reason = ""
        self._fallback_interval = max(0.5, float(fallback_interval_seconds))
        self._last_fallback_write = 0.0
        self._last_render = 0.0
        self._last_state = ""
        self._current_state: dict[str, Any] = {}
        self._logger: Optional[logging.Logger] = None
        self._console_handlers: list[logging.Handler] = []
        self._recent_events: deque[str] = deque(maxlen=3)
        atexit.register(self._atexit_stop)

    @property
    def mode_name(self) -> str:
        if self._layout == "fallback":
            return f"compact fallback (reason: {self._fallback_reason})"
        return f"{self._layout} dashboard"

    def configure_stream(self, stream: Optional[TextIO] = None) -> bool:
        resolved = sys.stdout if stream is None else stream
        while hasattr(resolved, "_wrapped_stream"):
            resolved = getattr(resolved, "_wrapped_stream")
        self._stream = resolved
        is_tty = bool(getattr(resolved, "isatty", lambda: False)())
        if is_tty and os.name == "nt":
            is_tty = _enable_windows_vt(resolved)
        self._ansi_enabled = is_tty
        return is_tty

    def write_log(self, message: str) -> None:
        """Write application log messages without corrupting the live terminal dashboard."""
        if not message:
            return

        stream = self._stream or sys.stdout

        # If dashboard rendering is not active, print normally.
        if not getattr(self, "dashboard_active", False):
            print(message, file=stream, flush=True)
            return

        # Preserve the log message while allowing the dashboard
        # to be redrawn on its next refresh.
        print(message, file=stream, flush=True)

        # Mark dashboard for redraw if supported.
        if hasattr(self, "needs_redraw"):
            self.needs_redraw = True

    def attach_logger(self, logger: logging.Logger) -> None:
        with self.lock:
            self._logger = logger

    def _stream_size(self) -> tuple[int, int]:
        stream = self._stream or sys.stdout
        if hasattr(stream, "fileno"):
            try:
                size = os.get_terminal_size(stream.fileno())
                return int(size.columns), int(size.lines)
            except (AttributeError, OSError, ValueError):
                pass
        size = shutil.get_terminal_size(fallback=(80, 24))
        return int(size.columns), int(size.lines)

    def add_log_event(self, event: str) -> None:
        with self.lock:
            event = _truncate(event, 68)
            if event:
                self._recent_events.append(event)

    def _detach_console_handlers(self) -> None:
        if self._logger is None:
            return
        self._console_handlers = [
            handler for handler in self._logger.handlers
            if isinstance(handler, logging.StreamHandler)
            and not isinstance(handler, logging.FileHandler)
        ]
        for handler in self._console_handlers:
            if handler in self._logger.handlers:
                self._logger.removeHandler(handler)

    def _restore_console_handlers(self) -> None:
        if self._logger is None:
            return
        for handler in self._console_handlers:
            if handler not in self._logger.handlers:
                self._logger.addHandler(handler)
        self._console_handlers = []

    def start(self) -> bool:
        with self.lock:
            if self._running:
                return self._ansi_enabled
            self.configure_stream()
            stream = self._stream or sys.stdout
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass

            cols, rows = self._stream_size()
            is_tty = bool(self._ansi_enabled)
            layout = choose_layout(rows, cols, is_tty)
            reason = (
                "stdout is not a TTY"
                if not is_tty
                else f"terminal {cols}x{rows}"
            )
            if layout == "minimal":
                reason = f"terminal {cols}x{rows}"

            self._running = True
            self._recent_events.clear()
            self._layout = layout
            self._fallback_reason = reason

            if self._logger is not None:
                self._logger.info(
                    f"Dashboard layout: {layout} ({reason})"
                )

            if layout in {"full", "compact"}:
                stream.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
                stream.flush()
            elif layout == "minimal":
                stream.write("\x1b[2J\x1b[H")
                stream.flush()

            self._detach_console_handlers()
            return layout in {"full", "compact"}

    def _state_signature(self, state: dict[str, Any]) -> str:
        keys = (
            "status", "captured_frames", "processed_frames", "total_frames",
            "total_unique_people", "total_entries", "total_exits",
            "today_entries", "today_exits", "reporting_date", "reset_time",
            "timezone",
            "current_occupancy", "processing_fps", "source_fps",
        )
        return "|".join([
            _text(state.get(key))
            for key in keys
        ]) + "|" + ",".join(
            str(track_id) for track_id in _active_ids(state)
        )

    def render(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        with self.lock:
            if not self._running:
                self.start()
            snapshot = dict(state)
            snapshot["recent_events"] = list(self._recent_events)

            cols, rows = self._stream_size()
            layout = choose_layout(rows, cols, bool(self._ansi_enabled))
            if layout != self._layout:
                stream = self._stream or sys.stdout
                old_layout = self._layout
                if old_layout in {"full", "compact"}:
                    stream.write("\x1b[?25h\x1b[?1049l")
                    stream.flush()
                if layout in {"full", "compact"}:
                    stream.write("\x1b[?1049h\x1b[?25l")
                    stream.flush()
                stream.write("\x1b[2J\x1b[H")
                stream.flush()
                self._layout = layout
                if self._logger is not None:
                    self._logger.info(
                        f"Dashboard layout: {layout} (terminal {cols}x{rows})"
                    )

            now = time.monotonic()
            signature = self._state_signature(snapshot)
            immediate = signature != self._last_state
            if not immediate and now - self._last_render < 0.25:
                return

            self._last_render = now
            self._last_state = signature
            self._current_state = snapshot
            stream = self._stream or sys.stdout

            if layout in {"full", "compact"}:
                lines = (
                    build_dashboard_lines(snapshot)
                    if layout == "full"
                    else build_compact_lines(snapshot)
                )
                stream.write("\x1b[H" + "\n".join(lines) + "\x1b[J")
                stream.flush()
            elif layout == "minimal":
                stream.write("\r\x1b[2K" + build_minimal_line(snapshot, cols))
                stream.flush()
            else:
                if now - self._last_fallback_write >= self._fallback_interval:
                    stream.write(build_minimal_line(snapshot, cols) + "\n")
                    stream.flush()
                    self._last_fallback_write = now

    def stop(self, final_state: Optional[dict[str, Any]] = None, summary: str = "") -> None:
        with self.lock:
            if not self._running:
                return
            state = dict(final_state or self._current_state)
            state["recent_events"] = list(self._recent_events)
            state["status"] = state.get("status") or "COMPLETE"
            stream = self._stream or sys.stdout
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass

            if self._layout in {"full", "compact"}:
                stream.write("\x1b[?25h\x1b[?1049l")
                stream.flush()
            elif self._layout == "minimal":
                stream.write("\r\x1b[2K")
                stream.flush()

            lines = build_dashboard_lines(state)
            stream.write("\n".join(lines) + "\n")
            if summary:
                stream.write(summary.rstrip("\n") + "\n")
            stream.flush()
            self._restore_console_handlers()
            self._running = False
            self._layout = "fallback"
            self._current_state = {}

    def finish(self, clear: bool = True, final_state: Optional[dict[str, Any]] = None) -> None:
        del clear
        self.stop(final_state)

    def intercept_stdout(self) -> Iterator[None]:
        import contextlib

        @contextlib.contextmanager
        def context() -> Iterator[None]:
            yield
        return context()

    def _atexit_stop(self) -> None:
        try:
            self.stop()
        except Exception:
            pass


terminal_output = TerminalOutput()

