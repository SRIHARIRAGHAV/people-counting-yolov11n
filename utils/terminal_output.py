"""Thread-safe terminal dashboard rendering."""

from __future__ import annotations

from contextlib import contextmanager
import os
import shutil
import sys
import threading
import time
from typing import Iterator, Optional, TextIO


_ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
_STD_OUTPUT_HANDLE = -11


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
                    if kernel32.SetConsoleMode(
                        handle,
                        mode.value | _ENABLE_VIRTUAL_TERMINAL_PROCESSING,
                    ):
                        return True
        os.system("")
        return True
    except Exception:
        try:
            os.system("")
        except Exception:
            pass
        return False


class _SynchronizedStdout:
    def __init__(self, manager: "TerminalOutput", stream: TextIO) -> None:
        self._manager = manager
        self._wrapped_stream = stream

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._manager.lock:
            return self._manager.write_stdout(data)

    def flush(self) -> None:
        with self._manager.lock:
            stream = self._manager._raw_stream()
            if hasattr(stream, "flush"):
                stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._wrapped_stream, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self._wrapped_stream.fileno()

    def __getattr__(self, name: str):
        return getattr(self._wrapped_stream, name)


class TerminalOutput:
    """Coordinate ANSI dashboard rendering, logging, and non-TTY fallback."""

    def __init__(self, fallback_interval_seconds: float = 5.0) -> None:
        self.lock = threading.RLock()
        self._stream: Optional[TextIO] = None
        self._active_text = ""
        self._active_line_count = 0
        self._suspend_depth = 0
        self._ansi_enabled = False
        self._ansi_ok = False
        self._fallback_interval = max(0.5, float(fallback_interval_seconds))
        self._last_fallback_write = 0.0
        self._final_full_printed = False
        self._cursor_hidden = False

    @property
    def mode_name(self) -> str:
        return "in-place ANSI dashboard" if self._ansi_enabled else "non-TTY fallback"

    @staticmethod
    def _unwrap_stream(stream: Optional[TextIO]) -> TextIO:
        resolved = sys.stdout if stream is None else stream
        seen: set[int] = set()
        while hasattr(resolved, "_wrapped_stream") and id(resolved) not in seen:
            seen.add(id(resolved))
            resolved = getattr(resolved, "_wrapped_stream")
        return resolved

    def _raw_stream(self) -> TextIO:
        if self._stream is not None:
            return self._unwrap_stream(self._stream)
        return self._unwrap_stream(sys.stdout)

    def configure_stream(self, stream: Optional[TextIO] = None) -> bool:
        resolved = self._unwrap_stream(stream)
        self._stream = resolved
        is_tty = bool(getattr(resolved, "isatty", lambda: False)())
        if is_tty and os.name == "nt":
            is_tty = _enable_windows_vt(resolved)
        self._ansi_enabled = bool(is_tty)
        self._ansi_ok = self._ansi_enabled
        return self._ansi_enabled

    def _stream_width(self) -> int:
        stream = self._raw_stream()
        if hasattr(stream, "fileno"):
            try:
                return max(1, os.get_terminal_size(stream.fileno()).columns)
            except (AttributeError, OSError, ValueError):
                pass
        try:
            return max(1, shutil.get_terminal_size(fallback=(80, 24)).columns)
        except (AttributeError, OSError, ValueError):
            return 80

    def _line_count(self, text: str) -> int:
        width = self._stream_width()
        count = 0
        for line in text.split("\n"):
            count += max(1, (len(line) + width - 1) // width)
        return count

    def _erase_active_block(self) -> None:
        if not self._ansi_enabled or not self._active_text:
            return
        if self._active_line_count <= 0:
            return
        stream = self._raw_stream()
        stream.write(f"\x1b[{self._active_line_count}A\r\x1b[J")
        stream.flush()

    def _hide_cursor(self) -> None:
        if not self._ansi_enabled or self._cursor_hidden:
            return
        stream = self._raw_stream()
        stream.write("\x1b[?25l")
        stream.flush()
        self._cursor_hidden = True

    def _show_cursor(self) -> None:
        if not self._cursor_hidden:
            return
        stream = self._raw_stream()
        stream.write("\x1b[?25h")
        stream.flush()
        self._cursor_hidden = False

    def _fit_to_terminal(self, text: str) -> str:
        width = max(1, self._stream_width())
        height = max(3, shutil.get_terminal_size(fallback=(80, 24)).lines - 2)
        lines = [line[: max(1, width - 1)] for line in text.split("\n")]
        if len(lines) > height:
            lines = lines[: height - 1] + ["... (enlarge terminal to see more)"]
        return "\n".join(lines)

    def _compact_status(self, text: str) -> str:
        fields: dict[str, str] = {}
        for raw_line in text.splitlines():
            if ":" in raw_line:
                key, value = raw_line.split(":", 1)
                fields[key.strip()] = value.strip()
        status = fields.get("Status", "PROCESSING")
        progress = fields.get("Progress", "N/A")
        processed = fields.get("Processed Frames", "?")
        total = fields.get("Total Frames", "?")
        occupancy = fields.get("Current Occupancy", "?")
        remaining = fields.get("Estimated Remaining")
        eta = f" | ETA {remaining}" if remaining else ""
        return (
            f"[{status}] {progress} | frames {processed}/{total} "
            f"| occupancy {occupancy}{eta}"
        )

    def render(self, text: str) -> None:
        normalized = text.rstrip("\n")
        with self.lock:
            stream = self._unwrap_stream(sys.stdout)
            self._stream = stream
            self.configure_stream(stream)
            if not normalized:
                return

            if self._ansi_enabled:
                if self._suspend_depth == 0:
                    fitted = self._fit_to_terminal(normalized)
                    self._erase_active_block()
                    self._hide_cursor()
                    stream.write(fitted + "\n")
                    stream.flush()
                    self._active_text = fitted
                    self._active_line_count = self._line_count(fitted)
                return

            if "Status             : COMPLETE" in normalized:
                if not self._final_full_printed:
                    stream.write(normalized + "\n")
                    stream.flush()
                    self._final_full_printed = True
                self._active_text = ""
                self._active_line_count = 0
                return

            now = time.monotonic()
            if now - self._last_fallback_write >= self._fallback_interval:
                stream.write(self._compact_status(normalized) + "\n")
                stream.flush()
                self._last_fallback_write = now

    def write_log(self, text: str) -> None:
        with self.lock:
            if not text:
                return
            stream = self._raw_stream()
            if self._ansi_enabled:
                self._erase_active_block()
                stream.write(text.rstrip("\n") + "\n")
                stream.flush()
                if self._active_text:
                    self._hide_cursor()
                    stream.write(self._active_text + "\n")
                    stream.flush()
            else:
                stream.write(text.rstrip("\n") + "\n")
                stream.flush()

    def suspend_for_log(self) -> None:
        with self.lock:
            if self._suspend_depth == 0 and self._active_text:
                self._erase_active_block()
            self._suspend_depth += 1

    def resume_after_log(self) -> None:
        with self.lock:
            if self._suspend_depth <= 0:
                return
            self._suspend_depth -= 1
            if self._suspend_depth == 0 and self._active_text and self._ansi_enabled:
                stream = self._raw_stream()
                self._hide_cursor()
                stream.write(self._active_text + "\n")
                stream.flush()

    def finish(self, clear: bool = True) -> None:
        with self.lock:
            if clear and self._ansi_enabled:
                self._erase_active_block()
            self._show_cursor()
            self._active_text = ""
            self._active_line_count = 0
            self._suspend_depth = 0

    def write_stdout(self, data: str) -> int:
        if not data:
            return 0
        stream = self._raw_stream()
        self.suspend_for_log()
        try:
            written = stream.write(data)
            stream.flush()
            return written
        finally:
            self.resume_after_log()

    @contextmanager
    def intercept_stdout(self) -> Iterator[None]:
        with self.lock:
            original = sys.stdout
            if isinstance(original, _SynchronizedStdout):
                yield
                return
            proxy = _SynchronizedStdout(self, original)
            sys.stdout = proxy
        try:
            yield
        finally:
            with self.lock:
                if sys.stdout is proxy:
                    proxy.flush()
                    sys.stdout = original


terminal_output = TerminalOutput()
