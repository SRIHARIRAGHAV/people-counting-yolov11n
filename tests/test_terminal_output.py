import io
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import main
from utils.logger import _LiveStatusStreamHandler, setup_logger
from utils.terminal_output import TerminalOutput, terminal_output


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return 1


def _screen(raw: str) -> str:
    lines: list[str] = [""]
    row = col = 0
    i = 0
    while i < len(raw):
        if raw.startswith("\x1b[", i):
            end = i + 2
            while end < len(raw) and raw[end] not in ("A", "J", "h", "l", "m"):
                end += 1
            if end >= len(raw):
                break
            cmd = raw[end]
            param = raw[i + 2:end] or "0"
            i = end + 1
            if cmd == "A":
                row = max(0, row - int(param))
            elif cmd == "J":
                if row < len(lines):
                    del lines[row + 1:]
                    lines[row] = lines[row][:col]
            continue
        ch = raw[i]
        i += 1
        if ch == "\r":
            col = 0
        elif ch == "\n":
            row += 1
            col = 0
            while row >= len(lines):
                lines.append("")
        else:
            while col >= len(lines[row]):
                lines[row] += " "
            lines[row] = lines[row][:col] + ch + lines[row][col + 1:]
            col += 1
    return "\n".join(lines)


class TestTerminalOutput(unittest.TestCase):
    def setUp(self) -> None:
        terminal_output.finish(clear=False)

    def tearDown(self) -> None:
        terminal_output.finish(clear=False)

    def test_n_renders_leave_one_dashboard_block(self) -> None:
        stream = _FakeTTY()
        manager = TerminalOutput()
        with (
            mock.patch.object(sys, "stdout", stream),
            mock.patch("utils.terminal_output._enable_windows_vt", return_value=True),
            mock.patch.object(manager, "_stream_width", return_value=80),
        ):
            for index in range(1, 31):
                manager.render(
                    "================================================\n"
                    "PEOPLE COUNTING - LIVE STATUS\n"
                    "================================================\n"
                    f"Processed Frames   : {index}"
                )

        output = stream.getvalue()
        self.assertIn("\x1b[?25l", output)
        self.assertEqual(output.count("PEOPLE COUNTING - LIVE STATUS"), 30)
        rendered = _screen(output)
        self.assertEqual(rendered.count("PEOPLE COUNTING - LIVE STATUS"), 1)
        self.assertIn("Processed Frames   : 30", rendered)

    def test_complete_table_replaces_processing_table(self) -> None:
        stream = _FakeTTY()
        manager = TerminalOutput()
        with (
            mock.patch.object(sys, "stdout", stream),
            mock.patch("utils.terminal_output._enable_windows_vt", return_value=True),
            mock.patch.object(manager, "_stream_width", return_value=80),
        ):
            manager.render("Status             : PROCESSING\nFrame: 1")
            manager.render(
                "Status             : COMPLETE\n"
                "Frame: 476\n"
                "Final session_entries=2"
            )

        rendered = _screen(stream.getvalue())
        self.assertIn("Status             : COMPLETE", rendered)
        self.assertNotIn("Status             : PROCESSING", rendered)

    def test_log_appears_above_dashboard(self) -> None:
        stream = _FakeTTY()
        manager = TerminalOutput()
        with (
            mock.patch.object(sys, "stdout", stream),
            mock.patch("utils.terminal_output._enable_windows_vt", return_value=True),
            mock.patch.object(manager, "_stream_width", return_value=80),
        ):
            manager.render("PEOPLE COUNTING - LIVE STATUS\nProcessed Frames: 10")
            manager.write_log("INFO | COUNT event")

        rendered = _screen(stream.getvalue())
        self.assertIn("INFO | COUNT event", rendered)
        self.assertIn("PEOPLE COUNTING - LIVE STATUS", rendered)
        self.assertLess(
            rendered.index("INFO | COUNT event"),
            rendered.index("PEOPLE COUNTING - LIVE STATUS"),
        )

    def test_finish_restores_cursor(self) -> None:
        stream = _FakeTTY()
        manager = TerminalOutput()
        with (
            mock.patch.object(sys, "stdout", stream),
            mock.patch("utils.terminal_output._enable_windows_vt", return_value=True),
            mock.patch.object(manager, "_stream_width", return_value=80),
        ):
            manager.render("PEOPLE COUNTING - LIVE STATUS")
            manager.finish(clear=True)

        self.assertIn("\x1b[?25h", stream.getvalue())

    def test_non_tty_prints_compact_status_not_full_table(self) -> None:
        stream = io.StringIO()
        stream.isatty = lambda: False
        manager = TerminalOutput(fallback_interval_seconds=0.5)
        with mock.patch.object(sys, "stdout", stream):
            for index in range(1, 20):
                manager.render(
                    "PEOPLE COUNTING - LIVE STATUS\n"
                    "Status             : PROCESSING\n"
                    f"Processed Frames   : {index}\n"
                    "Total Frames       : 476\n"
                    "Progress           : 10.00%\n"
                    "Current Occupancy  : 2"
                )
            manager.render(
                "PEOPLE COUNTING - LIVE STATUS\n"
                "Status             : COMPLETE\n"
                "Processed Frames   : 476\n"
                "Total Frames       : 476\n"
                "Progress           : 100.00%\n"
                "Current Occupancy  : 2"
            )

        output = stream.getvalue()
        self.assertNotEqual(output.count("PEOPLE COUNTING - LIVE STATUS"), 20)
        self.assertIn("PEOPLE COUNTING - LIVE STATUS", output)
        self.assertIn("Status             : COMPLETE", output)

    def test_setup_logger_uses_synchronized_handler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger_name = "test_terminal_output_logger"
            logging.getLogger(logger_name).handlers.clear()
            logger = setup_logger(name=logger_name, log_dir=Path(tmp))
            try:
                self.assertTrue(
                    any(isinstance(h, _LiveStatusStreamHandler) for h in logger.handlers)
                )
            finally:
                for h in list(logger.handlers):
                    h.close()
                logging.getLogger(logger_name).handlers.clear()


if __name__ == "__main__":
    unittest.main()
