import io
import sys
from unittest import mock

from utils.terminal_output import (
    TerminalOutput,
    build_dashboard_lines,
    build_compact_lines,
    build_minimal_line,
    choose_layout,
    fallback_decision,
)


def _base_state(track_count: int = 0) -> dict:
    return {
        "source_name": "park_video",
        "source_type": "VIDEO",
        "status": "PROCESSING",
        "width": 1038,
        "height": 480,
        "source_fps": 30.0,
        "processing_fps": 9.4,
        "total_unique_people": 98,
        "total_entries": 3,
        "total_exits": 1,
        "today_entries": 20,
        "today_exits": 15,
        "reporting_date": "15-12-2026",
        "reset_time": "12:00 AM",
        "timezone": "Asia/Kolkata",
        "current_occupancy": 2,
        "active_ids": list(range(1, track_count + 1)),
        "captured_frames": 388,
        "processed_frames": 384,
        "total_frames": 476,
        "recording": True,
        "recent_events": [],
    }


def test_all_dashboard_lines_are_exactly_72_characters():
    lines = build_dashboard_lines(_base_state(5))
    assert len(lines) > 0
    assert {len(line) for line in lines} == {72}


def test_dashboard_height_is_constant_for_active_track_counts():
    heights = {
        len(build_dashboard_lines(_base_state(track_count)))
        for track_count in (0, 1, 5, 12)
    }
    assert heights == {50}


def test_compact_layout_width_height_and_active_counts():
    heights = {
        len(build_compact_lines(_base_state(track_count)))
        for track_count in (0, 1, 5, 12)
    }
    assert heights == {14}
    assert all(
        len(line) == 72
        for count in (0, 1, 5, 12)
        for line in build_compact_lines(_base_state(count))
    )


def test_choose_layout_for_terminal_sizes():
    assert choose_layout(60, 120, True) == "full"
    assert choose_layout(30, 120, True) == "compact"
    assert choose_layout(20, 120, True) == "compact"
    assert choose_layout(8, 120, True) == "minimal"
    assert choose_layout(60, 50, True) == "minimal"
    assert choose_layout(60, 120, False) == "fallback"


def test_minimal_line_is_clipped():
    line = build_minimal_line(_base_state(12) | {"status": "PROCESSING"}, 40)
    assert len(line) <= 39


def test_render_writes_repeated_states_before_stop():
    class FakeTTY(io.StringIO):
        def isatty(self):
            return True

        def fileno(self):
            return 1

    stream = FakeTTY()
    terminal = TerminalOutput()
    with (
        mock.patch.object(sys, "stdout", stream),
        mock.patch.object(terminal, "_stream_size", return_value=(120, 24)),
        mock.patch("utils.terminal_output._enable_windows_vt", return_value=True),
    ):
        terminal.configure_stream(stream)
        terminal.start()
        for processed in (10, 20, 30):
            state = _base_state(2)
            state["processed_frames"] = processed
            terminal.render(state)
        terminal.stop(_base_state(2) | {"status": "COMPLETE"})

    assert stream.tell() > 0
    output = stream.getvalue()
    assert "\x1b[H" in output


def test_more_than_five_tracks_uses_last_row_for_remaining_count():
    lines = build_dashboard_lines(_base_state(12))
    assert any(" +8 more" in line for line in lines) or any("+8 more" in line for line in lines)


def test_dashboard_displays_daily_counts_and_reporting_configuration():
    lines = build_dashboard_lines(_base_state())
    text = "\n".join(lines)
    assert "Today's Entries" in text
    assert "Today's Exits" in text
    assert "Today's Entries               : 20" in text
    assert "Today's Exits                 : 15" in text
    assert "Reporting Date" in text
    assert "15-12-2026" in text
    assert "12:00 AM" in text
    assert "Asia/Kolkata" in text
    compact_text = "\n".join(build_compact_lines(_base_state()))
    assert "Reporting Date: 15-12-2026" in compact_text
    assert "Daily Reset: 12:00 AM" in compact_text
    assert "Timezone: Asia/Kolkata" in compact_text


def test_long_values_are_truncated_without_wrapping():
    state = _base_state(0)
    state["source_name"] = "X" * 300
    lines = build_dashboard_lines(state)
    assert all(len(line) == 72 for line in lines)
    assert all("\n" not in line for line in lines)


def test_fallback_decision_for_non_tty_and_small_terminal():
    assert fallback_decision(False, 120, 60) == (False, "stdout is not a TTY")
    allowed, reason = fallback_decision(True, 73, 60)
    assert not allowed
    assert "Terminal too small" in reason
    assert fallback_decision(True, 74, 50)[0]


def test_video_status_complete_requires_genuine_completion():
    from main import _final_processing_status, _video_processing_complete

    assert _video_processing_complete("video", True, None, 919, 919)
    assert not _video_processing_complete("video", True, None, 115, 919)
    assert not _video_processing_complete("video", False, None, 919, 919)
    assert _final_processing_status("video", False, None, False) == "STOPPED"
    assert _final_processing_status("video", True, None, True) == "STOPPED"
    assert _final_processing_status("video", False, None, True) == "COMPLETE"
    assert _final_processing_status("video", False, "decoder failed", False) == "ERROR"

