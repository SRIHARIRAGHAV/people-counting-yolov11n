"""Demo for the fixed-width live terminal dashboard; no YOLO model is loaded."""

from __future__ import annotations

import random
import time

from utils.terminal_output import TerminalOutput


def main() -> int:
    terminal = TerminalOutput()
    terminal.configure_stream()
    terminal.start()
    for index in range(60):
        track_count = (index * 3) % 13
        entries = index // 14
        exits = index // 20
        state = {
            "source_name": "park_video",
            "source_type": "VIDEO",
            "status": "PROCESSING",
            "width": 1038,
            "height": 480,
            "source_fps": 30.0,
            "processing_fps": 9.4,
            "device": "cpu",
            "total_unique_people": 98,
            "total_entries": entries,
            "total_exits": exits,
            "current_occupancy": max(0, entries - exits),
            "active_ids": list(range(1, track_count + 1)),
            "captured_frames": 388,
            "processed_frames": min(476, 384 + index),
            "total_frames": 476,
            "recording": True,
            "recent_events": [
                "COUNT: simulated frame update",
                f"ACTIVE TRACKS: {track_count}",
            ],
        }
        terminal.render(state)
        time.sleep(0.25)

    final_state = {
        "source_name": "park_video",
        "source_type": "VIDEO",
        "status": "COMPLETE",
        "width": 1038,
        "height": 480,
        "source_fps": 30.0,
        "processing_fps": 9.4,
        "device": "cpu",
        "total_unique_people": 98,
        "total_entries": 3,
        "total_exits": 1,
        "current_occupancy": 2,
        "active_ids": [10],
        "captured_frames": 476,
        "processed_frames": 476,
        "total_frames": 476,
        "recording": True,
        "recent_events": ["Final session summary"],
    }
    terminal.stop(
        final_state,
        "Final session_entries=3 session_exits=1 occupancy=2",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
