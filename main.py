"""People Counting application entry point."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

try:
    from .utils.config_loader import ConfigLoader
    from .utils.logger import setup_logger
    from .utils.terminal_output import terminal_output
    from .detection.person_detector import PersonDetector
    from .tracking.bytetrack_manager import ByteTrackManager
    from .counting.line_counter import LineCounter
    from .video.video_capture import VideoCapture
    from .video.video_display import VideoDisplay
    from .performance.fps_monitor import FPSMonitor
    from .integration.counting_api import CountingAPI
except ImportError:
    from utils.config_loader import ConfigLoader
    from utils.logger import setup_logger
    from utils.terminal_output import terminal_output
    from detection.person_detector import PersonDetector
    from tracking.bytetrack_manager import ByteTrackManager
    from counting.line_counter import LineCounter
    from video.video_capture import VideoCapture
    from video.video_display import VideoDisplay
    from performance.fps_monitor import FPSMonitor
    from integration.counting_api import CountingAPI


PROJECT_ROOT = Path(__file__).resolve().parent


def select_option(prompt: str, options: dict[str, str], default: str) -> str:
    print(prompt)
    for key, label in options.items():
        print(f"{key}. {label}")
    selection = input("Selection: ").strip()
    return selection if selection in options else default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time people counting")
    parser.add_argument("--source-type", choices=["video", "rtsp", "usb"], help="Capture source type")
    parser.add_argument("--source", help="Video path, RTSP URL or USB index")
    parser.add_argument("--mode", choices=["auto", "cpu", "gpu", "cuda"], help="Legacy inference mode alias")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "gpu"], help="Inference device")
    parser.add_argument("--config", help="Relative configuration YAML path")
    parser.add_argument("--output", help="Annotated output video path")
    parser.add_argument("--camera-config", help="Relative JSON camera configuration path")
    parser.add_argument("--no-display", action="store_true", help="Do not open an OpenCV window")
    parser.add_argument("--no-output", action="store_true", help="Do not save annotated video")
    return parser.parse_args()


def interactive_selections(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> tuple[str, str, str]:
    video = config.get("video", {})
    execution = config.get("execution", {})

    source_type = args.source_type
    source = args.source
    mode = args.device or args.mode

    if source_type is None:
        source_type = str(video.get("source_type", "usb")).lower()

    if source is None:
        source = str(video.get("source", "0"))

    if mode is None:
        mode = str(execution.get("mode", execution.get("device", "auto"))).lower()
    return source_type, source, mode


def configured_input_source(
    raw,
    project_root,
    source_type_override=None,
    source_override=None,
    interactive=False,
):
    """Resolve and validate either a named YAML source, CLI override or menu selection."""
    if not isinstance(raw, dict):
        raise ValueError("Input source configuration must be a mapping.")
    input_selection = raw.get("input_selection")
    sources = raw.get("sources")
    if not isinstance(input_selection, dict) or not isinstance(sources, dict):
        raise ValueError(
            "Input source configuration must define input_selection and sources mappings."
        )

    def validate_source(source_type, value):
        source_type = str(source_type).lower()
        if source_type == "video":
            if isinstance(value, (list, tuple)):
                raw_candidates = [str(item).strip() for item in value]
            elif value is not None:
                raw_candidates = [str(value).strip()]
            else:
                raw_candidates = []
            raw_candidates = [candidate for candidate in raw_candidates if candidate]
            if not raw_candidates:
                raise ValueError("Video source path must not be empty.")

            attempted_paths: list[Path] = []
            for raw_path in raw_candidates:
                path = Path(raw_path).expanduser()
                if not path.is_absolute():
                    path = Path(project_root) / path
                resolved_path = path.resolve()
                attempted_paths.append(resolved_path)
                if resolved_path.is_file():
                    return "video", str(resolved_path), f"Video path: {raw_path}"

            attempted = "\n".join(f"- {path}" for path in attempted_paths)
            raise FileNotFoundError(
                f"No configured video path exists. Attempted paths:\n{attempted}"
            )

        if source_type == "usb":
            if isinstance(value, bool) or (
                isinstance(value, float) and not value.is_integer()
            ):
                raise ValueError("Invalid USB camera index.")
            try:
                camera_index = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid USB camera index.") from exc
            if camera_index < 0:
                raise ValueError("Invalid USB camera index.")
            return "usb", camera_index, f"USB camera index: {camera_index}"

        if source_type == "rtsp":
            url = str(value).strip() if value is not None else ""
            try:
                parsed_url = urlsplit(url)
                valid_url = (
                    parsed_url.scheme.lower() == "rtsp"
                    and bool(parsed_url.hostname)
                    and (parsed_url.port is None or 0 < parsed_url.port < 65536)
                )
            except ValueError:
                valid_url = False
            if not valid_url:
                raise ValueError("Invalid RTSP URL.")
            return "rtsp", url, "RTSP camera"

        raise ValueError("Input source type must be video, usb, or rtsp.")

    if source_type_override is not None or source_override is not None:
        if source_type_override is None or source_override is None:
            raise ValueError("Both --source-type and --source are required for an override.")
        return validate_source(source_type_override, source_override)

    if not interactive:
        source_name = input_selection.get("active_source")
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("input_selection.active_source must name a source.")
        source_config = sources.get(source_name)
        if not isinstance(source_config, dict):
            raise ValueError(f"Selected source '{source_name}' is not defined.")
        if source_config.get("enabled") is not True:
            raise ValueError(f"Selected source '{source_name}' is disabled.")
        source_type = source_config.get("type")
        source_fields = {"video": "path", "usb": "camera_index", "rtsp": "url"}
        if source_type not in source_fields:
            raise ValueError(
                f"Selected source '{source_name}' has an invalid source type."
            )
        return validate_source(source_type, source_config.get(source_fields[source_type]))

    source_types = {
        "1": ("video", "VIDEO FILE"),
        "2": ("usb", "USB CAMERA"),
        "3": ("rtsp", "RTSP CAMERA"),
    }

    while True:
        print("\n" + "=" * 45)
        print("          PEOPLE COUNTING SYSTEM")
        print("=" * 45)
        print("\nSelect Input Source:")
        print("1. Video File")
        print("2. USB Camera")
        print("3. RTSP Camera")
        print("4. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "4":
            print("Exiting application.")
            raise SystemExit(0)

        if choice not in source_types:
            print("Invalid choice. Please select 1, 2, 3, or 4.")
            continue

        selected_type, display_name = source_types[choice]

        available_sources = [
            (name, config)
            for name, config in sources.items()
            if isinstance(config, dict)
            and config.get("type") == selected_type
            and config.get("enabled") is True
        ]

        if not available_sources:
            print(f"\nNo enabled {display_name} sources found.")
            print("Enable at least one source in configs/input_sources.yaml.")
            continue

        print(f"\nAvailable {display_name} SOURCES:")
        print("-" * 45)

        for index, (name, config) in enumerate(available_sources, start=1):
            if selected_type == "video":
                path_value = config.get("path", "")
                if isinstance(path_value, list):
                    description = " | ".join(str(path) for path in path_value)
                else:
                    description = str(path_value)
            elif selected_type == "usb":
                description = f"Camera index {config.get('camera_index')}"
            else:
                description = "Configured RTSP stream"

            print(f"{index}. {name} - {description}")

        print(f"{len(available_sources) + 1}. Back")

        while True:
            try:
                source_choice = int(
                    input("\nSelect source: ").strip()
                )
            except ValueError:
                print("Enter a valid number.")
                continue

            if source_choice == len(available_sources) + 1:
                break

            if not 1 <= source_choice <= len(available_sources):
                print("Invalid selection.")
                continue

            source_name, config = available_sources[source_choice - 1]

            if selected_type == "video":
                source_value = config.get("path", "")
            elif selected_type == "usb":
                source_value = config.get("camera_index")
            else:
                source_value = config.get("url", "")

            try:
                source_type, source, _ = validate_source(
                    selected_type,
                    source_value,
                )
            except ValueError as exc:
                print(str(exc))
                break

            label = f"{source_name} ({display_name})"
            print("\nSelected source:", label)
            return source_type, source, label


def resolve_source_identity(
    input_config: dict,
    source_type: str,
    source: Any,
) -> tuple[str, bool]:
    """Return a safe stable camera ID and whether occupancy is session-only."""
    source_type = str(source_type).lower()
    if source_type == "video":
        return "video_session", True
    if source_type == "usb":
        try:
            camera_index = int(source)
        except (TypeError, ValueError):
            camera_index = str(source).strip()
        return f"usb_{camera_index}", False
    if source_type == "rtsp":
        sources = input_config.get("sources", {}) if isinstance(input_config, dict) else {}
        if isinstance(sources, dict):
            for source_name, source_config in sources.items():
                if (
                    isinstance(source_config, dict)
                    and str(source_config.get("type", "")).lower() == "rtsp"
                    and str(source_config.get("url", "")).strip() == str(source).strip()
                ):
                    safe_name = "".join(
                        character if character.isalnum() or character in "-_" else "_"
                        for character in str(source_name).strip()
                    ).strip("_")
                    return safe_name if safe_name else "rtsp_camera", False

        try:
            parsed = urlsplit(str(source))
            host = parsed.hostname or "unknown"
            port = parsed.port
            path = parsed.path.rstrip("/") or ""
            identity = f"{host}:{port}" if port else host
            identity = f"{identity}{path}"
            safe_identity = "".join(
                character if character.isalnum() or character in "-_.:" else "_"
                for character in identity
            ).strip("_")
            return f"rtsp_{safe_identity}" if safe_identity else "rtsp_camera", False
        except ValueError:
            return "rtsp_camera", False

    return "unknown_source", False


def entrance_config_key(source_type: str, source: Any, camera_id: str) -> str:
    """Return a stable entrance configuration key for a source."""
    source_type = str(source_type).lower()
    if source_type == "video":
        name = Path(str(source)).stem or "video"
        safe_name = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in name
        ).strip("_")
        return f"video_{safe_name or 'session'}"
    return camera_id


def resolve_output_path(config: dict) -> None:
    output_path = config.get("video", {}).get("output_path")
    if not output_path:
        return
    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if path.suffix.lower() != ".mp4":
        path = path.with_suffix(".mp4")
    if path.exists():
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = path.with_name(f"{path.stem}_{timestamp}{path.suffix}")
    config["video"]["output_path"] = str(path)


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _print_live_status(
    *,
    source_name: str,
    source_type: str,
    status: str,
    width: int,
    height: int,
    source_fps: float,
    captured_frames: int,
    processed_frames: int,
    total_frames: int,
    elapsed_seconds: float,
    starting_occupancy: int,
    current_occupancy: int,
    session_entries: int,
    session_exits: int,
    active_tracks: int,
    active_ids: list[int],
    lifetime_entries: int,
    lifetime_exits: int,
    fps_snapshot: dict[str, Any],
    recording: bool,
    output_path: str,
) -> None:
    progress = (
        f"{processed_frames / total_frames * 100:.2f}%"
        if total_frames > 0
        else "N/A"
    )
    remaining = ""
    if total_frames > 0 and processed_frames > 0:
        remaining_frames = max(0, total_frames - processed_frames)
        elapsed_per_frame = elapsed_seconds / processed_frames
        remaining = f"\nEstimated Remaining : {_format_duration(remaining_frames * elapsed_per_frame)}"

    lines = [
        "==============================================================",
        "                  PEOPLE COUNTING - LIVE STATUS",
        "==============================================================",
        f"Source             : {source_name}",
        f"Source Type        : {source_type.upper()}",
        f"Status             : {status}",
        f"Resolution         : {width} x {height}",
        f"Source FPS         : {source_fps:.2f}" if source_fps > 0 else "Source FPS         : N/A",
        "--------------------------------------------------------------",
        "VIDEO / STREAM PROGRESS",
        f"Captured Frames    : {captured_frames}",
        f"Processed Frames   : {processed_frames}",
        f"Total Frames       : {total_frames if total_frames > 0 else 'N/A'}",
        f"Progress           : {progress}",
        f"Elapsed Time       : {_format_duration(elapsed_seconds)}",
        remaining.lstrip("\n") if remaining else "",
        "--------------------------------------------------------------",
        "LIVE COUNTING",
        f"Starting Occupancy : {starting_occupancy}",
        f"Current Occupancy  : {current_occupancy}",
        f"Session Entries    : {session_entries}",
        f"Session Exits      : {session_exits}",
        f"Lifetime Entries   : {lifetime_entries}",
        f"Lifetime Exits     : {lifetime_exits}",
        f"Active Persons     : {active_tracks}",
        f"Active Track IDs   : {', '.join(str(track_id) for track_id in active_ids) if active_ids else '-'}",
        "--------------------------------------------------------------",
        "PERFORMANCE",
        f"Capture FPS        : {fps_snapshot.get('capture_fps', 0.0):.2f}",
        f"Processing FPS     : {fps_snapshot.get('processing_fps', 0.0):.2f}",
        f"Inference FPS      : {fps_snapshot.get('inference_fps', 0.0):.2f}",
        f"Display FPS        : {fps_snapshot.get('display_fps', 0.0):.2f}",
        f"Average Inference  : {fps_snapshot.get('average_inference_latency_ms', 0.0):.2f} ms",
        f"Average Tracking   : {fps_snapshot.get('average_tracking_latency_ms', 0.0):.2f} ms",
        f"CPU Usage          : {fps_snapshot.get('cpu_percent', 0.0):.1f}%",
        f"Memory Usage       : {fps_snapshot.get('memory_rss_mib', 0.0):.1f} MB",
        "--------------------------------------------------------------",
        f"Recording          : {'ACTIVE' if recording else 'DISABLED'}",
        f"Output             : {output_path}",
        "==============================================================",
    ]
    text = "\n".join(line for line in lines if line)
    terminal_output.render(text)


def run() -> int:
    args = parse_args()
    logger = setup_logger(log_dir=PROJECT_ROOT / "outputs" / "logs")
    terminal_output.configure_stream()
    logger.info("Terminal dashboard mode: %s", terminal_output.mode_name)

    try:
        config_loader = ConfigLoader(PROJECT_ROOT)
        logger.info("Application startup.")
        logger.info("Loading input_sources.yaml...")
        input_config = config_loader.load("configs/input_sources.yaml")
        config = config_loader.load(args.config or "configs/config.yaml")
        if args.camera_config:
            camera = config_loader.load_camera(args.camera_config)
            config = config_loader.apply_camera(config, camera)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Configuration loaded: %s", args.config or "configs/config.yaml")
    _, _, mode = interactive_selections(args, config)
    try:
        source_type, source, source_description = configured_input_source(
            input_config,
            PROJECT_ROOT,
            source_type_override=args.source_type,
            source_override=args.source,
            interactive=True,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if mode == "cuda":
        mode = "gpu"
    config["execution"]["mode"] = mode
    config["video"]["source_type"] = source_type
    config["video"]["source"] = source
    config["video"]["source_label"] = source_description
    if source_type == "video":
        config["video"]["frame_skip"] = 0
    source_camera_id, session_only = resolve_source_identity(
        input_config,
        source_type,
        source,
    )
    config["counting"]["camera_id"] = source_camera_id
    config["counting"]["session_only"] = session_only
    if session_only:
        config["counting"]["initial_occupancy"] = 0
        config["counting"]["persistence_path"] = ":memory:"
    if args.no_display:
        config["video"]["display_enabled"] = False
    if args.no_output:
        config["video"]["output_enabled"] = False
    if args.output:
        config["video"]["output_enabled"] = True
        config["video"]["output_path"] = args.output
    resolve_output_path(config)
    logger.info("Selected input source: %s", source_type.upper())
    logger.info("%s", source_description)

    try:
        detector = PersonDetector(config, PROJECT_ROOT)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.error("Person detector initialization failed: %s", exc)
        return 1
    logger.info("Model checkpoint: %s", detector.model_path)
    logger.info("Model loaded successfully.")
    logger.info("Selected device: %s", detector.device)

    tracker = ByteTrackManager(config, detector)
    logger.info("ByteTrack tracker initialized.")
    fps = FPSMonitor(config.get("performance", {}).get("fps_log_interval_seconds", 5.0))
    fps.configure_resource_monitoring(
        float(
            config.get("performance", {}).get(
                "resource_log_interval_seconds",
                5.0,
            )
        )
    )
    capture = VideoCapture(config)
    display = VideoDisplay(config)
    counter: Optional[LineCounter] = None
    api: Optional[CountingAPI] = None
    session_start_entries = 0
    session_start_exits = 0
    session_start_occupancy = 0
    frame_skip = max(0, int(config.get("video", {}).get("frame_skip", 0)))
    frame_index = 0
    last_tracks: list[Any] = []
    processed_frames = 0
    processing_started = time.monotonic()
    last_status_print = 0.0
    try:
        logger.info("Connecting to %s source...", source_type)
        if not capture.start():
            if source_type == "usb":
                logger.error(
                    "Could not connect to USB camera index %d. %s",
                    source,
                    capture.last_error or "",
                )
            else:
                logger.error("Could not connect to %s source.", source_type.upper())
            return 1
        logger.info("%s source connected.", source_type.upper())
        if source_type == "usb":
            logger.info(
                "USB camera index=%d backend=%s",
                source,
                capture.backend_name,
            )

        first_frame_ok, first_frame = capture.read()
        if not first_frame_ok or first_frame is None:
            logger.error("Connected source did not provide a valid first frame.")
            return 1
        source_height, source_width = first_frame.shape[:2]
        capture.source_width = int(source_width)
        capture.source_height = int(source_height)
        display.configure_playback(capture.source_fps, source_type)
        logger.info(
            "Source frame dimensions retained: %dx%d",
            capture.source_width,
            capture.source_height,
        )

        entrance_key = entrance_config_key(source_type, source, source_camera_id)
        saved_entrance = config_loader.load_entrance(entrance_key)
        if saved_entrance is not None:
            saved_line = saved_entrance.get("line", {})
            config["counting"]["line"] = {
                "point_a": list(saved_line.get("point_a", [320, 360])),
                "point_b": list(saved_line.get("point_b", [320, 720])),
            }
            line_reference_width = float(saved_entrance.get("reference_width", source_width))
            line_reference_height = float(saved_entrance.get("reference_height", source_height))
            config["counting"]["entry_direction"] = str(saved_entrance.get("entry_direction", "a_to_b"))
            config["counting"]["exit_direction"] = str(saved_entrance.get("exit_direction", "b_to_a"))
            if "towards_camera_side" in saved_entrance:
                config["counting"]["towards_camera_side"] = str(saved_entrance["towards_camera_side"])
            if "away_camera_side" in saved_entrance:
                config["counting"]["away_camera_side"] = str(saved_entrance["away_camera_side"])
            elif config["counting"]["entry_direction"] == "a_to_b":
                config["counting"]["towards_camera_side"] = "b"
                config["counting"]["away_camera_side"] = "a"
            else:
                config["counting"]["towards_camera_side"] = "a"
                config["counting"]["away_camera_side"] = "b"
            logger.info("Loaded saved entrance geometry: camera=%s", entrance_key)
        elif display.display_enabled:
            selected_line = display.select_counting_line(first_frame)
            if selected_line is None:
                logger.info("Counting-line selection cancelled.")
                return 0
            config["counting"]["line"] = {
                "point_a": list(selected_line[0]),
                "point_b": list(selected_line[1]),
            }
            config["counting"]["entry_direction"] = display.entry_direction
            config["counting"]["exit_direction"] = (
                "b_to_a" if display.entry_direction == "a_to_b" else "a_to_b"
            )
            towards_side = "b" if display.entry_direction == "a_to_b" else "a"
            away_side = "a" if towards_side == "b" else "b"
            config["counting"]["towards_camera_side"] = towards_side
            config["counting"]["away_camera_side"] = away_side
            line_reference_width = source_width
            line_reference_height = source_height
            config_loader.save_entrance(
                entrance_key,
                {
                    "reference_width": source_width,
                    "reference_height": source_height,
                    "line": config["counting"]["line"],
                    "entry_direction": str(config["counting"].get("entry_direction", "a_to_b")),
                    "exit_direction": str(config["counting"].get("exit_direction", "b_to_a")),
                    "towards_camera_side": towards_side,
                    "away_camera_side": away_side,
                },
            )
            logger.info(
                "Saved entrance geometry once: camera=%s point_a=%s point_b=%s",
                entrance_key,
                selected_line[0],
                selected_line[1],
            )
        else:
            line_reference_width = float(
                config["counting"].get("line_reference_width", 640)
            )
            line_reference_height = float(
                config["counting"].get("line_reference_height", 720)
            )
            configured_line = config["counting"].get("line", {})
            entry_direction = str(config["counting"].get("entry_direction", "a_to_b"))
            exit_direction = str(config["counting"].get("exit_direction", "b_to_a"))
            towards_side = str(config["counting"].get(
                "towards_camera_side",
                "b" if entry_direction == "a_to_b" else "a",
            ))
            away_side = str(config["counting"].get(
                "away_camera_side",
                "a" if towards_side == "b" else "b",
            ))
            config_loader.save_entrance(
                entrance_key,
                {
                    "reference_width": line_reference_width,
                    "reference_height": line_reference_height,
                    "line": {
                        "point_a": list(configured_line.get("point_a", [320, 360])),
                        "point_b": list(configured_line.get("point_b", [320, 720])),
                    },
                    "entry_direction": entry_direction,
                    "exit_direction": exit_direction,
                    "towards_camera_side": towards_side,
                    "away_camera_side": away_side,
                },
            )
            logger.info(
                "Saved default entrance geometry for non-display startup: camera=%s",
                entrance_key,
            )

        configured_line = config["counting"].get("line", {})
        configured_a = tuple(
            float(value)
            for value in configured_line.get("point_a", [320, 360])
        )
        configured_b = tuple(
            float(value)
            for value in configured_line.get("point_b", [320, 720])
        )
        scaled_a, scaled_b = LineCounter.scale_line_for_frame(
            configured_a,
            configured_b,
            source_width,
            source_height,
            line_reference_width,
            line_reference_height,
        )
        config["counting"]["line"] = {
            "point_a": [scaled_a[0], scaled_a[1]],
            "point_b": [scaled_b[0], scaled_b[1]],
        }
        display.point_a = (int(round(scaled_a[0])), int(round(scaled_a[1])))
        display.point_b = (int(round(scaled_b[0])), int(round(scaled_b[1])))

        counter = LineCounter(config, PROJECT_ROOT)
        session_start_entries = counter.total_entries
        session_start_exits = counter.total_exits
        session_start_occupancy = counter.current_occupancy
        logger.info(
            "Persisted totals loaded from SQLite: entries=%d exits=%d occupancy=%d",
            session_start_entries,
            session_start_exits,
            session_start_occupancy,
        )
        api = CountingAPI(counter, fps, detector.device)
        api_config = config.get("api", {})
        if bool(api_config.get("enabled", False)):
            try:
                api.start_server(
                    str(api_config.get("host", "127.0.0.1")),
                    int(api_config.get("port", 8000)),
                )
                logger.info(
                    "REST API listening at http://%s:%s",
                    api_config.get("host", "127.0.0.1"),
                    int(api_config.get("port", 8000)),
                )
            except RuntimeError as exc:
                logger.warning("%s", exc)

        logger.info(
            "Output recording: %s",
            "enabled" if config["video"].get("output_enabled") else "disabled",
        )
        if config["video"].get("output_enabled"):
            logger.info("Annotated output: %s", display.output_path)
        logger.info(
            "Started type=%s mode=%s device=%s precision=%s",
            source_type,
            mode,
            detector.device,
            "fp16" if detector.fp16 else "fp32",
        )

        writer_initialized = False
        frame = first_frame
        processed_frames = 0
        processing_started = time.monotonic()
        last_status_print = 0.0
        with terminal_output.intercept_stdout():
            while True:
                if frame is None:
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        if source_type == "video":
                            if capture.capture_finished and capture.queue.empty():
                                break
                            time.sleep(0.01)
                            continue
                        time.sleep(0.01)
                        continue

                if not writer_initialized:
                    configured_output_fps = float(
                        config.get("video", {}).get("output_fps", 30.0)
                    )
                    output_writer_fps = (
                        capture.source_fps
                        if source_type == "video" and capture.source_fps > 0
                        else configured_output_fps
                    )
                    display.initialize_writer(
                        frame,
                        output_writer_fps,
                    )
                    writer_initialized = True
                    if config["video"].get("output_enabled"):
                        logger.info(
                            "Video writer initialized: path=%s fps=%.2f size=%s",
                            display.output_path,
                            display.writer_fps,
                            display.writer_size,
                        )

                fps.capture_frame()
                fps.record_capture_fps(capture.capture_fps)
                processing_start = time.perf_counter()
                should_process = (
                    source_type != "video"
                    and frame_index % (frame_skip + 1) == 0
                ) or source_type == "video"
                tracks = last_tracks
                new_events: list[dict[str, Any]] = []
                if should_process:
                    tracks = tracker.update(frame)
                    last_tracks = tracks
                    fps.record_inference(tracker.last_inference_ms / 1000.0)
                    fps.record_tracking(tracker.last_tracking_ms / 1000.0)
                    counting_start = time.perf_counter()
                    new_events = counter.process_tracks(tracks)
                    fps.record_counting(time.perf_counter() - counting_start)
                    for event in new_events:
                        session_entries = counter.session_entries
                        session_exits = counter.session_exits
                        logger.info(
                            "COUNT session_event=%s id=%s direction=%s "
                            "session_entries=%d session_exits=%d total_entries=%d total_exits=%d",
                            event["event_type"],
                            event["tracking_id"],
                            event["direction"],
                            session_entries,
                            session_exits,
                            counter.total_entries,
                            counter.total_exits,
                        )

                fps.record_processing(time.perf_counter() - processing_start)
                fps.sample_resources()
                snapshot = api.get_snapshot(active_tracks=len(tracks))
                processed_frames += 1

                if display.needs_rendering():
                    annotated = display.draw(
                        frame,
                        tracks,
                        snapshot["total_entries"],
                        snapshot["total_exits"],
                        snapshot["current_occupancy"],
                        snapshot["processing_fps"],
                        snapshot["inference_fps"],
                        snapshot["device"],
                        counter.session_entries,
                        counter.session_exits,
                    )
                else:
                    annotated = frame
                frame_index += 1
                if display.display_enabled:
                    fps.record_display()
                if display.show(annotated):
                    logger.info("Exit requested by user.")
                    break

                now_status = time.monotonic()
                if now_status - last_status_print >= 1.0:
                    last_status_print = now_status
                    _print_live_status(
                        source_name=source_description,
                        source_type=source_type,
                        status="PROCESSING" if source_type == "video" else "LIVE",
                        width=capture.source_width,
                        height=capture.source_height,
                        source_fps=capture.source_fps,
                        captured_frames=capture.captured_frames,
                        processed_frames=processed_frames,
                        total_frames=capture.total_source_frames,
                        elapsed_seconds=now_status - processing_started,
                        starting_occupancy=session_start_occupancy,
                        current_occupancy=counter.current_occupancy,
                        session_entries=counter.session_entries,
                        session_exits=counter.session_exits,
                        active_tracks=len(tracks),
                        active_ids=[track.track_id for track in tracks[:20]],
                        lifetime_entries=counter.total_entries,
                        lifetime_exits=counter.total_exits,
                        fps_snapshot=fps.snapshot(),
                        recording=config["video"].get("output_enabled", False),
                        output_path=display.output_path,
                    )
                frame = None
    except KeyboardInterrupt:
        logger.info("Application interrupted.")
    finally:
        try:
            capture.release()
        finally:
            try:
                display.release()
            finally:
                if config["video"].get("output_enabled"):
                    if display.writer_error:
                        logger.error("Video writer error: %s", display.writer_error)
                    elif display.recording_complete:
                        logger.info(
                            "Verified output recording: path=%s frames=%d fps=%.2f size=%s",
                            display.output_path,
                            display.frames_written,
                            display.writer_fps,
                            display.writer_size,
                        )
                    elif display.frames_written == 0:
                        logger.info("No output recording was finalized.")
                if display.window_error:
                    logger.error("OpenCV window cleanup error: %s", display.window_error)
                if source_type == "video":
                    complete = (
                        capture.decoded_error is None
                        and capture.total_source_frames > 0
                        and processed_frames >= capture.total_source_frames
                    )
                    logger.info(
                        "Video processing summary: captured=%d processed=%d "
                        "source_metadata_frames=%d complete=%s",
                        capture.captured_frames,
                        processed_frames,
                        capture.total_source_frames,
                        "yes" if complete else "no",
                    )
                    if capture.decoded_error:
                        logger.error("%s", capture.decoded_error)
                if counter is not None:
                    try:
                        _print_live_status(
                            source_name=source_description,
                            source_type=source_type,
                            status="COMPLETE" if source_type == "video" else "STOPPED",
                            width=capture.source_width,
                            height=capture.source_height,
                            source_fps=capture.source_fps,
                            captured_frames=capture.captured_frames,
                            processed_frames=processed_frames,
                            total_frames=capture.total_source_frames,
                            elapsed_seconds=max(
                                0.0,
                                time.monotonic() - processing_started,
                            ),
                            starting_occupancy=session_start_occupancy,
                            current_occupancy=counter.current_occupancy,
                            session_entries=counter.session_entries,
                            session_exits=counter.session_exits,
                            active_tracks=len(last_tracks),
                            active_ids=[track.track_id for track in last_tracks[:20]],
                            lifetime_entries=counter.total_entries,
                            lifetime_exits=counter.total_exits,
                            fps_snapshot=fps.snapshot(),
                            recording=config["video"].get("output_enabled", False),
                            output_path=display.output_path,
                        )
                        terminal_output.finish(clear=False)
                        print(
                            f"Final session_entries={counter.session_entries} "
                            f"session_exits={counter.session_exits} "
                            f"total_entries={counter.total_entries} "
                            f"total_exits={counter.total_exits} "
                            f"occupancy={counter.current_occupancy} "
                            f"session_occupancy_change={counter.current_occupancy - session_start_occupancy}"
                        )
                    finally:
                        terminal_output.finish(clear=True)
                        counter.occupancy.close()
                else:
                    terminal_output.finish(clear=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
