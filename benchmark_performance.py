"""CPU benchmark for YOLO11n detection and ByteTrack processing."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import yaml

try:
    import psutil
except ImportError:
    psutil = None

from detection.person_detector import PersonDetector
from tracking.bytetrack_manager import ByteTrackManager


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark people counting CPU performance")
    parser.add_argument("--source", default="video/park_video.mp4")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--image-width", type=int)
    parser.add_argument("--image-height", type=int)
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--iou", type=float)
    parser.add_argument("--frame-skip", type=int, default=0)
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = PROJECT_ROOT / args.source
    if not source.is_file():
        raise FileNotFoundError(f"Benchmark source not found: {source}")

    with (PROJECT_ROOT / "configs/config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["execution"] = {"mode": "cpu", "device": "cpu"}
    if args.image_width is not None:
        config["detection"]["image_width"] = args.image_width
    if args.image_height is not None:
        config["detection"]["image_height"] = args.image_height
    if args.confidence is not None:
        config["detection"]["confidence"] = args.confidence
        config["tracking"]["conf_thresh"] = args.confidence
    if args.iou is not None:
        config["detection"]["iou"] = args.iou

    detector = PersonDetector(config, PROJECT_ROOT)
    tracker = ByteTrackManager(config, detector)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open benchmark source: {source}")

    inference_ms: list[float] = []
    tracking_ms: list[float] = []
    total_ms: list[float] = []
    detections = 0
    tracks = 0
    frame_index = 0
    process = psutil.Process() if psutil is not None else None
    cpu_samples: list[float] = []
    memory_samples: list[float] = []

    try:
        while frame_index < args.frames + args.warmup:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index < args.warmup:
                tracker.update(frame)
                frame_index += 1
                continue

            should_process = frame_index % (args.frame_skip + 1) == 0
            start = time.perf_counter()
            if should_process:
                tracks_result = tracker.update(frame)
                inference_ms.append(tracker.last_inference_ms)
                tracking_ms.append(tracker.last_tracking_ms)
                detections += len(tracks_result)
                tracks = len(tracks_result)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            total_ms.append(elapsed_ms)

            if process is not None:
                cpu_samples.append(float(process.cpu_percent(interval=None)))
                memory_samples.append(
                    float(process.memory_info().rss) / (1024.0 * 1024.0)
                )
            frame_index += 1
    finally:
        capture.release()

    def mean(values: list[float]) -> float:
        return statistics.fmean(values) if values else 0.0

    benchmark = {
        "source": str(source),
        "frames_processed": len(total_ms),
        "warmup_frames": args.warmup,
        "frame_skip": args.frame_skip,
        "device": detector.device,
        "checkpoint": str(detector.model_path),
        "image_size": list(detector.image_size),
        "average_inference_latency_ms": round(mean(inference_ms), 3),
        "average_tracker_processing_ms": round(mean(tracking_ms), 3),
        "average_total_frame_ms": round(mean(total_ms), 3),
        "average_fps": round(
            1000.0 / mean(total_ms) if mean(total_ms) > 0 else 0.0,
            3,
        ),
        "cpu_percent": round(mean(cpu_samples), 3),
        "memory_rss_mib": round(mean(memory_samples), 3),
        "last_active_tracks": tracks,
        "track_result_count": detections,
    }

    print(json.dumps(benchmark, indent=2))
    if args.output:
        output_path = PROJECT_ROOT / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
