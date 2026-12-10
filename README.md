# People Counting

A real-time individual people-counting application for CCTV, RTSP, USB and recorded video. It uses one YOLO11n PyTorch model for all execution modes and Ultralytics ByteTrack for tracking.

## Features

- Individual person detection and persistent tracking IDs
- Entry and exit counts with configurable line direction
- Current occupancy calculation
- Automatic CPU/CUDA selection with one YOLO11n PyTorch model
- Bounded threaded capture for USB, RTSP and recorded video
- Annotated video display and optional MP4 output
- Structured Python events and snapshot interface
- Mockable unit tests that do not require model weights

## Project structure

```text
People_Counting/
├── configs/
│   ├── config.yaml
│   └── cameras/camera_01.json
├── models/
├── detection/person_detector.py
├── tracking/bytetrack_manager.py
├── counting/
├── video/
├── performance/
├── integration/counting_api.py
├── utils/
├── outputs/videos/
├── outputs/logs/
├── tests/
├── main.py
└── requirements.txt
```

## Dependencies

Install dependencies manually in a Python 3.10+ environment:

```powershell
python -m pip install -r People_Counting/requirements.txt
```

Install dependencies from `requirements.txt`. Install an appropriate CPU or CUDA-enabled PyTorch build separately according to the target hardware. PyTorch is intentionally not included in `requirements.txt`.

`lap>=0.5.12` is required by Ultralytics ByteTrack. Install it manually from `requirements.txt`; the application does not run pip or any dependency installer at runtime.

## Model weights

The application never downloads weights. Download or export them yourself and place them in `People_Counting/models/`:

- `yolo11n.pt`

The default path is `models/yolo11n.pt` and is controlled by `detection.model_path` in `configs/config.yaml`.

## Configuration

Edit `People_Counting/configs/config.yaml` to change:

- CPU/CUDA/automatic execution mode
- The one `models/yolo11n.pt` model path and confidence
- Detection resolution and FP16
- ByteTrack thresholds and track buffer
- ByteTrack minimum confirmation hits
- Optional frame skipping for lower processing load
- Optional relative geometric filtering
- Virtual line `point_a` and `point_b`
- Entry and exit directions
- Crossing confirmation frames
- Duplicate cooldown
- Capture source and reconnect settings
- Queue size and frame age
- Output video and FPS log settings

Camera-specific settings can also be stored in `configs/cameras/camera_01.json` and selected with:

```powershell
python People_Counting/main.py --camera-config configs/cameras/camera_01.json
```

The coordinate system starts at `(0, 0)` in the upper-left of the frame. The bottom-center of each person's box is used as the crossing reference point.

The optional `detection.geometric_filter` uses frame-relative height, width and area thresholds plus a maximum aspect ratio. It is disabled by default so distant people are not removed by fixed pixel thresholds.

Set `tracking.min_track_hits` to require multiple consecutive tracking observations before a track is sent to the counting system. Set `video.frame_skip` to a positive integer to infer every `frame_skip + 1` frames while still processing and optionally writing all captured frames.

## Run

From the workspace directory `C:\SA\people_count`:

### Interactive CPU mode

```powershell
python People_Counting/main.py --device cpu
```

The prompts let you choose recorded video, RTSP or USB input.

### Interactive GPU mode

```powershell
python People_Counting/main.py --device cuda
```

CUDA must be available for GPU mode. The application uses `models/yolo11n.pt` in both CPU and GPU modes. FP16 is used on compatible CUDA GPUs when `detection.fp16` is true; otherwise PyTorch FP32 is used.

### Automatic selection

```powershell
python People_Counting/main.py --device auto
```

### Recorded video

```powershell
python People_Counting/main.py --source-type video --source "C:\videos\entrance.mp4" --device cpu
```

### RTSP camera

```powershell
python People_Counting/main.py --source-type rtsp --source "rtsp://camera-ip:554/stream" --device cuda
```

The capture thread reconnects according to `video.rtsp_reconnect_seconds`.

### USB camera

```powershell
python People_Counting/main.py --source-type usb --source "0" --device auto
```

Press `Q` or `Ctrl+C` to exit cleanly.

Use custom configuration and annotated output with:

```powershell
python People_Counting/main.py --config configs/config.yaml --source-type video --source "C:\videos\entrance.mp4" --device cpu --output "outputs/videos/result.mp4"
```

Disable display while keeping detection and output enabled:

```powershell
python People_Counting/main.py --source-type usb --source "0" --device auto --no-display
```

## Testing

Run unit tests from the project directory:

```powershell
cd C:\SA_CC\people_count\People_Counting
python -m unittest discover -s tests -v
```

The tests use mocked track objects and do not require installed models or CUDA.

## Performance benchmarking

Run a known test video for at least 60 seconds and compare:

- Processing FPS
- Inference FPS
- Average inference latency
- Capture FPS
- CPU, GPU and memory use

Do not use a claimed FPS as a guarantee. Actual speed depends on GPU model, resolution, camera codec, tracker load and hardware.

Recommended starting values:

- CPU: YOLO11n PyTorch, 640x640, FP32
- GPU: YOLO11n PyTorch, 640x640, FP16 when supported

You can change detection resolution and track thresholds in `config.yaml`.

## Detection evaluation

Create a ground-truth JSON file in the format of `evaluation/ground_truth.example.json`. Each
`persons` entry must contain an `[x1, y1, x2, y2]` box and a `distance` category such as
`near`, `middle`, or `far`.

Run evaluation against the configured fine-tuned checkpoint:

```powershell
python -m evaluation.evaluate_detection --ground-truth evaluation/ground_truth.json
```

The evaluator reports overall recall, precision, true positives, false negatives and false
positives, plus the same metrics per distance category. An explicit resolution or confidence
experiment is run without changing the saved configuration:

```powershell
python -m evaluation.evaluate_detection --ground-truth evaluation/ground_truth.json --image-width 1280 --image-height 1280 --confidence 0.25
```

Tiled inference can be enabled for a separate experiment with `--tiled` or with
`detection.tiled_inference.enabled: true`. It remains optional and ByteTrack is still used.

## Dashboard integration

FastAPI support is optional. Install `fastapi` and `uvicorn` manually if REST endpoints are needed, then set `api.enabled: true` in `configs/config.yaml`. The server exposes:

- `GET /api/occupancy`
- `GET /api/events`
- `GET /api/cameras`
- `GET /api/health`
- `GET /api/performance`

The `CountingAPI` class provides a callable in-process interface:

```python
from integration.counting_api import CountingAPI

api = CountingAPI(line_counter, fps_monitor, device="cpu")
snapshot = api.get_snapshot(active_tracks=4)
events = api.get_events()
latest = api.get_latest_event()
```

The snapshot contains entries, exits, occupancy, active tracks, processing FPS, inference FPS, device and ISO-8601 timestamp. Entry and exit events contain tracking ID, direction, timestamp and event type.

## Stage 9 performance benchmarks

Run the CPU benchmark against a representative video:

```powershell
python benchmark_performance.py --source video/park_video.mp4 --frames 120 --warmup 10 --output outputs/performance/benchmark_cpu_640.json
```

The benchmark reports detector inference latency, ByteTrack processing latency, total
frame-processing latency, average FPS, CPU utilization and RSS memory. The benchmark does
not change detection confidence, geometric filtering or counting behavior.

The measured CPU baseline on `park_video.mp4` before the Stage 9 output/resource changes was:

- Inference: 161.94 ms per frame
- ByteTrack/total tracker update: 271.28 ms per frame
- Average total FPS: 3.69
- RSS: 380.99 MiB

The measured post-change run with the configured 640x640 resolution was:

- Inference: 179.37 ms per frame
- ByteTrack processing: 9.98 ms per frame
- Total measured frame processing: 189.40 ms per frame
- Average FPS: 5.28
- RSS: 358.68 MiB

These runs used the same fine-tuned checkpoint and CPU mode, but timings vary between runs.
Only measured differences are presented; detection recall and counting accuracy were not
changed or claimed by this benchmark.

## Remaining limitations

- Accuracy depends on camera angle, lighting, occlusion and model quality.
- Very fast or heavily overlapping crossings can produce track switches.
- A single line is supported per application instance.
- MP4 output is encoded with OpenCV and the selected codec.
- GPU mode requires an available CUDA runtime and NVIDIA-compatible PyTorch installation.
