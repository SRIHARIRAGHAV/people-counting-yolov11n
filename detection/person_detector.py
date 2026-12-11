"""PyTorch person detector using Ultralytics YOLO11n."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

try:
    import numpy as np
except ImportError:
    np = None


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0


class PersonDetector:
    """Detect COCO person class 0 with YOLO11n on CPU or CUDA."""

    def __init__(self, config: dict[str, Any], project_root: Optional[Path] = None):
        det = config.get("detection", {})
        execution = config.get("execution", {})
        self.project_root = Path(project_root or Path.cwd())
        requested_mode = str(execution.get("mode", execution.get("device", "auto"))).lower()
        if requested_mode == "cuda":
            requested_mode = "gpu"
        if requested_mode not in {"auto", "cpu", "gpu"}:
            raise ValueError("Execution mode must be 'auto', 'cpu', 'cuda', or 'gpu'")

        self.requested_mode = requested_mode
        self.confidence = float(det.get("confidence", 0.25))
        self.iou = float(det.get("iou", 0.45))
        self.max_detections = max(1, int(det.get("max_detections", 300)))
        self.image_size = (
            int(det.get("image_width", 640)),
            int(det.get("image_height", 640)),
        )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Detection confidence must be between 0 and 1")
        if not 0.0 <= self.iou <= 1.0:
            raise ValueError("Detection IoU threshold must be between 0 and 1")
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError("Detection image resolution must be positive")

        self.request_fp16 = bool(det.get("fp16", True))
        tile_config = det.get("tiled_inference", {})
        self.tiled_inference_enabled = bool(tile_config.get("enabled", False))
        self.tile_width = max(32, int(tile_config.get("tile_width", 640)))
        self.tile_height = max(32, int(tile_config.get("tile_height", 640)))
        self.tile_overlap = min(
            0.75,
            max(0.0, float(tile_config.get("overlap", 0.20))),
        )
        self.tile_merge_iou = min(
            1.0,
            max(0.0, float(tile_config.get("merge_iou", 0.55))),
        )
        filter_config = det.get("geometric_filter", {})
        self.geometric_filter_enabled = bool(filter_config.get("enabled", False))
        self.max_aspect_ratio = float(filter_config.get("max_aspect_ratio", 6.0))
        self.min_height_ratio = max(0.0, float(filter_config.get("min_height_ratio", 0.0)))
        self.min_width_ratio = max(0.0, float(filter_config.get("min_width_ratio", 0.0)))
        self.min_area_ratio = max(0.0, float(filter_config.get("min_area_ratio", 0.0)))
        self.model_path = self._resolve_model(det)
        self.model: Any = None
        self.device = "cpu"
        self.fp16 = False
        self._load_model()

    def _resolve_model(self, det: dict[str, Any]) -> Path:
        candidate = Path(str(det.get("model_path", "models/yolo11n.pt")))
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        candidate = candidate.resolve()
        allowed_models = {
            (self.project_root / "models" / "yolo11n.pt").resolve(),
            (self.project_root / "models" / "crowdhuman_yolo11n_best.pt").resolve(),
            (self.project_root / "models" / "wider_yolo11n_best.pt").resolve(),
        }
        if candidate not in allowed_models:
            raise ValueError(
                "Unsupported model path. Use models/yolo11n.pt, "
                "models/crowdhuman_yolo11n_best.pt, or "
                "models/wider_yolo11n_best.pt."
            )
        if not candidate.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {candidate}")
        return candidate

    @staticmethod
    def select_device(mode: str, torch_module: Any = None) -> tuple[str, bool]:
        if torch_module is None:
            try:
                import torch

                torch_module = torch
            except ImportError as exc:
                raise RuntimeError(
                    "PyTorch is required. Install an appropriate CPU or CUDA build manually."
                ) from exc

        mode = mode.lower()
        if mode == "cuda":
            mode = "gpu"
        if mode not in {"auto", "cpu", "gpu", "cuda"}:
            raise ValueError("Execution mode must be 'auto', 'cpu', 'cuda', or 'gpu'")
        cuda_available = bool(torch_module.cuda.is_available())
        if mode == "gpu" and not cuda_available:
            raise RuntimeError(
                "GPU mode was explicitly requested, but CUDA is unavailable. "
                "Use mode=cpu or mode=auto."
            )
        if mode == "gpu" or (mode == "auto" and cuda_available):
            fp16_supported = False
            try:
                major, _minor = torch_module.cuda.get_device_capability()
                fp16_supported = major >= 7
            except Exception:
                fp16_supported = False
            return "cuda:0", fp16_supported
        return "cpu", False

    def _load_model(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {self.model_path}. "
                "Manually place YOLO11n weights at models/yolo11n.pt."
            )
        if self.model_path.suffix.lower() != ".pt":
            raise ValueError("Person detection requires the YOLO11n PyTorch .pt model.")

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required. Install an appropriate CPU or CUDA build manually."
            ) from exc
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is required for YOLO11n and ByteTrack.") from exc

        self.device, fp16_supported = self.select_device(self.requested_mode, torch)
        self.fp16 = (
            self.request_fp16 and fp16_supported
            if self.device.startswith("cuda")
            else False
        )
        self.model = YOLO(str(self.model_path))

    def detect(self, frame: Any) -> list[Detection]:
        if np is None:
            raise RuntimeError("NumPy is required for person detection.")
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        if self.tiled_inference_enabled:
            return self.detect_tiles(frame)
        predict_kwargs = {
            "source": frame,
            "conf": self.confidence,
            "iou": self.iou,
            "imgsz": self.image_size,
            "device": self.device,
            "classes": [0],
            "max_det": self.max_detections,
            "verbose": False,
        }
        if self.fp16:
            predict_kwargs["half"] = True
        results = self.model.predict(**predict_kwargs)
        return self._parse_ultralytics(results, getattr(frame, "shape", None))

    def _passes_geometric_filter(
        self,
        box: tuple[float, float, float, float],
        frame_shape: tuple[int, ...] | Any | None,
    ) -> bool:
        if not getattr(self, "geometric_filter_enabled", False):
            return True
        x1, y1, x2, y2 = box
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        if width <= 0.0 or height <= 0.0:
            return False
        if height / width > self.max_aspect_ratio:
            return False
        if frame_shape is None:
            return True
        try:
            frame_height = float(frame_shape[0])
            frame_width = float(frame_shape[1])
        except (IndexError, TypeError):
            return True
        if frame_height <= 0.0 or frame_width <= 0.0:
            return True
        if height / frame_height < self.min_height_ratio:
            return False
        if width / frame_width < self.min_width_ratio:
            return False
        if (width * height) / (frame_width * frame_height) < self.min_area_ratio:
            return False
        return True

    def _parse_ultralytics(
        self,
        results: Iterable[Any],
        frame_shape: tuple[int, ...] | Any | None = None,
    ) -> list[Detection]:
        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box, score, cls in zip(
                boxes.xyxy.detach().cpu().numpy(),
                boxes.conf.detach().cpu().numpy(),
                boxes.cls.detach().cpu().numpy(),
            ):
                class_id = int(cls)
                confidence = float(score)
                if class_id != 0 or confidence < self.confidence:
                    continue
                x1, y1, x2, y2 = (float(value) for value in box)
                if not self._passes_geometric_filter((x1, y1, x2, y2), frame_shape):
                    continue
                detections.append(Detection((x1, y1, x2, y2), confidence, class_id))
        return detections

    def detect_tiles(self, frame: Any) -> list[Detection]:
        if np is None:
            raise RuntimeError("NumPy is required for person detection.")
        frame_height, frame_width = frame.shape[:2]
        step_x = max(1, int(self.tile_width * (1.0 - self.tile_overlap)))
        step_y = max(1, int(self.tile_height * (1.0 - self.tile_overlap)))
        detections: list[Detection] = []

        for y1 in range(0, frame_height, step_y):
            tile_y2 = min(frame_height, y1 + self.tile_height)
            y1 = max(0, tile_y2 - self.tile_height)
            for x1 in range(0, frame_width, step_x):
                tile_x2 = min(frame_width, x1 + self.tile_width)
                x1 = max(0, tile_x2 - self.tile_width)
                tile = frame[y1:tile_y2, x1:tile_x2]
                if tile.size == 0:
                    continue
                predict_kwargs = {
                    "source": tile,
                    "conf": self.confidence,
                    "iou": self.iou,
                    "imgsz": (self.tile_height, self.tile_width),
                    "device": self.device,
                    "classes": [0],
                    "max_det": self.max_detections,
                    "verbose": False,
                }
                if self.fp16:
                    predict_kwargs["half"] = True
                results = self.model.predict(**predict_kwargs)
                for detection in self._parse_ultralytics(results, None):
                    dx1, dy1, dx2, dy2 = detection.box
                    box = (
                        dx1 + x1,
                        dy1 + y1,
                        dx2 + x1,
                        dy2 + y1,
                    )
                    if self._passes_geometric_filter(box, frame.shape):
                        detections.append(
                            Detection(box, detection.confidence, detection.class_id)
                        )

        return self._merge_detections(detections)

    def _merge_detections(self, detections: list[Detection]) -> list[Detection]:
        ordered = sorted(detections, key=lambda item: item.confidence, reverse=True)
        kept: list[Detection] = []
        for candidate in ordered:
            duplicate = False
            for existing in kept:
                if self._iou(candidate.box, existing.box) >= self.tile_merge_iou:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)
        return kept

    @staticmethod
    def _iou(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union > 0.0 else 0.0
