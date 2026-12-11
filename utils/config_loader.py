"""YAML configuration loader with project-relative path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class ConfigLoader:
    """Load a YAML config and optionally merge a JSON camera definition."""

    def __init__(self, project_root: Path | str):
        self.project_root = Path(project_root).resolve()

    def load(self, relative_path: str = "configs/config.yaml") -> dict[str, Any]:
        path = self.project_root / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to load YAML configuration files.") from exc
        try:
            with path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML configuration: {path}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration must contain a YAML object: {path}")
        return loaded

    def load_camera(self, relative_path: str) -> dict[str, Any]:
        import json

        path = self.project_root / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Camera configuration not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            camera = json.load(handle)
        if not isinstance(camera, dict):
            raise ValueError(f"Camera configuration must contain a JSON object: {path}")
        return camera

    def apply_camera(self, config: dict[str, Any], camera: dict[str, Any]) -> dict[str, Any]:
        video = config.setdefault("video", {})
        counting = config.setdefault("counting", {})
        video["source"] = str(camera.get("source", video.get("source", "0")))
        video["source_type"] = str(camera.get("source_type", video.get("source_type", "usb")))
        if "line" in camera:
            counting["line"] = dict(camera["line"])
        if "entry_direction" in camera:
            counting["entry_direction"] = str(camera["entry_direction"])
        if "exit_direction" in camera:
            counting["exit_direction"] = str(camera["exit_direction"])
        return config

    def load_entrance(self, camera_id: str) -> dict[str, Any] | None:
        """Load a saved entrance boundary for a named camera/source."""
        path = self.project_root / "configs" / "entrances.yaml"
        if not path.exists():
            return None
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to load entrance configuration.") from exc
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if not isinstance(loaded, dict):
            return None
        entrances = loaded.get("entrances")
        if not isinstance(entrances, dict):
            return None
        entrance = entrances.get(str(camera_id))
        return dict(entrance) if isinstance(entrance, dict) else None

    def save_entrance(
        self,
        camera_id: str,
        entrance: dict[str, Any],
    ) -> Path:
        """Persist one entrance boundary keyed by camera/source identity."""
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to save entrance configuration.") from exc
        path = self.project_root / "configs" / "entrances.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        loaded: dict[str, Any] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                existing = yaml.safe_load(handle)
            if isinstance(existing, dict):
                loaded = existing
        entrances = loaded.get("entrances")
        if not isinstance(entrances, dict):
            entrances = {}
        entrances[str(camera_id)] = dict(entrance)
        loaded["entrances"] = entrances
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                loaded,
                handle,
                default_flow_style=False,
                sort_keys=True,
            )
        return path
