import tempfile
import unittest
from pathlib import Path
from unittest import mock

from main import configured_input_source, resolve_source_identity
from utils.config_loader import ConfigLoader
from video.video_capture import VideoCapture


class TestInputSources(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.project_root = Path(self.temporary_directory.name)
        (self.project_root / "video").mkdir()
        (self.project_root / "video" / "park video.mp4").touch()

    def tearDown(self):
        self.temporary_directory.cleanup()

    @staticmethod
    def config(active_source, sources):
        return {
            "input_selection": {"active_source": active_source},
            "sources": sources,
        }

    def test_video_named_source_resolves_project_relative_path(self):
        config = self.config(
            "park_video",
            {
                "other_video": {
                    "type": "video",
                    "enabled": False,
                    "path": "missing.mp4",
                },
                "park_video": {
                    "type": "video",
                    "enabled": True,
                    "path": "video/park video.mp4",
                },
            },
        )

        source_type, source, description = configured_input_source(
            config,
            self.project_root,
        )

        self.assertEqual(source_type, "video")
        self.assertEqual(
            Path(source),
            (self.project_root / "video" / "park video.mp4").resolve(),
        )
        self.assertEqual(description, "Video path: video/park video.mp4")

    def test_named_source_configuration_loads_from_yaml(self):
        config_directory = self.project_root / "configs"
        config_directory.mkdir()
        config_path = config_directory / "input_sources.yaml"
        config_path.write_text(
            "input_selection:\n"
            "  active_source: park_video\n"
            "sources:\n"
            "  park_video:\n"
            "    type: video\n"
            "    enabled: true\n"
            "    path: video/park video.mp4\n",
            encoding="utf-8",
        )

        config = ConfigLoader(self.project_root).load("configs/input_sources.yaml")
        source_type, source, _ = configured_input_source(config, self.project_root)

        self.assertEqual(source_type, "video")
        self.assertEqual(
            Path(source),
            (self.project_root / "video" / "park video.mp4").resolve(),
        )

    def test_video_named_source_accepts_multiple_paths_and_uses_second_existing_path(self):
        first_missing = self.project_root / "video" / "missing.mp4"
        second_existing = self.project_root / "video" / "second.mp4"
        second_existing.touch()
        config = self.config(
            "park_video",
            {
                "park_video": {
                    "type": "video",
                    "enabled": True,
                    "path": ["video/missing.mp4", "video/second.mp4"],
                }
            },
        )

        source_type, source, description = configured_input_source(
            config,
            self.project_root,
        )

        self.assertEqual(source_type, "video")
        self.assertFalse(first_missing.exists())
        self.assertEqual(Path(source), second_existing.resolve())
        self.assertEqual(description, "Video path: video/second.mp4")

    def test_video_named_source_accepts_absolute_windows_or_linux_candidate(self):
        absolute_existing = self.project_root / "video" / "absolute.mp4"
        absolute_existing.touch()
        for candidate in (str(absolute_existing), absolute_existing.as_posix()):
            config = self.config(
                "absolute_video",
                {
                    "absolute_video": {
                        "type": "video",
                        "enabled": True,
                        "path": [candidate],
                    }
                },
            )
            source_type, source, _ = configured_input_source(config, self.project_root)
            self.assertEqual(source_type, "video")
            self.assertEqual(Path(source), absolute_existing.resolve())

    def test_video_named_source_lists_all_paths_when_none_exist(self):
        config = self.config(
            "missing_video",
            {
                "missing_video": {
                    "type": "video",
                    "enabled": True,
                    "path": ["video/one.mp4", "video/two.mp4"],
                }
            },
        )

        with self.assertRaises(FileNotFoundError) as context:
            configured_input_source(config, self.project_root)

        message = str(context.exception)
        self.assertIn(str((self.project_root / "video" / "one.mp4").resolve()), message)
        self.assertIn(str((self.project_root / "video" / "two.mp4").resolve()), message)

    def test_usb_named_source_returns_camera_index_without_opening_camera(self):
        config = self.config(
            "usb_0",
            {"usb_0": {"type": "usb", "enabled": True, "camera_index": 0}},
        )

        source_type, source, description = configured_input_source(
            config,
            self.project_root,
        )

        self.assertEqual(source_type, "usb")
        self.assertEqual(source, 0)
        self.assertEqual(description, "USB camera index: 0")

    def test_rtsp_named_source_validates_url_without_exposing_credentials(self):
        url = "rtsp://username:secret@camera-ip:554/stream"
        config = self.config(
            "rtsp_camera_1",
            {
                "rtsp_camera_1": {
                    "type": "rtsp",
                    "enabled": True,
                    "url": url,
                }
            },
        )

        source_type, source, description = configured_input_source(
            config,
            self.project_root,
        )

        self.assertEqual(source_type, "rtsp")
        self.assertEqual(source, url)
        self.assertEqual(description, "RTSP camera")
        self.assertNotIn("secret", description)

    def test_selected_disabled_source_is_rejected(self):
        config = self.config(
            "usb_0",
            {"usb_0": {"type": "usb", "enabled": False, "camera_index": 0}},
        )

        with self.assertRaisesRegex(ValueError, "usb_0.*disabled"):
            configured_input_source(config, self.project_root)

    def test_missing_selected_source_is_rejected(self):
        config = self.config("park_video", {})

        with self.assertRaisesRegex(ValueError, "park_video.*not defined"):
            configured_input_source(config, self.project_root)

    def test_invalid_configuration_mappings_are_rejected(self):
        for config in (None, {}, {"input_selection": [], "sources": {}}):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "configuration"):
                    configured_input_source(config, self.project_root)

    def test_missing_name_or_invalid_type_is_rejected(self):
        invalid_configs = (
            self.config("", {}),
            self.config("camera", {"camera": {"enabled": True, "camera_index": 0}}),
            self.config(
                "camera",
                {"camera": {"type": "file", "enabled": True, "path": "video.mp4"}},
            ),
        )
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    configured_input_source(config, self.project_root)

    def test_invalid_source_values_are_rejected(self):
        invalid_configs = (
            self.config(
                "video_1",
                {"video_1": {"type": "video", "enabled": True, "path": "missing.mp4"}},
            ),
            self.config(
                "usb_1",
                {"usb_1": {"type": "usb", "enabled": True, "camera_index": 0.5}},
            ),
            self.config(
                "rtsp_1",
                {"rtsp_1": {"type": "rtsp", "enabled": True, "url": "not-a-url"}},
            ),
        )
        for config in invalid_configs:
            with self.subTest(config=config):
                source_name = config["input_selection"]["active_source"]
                source_type = config["sources"].get(source_name, {}).get("type")
                expected_error = FileNotFoundError if source_type == "video" else ValueError
                with self.assertRaises(expected_error):
                    configured_input_source(config, self.project_root)

    def test_cli_source_overrides_remain_supported(self):
        config = self.config(
            "park_video",
            {
                "park_video": {
                    "type": "video",
                    "enabled": True,
                    "path": "video/park video.mp4",
                }
            },
        )

        source_type, source, description = configured_input_source(
            config,
            self.project_root,
            source_type_override="usb",
            source_override="1",
        )

        self.assertEqual(source_type, "usb")
        self.assertEqual(source, 1)
        self.assertEqual(description, "USB camera index: 1")

    def test_interactive_menu_still_selects_enabled_named_source(self):
        config = self.config(
            "park_video",
            {
                "park_video": {
                    "type": "video",
                    "enabled": True,
                    "path": "video/park video.mp4",
                }
            },
        )

        with mock.patch("builtins.input", side_effect=["1", "1"]):
            source_type, source, description = configured_input_source(
                config,
                self.project_root,
                interactive=True,
            )

        self.assertEqual(source_type, "video")
        self.assertEqual(
            Path(source),
            (self.project_root / "video" / "park video.mp4").resolve(),
        )
        self.assertEqual(description, "park_video (VIDEO FILE)")

    def test_source_identity_rules_are_separate_and_credentials_are_not_exposed(self):
        config = self.config(
            "rtsp_camera_1",
            {
                "rtsp_camera_1": {
                    "type": "rtsp",
                    "enabled": True,
                    "url": "rtsp://username:secret@camera-ip:554/live/2",
                },
                "rtsp_camera_2": {
                    "type": "rtsp",
                    "enabled": True,
                    "url": "rtsp://username:secret@camera-ip:554/live/3",
                },
            },
        )

        video_identity, video_session_only = resolve_source_identity(
            config, "video", "/tmp/video-a.mp4"
        )
        second_video_identity, second_session_only = resolve_source_identity(
            config, "video", "/tmp/video-b.mp4"
        )
        usb_0_identity, usb_0_session_only = resolve_source_identity(
            config, "usb", 0
        )
        usb_1_identity, usb_1_session_only = resolve_source_identity(
            config, "usb", 1
        )
        rtsp_1_identity, rtsp_1_session_only = resolve_source_identity(
            config,
            "rtsp",
            "rtsp://username:secret@camera-ip:554/live/2",
        )
        rtsp_2_identity, rtsp_2_session_only = resolve_source_identity(
            config,
            "rtsp",
            "rtsp://username:secret@camera-ip:554/live/3",
        )

        self.assertEqual(video_identity, "video_session")
        self.assertEqual(second_video_identity, "video_session")
        self.assertTrue(video_session_only)
        self.assertTrue(second_session_only)
        self.assertEqual(usb_0_identity, "usb_0")
        self.assertEqual(usb_1_identity, "usb_1")
        self.assertFalse(usb_0_session_only)
        self.assertFalse(usb_1_session_only)
        self.assertEqual(rtsp_1_identity, "rtsp_camera_1")
        self.assertEqual(rtsp_2_identity, "rtsp_camera_2")
        self.assertFalse(rtsp_1_session_only)
        self.assertFalse(rtsp_2_session_only)
        self.assertNotIn("secret", rtsp_1_identity)
        self.assertNotIn("username", rtsp_1_identity)

    def test_selected_video_is_passed_to_existing_capture(self):
        config = self.config(
            "park_video",
            {
                "park_video": {
                    "type": "video",
                    "enabled": True,
                    "path": "video/park video.mp4",
                }
            },
        )
        source_type, source, _ = configured_input_source(config, self.project_root)
        capture = VideoCapture(
            {"video": {"source_type": source_type, "source": source}}
        )

        self.assertEqual(capture.source_type, "video")
        self.assertEqual(capture.source, str(self.project_root / "video" / "park video.mp4"))


if __name__ == "__main__":
    unittest.main()
