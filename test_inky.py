import os
import sys
import tempfile
import unittest
from PIL import Image
from pathlib import Path
from unittest.mock import Mock, patch

from display_manager import DisplayManager
from image_converter import ImageConverter
from sd_monitor import get_display_driver, get_refresh_time


class InkyTests(unittest.TestCase):
    def test_cover_preserves_centered_square(self):
        converter = ImageConverter(None, None, use_inky=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "photo.png")
            for w, h in [(1200, 480), (800, 1200), (800, 480)]:
                with self.subTest(size=(w, h)):
                    photo = Image.new("RGB", (w, h), "white")
                    x, y = w // 2, h // 2
                    photo.paste("black", (x-50, y-50, x+50, y+50))
                    photo.save(path)
                    result = converter.prepare_image(path)
                    self.assertEqual(result.size, (800, 480))
                    dark = result.convert("L").point(lambda v: 255 if v < 128 else 0)
                    self.assertEqual(dark.getbbox(), (350, 190, 450, 290))

    def test_refresh_interval(self):
        with tempfile.TemporaryDirectory() as folder, patch("sd_monitor.REPO_DIR", Path(folder)):
            source = Path(folder, "photos")
            source.mkdir()
            default = Path(folder, "refresh_time.txt")
            override = source / "refresh_time.txt"
            self.assertEqual(get_refresh_time(source), 600)
            default.write_text("300")
            self.assertEqual(get_refresh_time(source), 300)
            override.write_text("60")
            self.assertEqual(get_refresh_time(source), 60)
            override.write_text("0")
            self.assertEqual(get_refresh_time(source), 300)
            default.write_text("invalid")
            self.assertEqual(get_refresh_time(source), 600)

    def test_card_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(get_display_driver(folder), "inky")
            Path(folder, "display_driver.txt").write_text("epd7in3e")
            self.assertEqual(get_display_driver(folder), "epd7in3e")

    @patch.dict(os.environ, EINK_DRIVER="inky")
    def test_photo_and_messages(self):
        panel = Mock(resolution=(800, 480))
        module = Mock()
        module.auto.return_value = panel
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            sys.modules, {"inky": Mock(), "inky.auto": module}
        ):
            manager = DisplayManager(folder, 600)
            manager.display_message("start.jpg")
            manager.display_images()
            ImageConverter("messages", folder, use_inky=True).preprocess_image(
                "messages/start.jpg", "photo.jpg"
            )
            panel.show.side_effect = lambda: setattr(manager, "stop_display", True)
            manager.display_images()
            self.assertEqual(panel.show.call_count, 3)
            self.assertEqual(panel.set_image.call_count, 3)
            for call in panel.set_image.call_args_list:
                image = call.args[0]
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, panel.resolution)
            panel.resolution = (400, 300)
            with self.assertRaises(RuntimeError):
                DisplayManager(folder, 600)


if __name__ == "__main__":
    unittest.main()
