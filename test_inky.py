import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from display_manager import DisplayManager
from image_converter import ImageConverter
from sd_monitor import get_display_driver


class InkyTests(unittest.TestCase):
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
