import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from frame_manager import Slideshow


class SourceTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.inbox = Path(root.name, "inbox")
        self.card = Path(root.name, "card")
        self.inbox.mkdir()
        self.card.mkdir()
        self.display = Mock(is_inky=True, refresh_time=0)
        self.show = Slideshow(self.display)

    def photo(self, path):
        Image.new("RGB", (32, 32), "red").save(path)
        return path

    def test_insert_and_remove(self):
        wireless = self.photo(self.inbox / "one.jpg")
        card = self.photo(self.card / "one.jpg")
        self.show.update([self.inbox])
        self.display.show_image.assert_not_called()
        self.show.update([self.inbox])
        self.assertEqual(self.show.current[0], wireless)
        self.show.update([self.inbox, self.card])
        self.show.update([self.inbox, self.card])
        self.assertEqual(self.show.current[0], card)
        self.display.refresh_time = 600
        self.show.update([self.inbox])
        self.assertEqual(self.show.current[0], wireless)
        self.show.update([self.inbox])
        self.assertEqual(self.display.show_image.call_count, 3)

    def test_upload_and_recovery(self):
        folders = [self.inbox, self.card]
        self.show.update(folders)
        card = self.photo(self.card / "card.png")
        upload = self.inbox / "incoming.jpg"
        upload.write_bytes(b"unfinished")
        for _ in range(3):
            self.show.update(folders)
        self.assertEqual(self.show.current[0], card)
        self.photo(upload)
        self.display.refresh_time = 600
        self.show.update(folders)
        self.show.update(folders)
        self.assertEqual(self.show.current[0], card)
        self.display.refresh_time = 0
        self.show.update(folders)
        self.assertEqual(self.show.current[0], upload)
        self.display.display_message.assert_called_once()

    def test_shuffle_cycle(self):
        folders = [self.inbox, self.card]
        paths = {self.photo(folder / name) for folder in folders
                 for name in ("a.jpg", "b.png")}
        self.show.update(folders)
        seen = []
        for _ in range(8):
            self.show.update(folders)
            seen.append(self.show.current[0])
        self.assertEqual(set(seen[:4]), paths)
        self.assertEqual(set(seen[4:]), paths)
        self.assertNotEqual(seen[3], seen[4])
