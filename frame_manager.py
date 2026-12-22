"""Cycle through live photo sources without copying or deleting originals."""
import random
import time

from PIL import Image

from image_converter import ImageConverter

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".heic", ".heif"}


def scan(folders):
    photos = set()
    for folder in folders:
        try:
            for path in folder.iterdir():
                if path.name.startswith(".") or path.suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    stat = path.stat()
                    if stat.st_size:
                        photos.add((path, stat.st_size, stat.st_mtime_ns))
                except OSError:
                    continue
        except OSError:
            continue
    return photos


class Slideshow:
    def __init__(self, display):
        self.display = display
        self.converter = ImageConverter(None, None, use_inky=display.is_inky)
        self.previous_scan = set()
        self.last_ready = set()
        self.rejected = set()
        self.remaining = set()
        self.current = None
        self.empty = False
        self.shown_at = 0

    def update(self, folders):
        # Require two matching scans before decoding an incoming file.
        photos = scan(folders)
        self.rejected.intersection_update(photos)
        ready = (photos & self.previous_scan) - self.rejected
        if self.current in ready:
            self.remaining.update(ready - self.last_ready)
        self.last_ready = ready.copy()
        self.previous_scan = photos
        self.remaining.intersection_update(ready)
        if self.current in ready:
            if len(ready) == 1 or time.monotonic() - self.shown_at < self.display.refresh_time:
                return

        while ready:
            if not self.remaining:
                self.remaining = ready.copy()
            choices = self.remaining - {self.current}
            selected = random.choice(tuple(choices or self.remaining))
            self.remaining.remove(selected)
            try:
                image = self.converter.prepare_image(selected[0])
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                print(f"Skipping {selected[0]}: {exc}")
                self.rejected.add(selected)
                ready.remove(selected)
                continue
            self.display.show_image(image)
            self.current = selected
            self.empty = False
            self.shown_at = time.monotonic()
            return

        if not self.empty and not photos - self.rejected:
            self.display.display_message("no_valid_images.jpg")
            self.empty = True
            self.current = None
