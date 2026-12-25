import getpass
import os
import sys
import time
from pathlib import Path

from display_manager import DisplayManager
from frame_manager import Slideshow

SD_MOUNT_BASE = Path("/media") / getpass.getuser()
INBOX = Path.home() / "Pictures" / "eInkFrame"
SUPPORTED_DRIVERS = {"inky", "epd7in3f", "epd7in3e"}


REPO_DIR = Path(__file__).resolve().parent


def get_refresh_time(sd_path, filename="refresh_time.txt"):
    for folder in (Path(sd_path), REPO_DIR):
        try:
            seconds = int((folder / filename).read_text().strip())
            if seconds > 0:
                return seconds
        except (OSError, ValueError):
            continue
    return 600


def get_display_driver(sd_path, filename="display_driver.txt"):
    """Read optional panel driver name from SD card directory."""
    file_path = os.path.join(sd_path, filename)
    if os.path.exists(file_path):
        try:
            with open(file_path, "r") as f:
                driver = f.read().strip()
                if driver in SUPPORTED_DRIVERS:
                    return driver
                print(f"Invalid {filename} value '{driver}', defaulting to inky")
        except Exception as e:
            print(f"Error reading {filename}: {e}")
    return "inky"


def find_card():
    try:
        return next((p for p in sorted(SD_MOUNT_BASE.iterdir())
                     if not p.is_symlink() and p.is_mount()), None)
    except OSError:
        return None


def monitor_sd_card():
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        print("HEIF decoder unavailable. Use JPEG or PNG for this frame.")
    else:
        register_heif_opener()
    INBOX.mkdir(parents=True, exist_ok=True)
    slideshow = None
    previous = None
    while True:
        card = find_card()
        if slideshow is None or card != previous:
            driver = get_display_driver(card) if card else "inky"
            if slideshow is not None and driver != os.environ["EINK_DRIVER"]:
                # Release GPIO handles before switching panel drivers.
                os.execv(sys.executable, [sys.executable, "-u", __file__])
            interval = get_refresh_time(card or INBOX)
            if slideshow is None:
                os.environ["EINK_DRIVER"] = driver
                display = DisplayManager(INBOX, interval)
                slideshow = Slideshow(display)
            display.refresh_time = interval
            previous = card
            print(f"Watching {INBOX}, card={card}, interval={interval}s")
        slideshow.update([INBOX, card] if card else [INBOX])
        time.sleep(3)


if __name__ == "__main__":
    monitor_sd_card()
