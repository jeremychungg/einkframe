import os
import sys
import time
import random
import importlib
from PIL import Image, ImageOps

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(SCRIPT_DIR, 'lib')
sys.path.append(LIB_PATH)

class DisplayManager:
    """
    Class to manage the display of images on the e-Paper screen.
    """

    def __init__(self, image_folder, refresh_time):
        self.last_display_time = time.time()
        self.last_selected_image = None
        self.image_folder = image_folder
        self.rotation = 0
        self.refresh_time = refresh_time
        driver_name = os.getenv("EINK_DRIVER", "inky").strip()
        self.is_inky = driver_name == "inky"
        self.stop_display = False
        if self.is_inky:
            from inky.auto import auto

            self.epd = auto(ask_user=False, verbose=True)
            if self.epd.resolution != (800, 480):
                raise RuntimeError(f"Expected a 7.3-inch Inky, detected {self.epd.resolution}")
            return
        try:
            epd_module = importlib.import_module(f"lib.waveshare_epd.{driver_name}")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"Unsupported EINK_DRIVER '{driver_name}'. Try 'inky', 'epd7in3e' or 'epd7in3f'."
            ) from exc
        print(f"Using ePaper driver: {driver_name}")
        self.epd = epd_module.EPD()
        self.epd.init()

    def show_image(self, image):
        image = ImageOps.exif_transpose(image).rotate(self.rotation)
        size = self.epd.resolution if self.is_inky else (self.epd.width, self.epd.height)
        if image.size != size:
            image = ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS)
        if self.is_inky:
            image = image.convert("RGB")
            self.epd.set_image(image)
            self.epd.show()
        else:
            self.epd.display(self.epd.getbuffer(image))

    # Fetches the image files from the specified folder.
    def fetch_image_files(self):
        return [f for f in os.listdir(self.image_folder)]


    # Selects a random image from the list of images.
    def select_random_image(self, images):
        # If one image or less
        if len(images) <= 1:
            return images[0]
        
        # Select a random image unless it was previously selected
        random_image = random.choice([img for img in images if img != self.last_selected_image])
        
        return random_image


    # Continuously loop to display a random image from the specified folder at the specified refresh time.
    def display_images(self):
        self.stop_display = False

        while not self.stop_display:
            images = self.fetch_image_files()
            if not images:
                self.display_message('no_valid_images.jpg')
                return

            selected = self.select_random_image(images)
            with Image.open(os.path.join(self.image_folder, selected)) as pic:
                self.show_image(pic)
            self.last_selected_image = selected
            self.last_display_time = time.time()
            deadline = time.monotonic() + self.refresh_time
            while not self.stop_display and (remaining := deadline - time.monotonic()) > 0:
                time.sleep(min(1, remaining))

    def display_message(self, message_file):
        with Image.open(os.path.join(SCRIPT_DIR, "messages", message_file)) as image:
            self.show_image(image)
