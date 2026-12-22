# eInkFrame for Raspberry Pi 4 Model B

DISCLAIMER: To give credit where credit is due, all original ideas, source code, and 3D parts were created by Enrique Neya. I modified his repo since his project used a 6-color display, while the one I bought was 7 colors, so the image preprocessing is different to account for this. Hopefully this avoids any confusion :)

The slideshow reads photos from LocalSend, a USB microSD reader, or both and uses the [Pimoroni Inky driver](https://github.com/pimoroni/inky) to detect the 800 x 480 Inky Impression 7.3-inch board and select its colour palette.

## Assembly

With the Pi powered off, align the Inky board with the Pi 4's 40-pin GPIO header and seat it fully. Use a Pi 4 USB-C supply, a Raspberry Pi OS boot card and a separate photo card in a USB-A reader. The original Pi Zero case and demo photos below are for the older build.

## Pi Setup

Use 64-bit Raspberry Pi OS Desktop (Bookworm or newer) with desktop auto-login and removable media auto-mount enabled. Copy this updated project to a writable directory on the Pi. From that directory as the desktop user, run

```bash
bash setup.sh
```

The installer creates a Python environment, enables SPI and I2C, adds the i2c1 and spi0-0cs boot overlays and enables epaper.service. The SPI overlay changes chip select handling for other SPI devices. Reboot when prompted.

Leave display_driver.txt off the photo card or set it to `inky`. Remove any old Waveshare selection before starting. The legacy driver names `epd7in3e` and `epd7in3f` are reserved for Waveshare hardware.

To check detection after reboot, run

```bash
.venv/bin/python -c 'from inky.auto import auto; print(auto(verbose=True).resolution)'
journalctl -u epaper.service -b -n 50
```

Expect (800, 480). If no EEPROM is found, power down and check the header alignment. If detection succeeds but the slideshow stays idle, check that the photo card is mounted under /media/$USER and reinsert it.

## Receive photos with LocalSend

Setup attempts to install the [official Linux ARM64 LocalSend package](https://github.com/localsend/localsend/releases/tag/v1.19.1) and start it at desktop login. If the installer reports a warning, install the ARM64 .deb from that page and enable autostart in LocalSend.

1. On the Pi desktop, open LocalSend settings. Set the receiving destination to the **Pictures/eInkFrame** folder in your home directory. Choose a recognizable device name such as eInk Frame.
2. For unattended use, configure Quick Save for trusted favorites if available. Keep manual approval on shared networks and avoid accepting arbitrary files from strangers. Leave LocalSend running.
3. Install [LocalSend](https://localsend.org/) on your phone. Join the same local network, allow local network access, select Send, choose photos and select the frame. Accept on the Pi if prompted.
4. Check that the files arrive directly in `~/Pictures/eInkFrame`. If the frame is missing from the phone, check that LocalSend is running on the Pi and that Wi-Fi client isolation is off.

## Use both photo sources

Put photos directly in the root of the microSD card and insert it using a USB reader. The first mounted volume under `/media/$USER` joins the wireless library. Safely eject it to return to wireless photos alone. Wireless originals stay on the Pi until you delete them. Card photos stay on the card. Identical filenames from different folders work independently.

The frame scans every three seconds. Files must be unchanged across two scans. JPEG, PNG, BMP, GIF, TIFF, HEIC and HEIF files are supported. Hidden files and subfolders are ignored. The first available photo appears automatically. Later arrivals join the current shuffle without interrupting the displayed photo. Each photo gets a turn before another shuffle. A single photo stays on screen without repeated refreshes.

Edit [refresh_time.txt](refresh_time.txt) in the repo root to set the interval in seconds. The default is `600` (10 minutes). Use `300` for 5 minutes. A positive integer in a file of the same name at the card root overrides this setting. With no card inserted, the frame checks `~/Pictures/eInkFrame/refresh_time.txt` for the override instead. Restart the slideshow to apply changes immediately. It also reloads settings when a card is inserted or removed.

### SD + Power Connections & Setup Screen
<table>
<tr>
<td><img src="https://github.com/user-attachments/assets/1a624bbd-fe04-43ba-9848-4d6f9a4e9256" width="500"></td>
<td><img src="https://github.com/user-attachments/assets/0caeab3e-0e62-4c46-a58e-45cc1a4e156e" width="500"></td>
</tr>
</table>

Your first image should appear shortly!

---

## Video Demo

> ⚠️ Note: The video was shortened due to upload size constraints.  
> Actual setup can take several minutes. Image display/refresh time is ~30 seconds.

<video src="https://github.com/user-attachments/assets/c6cf8acc-d6ac-4012-bf26-b0e4b8fefe73">

---

## Questions?

Open an issue or reach out via GitHub!
