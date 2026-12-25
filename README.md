# eInkFrame for Raspberry Pi 4 Model B and Zero W

DISCLAIMER: To give credit where credit is due, all original ideas, source code, and 3D parts were created by Enrique Neya. I modified his repo since his project used a 6-color display, while the one I bought was 7 colors, so the image preprocessing is different to account for this. Hopefully this avoids any confusion :)

The slideshow reads photos from LocalSend, a USB microSD reader, or both and uses the [Pimoroni Inky driver](https://github.com/pimoroni/inky) to detect the 800 x 480 Inky Impression 7.3-inch board and select its colour palette.

## Assembly

With the Pi powered off, align the Inky board with the Pi 4's 40-pin GPIO header and seat it fully. Use a Pi 4 USB-C supply, a Raspberry Pi OS boot card and a separate photo card in a USB-A reader. The original Pi Zero case and demo photos below are for the older build.

## Original Zero W (32-bit)

Use Raspberry Pi OS 32-bit (Bookworm or newer) with the same 800 × 480 Inky display and a fitted GPIO header. Copy the repo to a writable directory on the Zero without the Pi 4's virtual environment. Run `bash setup.sh` as the normal user and reboot. The installer detects `armhf`, builds GPIO bindings locally when needed and enables reduced-memory JPEG decoding in the service.

The 32-bit setup skips the optional HEIC decoder. Use JPEG or PNG. Copy photos directly into `~/Pictures/eInkFrame/` on the Pi, for example via SFTP with SSH enabled. On Lite, mount a photo card under `/media/<username>/<card-name>` yourself if using one. No desktop is required for folder playback. Check startup with `journalctl -u epaper.service -b -n 50`.

## Pi 4 Setup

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

Run `bash setup.sh` and reboot each Pi. A receive-only [LocalSend v2](https://github.com/localsend/protocol) service starts at boot on both architectures without a desktop. Leave the Pi desktop LocalSend app closed to avoid a port conflict. Setup disables the unchanged autostart copy from older installs. Disable any custom LocalSend autostart separately.

On your phone, open [LocalSend](https://localsend.org/), select photos and send to **eInkFrame** followed by the Pi hostname and four identifying characters. The frame automatically accepts supported images up to 32 MiB and 50 megapixels each. Use JPEG or PNG on either frame. Completed photos get unique names in `~/Pictures/eInkFrame/` and join the normal slideshow rotation.

**Use only on trusted networks.** Any reachable sender with a private IPv4 address can add pictures without approval. Transfers use HTTPS. Discovery uses UDP multicast and transfers use TCP on port 53317. Check `journalctl -u eink-receiver -b -n 50` if missing. To stop automatic receipt, run `sudo systemctl disable --now eink-receiver.service`. Running setup again re-enables it.

## Use both photo sources

Put photos directly in the root of the microSD card and insert it using a USB reader. The first mounted volume under `/media/$USER` joins the wireless library. Safely eject it to return to wireless photos alone. Wireless originals stay on the Pi until you delete them. Card photos stay on the card. Identical filenames from different folders work independently.

The frame scans every three seconds. Files must be unchanged across two scans. JPEG, PNG, BMP, GIF, TIFF, HEIC and HEIF files are supported. Hidden files and subfolders are ignored. The first available photo appears automatically. Later arrivals join the current shuffle without interrupting the displayed photo. Each photo gets a turn before another shuffle. A single photo stays on screen without repeated refreshes.

Edit [refresh_time.txt](refresh_time.txt) in the repo root to set the interval in seconds. The default is `120` (2 minutes). Use `300` for 5 minutes. A positive integer in a file of the same name at the card root overrides this setting. With no card inserted, the frame checks `~/Pictures/eInkFrame/refresh_time.txt` for the override instead. Restart the slideshow to apply changes immediately. It also reloads settings when a card is inserted or removed.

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
