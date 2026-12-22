#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
CURRENT_USER=${SUDO_USER:-$(whoami)}

sudo apt-get update
sudo apt-get install -y python3-venv python3-dev python3-pil python3-numpy python3-spidev build-essential curl
sudo -u "$CURRENT_USER" /usr/bin/python3 -m venv --system-site-packages .venv
sudo -u "$CURRENT_USER" .venv/bin/python -m pip install --upgrade inky 'gpiod>=2' pillow-heif
.venv/bin/python -c 'from inky.auto import auto; import pillow_heif'

desktop_home=$(getent passwd "$CURRENT_USER" | cut -d: -f6)
sudo -u "$CURRENT_USER" mkdir -p "$desktop_home/Pictures/eInkFrame"

install_localsend() (
    if [[ "$(dpkg --print-architecture)" != arm64 ]]; then
        echo "LocalSend installer requires 64-bit Raspberry Pi OS."
        return 1
    fi
    if ! dpkg-query -W -f='${Status}' localsend 2>/dev/null | grep -q 'install ok installed'; then
        tmp=$(mktemp -d) || return 1
        trap 'rm -f "$tmp/localsend.deb"; rmdir "$tmp"' EXIT
        curl -fL --retry 2 -o "$tmp/localsend.deb" \
            https://github.com/localsend/localsend/releases/download/v1.19.1/LocalSend-1.19.1-linux-arm-64.deb || return 1
        echo "de0d03fa5d00d2769009cb9f5457e25bb5268b4ba721cb55327ba965184d6095  $tmp/localsend.deb" | sha256sum -c - || return 1
        sudo apt-get install -y "$tmp/localsend.deb" || return 1
    fi
    launcher=$(find /usr/share/applications -iname '*localsend*.desktop' -print -quit)
    [[ -n "$launcher" ]] || return 1
    sudo -u "$CURRENT_USER" mkdir -p "$desktop_home/.config/autostart" || return 1
    sudo -u "$CURRENT_USER" cp -n "$launcher" "$desktop_home/.config/autostart/$(basename "$launcher")"
)
if install_localsend; then
    echo "After login set LocalSend's destination to $desktop_home/Pictures/eInkFrame"
else
    echo "LocalSend setup incomplete. Install or launch it manually. Card playback remains available."
fi

sudo raspi-config nonint do_spi 0
sudo raspi-config nonint do_i2c 0
# Let Inky control chip select via GPIO on the Pi 4.
config=/boot/firmware/config.txt
if [[ ! -f "$config" ]]; then config=/boot/config.txt; fi
[[ -f "$config" ]] || { echo "Cannot find Pi boot config"; exit 1; }
for overlay in i2c1 spi0-0cs; do
    if ! grep -Fxq "dtoverlay=$overlay" "$config"; then
        printf '\n[all]\ndtoverlay=%s\n' "$overlay" | sudo tee -a "$config" >/dev/null
    fi
done
sudo usermod -aG gpio,spi,i2c "$CURRENT_USER"

echo "Setting up python script epaper service..."
SERVICE_NAME="epaper.service"
SERVICE_PATH="/etc/systemd/system/${SERVICE_NAME}"

sudo tee "$SERVICE_PATH" > /dev/null <<EOF
[Unit]
Description=ePaper Display Service
After=network.target

[Service]
ExecStart="$(pwd)/.venv/bin/python" -u "$(pwd)/sd_monitor.py"
WorkingDirectory=$(pwd)
Restart=always
RestartSec=5
User=$CURRENT_USER

[Install]
WantedBy=multi-user.target
EOF

echo "Enabling service..."
sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE_NAME"

echo "Setup complete!"
read -p "Reboot required. Reboot now? (y/n): " REBOOT_CHOICE
if [[ "$REBOOT_CHOICE" == "y" || "$REBOOT_CHOICE" == "Y" ]]; then
    echo "Rebooting now..."
    sudo reboot
else
    echo "Reboot skipped. Please remember to reboot at a later time."
fi