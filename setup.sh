#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
CURRENT_USER=${SUDO_USER:-$(whoami)}
arch=$(dpkg --print-architecture)
low_memory=0
if [[ "$arch" == armhf ]]; then
    low_memory=1
    echo "32-bit Raspberry Pi OS: using low-memory photo decoding."
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-dev python3-pil python3-numpy python3-spidev build-essential python3-aiohttp openssl
sudo -u "$CURRENT_USER" /usr/bin/python3 -m venv --system-site-packages .venv
if [[ "$arch" == armhf ]]; then
    # Use the OS builds of Pillow, NumPy and spidev. Compile GPIO for this CPU.
    sudo -u "$CURRENT_USER" .venv/bin/python -m pip install --no-binary=gpiod inky 'gpiod>=2'
else
    sudo -u "$CURRENT_USER" .venv/bin/python -m pip install --upgrade inky 'gpiod>=2' pillow-heif
    .venv/bin/python -c 'import pillow_heif'
fi
.venv/bin/python -c 'from inky.auto import auto; from gpiod import request_lines'

desktop_home=$(getent passwd "$CURRENT_USER" | cut -d: -f6)
sudo -u "$CURRENT_USER" mkdir -p "$desktop_home/Pictures/eInkFrame"

# Retire only the unmodified desktop launcher copied by earlier setup versions.
for launcher in /usr/share/applications/*[Ll]ocal[Ss]end*.desktop; do
    startup="$desktop_home/.config/autostart/$(basename "$launcher")"
    if [[ -f "$launcher" && -f "$startup" ]] && cmp -s "$launcher" "$startup"; then
        sudo -u "$CURRENT_USER" mv -n "$startup" "$startup.disabled"
    fi
done
.venv/bin/python -c 'from aiohttp import web'
sudo tee /etc/systemd/system/eink-receiver.service >/dev/null <<EOF
[Unit]
Description=LocalSend photo receiver for eInkFrame
After=network-online.target
Wants=network-online.target

[Service]
User=$CURRENT_USER
WorkingDirectory=$(pwd)
StateDirectory=eink-receiver
StateDirectoryMode=0700
UMask=0077
ExecStartPre=/bin/sh -c 'test -s /var/lib/eink-receiver/cert.pem && test -s /var/lib/eink-receiver/key.pem || exec /usr/bin/openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 3650 -subj /CN=eInkFrame -keyout /var/lib/eink-receiver/key.pem -out /var/lib/eink-receiver/cert.pem'
ExecStart="$(pwd)/.venv/bin/python" -Bu "$(pwd)/localsend_receiver.py"
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths="$desktop_home/Pictures/eInkFrame"
PrivateTmp=true
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
echo "LocalSend auto-accept enabled for photos on trusted private networks after reboot."

sudo raspi-config nonint do_spi 0
sudo raspi-config nonint do_i2c 0
# Let Inky control chip select via GPIO.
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
Environment=EINK_LOW_MEMORY=$low_memory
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
sudo systemctl enable "$SERVICE_NAME" eink-receiver.service

echo "Setup complete!"
read -p "Reboot required. Reboot now? (y/n): " REBOOT_CHOICE
if [[ "$REBOOT_CHOICE" == "y" || "$REBOOT_CHOICE" == "Y" ]]; then
    echo "Rebooting now..."
    sudo reboot
else
    echo "Reboot skipped. Please remember to reboot at a later time."
fi
