#!/usr/bin/env bash
# One-time setup of a fresh Raspberry Pi (run from the Mac: make setup-pi).
# See docs/pi-setup.md.
set -euo pipefail

BOOT=/boot/firmware/config.txt

echo "==> apt packages"
# headers/compiler: sounddevice and robot_hat build from source on aarch64
sudo apt-get update
sudo apt-get install -y \
  python3-picamera2 libcamera-apps python3-smbus i2c-tools \
  libportaudio2 portaudio19-dev libasound2 alsa-utils \
  python3-dev python3-venv build-essential libffi-dev \
  git curl ca-certificates

echo "==> enable i2c (servo HAT), spi (round display later), camera"
sudo raspi-config nonint do_i2c 0 2>/dev/null || true
sudo raspi-config nonint do_spi 0 2>/dev/null || true
sudo raspi-config nonint do_camera 0 2>/dev/null || true
# raspi-config missing or silent (plain Debian): make sure config.txt has them
for param in i2c_arm=on spi=on; do
  if ! grep -qE "^\s*dtparam=${param%%=*}=" "$BOOT"; then
    echo "dtparam=$param" | sudo tee -a "$BOOT"
    echo "    added dtparam=$param to $BOOT"
  fi
done
# keep the HDMI audio sink alive without a display (speaker on an HDMI amp)
grep -q hdmi_force_hotplug "$BOOT" || echo "hdmi_force_hotplug=1" | sudo tee -a "$BOOT"

echo "==> Robot HAT V4 speaker: I2S DAC"
# The HAT speaker is on an I2S DAC; deploy.sh's service enables its amp pin.
for line in "dtoverlay=hifiberry-dac"; do
  if ! grep -qxF "$line" "$BOOT"; then
    echo "$line" | sudo tee -a "$BOOT"
    echo "    added $line to $BOOT"
  fi
done

echo "==> persistent journal: logs survive a brownout or a crash"
# Raspberry Pi OS keeps the journal in RAM; persist it (capped for the SD card).
sudo mkdir -p /etc/systemd/journald.conf.d
printf '[Journal]\nStorage=persistent\nSystemMaxUse=100M\n' |
  sudo tee /etc/systemd/journald.conf.d/90-shikigami-persistent.conf >/dev/null
sudo mkdir -p /var/log/journal
sudo systemd-tmpfiles --create --prefix /var/log/journal
sudo systemctl restart systemd-journald

echo "==> bedtime: allow exactly 'shutdown -h now' without a password"
# The sleep tool runs this from the user service, without a tty.
RULE_FILE=/etc/sudoers.d/shikigami-shutdown
RULE="$USER ALL=(root) NOPASSWD: /usr/sbin/shutdown -h now"
tmp_rule="$(mktemp)"
echo "$RULE" > "$tmp_rule"
if sudo visudo -cf "$tmp_rule" >/dev/null; then
  sudo install -m 0440 -o root -g root "$tmp_rule" "$RULE_FILE"
  echo "    $RULE_FILE: $RULE"
else
  echo "    sudoers rule failed validation, not installed" >&2
fi
rm -f "$tmp_rule"

if ! command -v uv >/dev/null 2>&1; then
  echo "==> install uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
else
  echo "==> uv already installed"
fi

echo
echo "==> i2c buses:"; ls /dev/i2c-* 2>/dev/null || echo "    none yet — reboot needed"
# trixie renamed libcamera-* to rpicam-*
cam_tool="$(command -v rpicam-hello || command -v libcamera-hello || true)"
echo "==> camera:"; if [[ -n "$cam_tool" ]]; then "$cam_tool" --list-cameras 2>&1 | head -4 || true; else echo "    no rpicam-hello / libcamera-hello"; fi
echo "==> audio devices (USB mic + speaker):"
arecord -l 2>/dev/null || echo "    no capture device — is the USB mic plugged in?"
aplay -l 2>/dev/null || echo "    no playback device — is the speaker plugged in?"
echo
echo "Done. Safe to re-run. Reboot only if i2c/spi/camera/speaker were newly enabled"
echo "above (first run or a changed config.txt):  sudo reboot"
echo "Fresh Pi, from the Mac:  make deploy && make calibrate && make deploy-run"
echo "(calibration is kept across re-runs and reboots: ~/.config/.picrawler.config)"
