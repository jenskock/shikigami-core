# Raspberry Pi setup & network deploy (headless)

The Pi runs **without a display**: everything goes over ssh. No face window, no
camera preview window — `config/pi.yaml` (overlay over `config/default.yaml`)
sets `sim.window: false` and `sim.camera_preview: false`. Face tracking,
recognition and the `look()` tool still run; they only need the camera. The
PiCrawler expression is log-only until a display/LED is wired
(`hal/picrawler/backend.py`).

## What you need

- Raspberry Pi 4 or 5, **64-bit Debian / Raspberry Pi OS** (trixie: system python 3.13 — the deploy pins the system python, `.python-version` is ignored on the Pi)
- SunFounder **PiCrawler** (assembled, servo HAT on the Pi, header i2c)
- Pi camera module (picamera2 / libcamera, `camera_auto_detect=1`)
- USB mic + speaker (or amp) — the echo guard assumes mic next to speaker
- No display, no HDMI — headless from the start

## 1. Flash the OS (headless)

Raspberry Pi Imager: choose Bookworm 64-bit, then "edit settings":

- hostname: `raspberrypi` (so it answers as `raspberrypi.local` via mDNS)
- user `pi` + password, **enable SSH**
- Wi-Fi SSID + password (same network as your Mac)

Boot, then from the Mac (one-time, so deploys need no password):

```bash
ssh-copy-id pi@raspberrypi.local
```

## 2. One-time OS prep on the Pi

```bash
make setup-pi        # uploads scripts/setup-pi.sh and runs it on the Pi with a pty
```

(Run from a real terminal: the target uses `ssh -tt ... < /dev/tty` because make
gives recipes `/dev/null` as stdin, which would break sudo's password prompt.)

Installs: `python3-picamera2` (apt — the venv sees it via `--system-site-packages`)
+ `libcamera-apps` (CLI camera check), `python3-smbus`/`i2c-tools` (servo HAT),
`libportaudio2` + headers + compiler (sounddevice/robot_hat build from source on
aarch64), enables camera + i2c + spi, installs `uv`.

On plain Debian (not Raspberry Pi OS) the header buses are off in
`/boot/firmware/config.txt` (`#dtparam=i2c_arm=on`) and the i2c bus numbers are
renumbered (`/dev/i2c-20/21` instead of `i2c-1`) — the script enables
`dtparam=i2c_arm=on`/`spi=on` via raspi-config and a config.txt fallback, and adds
`hdmi_force_hotplug=1` so HDMI audio stays alive without a display. That also
brings back `/dev/i2c-1` (the header bus) that robot_hat opens. Reboot once after
this step: `sudo reboot`.

Check on the Pi:

```bash
ls /dev/i2c-*                       # header bus present (e.g. i2c-1 or i2c-20+)
libcamera-still --list-cameras      # camera detected
arecord -l && aplay -l              # mic + speaker present
```

## 3. Calibrate the PiCrawler (before the first run)

Servo offsets from assembly deviations are trimmed **before** shikigami starts:
the HAL moves the servos to a stand pose at startup and assumes calibrated
offsets. Needs the Pi venv from `make deploy` (section 4) once. From the Mac, in
a real terminal:

```bash
make calibrate-check   # 1. battery + under-voltage check only (no servos move)
make calibrate         # 2. the actual calibration
```

**Power first: charge the battery.** The Robot HAT feeds the Pi *and* all 12
servos from the battery through one 5 V regulator. When the legs jump into the
calibration pose, a half-empty pack sags enough to brown the Pi out: it drops off
the network mid-calibration (that is what happened at 7.6 V). Charge with a
5 V/2 A USB-C supply in the **Robot HAT's** USB-C port (the switch can stay off,
which charges fastest) until the red `CHG` light goes out; a full pack reads
about 8.0–8.4 V. Don't add a second 5 V supply on the Pi's own USB-C port.

`make calibrate` uploads `scripts/calibrate-picrawler.sh` to `/tmp/shikigami-cal`
on the Pi. It reads the battery voltage (refuses below 7.4 V, override with
`MIN_BATTERY_V`) and `vcgencmd get_throttled` (refuses on active under-voltage),
then runs **SunFounder's own `examples/0_calibration.py`**, unchanged, downloaded
from a pinned picrawler commit. Afterwards it shows `get_throttled` again, so a
brownout during calibration is visible.

Lay the calibration chart (last page of the assembly leaflet) flat, place the
robot on it, then: `1`-`4` select a leg, `w`/`s`, `a`/`d`, `r`/`f` nudge it onto
the calibration point, `space` then confirm to save, `Ctrl+C` quits.

All four legs move to the same pose at start (`[60, 0, -30]` per leg). If two
legs touch there, check the robot sits on the chart as shown; if a leg is clearly
off, its servo horn is probably mounted a tooth off: calibration only corrects
±20° per servo, so remount that horn instead.

**If anything hangs:**

1. `Ctrl+C`.
2. Still stuck? Kill the ssh session itself: press `Enter`, then `~`, then `.`
   (ssh escape sequence, works even when the remote side is frozen). The Mac
   side also gives up on its own about 15 s after the Pi stops answering.
3. If the Pi still answers: `ssh <host> 'pkill -f 0_calibration'`, then
   `ssh -t <host> 'sudo shutdown -h now'` and wait for the green LED to go dark.
   If it does not answer at all (brownout), power-cycling is the only option;
   charge the battery before the next try.

Offsets land in `~/.config/.picrawler.config`, which `robot_hat`'s `Picrawler`
loads automatically, so the app picks them up. No sudo: the `pi` user is in the
i2c/spi/gpio groups (with sudo the offsets would be written to `/root/.config`
instead).

## 4. Deploy the code

From the Mac, in this repo:

```bash
make deploy                  # rsync code + data/models (vision ONNX), remote venv, uv sync, SunFounder libs
DEPLOY_PUSH_ENV=1 make deploy  # once: also copy .env (API keys) to the Pi — .env is never committed
```

`scripts/deploy.sh` reads `DEPLOY_HOST` (default `pi@raspberrypi.local`) from `.env`.
It creates the Pi venv on the **system python with `--system-site-packages`**
(that is how apt's `python3-picamera2` becomes importable), runs `uv sync`
(falls back to `--no-install-package pyside6-essentials --no-install-package pygame`
if a GUI-only wheel is missing on aarch64; both are unused headless), and installs
`robot-hat` from the **v2.0 git branch**, `picrawler` from git, plus `pyaudio`
(robot_hat v2.x imports it at module load) into the venv — neither lib is on PyPI
in a compatible combination: picrawler needs both `Robot` and `utils.reset_mcu`
from robot_hat, which only the v2.0 branch provides.

`data/` is not synced except `data/models/` — the Pi starts with a fresh
`data/memory.sqlite3` (no enrolled faces). Either enroll on the Pi (below) or
copy the Mac's `data/memory.sqlite3` once.

## 5. Run it

```bash
DEPLOY_RUN=1 make deploy     # installs + starts the systemd user service `shikigami`
```

The service runs `uv run shikigami` with `SHIKIGAMI_CONFIG=config/pi.yaml`,
restarts on failure, and autostarts at boot (`loginctl enable-linger`).

Operate over ssh:

```bash
ssh pi@raspberrypi.local
journalctl --user -u shikigami -f          # logs
systemctl --user restart shikigami         # restart after a deploy
systemctl --user stop shikigami            # stop (needed for face enrollment)
cd ~/shikigami-core && SHIKIGAMI_CONFIG=config/pi.yaml uv run shikigami   # manual foreground run
```

### Watch the camera

While the service runs, open **https://kogane.fritz.box:8080/** (or the Pi's IP) on
the home network: live stream with face boxes and what Kogane sees. The certificate
is self-signed (made once in `data/tls`), so each browser warns once; accept it.

**Hold to talk:** the button on the page sends this device's mic to Kogane while you
hold it (Space on a laptop). The phone or laptop near your mouth, with the browser's
echo and noise cancelling, hears far better than the robot's mic next to its servos.
The first press asks for mic permission; hold again to talk. Browsers only allow the
mic on HTTPS pages, which is why `config/pi.yaml` sets `webcam.tls: true`. The service
serves it itself, because only one process can open the camera. Direct links:
`/stream.mjpg` (MJPEG, `?boxes=0` without boxes), `/snapshot.jpg`, `/status.json`.
There is no login, so `config/pi.yaml` only listens on all interfaces (`host: ""`, IPv4 and
IPv6 — `kogane.fritz.box` resolves to both) for a trusted LAN; set
`webcam.host: 127.0.0.1` to keep it local (then `ssh -L 8080:localhost:8080 …`).

## 6. Enroll faces on the Pi

With the service stopped (the camera is exclusive):

```bash
cd ~/shikigami-core
SHIKIGAMI_CONFIG=config/pi.yaml uv run python scripts/enroll_face.py --name Jens
SHIKIGAMI_CONFIG=config/pi.yaml uv run python scripts/enroll_face.py --list
systemctl --user start shikigami
```

## 7. Update after changes on the Mac

```bash
DEPLOY_RUN=1 make deploy     # rsync + restart the service
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `picamera2 missing` in deploy output | `make setup-pi`, enable camera (`sudo raspi-config nonint do_camera 0`), reboot |
| `BackendUnavailable` (picrawler) | SunFounder libs missing — deploy installs them (`robot_hat` from PyPI, `picrawler` from git); needs i2c enabled + build tools from `setup-pi` |
| sounddevice: "PortAudio library not found" | `sudo apt install libportaudio2 portaudio19-dev` (done by `setup-pi`) |
| no mic/speaker in `arecord -l`/`aplay -l` | plug in the USB sound device; set `sim.mic_device`/`speaker_device` indexes in `config/pi.yaml` if the default is wrong |
| `uv sync` builds forever / fails on one package | deploy already retries without `pyside6-essentials`/`pygame`; for others add `--no-install-package <name>` |
| robot hears itself | keep `voice.echo_guard: true` (default) — only disable with headphones |
| service won't start at boot | `loginctl enable-linger pi`, then `systemctl --user enable shikigami` |

## Config on the Pi

`config/pi.yaml` is merged over `config/default.yaml` (`load_config` deep-merges
custom config files), so it only contains the deltas. Env vars still win
(`SHIKIGAMI_BACKEND`, `LLM_*`, etc. — see `.env.example`). When the display
arrives, wire a renderer into `PicrawlerExpression`; until then the robot runs
fully headless.
