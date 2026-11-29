#!/usr/bin/env bash
# PiCrawler servo calibration on the Pi (run from the Mac: make calibrate).
# Checks battery and under-voltage first, then runs SunFounder's 0_calibration.py.
# No sudo: robot_hat would then save the offsets to /root/.config.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

PICRAWLER_REV=14a54bc1909d4ce8f73e95d0fc09514c974910ce
VENDOR_URL="https://raw.githubusercontent.com/sunfounder/picrawler/$PICRAWLER_REV/examples/0_calibration.py"
VENDOR="$HERE/0_calibration.py"
MIN_BATTERY_V="${MIN_BATTERY_V:-7.4}"  # 2S Li-ion: ~8.4 V full, ~7.4 V nominal
PY="$HOME/shikigami-core/.venv/bin/python"

CHECK_ONLY=0
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=1

# get_throttled bits: 0 under-voltage now, 2 throttled now,
# 16 under-voltage since boot, 18 throttled since boot
throttled() { vcgencmd get_throttled | cut -d= -f2; }

if [[ ! -x "$PY" ]] || ! "$PY" -c "import picrawler, readchar" 2>/dev/null; then
  echo "calibrate: $PY cannot import picrawler + readchar. Run 'make deploy' first." >&2
  exit 1
fi

echo "==> power check"
T=$(throttled)
V=$("$PY" -c "from robot_hat.utils import get_battery_voltage as g; print(round(g(), 2))")
echo "    battery: ${V} V (minimum ${MIN_BATTERY_V} V)   throttled: ${T}"
FAIL=0
if awk -v v="$V" -v m="$MIN_BATTERY_V" 'BEGIN { exit !(v < m) }'; then
  echo "    !! battery too low: charge it until the red CHG light goes out." >&2
  FAIL=1
fi
if (( T & 0x1 )); then
  echo "    !! under-voltage right now: the 5 V supply is already sagging." >&2
  FAIL=1
elif (( T & 0x10000 )); then
  echo "    !  under-voltage happened earlier in this boot. Battery looks OK now," >&2
  echo "       but if the Pi drops out during calibration, charge it fully first." >&2
fi
if (( FAIL )); then
  echo "calibrate: not moving any servos. (Override: MIN_BATTERY_V=<volts>)" >&2
  exit 1
fi
echo "    ok"
(( CHECK_ONLY )) && exit 0

if [[ ! -t 0 ]]; then
  echo "calibrate: stdin is not a terminal; run it via 'make calibrate' or 'ssh -t'." >&2
  exit 1
fi

if [[ ! -s "$VENDOR" ]]; then
  echo "==> downloading SunFounder 0_calibration.py (picrawler@${PICRAWLER_REV:0:7})"
  curl -fsSL "$VENDOR_URL" -o "$VENDOR.tmp" && mv "$VENDOR.tmp" "$VENDOR"
fi

echo
echo "Place the PiCrawler on the calibration chart (last page of the assembly"
echo "leaflet), battery charged and the Robot HAT switched on."
echo "Keys: 1-4 leg, w/s a/d r/f nudge, SPACE then y save, Ctrl+C quit."
echo
sleep 1

set +e
(cd "$HERE" && "$PY" -u "$VENDOR")
RC=$?
set -e
T=$(throttled)
echo
echo "==> calibration exited (code $RC), throttled now: $T"
if (( T & 0x10000 )); then
  echo "    !  under-voltage happened during this boot: charge the battery before the next run." >&2
fi
exit "$RC"
