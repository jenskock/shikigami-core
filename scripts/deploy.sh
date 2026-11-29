#!/usr/bin/env bash
# Deploy to the Raspberry Pi (ssh + rsync). DEPLOY_RUN=1 also (re)starts the service.
# Settings: DEPLOY_* in .env (see .env.example).
set -euo pipefail

if [[ -f .env ]]; then
  eval "$(grep -E '^DEPLOY_[A-Z_]+=' .env || true)"
fi

HOST="${DEPLOY_HOST:-pi@raspberrypi.local}"
REMOTE_DIR="${DEPLOY_REMOTE_DIR:-/home/pi/shikigami-core}"
PUSH_ENV="${DEPLOY_PUSH_ENV:-0}"
RUN="${DEPLOY_RUN:-0}"
PI_CONFIG="${DEPLOY_PI_CONFIG:-config/pi.yaml}"

cd "$(dirname "$0")/.."

ssh "$HOST" "mkdir -p '$REMOTE_DIR'"

echo "==> rsync code to ${HOST}:${REMOTE_DIR}"
rsync -avz --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '.env' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude '.ruff_cache' \
  --exclude 'data' \
  --exclude 'logs' \
  ./ "${HOST}:${REMOTE_DIR}/"

if [[ -d data/models ]]; then
  echo "==> rsync vision models (data/models — gitignored, needed for YuNet/SFace)"
  ssh "$HOST" "mkdir -p '$REMOTE_DIR/data/models'"
  rsync -avz --delete ./data/models/ "${HOST}:${REMOTE_DIR}/data/models/"
else
  echo "==> no local data/models — run 'make setup-vision' here or on the Pi"
fi

if [[ "$PUSH_ENV" == "1" ]]; then
  echo "==> copying local .env (API keys) to ${HOST}"
  rsync -avz ./.env "${HOST}:${REMOTE_DIR}/.env"
fi

echo "==> preparing remote venv on ${HOST}"
ssh "$HOST" REMOTE_DIR="$REMOTE_DIR" bash -s <<'REMOTE'
set -euo pipefail
cd "$REMOTE_DIR"
export PATH="$HOME/.local/bin:$PATH"
# System python, so the venv sees apt's python3-picamera2
export UV_PYTHON=/usr/bin/python3

if ! command -v uv >/dev/null 2>&1; then
  echo "==> installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ ! -d .venv ]]; then
  echo "==> creating .venv (system python, --system-site-packages)"
  uv venv --python /usr/bin/python3 --system-site-packages .venv
fi

echo "==> uv sync"
if ! uv sync --python /usr/bin/python3; then
  echo "==> uv sync failed — retrying without the GUI-only wheels (headless Pi)"
  uv sync --python /usr/bin/python3 --no-install-package pyside6-essentials --no-install-package pygame
fi

echo "==> SunFounder libs (from git: only robot-hat v2.0 works with picrawler)"
uv pip install --python .venv/bin/python \
  "robot-hat @ git+https://github.com/sunfounder/robot-hat.git@v2.0" \
  "picrawler @ git+https://github.com/sunfounder/picrawler.git" \
  pyaudio  # robot_hat v2.x imports pyaudio at module load

echo "==> checks"
if [[ ! -f .env ]]; then
  echo "WARN: no .env on the Pi — the LLM has no API key. Copy it: DEPLOY_PUSH_ENV=1 make deploy"
fi
uv run python -c "import picamera2; print('picamera2 ok')" \
  || echo "WARN: picamera2 missing — run 'make setup-pi' (apt install python3-picamera2, enable camera)"
uv run python -c "import picrawler; print('picrawler ok')" \
  || echo "WARN: picrawler lib missing — motion will fail with BackendUnavailable"
REMOTE

if [[ "$RUN" == "1" ]]; then
  echo "==> (re)starting the systemd user service on ${HOST}"
  ssh "$HOST" REMOTE_DIR="$REMOTE_DIR" PI_CONFIG="$PI_CONFIG" bash -s <<'REMOTE'
set -euo pipefail
UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/shikigami.service" <<UNIT
[Unit]
Description=shikigami robot companion (Kogane)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$REMOTE_DIR
Environment=SHIKIGAMI_CONFIG=$PI_CONFIG
Environment=UV_PYTHON=/usr/bin/python3
Environment=QT_QPA_PLATFORM=offscreen
# Speaker amp enable (Robot HAT V4: GPIO 20), claimed by the I2S overlay at boot
ExecStartPre=-/usr/bin/pinctrl set 20 op dh
ExecStart=$UV_BIN run shikigami
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
loginctl enable-linger "$USER" 2>/dev/null || true
systemctl --user enable shikigami.service
systemctl --user restart shikigami.service
sleep 2
systemctl --user --no-pager --full status shikigami.service || true
REMOTE
  echo "==> logs on the Pi:  journalctl --user -u shikigami -f"
fi

echo "==> deployed. Manual run on the Pi:"
echo "    ssh ${HOST} 'cd ${REMOTE_DIR} && SHIKIGAMI_CONFIG=${PI_CONFIG} uv run shikigami'"
echo "    or as a service:     DEPLOY_RUN=1 make deploy"
