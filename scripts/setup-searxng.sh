#!/usr/bin/env bash
# Install SearXNG (Kogane's web search) into .searxng/ next to the app, in its own venv.
#
# The app starts it as a child process on 127.0.0.1 (skills.web_search in the config):
# on the Mac for the sim, on the Pi in production. Nothing listens on the network.
# Pinned to one commit so Mac and Pi run the same version; run again after changing it.
#
#   scripts/setup-searxng.sh          # install or update to SEARXNG_COMMIT
#   make setup-searxng                # same
set -euo pipefail

SEARXNG_COMMIT="${SEARXNG_COMMIT:-d370bd309721f54f4548c93c13fc2161153c4634}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/.searxng"
SRC="$DIR/src"
VENV="$DIR/venv"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

mkdir -p "$DIR"
if [[ ! -d "$SRC/.git" ]]; then
  echo "==> cloning searxng"
  git clone --quiet --filter=blob:none https://github.com/searxng/searxng.git "$SRC"
fi
if [[ "$(git -C "$SRC" rev-parse HEAD)" != "$SEARXNG_COMMIT" ]]; then
  echo "==> checking out $SEARXNG_COMMIT"
  git -C "$SRC" fetch --quiet origin
  git -C "$SRC" checkout --quiet "$SEARXNG_COMMIT"
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "==> venv"
  "$UV" venv --quiet --python "${SEARXNG_PYTHON:-3.11}" "$VENV"
fi
echo "==> installing searxng requirements"
"$UV" pip install --quiet --python "$VENV/bin/python" -r "$SRC/requirements.txt" setuptools wheel
"$UV" pip install --quiet --python "$VENV/bin/python" --no-build-isolation -e "$SRC"
echo "$SEARXNG_COMMIT" > "$DIR/installed"
echo "searxng ready: $VENV/bin/python -m searx.webapp ($(git -C "$SRC" log -1 --format=%cs))"
