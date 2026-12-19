.PHONY: sync run-sim test lint fmt deploy deploy-run setup-pi calibrate calibrate-check servo-check body-spike voice-lines voice-lines-play setup-searxng setup-piper setup-whisper setup-vision enroll-face

UV ?= uv

sync: ## create venv + deps (incl. face/mic/speaker)
	$(UV) sync

run-sim: ## Mac buddy: dashboard + mic
	$(UV) run sim

test: ## unit tests (no camera/mic/network needed)
	$(UV) run pytest

lint: ## ruff check + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

fmt: ## ruff format
	$(UV) run ruff format .

deploy: ## rsync code + vision models to the Pi and prepare the venv there (DEPLOY_HOST in .env; docs/pi-setup.md)
	bash scripts/deploy.sh

deploy-run: ## deploy + (re)start the systemd user service on the Pi
	DEPLOY_RUN=1 bash scripts/deploy.sh

# make gives recipes /dev/null as stdin, so ssh -tt reads from /dev/tty (run from a terminal).
setup-pi: ## one-time OS setup on a fresh Pi (scripts/setup-pi.sh via ssh, pty for sudo)
	@bash -c 'set -a; [[ -f .env ]] && source .env; set +a; H="$${DEPLOY_HOST:-pi@raspberrypi.local}"; ssh "$$H" "cat > /tmp/setup-pi.sh" < scripts/setup-pi.sh && ssh -tt "$$H" "bash /tmp/setup-pi.sh" < /dev/tty'

CAL_ARGS ?=
CAL_DIR := /tmp/shikigami-cal
calibrate: ## PiCrawler servo calibration on the Pi (SunFounder script, power check first; docs/pi-setup.md)
	@bash -c 'set -a; [[ -f .env ]] && source .env; set +a; H="$${DEPLOY_HOST:-pi@raspberrypi.local}"; \
	  ssh "$$H" "mkdir -p $(CAL_DIR) && cat > $(CAL_DIR)/calibrate-picrawler.sh" < scripts/calibrate-picrawler.sh && \
	  ssh -tt -o ServerAliveInterval=5 -o ServerAliveCountMax=3 "$$H" \
	    "bash $(CAL_DIR)/calibrate-picrawler.sh $(CAL_ARGS)" < /dev/tty'

calibrate-check: ## only the battery / under-voltage check on the Pi (no servos move)
	@$(MAKE) --no-print-directory calibrate CAL_ARGS=--check

servo-check: ## move servos to 0° one at a time (robot on a box) to find mis-mounted legs / swapped cables
	@bash -c 'set -a; [[ -f .env ]] && source .env; set +a; H="$${DEPLOY_HOST:-pi@raspberrypi.local}"; \
	  ssh "$$H" "mkdir -p $(CAL_DIR) && cat > $(CAL_DIR)/servo_zero_check.py" < scripts/servo_zero_check.py && \
	  ssh -tt -o ServerAliveInterval=5 -o ServerAliveCountMax=3 "$$H" \
	    "~/shikigami-core/.venv/bin/python -u $(CAL_DIR)/servo_zero_check.py" < /dev/tty'

SPIKE_ARGS ?=
body-spike: ## V2 phase 0: continuous body motion, servo write rate + power (run `make deploy` first; stops the service)
	@bash -c 'set -a; [[ -f .env ]] && source .env; set +a; H="$${DEPLOY_HOST:-pi@raspberrypi.local}"; \
	  D="$${DEPLOY_REMOTE_DIR:-/home/pi/shikigami-core}"; \
	  ssh "$$H" "systemctl --user stop shikigami.service 2>/dev/null || true" && \
	  ssh -tt -o ServerAliveInterval=5 -o ServerAliveCountMax=3 "$$H" \
	    "cd $$D && .venv/bin/python -u scripts/body_spike.py $(SPIKE_ARGS)" < /dev/tty'

voice-lines: ## record Kogane's interjections here, in the robot's voice (pi.yaml + .env); `make deploy` copies them
	SHIKIGAMI_CONFIG=config/pi.yaml $(UV) run python -u scripts/make_voice_lines.py $(VOICE_ARGS)

voice-lines-play: ## listen to the recorded interjections (MOMENTS="hello yawn" for only some)
	SHIKIGAMI_CONFIG=config/pi.yaml $(UV) run python -u scripts/make_voice_lines.py --play $(MOMENTS)

setup-searxng: ## install SearXNG (web search) into .searxng/; the app starts it itself (make deploy does this on the Pi)
	scripts/setup-searxng.sh

setup-piper: ## install piper-tts + German voice, start the TTS server (on jesktop or locally)
	bash scripts/setup-piper.sh

setup-whisper: ## install faster-whisper-server, start OpenAI-compatible STT on :8000 (on jesktop)
	bash scripts/setup-whisper.sh

setup-vision: ## download vision models (YuNet faces, SFace recognition, NanoDet objects) into data/models
	bash scripts/setup-vision.sh

enroll-face: ## learn a face: make enroll-face NAME=Anna (or ARGS=--list / ARGS="--delete Anna")
	$(UV) run python scripts/enroll_face.py $(if $(NAME),--name "$(NAME)") $(ARGS)
