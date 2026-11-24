#!/usr/bin/env bash
# Installs Vitalis AI (backend + built UI + models) on a Raspberry Pi and starts it on boot.
# Run ON THE PI, from the unpacked repository:   bash deployment/pi/install.sh [--with-mic]
#   --with-mic   also run the Pi USB-mic agent as a service: the Pi's mic is ALWAYS listening and answers play on the
#                device the person is logged in with (needs a USB mic plugged into the Pi)
# Needs: Raspberry Pi OS 64-bit, internet for the first install (pip packages, speech models, Ollama models), sudo.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
USER_NAME="$(id -un)"
WITH_MIC=0; [[ "${1:-}" == "--with-mic" ]] && WITH_MIC=1
HTTPS_PORT="${HVA_HTTPS_PORT:-8443}"; HTTP_PORT="${HVA_HTTP_PORT:-8000}"
MED_MODEL="hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M"; CHAT_MODEL="$MED_MODEL"   # one model for both tabs: the Pi holds only one in RAM
say() { printf '\n\033[1;32m== %s\033[0m\n' "$*"; }

[[ -f "$ROOT/src/frontend/dist/index.html" ]] || { echo "UI build missing (src/frontend/dist). Run deployment/pack-for-pi.ps1 on the laptop first."; exit 1; }
[[ "$(uname -m)" == "aarch64" ]] || echo "Warning: expected a 64-bit Pi (aarch64), found $(uname -m). Some Python wheels may be missing."

say "1/6 System packages"
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-dev python3-pip build-essential openssl curl ffmpeg libportaudio2 libsndfile1 avahi-daemon espeak-ng

say "2/6 Python environment (takes a while on a Pi)"
python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install --upgrade pip wheel
"$ROOT/.venv/bin/pip" install -r "$ROOT/src/backend/requirements.txt"
[[ $WITH_MIC -eq 1 ]] && "$ROOT/.venv/bin/pip" install -r "$ROOT/src/raspberry-pi/requirements.txt"

say "3/6 Configuration and HTTPS certificate"
mkdir -p "$ROOT/config/tls" "$ROOT/logs" "$ROOT/data"
if [[ ! -f "$ROOT/config/.env" ]]; then
cat > "$ROOT/config/.env" <<ENV
# Written by deployment/pi/install.sh. Everything runs on this Pi; other devices on the same Wi-Fi/LAN open it in a browser.
HVA_OLLAMA_URL=http://127.0.0.1:11434
HVA_LLM_MODEL=$CHAT_MODEL
# Same model AND same settings as Patient Consult, otherwise Ollama reloads the model (~1 min) on every switch between tabs.
HVA_LLM_NUM_CTX=2048
HVA_LLM_KEEP_ALIVE=60m
HVA_LLM_TIMEOUT_S=300
# Speech to text: small.en is far more accurate than base.en on a noisy USB mic (about 15 s per 7 s of speech on a Pi 4).
HVA_WHISPER_MODEL=small.en
# Fast first pass: clear speech is answered by base.en (~2.5 s); small.en only runs when base.en is unsure.
HVA_WHISPER_FAST_MODEL=base.en
HVA_MED_MODEL=$MED_MODEL
HVA_MED_OLLAMA_URLS=["http://127.0.0.1:11434"]
HVA_CORS_ORIGINS=[]
# Google cannot redirect back to a LAN address, so people sign in with name + email (their own private history).
HVA_LOCAL_AUTH=true
ENV
fi
if [[ ! -f "$ROOT/config/tls/cert.pem" ]]; then
  HOST="$(hostname)"; IPS="$(hostname -I 2>/dev/null || true)"
  SAN="DNS:localhost,DNS:$HOST,DNS:$HOST.local,IP:127.0.0.1"
  for ip in $IPS; do [[ "$ip" == *.* ]] && SAN="$SAN,IP:$ip"; done
  openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -keyout "$ROOT/config/tls/key.pem" -out "$ROOT/config/tls/cert.pem" \
    -subj "/CN=$HOST/O=Vitalis AI" -addext "subjectAltName=$SAN"
  chmod 600 "$ROOT/config/tls/key.pem"
fi

say "4/6 Ollama and the models"
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
if curl -fs http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Ollama is already running (e.g. started from cron) - reusing it."
else
  sudo mkdir -p /etc/systemd/system/ollama.service.d
  printf '[Service]
Environment="OLLAMA_HOST=0.0.0.0"
Environment="OLLAMA_KEEP_ALIVE=60m"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
' | sudo tee /etc/systemd/system/ollama.service.d/vitalis.conf >/dev/null
  sudo systemctl daemon-reload && sudo systemctl enable --now ollama && sudo systemctl restart ollama
  for i in $(seq 1 30); do curl -fs http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 2; done
fi
for m in "$MED_MODEL"; do ollama list | grep -qF "$m" || ollama pull "$m"; done

say "5/6 Speech models (downloaded once, then cached)"
(cd "$ROOT/src/backend" && "$ROOT/.venv/bin/python" - <<'PY'
from app import stt, tts, embeddings
stt._get_model(); embeddings.embed_query("warmup"); print("speech to text ok; text to speech:", tts.engine_name())
PY
) || echo "Warning: warm-up failed - the first request will download the models instead."

say "6/6 Services (start on boot)"
sudo tee /etc/systemd/system/vitalis.service >/dev/null <<UNIT
[Unit]
Description=Vitalis AI (backend + web UI)
After=network-online.target ollama.service
Wants=network-online.target

[Service]
User=$USER_NAME
WorkingDirectory=$ROOT/src/backend
Environment=HVA_HTTPS_PORT=$HTTPS_PORT
Environment=HVA_HTTP_PORT=$HTTP_PORT
ExecStart=$ROOT/.venv/bin/python serve.py
Restart=always
RestartSec=5
AmbientCapabilities=

[Install]
WantedBy=multi-user.target
UNIT
if [[ $WITH_MIC -eq 1 ]]; then
sudo tee /etc/systemd/system/vitalis-mic.service >/dev/null <<UNIT
[Unit]
Description=Vitalis AI - Raspberry Pi USB microphone agent
After=vitalis.service
Wants=vitalis.service

[Service]
User=$USER_NAME
WorkingDirectory=$ROOT/src/raspberry-pi
ExecStart=$ROOT/.venv/bin/python pi_mic_agent.py --profile pi --server https://localhost:$HTTPS_PORT
Restart=always
RestartSec=5
SupplementaryGroups=audio

[Install]
WantedBy=multi-user.target
UNIT
fi
sudo systemctl daemon-reload
sudo systemctl enable --now vitalis
if [[ $WITH_MIC -eq 1 ]]; then
  # an older hand-made agent started from cron would fight for the USB mic (and may point at another server)
  crontab -l 2>/dev/null | grep -v pi_mic_agent | crontab - || true
  pkill -f "[p]i_mic_agent.py" || true
  sudo systemctl enable --now vitalis-mic
fi
command -v ufw >/dev/null && sudo ufw status | grep -q "Status: active" && sudo ufw allow "$HTTPS_PORT/tcp" && sudo ufw allow "$HTTP_PORT/tcp" || true

# The service has to load models before it answers; wait for it.
for i in $(seq 1 60); do curl -fsk "https://localhost:$HTTPS_PORT/api/health" >/dev/null 2>&1 && break; sleep 3; done
say "Done"
echo "Open from any device on the same network:"
echo "   https://$(hostname).local:$HTTPS_PORT"
for ip in $(hostname -I); do [[ "$ip" == *.* ]] && echo "   https://$ip:$HTTPS_PORT"; done
echo "The browser warns about the certificate once (it is self-signed): Advanced -> Proceed. That is what allows the microphone."
echo "Logs: journalctl -u vitalis -f      Restart: sudo systemctl restart vitalis"
