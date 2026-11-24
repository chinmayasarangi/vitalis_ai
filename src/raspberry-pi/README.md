# Raspberry Pi integration

## Architecture

```
 ┌──────────── Raspberry Pi (edge) ───────────┐        LAN / VPN (TLS)        ┌──────── Laptop / server ────────┐
 │ External USB/I2S mic ─► pi_client.py       │  POST /api/voice/chat (WAV)   │ FastAPI: STT → 3-tier RAG → TTS │
 │   (energy VAD or push-to-talk, 16 kHz mono)│ ────────────────────────────► │ faster-whisper · Ollama · Chroma│
 │ Speaker ◄── plays WAV reply                │ ◄──────────────────────────── │ returns transcript+text+WAV     │
 └────────────────────────────────────────────┘       JSON {answer, audio}    └─────────────────────────────────┘
```

The Pi is a **thin client**: it only captures audio and plays audio. All models run on the server, so the same
backend serves the React UI (laptop mic via the browser) and the Pi (external mic) with no code changes.

| Stage | Today (laptop mic) | Later (Pi + external mic) |
|---|---|---|
| Capture | Browser `MediaRecorder` (React UI) **or** `pi_client.py` with default device | `pi_client.py --device <USB mic>` |
| Transport | `/api/stt`, `/api/chat` | `/api/voice/chat` (one round trip) |
| Models | on the laptop | still on the laptop/server (Pi 4/5 is too slow for a 3B LLM) |
| Switch | – | change `HVA_MIC_DEVICE` (one value) |

## Setup on the Pi

```bash
sudo apt update && sudo apt install -y python3-venv libportaudio2 alsa-utils
python3 -m venv ~/vitalis-ai/.venv && source ~/vitalis-ai/.venv/bin/activate
pip install -r requirements.txt

arecord -l                       # confirm the external mic is detected
python pi_client.py --list-devices
python pi_client.py --device "USB" --server http://<laptop-ip>:8000 --patient P0000002
```

Run the backend with `uvicorn app.main:app --host 0.0.0.0 --port 8000` and set `HVA_API_KEY` (the client sends it
via `--api-key` / `HVA_API_KEY`). Install `deployment/hva-client.service` to start the client on boot.

## Use the Pi's mic from the website

The browser can only reach the laptop's mic, so the backend relays the Pi's mic to the web UI:

```bash
# on the Pi (leave running)
python pi_mic_agent.py --profile pi
```

In the website header set **mic: Raspberry Pi** (or **Auto**, which uses the Pi whenever the agent is connected and
the laptop mic otherwise). The 🎤 button in both tabs then records on the Pi: click to start, click again to stop.
Answers still appear and play in the browser. `pi_client.py` is the alternative when you want a headless, speaker-on-Pi
conversation without the website.

## Hosting the medical model on the Pi (Patient Consult)

```bash
# on the Pi (Pi 4/5 with >= 6 GB RAM; the model is 3.3 GB)
OLLAMA_HOST=0.0.0.0:11434 OLLAMA_KEEP_ALIVE=60m OLLAMA_NUM_PARALLEL=1 nohup ollama serve > ~/ollama.log 2>&1 &
ollama pull hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M        # Google MedGemma-4B-it (medical), ~2.5 GB + 0.9 GB vision part
```

The backend calls `http://<pi>:11434` first and falls back to the laptop's Ollama (`HVA_MED_OLLAMA_URLS`). Measured on a Pi 4 (8 GB):
≈1.4 tokens/s generation, ≈2 min for the first answer after a cold start, ≈1 min afterwards. The backend pre-loads the model at startup.
To survive reboots, run Ollama as a systemd service with `Environment=OLLAMA_HOST=0.0.0.0:11434` (needs sudo).

## Tuning

- **Too sensitive / not triggering:** adjust `--threshold` (RMS on the int16 scale; 300–800 typical, higher in noisy rooms).
- **Echo of its own voice:** use push-to-talk (`--ptt`) or a directional mic / headset.
- **Mic gain:** `alsamixer` → F6 select the card → F4 capture level.
- **Fully on-device later (optional):** `faster-whisper` `tiny.en` runs on a Pi 5 (~2–3× real-time); the LLM should stay on a server.
- **Security:** use HTTPS (reverse proxy such as Caddy) or a WireGuard tunnel if audio leaves a trusted LAN; audio contains PHI.
