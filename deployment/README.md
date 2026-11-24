# Deployment

## Topology

```
Browser (patient / clinician) ──► laptop or server :8000  FastAPI + built React UI
                                       │  ├─ Ollama :11434          Qwen2.5-3B (Clinical Assistant) + MedGemma fallback
                                       │  ├─ data/                  SQLite + Chroma indexes (git-ignored)
                                       │  └─ outbound (anonymised): Google sign-in, web search, MedlinePlus, openFDA, OpenStreetMap
Raspberry Pi 4 ── Ollama :11434  MedGemma-4B (preferred Patient Consult model)
              └── USB mic ── pi_mic_agent.py ──► /api/remote/*  (relays the mic to the website)
```

Everything is configured in `config/.env` (copy `config/.env.example`). Microphone profiles are in `config/mic_config.json`.

## Scripts

| File | What it does |
|---|---|
| `run.ps1` | Generates data on first run, starts Ollama if needed, starts the backend on `0.0.0.0:8000`, then the Vite dev UI on :5173. Reuses a healthy backend already on the port. |
| `run_and_test.ps1` | One-shot: venv, dependencies, data, Ollama model, backend, then pytest, smoke test, voice round trip and the accuracy evaluation. `-SkipTests`, `-KeepRunning`, `-Heldout`, `-Consult` switches. |
| `hva-client.service` | systemd unit that runs the Pi edge client on boot. |

From the repository root:

```powershell
.\deployment\run.ps1                    # run
.\deployment\run_and_test.ps1           # run + all checks
```

## Production build of the UI

```powershell
cd src\frontend; npm install; npm run build        # writes src\frontend\dist, served by the backend at http://localhost:8000
```

## Deploy everything on the Raspberry Pi (backend + UI + models)

One Pi serves the whole app; any phone or laptop on the same Wi-Fi/LAN opens it in a browser. It listens for speech at all times (no button).

1. **On the laptop** (stop the local backend first): `.\deployment\pack-for-pi.ps1` - builds the UI and writes `vitalis-pi.tar.gz` (no secrets inside).
2. `scp vitalis-pi.tar.gz hackteam@hackteam.local:~`
3. **On the Pi**: `mkdir -p ~/vitalis-ai && tar xzf vitalis-pi.tar.gz -C ~/vitalis-ai && bash ~/vitalis-ai/deployment/pi/install.sh` (add `--with-mic` for the USB-mic push-to-talk agent).
4. Open `https://hackteam.local:8443` (or `https://<pi-ip>:8443`) from any device on the network. `http://...:8000` redirects there.

What the installer sets up: Python venv, Ollama with MedGemma + Qwen (both on the Pi), a self-signed HTTPS certificate, and two systemd services (`ollama`, `vitalis`) that start on boot.
Logs: `journalctl -u vitalis -f`.

Why HTTPS and a certificate warning: browsers only allow the microphone on `https://` or `localhost`. The certificate is self-signed, so each device shows a warning once - choose *Advanced -> Proceed*. Then allow the microphone when asked.

Sign-in on the LAN is name + email (`HVA_LOCAL_AUTH=true`), because Google OAuth cannot redirect to a private address. Google sign-in still works at `http://localhost:8000` on the machine that has the credentials. Do not expose the Pi to the internet in this mode.

Always-listening: the browser keeps the mic open, detects when you start and stop speaking, transcribes on the Pi (Whisper) and acts on it. It pauses while the assistant is speaking or thinking. The pill at the bottom shows the state; tap it to mute. On a phone, tap the page once after loading (browsers require a touch before audio can play).

## Raspberry Pi (model host only, app on the laptop)

```bash
# model host (once)
OLLAMA_HOST=0.0.0.0 ollama serve &
ollama pull hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M

# external mic agent
python3 -m venv ~/vitalis-ai/.venv && source ~/vitalis-ai/.venv/bin/activate
pip install -r src/raspberry-pi/requirements.txt
python src/raspberry-pi/pi_mic_agent.py --profile pi        # then choose "Raspberry Pi" as the mic in the website

# start on boot
sudo cp deployment/hva-client.service /etc/systemd/system/ && sudo systemctl enable --now hva-client
```

Point the backend at the Pi with `HVA_MED_OLLAMA_URLS` (first entry is preferred, the laptop is the automatic fallback).

## Google sign-in

1. Create an OAuth 2.0 **Web application** client in Google Cloud Console.
2. Add the authorized redirect URI `<HVA_PUBLIC_URL>/api/auth/google/callback` (default `http://localhost:8000/api/auth/google/callback`).
3. Put `AUTH_GOOGLE_ID` and `AUTH_GOOGLE_SECRET` in `config/.env` and restart the backend.
4. While the consent screen is in Testing mode, add your Google account under **Test users**.

## Before exposing it beyond localhost

Put it behind HTTPS, set `HVA_API_KEY`, restrict who can sign in, and read [SECURITY.md](../SECURITY.md).
