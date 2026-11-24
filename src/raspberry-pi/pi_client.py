#!/usr/bin/env python3
"""Thin voice client for the Raspberry Pi (also runs on the laptop for testing).

Captures audio from ONE configurable input device, sends it to the Vitalis AI server, prints the answer
and plays the spoken reply. Switching from the laptop mic to the Pi's external USB mic is a one-line change:

    python pi_client.py --list-devices
    python pi_client.py --device 2                 # index from the list above
    HVA_MIC_DEVICE="USB Audio" python pi_client.py # or a name substring
    python pi_client.py --server http://192.168.1.20:8000 --patient P0000002

Mic profiles live in mic_config.json ("laptop" = system default mic, "pi" = external USB mic). Switch with
    python pi_client.py --profile pi        # or HVA_MIC_PROFILE=pi, or change "active" in the file
CLI flags and HVA_* env vars still override the profile.

Modes: default = hands-free (energy VAD: starts on speech, stops after silence).  --ptt = press Enter to start/stop.
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import wave

import httpx
import numpy as np
import sounddevice as sd

RATE = 16000          # Whisper's native rate; avoids resampling on the server
BLOCK = 480           # 30 ms


_HERE = os.path.dirname(os.path.abspath(__file__))
# mic_config.json: next to this script when deployed on the Pi, otherwise the repo's config/ folder
CONFIG_PATH = next((p for p in (os.path.join(_HERE, "mic_config.json"), os.path.join(_HERE, "..", "..", "config", "mic_config.json")) if os.path.exists(p)),
                   os.path.join(_HERE, "mic_config.json"))


def load_profile(name: str | None, path: str = CONFIG_PATH) -> tuple[str, dict]:
    """Return (profile_name, settings) from mic_config.json. Missing file -> no profile (old behaviour)."""
    if not os.path.exists(path):
        return "", {}
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    name = name or cfg.get("active", "")
    profiles = cfg.get("profiles", {})
    if name and name not in profiles:
        sys.exit(f"Unknown mic profile '{name}'. Available: {', '.join(profiles)}")
    return name, profiles.get(name, {})


def resolve_device(spec: str | None):
    if spec in (None, ""):
        return None                                  # system default (the laptop mic today)
    if spec.isdigit():
        return int(spec)
    for i, d in enumerate(sd.query_devices()):
        if spec.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            return i
    sys.exit(f"No input device matches '{spec}'. Use --list-devices.")


def mic_rate(device) -> int:
    """16 kHz if the device accepts it, else its native rate (many cheap USB mics only do 44.1/48 kHz)."""
    try:
        sd.check_input_settings(device=device, samplerate=RATE, channels=1, dtype="int16")
        return RATE
    except sd.PortAudioError:
        return int(sd.query_devices(device, "input")["default_samplerate"])


def resample(pcm: np.ndarray, src: int, dst: int = RATE) -> np.ndarray:
    """Linear-interpolation resample of int16 mono PCM (speech-grade, no extra deps)."""
    if src == dst or len(pcm) == 0:
        return pcm
    n = max(1, int(round(len(pcm) * dst / src)))
    out = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm.astype(np.float32))
    return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def to_wav(pcm: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def record_vad(device, threshold: float, silence_s: float, max_s: float) -> np.ndarray | None:
    """Wait for speech, record until `silence_s` of quiet. Returns int16 PCM or None."""
    frames, started, quiet, t0 = [], False, 0.0, time.time()
    pre = []                                         # 300 ms pre-roll so the first syllable is not clipped
    rate = mic_rate(device)
    block_n = int(round(BLOCK * rate / RATE))        # 30 ms at the device's rate
    with sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=device) as s:
        while time.time() - t0 < max_s + 30:
            block, _ = s.read(block_n)
            rms = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
            if not started:
                pre = (pre + [block])[-10:]
                if rms > threshold:
                    started, frames = True, list(pre)
                continue
            frames.append(block)
            quiet = quiet + block_n / rate if rms < threshold else 0.0
            if quiet >= silence_s or len(frames) * block_n / rate > max_s:
                break
    return resample(np.concatenate(frames)[:, 0], rate) if frames else None


def record_ptt(device) -> np.ndarray | None:
    input("Press Enter to START recording...")
    frames = []
    rate = mic_rate(device)
    with sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=device, callback=lambda d, *_: frames.append(d.copy())):
        input("Recording... press Enter to STOP.")
    return resample(np.concatenate(frames)[:, 0], rate) if frames else None


def play_wav(wav_bytes: bytes) -> None:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        rate = w.getframerate()
    try:
        sd.check_output_settings(samplerate=rate, channels=1, dtype="int16")
    except sd.PortAudioError:                        # e.g. Pi headphone jack refuses Piper's 22.05 kHz
        out_rate = int(sd.query_devices(kind="output")["default_samplerate"])
        data, rate = resample(data, rate, out_rate), out_rate
    sd.play(data, rate)
    sd.wait()


def test_mic(device, seconds: float = 5.0) -> None:
    """Record from `device`, show a live level meter, save mic_test.wav and play it back (no server needed)."""
    print(f"Speak now for {seconds:.0f}s...")
    frames = []
    rate = mic_rate(device)
    block_n = int(round(BLOCK * rate / RATE))
    print(f"Capturing at {rate} Hz" + (f" (resampled to {RATE} Hz)" if rate != RATE else ""))
    with sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=device) as s:
        for _ in range(int(seconds * rate / block_n)):
            block, _ = s.read(block_n)
            frames.append(block)
            rms = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
            print(f"\r[{'#' * min(40, int(rms / 100)):<40}] rms={rms:6.0f}", end="", flush=True)
    pcm = resample(np.concatenate(frames)[:, 0], rate)
    peak = int(np.abs(pcm).max())
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mic_test.wav")
    with open(path, "wb") as f:
        f.write(to_wav(pcm))
    verdict = "OK - signal detected" if peak > 1000 else "VERY QUIET - wrong device, muted, or gain too low"
    print(f"\n\nPeak amplitude: {peak} / 32767  ->  {verdict}\nSaved {path}\nPlaying back...")
    play_wav(to_wav(pcm))


def main() -> None:
    ap = argparse.ArgumentParser()
    # Precedence for server/device/threshold: CLI flag > env var > mic_config.json profile > built-in default.
    ap.add_argument("--profile", default=os.getenv("HVA_MIC_PROFILE"), help="profile in mic_config.json (e.g. laptop, pi)")
    ap.add_argument("--server", default=os.getenv("HVA_SERVER"))
    ap.add_argument("--device", default=os.getenv("HVA_MIC_DEVICE"))
    ap.add_argument("--api-key", default=os.getenv("HVA_API_KEY", ""))
    ap.add_argument("--patient", default=None)
    ap.add_argument("--ptt", action="store_true")
    ap.add_argument("--threshold", type=float, default=os.getenv("HVA_VAD_THRESHOLD"), help="RMS speech threshold (int16 scale)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--test-mic", action="store_true", help="record 5s from the selected mic, show level, play back, exit")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return
    profile, cfg = load_profile(args.profile)
    args.server = args.server or cfg.get("server") or "http://localhost:8000"
    args.device = args.device if args.device is not None else cfg.get("device", "")
    args.threshold = float(args.threshold if args.threshold is not None else cfg.get("threshold", 500))
    dev = resolve_device(args.device)
    name = sd.query_devices(dev, "input")["name"] if dev is not None else sd.query_devices(kind="input")["name"]
    print(f"Profile: {profile or '(none)'}\nInput device: {name}\nServer: {args.server}\nCtrl+C to quit.\n")
    if args.test_mic:
        test_mic(dev)
        return
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    history: list[dict] = []

    with httpx.Client(base_url=args.server, headers=headers, timeout=120) as http:
        while True:
            try:
                print("Listening..." if not args.ptt else "")
                pcm = record_ptt(dev) if args.ptt else record_vad(dev, args.threshold, 1.0, 20.0)
                if pcm is None or len(pcm) < RATE // 2:
                    continue
                t0 = time.time()
                r = http.post("/api/voice/chat", files={"audio": ("speech.wav", to_wav(pcm), "audio/wav")},
                              data={"patient_id": args.patient or "", "history": json.dumps(history[-6:])})
                r.raise_for_status()
                out = r.json()
                if not out.get("transcript"):
                    print("(nothing recognised)")
                    continue
                print(f"\nYou   : {out['transcript']}\nAI    : {out['answer']}\n[{out.get('tier')}, {time.time() - t0:.1f}s round trip]")
                history += [{"role": "user", "content": out["transcript"]}, {"role": "assistant", "content": out["answer"]}]
                if out.get("audio_b64"):
                    play_wav(base64.b64decode(out["audio_b64"]))
            except KeyboardInterrupt:
                print("\nBye.")
                return
            except httpx.HTTPError as e:
                print(f"Server error: {e}")
                time.sleep(2)


if __name__ == "__main__":
    main()
