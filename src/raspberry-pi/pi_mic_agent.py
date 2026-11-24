#!/usr/bin/env python3
"""Makes the Pi's external mic the microphone of the web UI.

Run this on the Pi, choose "Raspberry Pi" as the mic in the website header, and the 🎤 button in every tab
(Patient Consult, Clinical Assistant) records from the Pi instead of the laptop. Click 🎤 to start, click again to stop -
exactly like the laptop mic. Answers still appear (and play) in the browser.

    python pi_mic_agent.py --profile pi          # server + device come from mic_config.json
    python pi_mic_agent.py --server http://<laptop-ip>:8000 --device USB

The agent only makes outgoing HTTP requests (long-poll), so no port needs to be opened on the Pi.
It survives the usual real-world hiccups: the USB mic being unplugged/re-plugged (it waits and re-detects it, and
meanwhile shows the Pi as offline in the website) and the laptop being unreachable (it keeps retrying).
"""
import argparse
import os
import queue
import threading
import time
from collections import deque

import httpx
import numpy as np
import sounddevice as sd

from pi_client import load_profile, mic_rate, resample, resolve_device, to_wav

MAX_SECONDS = 60          # safety cap if the browser never sends "stop" (tab closed, network drop)
MIC_RECHECK_S = 5


class MicLost(Exception):
    """The wanted microphone disappeared (unplugged) while the agent was running."""


class Recorder:
    """Records from the mic in the background until stop() is called."""

    def __init__(self, device):
        self.device = device
        self.rate = mic_rate(device)
        self.frames: list[np.ndarray] = []
        self.stream = None
        self.started = 0.0

    def start(self) -> None:
        self.frames = []
        try:
            self.stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="int16", device=self.device,
                                         callback=lambda d, *_: self.frames.append(d.copy()))
            self.stream.start()
        except sd.PortAudioError as e:
            self.stream = None
            raise MicLost(str(e)) from e
        self.started = time.time()

    @property
    def active(self) -> bool:
        return self.stream is not None

    def stop(self) -> bytes:
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except sd.PortAudioError:
                pass
        if not self.frames:
            return b""
        pcm = resample(np.concatenate(self.frames)[:, 0], self.rate)
        peak = int(np.abs(pcm).max()) if len(pcm) else 0
        print(f"  captured {len(pcm) / 16000:.1f}s, peak {peak}/32767" + ("  (very quiet - check mic gain)" if peak < 1000 else ""))
        return to_wav(pcm)


def find_device(spec):
    """(found, index) for the wanted input device. Re-scans the hardware first so a re-plugged mic is noticed."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass
    try:
        return True, resolve_device(spec)
    except SystemExit:                       # resolve_device() exits when nothing matches
        return False, None


def wait_for_device(spec):
    """Block until the wanted mic is present (unplugged mic, or the Pi is still booting)."""
    shown = False
    while True:
        ok, device = find_device(spec)
        if ok:
            return device
        if not shown:
            print(f"No input device matches '{spec}'. Waiting for the microphone - plug in the USB mic (checking every {MIC_RECHECK_S}s)...")
            shown = True
        time.sleep(MIC_RECHECK_S)


def upload(http: httpx.Client, rid: str, wav: bytes) -> None:
    def send():
        try:
            http.post(f"/api/remote/audio/{rid}", files={"audio": ("pi.wav", wav, "audio/wav")})
        except httpx.HTTPError as e:
            print(f"  upload failed: {e}")
    threading.Thread(target=send, daemon=True).start()   # keep polling while the clip uploads


def serve(http: httpx.Client, device, name: str, spec) -> None:
    """Poll the server and record on command until the mic is lost (raises MicLost) or Ctrl+C."""
    rec = Recorder(device)
    current = None
    connected = None
    last_check = time.time()
    try:
        while True:
            if not rec.active and time.time() - last_check > 30:          # idle: is the mic still plugged in?
                last_check = time.time()
                if not find_device(spec)[0]:
                    raise MicLost("microphone unplugged")
            try:
                cmd = http.get("/api/remote/poll", params={"device": name}).json()
                if connected is not True:
                    print("Connected to server - waiting for the website's mic button.")
                    connected = True
            except (httpx.HTTPError, ValueError) as e:
                if connected is not False:
                    print(f"Server unreachable ({e.__class__.__name__}) - retrying...")
                    connected = False
                time.sleep(2)
                continue

            kind, rid = cmd.get("command"), cmd.get("id")
            if kind == "start":
                if rec.active:                       # a new start supersedes an abandoned recording
                    rec.stop()
                rec.start()
                current = rid
                print("● recording...")
            elif kind == "stop" and rec.active and rid == current:
                print("■ stopped")
                upload(http, rid, rec.stop())
                current = None
            if rec.active and time.time() - rec.started > MAX_SECONDS:
                print("■ stopped (max length reached)")
                upload(http, current, rec.stop())
                current = None
    finally:
        if rec.active:
            rec.stop()


FRAME_S = 0.03
START_BLOCKS = 3            # ~90 ms of sound before it counts as speech
END_SILENCE_S = 1.3          # people pause mid-sentence; a shorter wait cuts one sentence into two clips
MIN_SPEECH_S = 0.15         # one-word answers ("yes", "no") are short; the server filters clicks and coughs
MAX_UTTERANCE_S = 25
HEARTBEAT_S = 8


def heartbeat(http: httpx.Client, name: str) -> None:
    """Tell the server this mic is alive (the website shows 'Raspberry Pi mic offline' otherwise)."""
    ok = None
    while True:
        try:
            http.post("/api/remote/beat", params={"device": name})
            if ok is not True:
                print("Connected to server.", flush=True)
            ok = True
        except httpx.HTTPError as e:
            if ok is not False:
                print(f"Server unreachable ({e.__class__.__name__}) - retrying...", flush=True)
            ok = False
        time.sleep(HEARTBEAT_S)


CLIPS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "mic_clips")


def clean(pcm: np.ndarray) -> np.ndarray:
    """Speech-to-text prep: drop DC offset and rumble below 80 Hz (USB mics have both), then bring the level to a steady ~90% of full scale."""
    x = pcm.astype(np.float32)
    x -= x.mean()
    spec = np.fft.rfft(x)
    spec[: int(80 * len(x) / 16000)] = 0
    x = np.fft.irfft(spec, len(x))
    peak = float(np.abs(x).max())
    if peak > 1:
        x *= min(8.0, 0.9 * 32767 / peak)
    return np.clip(x, -32768, 32767).astype(np.int16)


def keep_clip(wav: bytes, text: str) -> None:
    """Keep the last few clips on the Pi so a bad transcription can be diagnosed by listening to what the mic really captured."""
    try:
        os.makedirs(CLIPS_DIR, exist_ok=True)
        with open(os.path.join(CLIPS_DIR, f"{int(time.time())}.wav"), "wb") as f:
            f.write(wav)
        for old in sorted(os.listdir(CLIPS_DIR))[:-12]:
            os.remove(os.path.join(CLIPS_DIR, old))
    except OSError:
        pass


def uploader(http: httpx.Client, q: "queue.Queue") -> None:
    while True:
        wav, secs, started, ended = q.get()
        keep_clip(wav, "")
        try:
            r = http.post("/api/remote/utterance", files={"audio": ("speech.wav", wav, "audio/wav")},
                          data={"duration": f"{secs:.2f}", "started": f"{started:.3f}", "ended": f"{ended:.3f}"},
                          timeout=httpx.Timeout(10, read=120)).json()
            print("  heard: " + (f'"{r.get("text")}"' if r.get("accepted") else f"(ignored: {r.get('reason')})"), flush=True)
        except (httpx.HTTPError, ValueError) as e:
            print(f"  upload failed: {e}", flush=True)


def listen_forever(http: httpx.Client, device, name: str, min_rms: float) -> None:
    """Always listening: detect when someone starts and stops speaking (adaptive to the room's noise), upload each utterance.
    The server decides what to do with it; the reply is spoken by the device the person is logged in with, not the Pi."""
    uploads: "queue.Queue" = queue.Queue(maxsize=4)
    threading.Thread(target=uploader, args=(http, uploads), daemon=True).start()
    rate = mic_rate(device)
    block_n = int(rate * FRAME_S)
    floor, loud, quiet, voiced, speaking, t_start = 100.0, 0, 0.0, 0, False, 0.0
    recent: deque = deque(maxlen=100)                      # levels of the last ~3 s: the room's background is their quiet end
    frames: list[np.ndarray] = []
    pre: deque = deque(maxlen=10)                          # ~300 ms before the trigger so the first word is not clipped
    try:
        with sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=device) as s:
            print("Listening (always on). Speak, and answers appear on the device you are logged in with.", flush=True)
            while True:
                block, _ = s.read(block_n)
                x = block.astype(np.float32)
                rms = float(np.sqrt(np.mean((x - x.mean()) ** 2)))     # minus the DC offset many USB mics have
                recent.append(rms)
                if not speaking:
                    floor = float(np.percentile(recent, 25))           # adapts to any steady noise, never to short speech
                is_loud = rms > max(min_rms, floor * 2.5)
                if not speaking:
                    pre.append(block.copy())
                    loud = loud + 1 if is_loud else 0
                    if loud >= START_BLOCKS:
                        speaking, frames, voiced, quiet = True, list(pre), loud, 0.0
                        t_start = time.time() - len(pre) * FRAME_S
                    continue
                frames.append(block.copy())
                if is_loud:
                    voiced, quiet = voiced + 1, 0.0
                else:
                    quiet += FRAME_S
                if quiet >= END_SILENCE_S or len(frames) * FRAME_S > MAX_UTTERANCE_S:
                    secs = voiced * FRAME_S
                    t_end = time.time() - quiet                  # when the person stopped talking (not when the silence timer ran out)
                    pcm = clean(resample(np.concatenate(frames)[:, 0], rate))
                    pad = np.zeros(int(16000 * 0.4), dtype=np.int16)        # a little silence around very short clips helps Whisper
                    pcm = np.concatenate([pad, pcm, pad])
                    speaking, frames, loud = False, [], 0
                    pre.clear()
                    if secs < MIN_SPEECH_S:
                        continue
                    peak = int(np.abs(pcm).max())
                    print(f"● utterance {len(pcm) / 16000:.1f}s, peak {peak}/32767, noise floor {floor:.0f}" +
                          ("  (very quiet - check mic gain)" if peak < 1000 else ""), flush=True)
                    try:
                        uploads.put_nowait((to_wav(pcm), secs, t_start, t_end))
                    except queue.Full:
                        print("  too many clips waiting - dropped one", flush=True)
    except sd.PortAudioError as e:
        raise MicLost(str(e)) from e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-to-talk", action="store_true", help="old mode: record only while the website's mic button is pressed")
    ap.add_argument("--threshold", type=float, default=None, help="minimum speech level (int16 RMS); default from the profile")
    ap.add_argument("--profile", default=os.getenv("HVA_MIC_PROFILE"))
    ap.add_argument("--server", default=os.getenv("HVA_SERVER"))
    ap.add_argument("--device", default=os.getenv("HVA_MIC_DEVICE"))
    ap.add_argument("--api-key", default=os.getenv("HVA_API_KEY", ""))
    args = ap.parse_args()

    profile, cfg = load_profile(args.profile)
    server = args.server or cfg.get("server") or "http://localhost:8000"
    spec = args.device if args.device is not None else cfg.get("device", "")
    headers = {"X-API-Key": args.api_key} if args.api_key else {}

    # The Pi's own server uses a self-signed certificate; trust it only when the agent talks to itself.
    local = server.split("://", 1)[-1].split(":")[0].split("/")[0] in ("localhost", "127.0.0.1")
    with httpx.Client(base_url=server, headers=headers, timeout=httpx.Timeout(10, read=35), verify=not local) as http:
        beat_started = False
        while True:
            device = wait_for_device(spec)
            name = sd.query_devices(device, "input")["name"] if device is not None else sd.query_devices(kind="input")["name"]
            print(f"Profile: {profile or '(none)'}\nMic: {name}\nServer: {server}\nMode: " +
                  ("push-to-talk (use the website's 🎤 button)" if args.push_to_talk else "always listening") + "\nCtrl+C to quit.\n", flush=True)
            try:
                if args.push_to_talk:
                    serve(http, device, name, spec)
                else:
                    if not beat_started:
                        threading.Thread(target=heartbeat, args=(http, name), daemon=True).start()
                        beat_started = True
                    min_rms = (args.threshold if args.threshold is not None else float(cfg.get("threshold", 500))) * 0.5
                    listen_forever(http, device, name, min_rms)
            except MicLost as e:
                print(f"Microphone lost ({e}). Waiting for it to come back...")
            except KeyboardInterrupt:
                print("Bye.")
                return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Bye.")
