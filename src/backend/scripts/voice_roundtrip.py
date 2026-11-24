"""Voice loop self-test without a microphone: Piper speaks a question -> Whisper transcribes -> pipeline answers.

    python scripts/voice_roundtrip.py [http://localhost:8000]
"""
import base64
import sys
import time

import httpx

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000") + "/api"
c = httpx.Client(timeout=300)

for q in ["What is the usual adult dose of metformin?", "What are the red flag symptoms of dengue fever?",
          "Does paracetamol interact with warfarin?"]:
    wav = c.post(f"{BASE}/tts", json={"text": q}).content
    t = time.time()
    r = c.post(f"{BASE}/voice/chat", files={"audio": ("q.wav", wav, "audio/wav")}).json()
    print(f"spoken : {q}\nheard  : {r['transcript']}\ntier   : {r.get('tier')}  ({time.time() - t:.1f}s incl. STT + answer + TTS)")
    print(f"answer : {r['answer'][:200]}\nreply audio: {len(base64.b64decode(r['audio_b64'] or ''))} bytes\n")
