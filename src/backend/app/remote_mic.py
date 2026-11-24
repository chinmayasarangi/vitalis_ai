"""Relay that lets the web UI record from the Raspberry Pi's external mic.

The browser can only reach mics on the machine it runs on, so for the Pi the backend acts as a go-between:

    browser --POST /remote/start--> backend --(long-poll reply "start")--> raspberry-pi/pi_mic_agent.py  (records)
    browser --POST /remote/stop---> backend --(long-poll reply "stop")---> agent --POST /remote/audio/{id}--> backend
    backend transcribes the clip and answers the browser's /remote/stop with {"text": ...}

The Pi only makes outgoing requests, so nothing has to be opened on the Pi's side of the network.
State is in-memory and single-process (one Pi, one uvicorn worker), which matches how this app is run.
"""
import asyncio
import time
import uuid

POLL_SECONDS = 20        # how long a Pi poll is held open waiting for a command
ONLINE_GRACE = 8         # Pi counts as online if it polled within POLL_SECONDS + this
UPLOAD_TIMEOUT = 20      # how long /remote/stop waits for the Pi's audio


class RemoteMicOffline(Exception):
    pass


class RemoteMic:
    def __init__(self) -> None:
        self._commands: asyncio.Queue | None = None
        self._pending: dict[str, asyncio.Future] = {}
        self.last_seen = 0.0
        self.device = ""

    @property
    def commands(self) -> asyncio.Queue:
        if self._commands is None:           # created lazily inside the running event loop
            self._commands = asyncio.Queue()
        return self._commands

    def online(self) -> bool:
        return time.time() - self.last_seen < POLL_SECONDS + ONLINE_GRACE

    def status(self) -> dict:
        return {"online": self.online(), "device": self.device,
                "last_seen_s": round(time.time() - self.last_seen, 1) if self.last_seen else None}

    # ---- browser side ----
    def start(self) -> str:
        if not self.online():
            raise RemoteMicOffline("Raspberry Pi mic is offline - start pi_mic_agent.py on the Pi")
        self._drain()                        # drop commands left over from an abandoned recording
        rid = uuid.uuid4().hex[:12]
        self._pending[rid] = asyncio.get_running_loop().create_future()
        self.commands.put_nowait({"command": "start", "id": rid})
        return rid

    async def stop(self, rid: str) -> bytes:
        fut = self._pending.get(rid)
        if fut is None:
            raise KeyError(rid)
        self.commands.put_nowait({"command": "stop", "id": rid})
        try:
            return await asyncio.wait_for(fut, UPLOAD_TIMEOUT)
        finally:
            self._pending.pop(rid, None)

    # ---- Pi side ----
    async def poll(self, device: str = "") -> dict:
        self.last_seen = time.time()
        self.device = device or self.device
        try:
            cmd = await asyncio.wait_for(self.commands.get(), POLL_SECONDS)
        except asyncio.TimeoutError:
            cmd = {"command": "idle"}
        self.last_seen = time.time()
        return cmd

    def upload(self, rid: str, wav: bytes) -> bool:
        fut = self._pending.get(rid)
        if fut is None or fut.done():
            return False                     # recording was abandoned by the browser
        fut.set_result(wav)
        return True

    def _drain(self) -> None:
        while not self.commands.empty():
            self.commands.get_nowait()
        for rid, fut in list(self._pending.items()):
            if not fut.done():
                fut.cancel()
            self._pending.pop(rid, None)


class AlwaysOnMic:
    """Always-listening mode: the Pi's agent runs voice-activity detection on its own mic and uploads every finished
    utterance; the signed-in browser long-polls for the transcripts. Audio in = the Pi's mic; audio out = the browser's device.

    The browser reports when it is speaking / busy (set_busy). An utterance whose capture window overlapped that time is
    thrown away, so the assistant never answers its own voice picked up by the Pi's mic."""
    BEAT_TTL = 30            # agent counts as online if it checked in within this many seconds
    BUSY_TTL = 12            # a "busy" report expires unless the browser keeps repeating it
    COOLDOWN = 0.6           # keep ignoring this long after the assistant stopped speaking (room echo)
    NOISE = {"you", "thanks for watching", "uh", "um", "hmm", "mm"}   # typical Whisper hallucinations on near-silence

    def __init__(self) -> None:
        self.seq = 0
        self.items: list[dict] = []
        self.last_beat = 0.0
        self.device = ""
        self._busy_until = 0.0
        self._busy_start = 0.0
        self._busy_end = 0.0
        self.pending = 0                                  # clips being transcribed right now
        self._wake: asyncio.Event | None = None

    @property
    def wake(self) -> asyncio.Event:
        if self._wake is None:
            self._wake = asyncio.Event()
        return self._wake

    def beat(self, device: str = "") -> None:
        self.last_beat = time.time()
        self.device = device or self.device

    def online(self) -> bool:
        return time.time() - self.last_beat < self.BEAT_TTL

    def set_busy(self, busy: bool) -> None:
        now = time.time()
        if busy:
            if now >= self._busy_until:                   # a new busy interval begins (repeats only extend it)
                self._busy_start = now
            self._busy_until, self._busy_end = now + self.BUSY_TTL, now
        elif self._busy_until > now:                      # busy -> idle
            self._busy_until, self._busy_end = 0.0, now

    def is_busy(self) -> bool:
        return time.time() < self._busy_until

    def should_drop(self, started: float, ended: float) -> bool:
        """True if the browser was speaking at any moment while this clip was being spoken (+ a short echo cooldown).
        Answering right after the assistant finished is fine: the clip starts after the cooldown."""
        if time.time() < self._busy_until:
            return self._busy_start <= ended              # busy now: only a clip that ended before it began is safe
        return self._busy_start < ended and self._busy_end > started - self.COOLDOWN

    def plausible(self, text: str, duration_s: float) -> bool:
        bare = "".join(ch for ch in text.lower() if ch.isalnum() or ch == " ").strip()       # digits count: "3" is a fine answer
        return len(bare) >= 1 and not (duration_s < 1.8 and bare in self.NOISE)

    def add(self, text: str, note: str = "") -> dict:
        self.seq += 1
        item = {"seq": self.seq, "text": text, "t": time.time(), **({"note": note} if note else {})}
        self.items = (self.items + [item])[-30:]
        self.wake.set()
        self.wake.clear()
        return item

    def changed_pending(self, n: int) -> None:
        self.pending = max(0, self.pending + n)
        self.wake.set()
        self.wake.clear()

    async def wait(self, after: int, timeout: float, transcribing: bool = False) -> list[dict]:
        """Transcripts newer than `after`; waits up to `timeout` seconds for one (or for the 'transcribing' state to change).
        after < 0 means "from now on"."""
        if after < 0:
            return []
        deadline = time.time() + timeout
        while True:
            new = [i for i in self.items if i["seq"] > after]
            left = deadline - time.time()
            if new or left <= 0 or (self.pending > 0) != transcribing:
                return new
            try:
                await asyncio.wait_for(self.wake.wait(), min(left, 5))
            except asyncio.TimeoutError:
                pass

    def status(self) -> dict:
        return {"online": self.online(), "device": self.device, "busy": self.is_busy(), "seq": self.seq, "transcribing": self.pending > 0}


remote_mic = RemoteMic()
always_on = AlwaysOnMic()
