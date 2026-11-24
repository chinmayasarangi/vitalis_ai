"""Raspberry Pi mic relay: browser start/stop <-> Pi long-poll + upload."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "backend"))
import pytest  # noqa: E402

from app import remote_mic as rm  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def test_offline_pi_is_refused():
    async def go():
        m = rm.RemoteMic()
        with pytest.raises(rm.RemoteMicOffline):
            m.start()
    run(go())


def test_full_round_trip():
    async def go():
        m = rm.RemoteMic()
        m.last_seen = __import__("time").time()          # Pi polled recently
        rid = m.start()
        assert (await m.poll("USB PnP"))["command"] == "start"
        stop_task = asyncio.create_task(m.stop(rid))
        cmd = await m.poll()
        assert cmd == {"command": "stop", "id": rid}
        assert m.upload(rid, b"RIFFwav")
        assert await stop_task == b"RIFFwav"
        assert m.status()["device"] == "USB PnP" and m.status()["online"]
    run(go())


def test_poll_times_out_to_idle(monkeypatch):
    monkeypatch.setattr(rm, "POLL_SECONDS", 0.05)
    async def go():
        assert (await rm.RemoteMic().poll())["command"] == "idle"
    run(go())


def test_stop_times_out_when_pi_never_uploads(monkeypatch):
    monkeypatch.setattr(rm, "UPLOAD_TIMEOUT", 0.05)
    async def go():
        m = rm.RemoteMic()
        m.last_seen = __import__("time").time()
        rid = m.start()
        with pytest.raises(asyncio.TimeoutError):
            await m.stop(rid)
        assert not m.upload(rid, b"late")                 # late upload is ignored, not an error
    run(go())


def test_unknown_id_and_abandoned_recording():
    async def go():
        m = rm.RemoteMic()
        m.last_seen = __import__("time").time()
        with pytest.raises(KeyError):
            await m.stop("nope")
        first = m.start()                                 # browser starts, then tab is closed (no stop)
        second = m.start()                                # next start clears the stale command + pending
        assert (await m.poll())["id"] == second
        assert not m.upload(first, b"x")
    run(go())


def test_goes_offline_after_grace():
    m = rm.RemoteMic()
    m.last_seen = __import__("time").time() - (rm.POLL_SECONDS + rm.ONLINE_GRACE + 1)
    assert not m.online()


# ---------------------------------------------------------------- Pi agent resilience (mic unplugged / re-plugged)
def _agent():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "raspberry-pi"))
    import pi_mic_agent
    return pi_mic_agent


def test_agent_waits_for_a_missing_mic_and_continues_when_it_appears(monkeypatch):
    agent = _agent()
    seen = iter([(False, None), (False, None), (True, 3)])
    monkeypatch.setattr(agent, "find_device", lambda spec: next(seen))
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    assert agent.wait_for_device("USB") == 3


def test_agent_recorder_reports_a_vanished_mic_as_miclost(monkeypatch):
    agent = _agent()
    monkeypatch.setattr(agent, "mic_rate", lambda d: 44100)

    class Boom:
        def __init__(self, *a, **k):
            raise agent.sd.PortAudioError("Error opening InputStream: Invalid device")
    monkeypatch.setattr(agent.sd, "InputStream", Boom)
    rec = agent.Recorder(1)
    with pytest.raises(agent.MicLost):
        rec.start()
    assert not rec.active


def test_agent_find_device_turns_resolve_failure_into_not_found(monkeypatch):
    agent = _agent()
    monkeypatch.setattr(agent.sd, "_terminate", lambda: None)
    monkeypatch.setattr(agent.sd, "_initialize", lambda: None)

    def nothing(spec):
        raise SystemExit("No input device matches 'USB'")
    monkeypatch.setattr(agent, "resolve_device", nothing)
    assert agent.find_device("USB") == (False, None)
    monkeypatch.setattr(agent, "resolve_device", lambda spec: 7)
    assert agent.find_device("USB") == (True, 7)


# ---- always-listening mode: the Pi's mic is heard, the browser's device speaks ----
def test_always_on_hands_transcripts_to_the_browser():
    async def go():
        m = rm.AlwaysOnMic()
        assert await m.wait(-1, 1) == []                      # first call = "from now on"
        waiter = asyncio.create_task(m.wait(0, 5))
        await asyncio.sleep(0.05)
        m.add("I have a headache")
        got = await waiter
        assert [i["text"] for i in got] == ["I have a headache"] and got[0]["seq"] == 1
        assert await m.wait(1, 0.05) == []                    # nothing newer
    run(go())


def test_always_on_ignores_only_what_overlapped_the_assistants_voice():
    import time
    t = time.time()
    m = rm.AlwaysOnMic()
    assert not m.should_drop(t - 3, t - 1)                    # idle: keep
    m.set_busy(True)                                          # assistant starts speaking now
    assert m.should_drop(t - 1, t + 1)                        # spoken during it: drop
    assert not m.should_drop(t - 5, t - 3)                    # finished before it began: keep
    m.set_busy(False)
    now = time.time()
    assert m.should_drop(now - 1, now + 1)                    # overlapped
    assert not m.should_drop(now + 1.0, now + 4.0)            # the person answered after the cooldown: keep
    assert m.should_drop(now + 0.1, now + 3.0)                # started inside the echo cooldown: drop
    m._busy_start -= 60; m._busy_end -= 60
    assert not m.should_drop(now - 1, now + 1)                # long ago: keep


def test_always_on_filters_noise_and_reports_online():
    m = rm.AlwaysOnMic()
    assert not m.plausible("you", 1.0) and not m.plausible("", 2.0) and not m.plausible(".", 1.0)
    assert m.plausible("I have a fever", 1.0) and m.plausible("thank you doctor", 1.0)
    assert all(m.plausible(w, 0.4) for w in ("Yes.", "No.", "Okay.", "3", "Thank you."))      # one-word answers must get through
    assert not m.online()
    m.beat("USB PnP")
    assert m.online() and m.status()["device"] == "USB PnP"


def test_always_on_endpoints(monkeypatch):
    from fastapi.testclient import TestClient
    from app import stt
    from app.config import get_settings
    from app.main import app
    s = get_settings()
    monkeypatch.setattr(s, "auth_disabled", True)
    monkeypatch.setattr(rm, "always_on", rm.AlwaysOnMic())
    import app.main as main
    monkeypatch.setattr(main, "always_on", rm.always_on)
    monkeypatch.setattr(stt, "transcribe", lambda b, suffix=".wav": {"text": "my throat hurts", "language": "en"})
    c = TestClient(app)
    assert c.get("/api/remote/heard?after=-1").json()["items"] == []
    r = c.post("/api/remote/utterance", files={"audio": ("a.wav", b"RIFF....", "audio/wav")}, data={"duration": "2.0"}).json()
    assert r == {"accepted": True, "text": "my throat hurts"}
    got = c.get("/api/remote/heard?after=0&wait=1").json()
    assert got["items"][0]["text"] == "my throat hurts" and got["online"] is True
    c.post("/api/remote/busy", json={"busy": True})
    r = c.post("/api/remote/utterance", files={"audio": ("a.wav", b"RIFF....", "audio/wav")}, data={"duration": "2.0"}).json()
    assert r["accepted"] is False and "speaking" in r["reason"]
