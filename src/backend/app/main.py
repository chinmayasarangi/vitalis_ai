import asyncio
import base64
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from . import auth, clinical, history, consult, db, dialogues, doctors, llm, medllm, patients, rag, safety, stt, tts, triage, vectorstore
from .remote_mic import RemoteMicOffline, always_on, remote_mic
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_DIR, get_settings

log = logging.getLogger("hva")


async def require_key(x_api_key: str = Header(default="")) -> None:
    key = get_settings().api_key
    if key and x_api_key != key:
        raise HTTPException(401, "Invalid or missing X-API-Key")


def _warmup() -> None:
    """Load models once at startup so the first real request is not slow."""
    try:
        from .embeddings import embed_query
        embed_query("warmup")
        vectorstore.count()
        if stt.available():
            stt.preload()
        tts.engine_name()
    except Exception as e:  # warmup must never block startup
        log.warning("warmup incomplete: %s", e)


async def _warm_med_model() -> None:
    try:
        if await medllm.is_available():
            await medllm.chat([{"role": "user", "content": "ok"}], max_tokens=1)
    except Exception as e:                      # a missing/slow Pi must never block startup
        log.warning("medical model warmup skipped: %s", e)


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_schema()
    asyncio.get_running_loop().run_in_executor(None, _warmup)
    if await llm.is_available():
        asyncio.create_task(llm.chat([{"role": "user", "content": "ok"}], max_tokens=1))   # pre-load model weights
    asyncio.create_task(auth.run_relay())     # listens on the redirect port Google has registered
    asyncio.create_task(_warm_med_model())     # load MedGemma into the Pi's RAM now (a cold start costs ~1 min)
    yield


app = FastAPI(title="Vitalis AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_methods=["*"], allow_headers=["*"])
api = APIRouter(prefix="/api", dependencies=[Depends(require_key)])


# ---------- schemas ----------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    patient_id: str | None = None
    history: list[dict] = []
    speak: bool = True


class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


# ---------- helpers ----------
async def _speak(text: str) -> dict:
    wav, engine = await asyncio.to_thread(tts.synthesize, text)
    return {"audio_b64": base64.b64encode(wav).decode() if wav else None, "tts_engine": engine}


async def _chat(req: ChatRequest) -> dict:
    ans = await rag.answer(req.message, req.patient_id, req.history)
    out = asdict(ans)
    db.audit("api", "chat", {"tier": ans.tier, "q": safety.mask_pii(req.message), "patient": bool(req.patient_id)})
    if req.speak:
        out.update(await _speak(ans.answer))
    return out


# ---------- routes ----------
@api.get("/health")
async def health():
    return {
        "status": "ok",
        "llm": {"model": get_settings().llm_model, "available": await llm.is_available()},
        "vector_db": {"documents": await asyncio.to_thread(vectorstore.count)},
        "patients": await asyncio.to_thread(patients.count),
        "stt": {"model": get_settings().whisper_model, "available": stt.available()},
        "tts": {"engine": await asyncio.to_thread(tts.engine_name)},
        "fallback_enabled": get_settings().fallback_enabled,
        "pi_mic": {**remote_mic.status(), "always_on": always_on.status()},
        "med_llm": await medllm.status(),
        "dialogues": {"cases": await asyncio.to_thread(dialogues.count)},
    }


@api.post("/chat", dependencies=[Depends(auth.require_user)])
async def chat(req: ChatRequest):
    return await _chat(req)


@api.post("/stt", dependencies=[Depends(auth.require_user)])
async def speech_to_text(audio: UploadFile = File(...)):
    data = await audio.read()
    if not data:
        raise HTTPException(400, "Empty audio")
    suffix = "." + (audio.filename or "a.webm").rsplit(".", 1)[-1]
    return await asyncio.to_thread(stt.transcribe, data, suffix)


@api.post("/tts", dependencies=[Depends(auth.require_user)])
async def text_to_speech(req: TtsRequest):
    wav, _ = await asyncio.to_thread(tts.synthesize, req.text)
    if wav is None:
        raise HTTPException(503, "No server-side TTS engine available; use browser speech synthesis")
    return Response(wav, media_type="audio/wav")


@api.post("/voice/chat", dependencies=[Depends(auth.require_user)])
async def voice_chat(audio: UploadFile = File(...), patient_id: str | None = Form(None), history: str = Form("[]")):
    """Single round-trip for thin clients (Raspberry Pi): audio in -> transcript + answer text + answer audio out."""
    data = await audio.read()
    suffix = "." + (audio.filename or "a.wav").rsplit(".", 1)[-1]
    heard = await asyncio.to_thread(stt.transcribe, data, suffix)
    if not heard["text"]:
        return {"transcript": "", "answer": "I did not catch that. Please try again.", "tier": "none", "audio_b64": None}
    res = await _chat(ChatRequest(message=heard["text"], patient_id=patient_id, history=json.loads(history)))
    return {"transcript": heard["text"], **res}


# ---------- Patient consult (see consult.py) ----------
class ConsultMessage(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    speak: bool = True
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    place: str | None = Field(default=None, max_length=120)      # typed location when GPS is unavailable
    # True (default): reply at once with the rule-based assessment + nearby doctors, and fetch the model's explanation from
    # /consult/{sid}/answer. False: one slow call that also contains the answer (simple clients).
    defer_answer: bool = True


class ConsultAnswer(BaseModel):
    question: str | None = Field(default=None, max_length=2000)
    speak: bool = True


class ConsultLocation(BaseModel):
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    place: str | None = Field(default=None, max_length=120)


def _consult_session(sid: str) -> consult.Session:
    s = consult.get(sid)
    if not s:
        raise HTTPException(404, "Unknown consult session")
    return s


async def _set_location(s: consult.Session, lat, lon, place) -> None:
    """Remember where the patient is. Coordinates are rounded (~1 km) right here, so nothing finer is ever stored or sent."""
    if lat is not None and lon is not None:
        la, lo = doctors.round_coord(lat), doctors.round_coord(lon)
        same = s.location is not None and (s.location["lat"], s.location["lon"]) == (la, lo)
        s.location = {"lat": la, "lon": lo, "label": s.location["label"] if same else await doctors.reverse_geocode(la, lo)}
    elif place and place.strip():
        try:
            g = await doctors.geocode(place.strip())
        except Exception:
            g = None
        if not g:
            raise HTTPException(404, f"Could not find '{place.strip()}'. Try a city, area or PIN/ZIP code.")
        s.location = {"lat": doctors.round_coord(g["lat"]), "lon": doctors.round_coord(g["lon"]), "label": g["label"]}


async def _doctors_for(s: consult.Session) -> dict | None:
    if not s.assessment:
        return None
    if not s.location:
        return {"needs_location": True, "results": [], "specialty": s.assessment.specialty}
    _, tokens = triage.pick_specialty(s.facts.symptom_text or s.facts.text, s.facts.age)
    emergency = s.assessment.level == "emergency"
    found = await doctors.nearby(s.location["lat"], s.location["lon"], tokens, emergency=emergency)
    return {**found, "needs_location": False, "location": s.location,
            "specialty": "Emergency department" if emergency else s.assessment.specialty}


@api.post("/consult/start", dependencies=[Depends(auth.require_user)])
async def consult_start(speak: bool = True):
    s, q = consult.start()
    return {"session_id": s.id, "stage": "interview", "message": q, "question": q, "progress": 0.0,
            **(await _speak(q) if speak else {})}


@api.post("/consult/{sid}/message", dependencies=[Depends(auth.require_user)])
async def consult_message(sid: str, req: ConsultMessage):
    s = _consult_session(sid)
    if req.lat is not None or req.place:
        await _set_location(s, req.lat, req.lon, req.place)
    out = await consult.handle(s, req.text, with_answer=not req.defer_answer)
    ans = out.get("answer") or {}
    db.audit("api", "consult", {"stage": out["stage"], "level": (out.get("assessment") or {}).get("level"),
                                "source": ans.get("source"), "q": safety.mask_pii(req.text)[:200]})
    # Nearby doctors are NOT looked up here: the public map service can take many seconds, and urgency must not wait for it.
    # The client fetches them in parallel from GET /consult/{sid}/doctors.
    out["doctors_pending"] = bool(out["stage"] == "advice" and out.get("assessment") and s.location)
    out["location"] = s.location
    if req.speak and out["message"]:
        out.update(await _speak(safety.strip_for_speech(out["message"])))
    out["session_id"] = s.id
    return out


@api.post("/consult/{sid}/answer", dependencies=[Depends(auth.require_user)])
async def consult_answer(sid: str, req: ConsultAnswer):
    """The slow half of a consult turn: the medical model's explanation from the three knowledge sources."""
    s = _consult_session(sid)
    try:
        out = await consult.respond(s, req.question or "")
    except ValueError:
        raise HTTPException(409, "Finish the interview first")
    db.audit("api", "consult_answer", {"source": out["answer"]["source"], "flags": out["answer"]["flags"]})
    if req.speak:
        out.update(await _speak(safety.strip_for_speech(out["message"])))
    return out


@api.post("/consult/{sid}/location", dependencies=[Depends(auth.require_user)])
async def consult_location(sid: str, req: ConsultLocation):
    s = _consult_session(sid)
    if req.lat is None and not req.place:
        raise HTTPException(422, "Send lat/lon or a place name")
    await _set_location(s, req.lat, req.lon, req.place)
    return {"location": s.location, "doctors": await _doctors_for(s)}


@api.get("/geocode", dependencies=[Depends(auth.require_user)])
async def geocode_place(q: str):
    """Typed place -> coordinates (rounded), so a location can be chosen before a consultation starts."""
    try:
        g = await doctors.geocode(q.strip())
    except Exception:
        g = None
    if not g:
        raise HTTPException(404, f"Could not find '{q.strip()}'. Try a city, area or PIN/ZIP code.")
    return {"lat": doctors.round_coord(g["lat"]), "lon": doctors.round_coord(g["lon"]), "label": g["label"]}


@api.get("/consult/{sid}/doctors", dependencies=[Depends(auth.require_user)])
async def consult_doctors(sid: str):
    return await _doctors_for(_consult_session(sid))


# ---------- Raspberry Pi mic relay (see remote_mic.py) ----------
class RemoteStop(BaseModel):
    id: str


@api.get("/remote/status")
async def remote_status():
    return remote_mic.status()


@api.post("/remote/start")
async def remote_start():
    try:
        return {"id": remote_mic.start()}
    except RemoteMicOffline as e:
        raise HTTPException(503, str(e))


@api.post("/remote/stop")
async def remote_stop(req: RemoteStop):
    try:
        wav = await remote_mic.stop(req.id)
    except KeyError:
        raise HTTPException(404, "Unknown or expired recording")
    except (asyncio.TimeoutError, asyncio.CancelledError):
        raise HTTPException(504, "No audio received from the Raspberry Pi - is pi_mic_agent.py still running?")
    if not wav:
        return {"text": "", "language": "en"}
    return await asyncio.to_thread(stt.transcribe, wav, ".wav")


@api.get("/remote/poll")
async def remote_poll(device: str = ""):
    """Long-poll used by the Pi agent; returns {"command": "start"|"stop"|"idle", "id": ...}."""
    return await remote_mic.poll(device)


@api.post("/remote/audio/{rid}")
async def remote_audio(rid: str, audio: UploadFile = File(...)):
    return {"accepted": remote_mic.upload(rid, await audio.read())}


# ---------- Always-listening Pi mic (see remote_mic.AlwaysOnMic) ----------
class BusyReport(BaseModel):
    busy: bool


@api.post("/remote/beat")
async def remote_beat(device: str = ""):
    """Heartbeat from the Pi agent running in always-listening mode."""
    always_on.beat(device)
    return {"ok": True}


@api.post("/remote/utterance")
async def remote_utterance(audio: UploadFile = File(...), duration: float = Form(0.0), started: float = Form(0.0), ended: float = Form(0.0)):
    """One finished utterance heard by the Pi's mic. Transcribed here, then handed to the signed-in browser."""
    always_on.beat()
    wav = await audio.read()
    if not wav:
        return {"accepted": False, "reason": "empty"}
    ended = ended or time.time()                           # older agents send no timestamps
    started = started or ended - duration
    if always_on.should_drop(started, ended):
        always_on.add("", note="Ignored: the assistant was speaking")
        return {"accepted": False, "reason": "assistant was speaking"}
    always_on.changed_pending(1)
    try:
        text = (await asyncio.to_thread(stt.transcribe, wav, ".wav"))["text"].strip()
    finally:
        always_on.changed_pending(-1)
    if not always_on.plausible(text, duration):
        always_on.add("", note="Could not make out what you said - please repeat it a little closer to the microphone")
        return {"accepted": False, "reason": "no speech"}
    always_on.add(text)
    return {"accepted": True, "text": text}


@api.post("/remote/busy", dependencies=[Depends(auth.require_user)])
async def remote_busy(rep: BusyReport):
    """The browser says whether it is speaking / thinking / muted: the Pi mic must be ignored meanwhile."""
    always_on.set_busy(rep.busy)
    return {"ok": True}


@api.get("/remote/heard", dependencies=[Depends(auth.require_user)])
async def remote_heard(after: int = 0, wait: float = 20.0, tr: int = 0):
    """Long-poll for what the Pi's mic heard. `after=-1` just returns the current position."""
    items = await always_on.wait(after, max(0.0, min(wait, 25.0)), bool(tr))
    return {"items": items, "seq": always_on.seq, **always_on.status()}


@api.get("/patients/search")
async def patient_search(q: str):
    return await asyncio.to_thread(patients.search, q)


@api.get("/patients/{patient_id}")
async def patient_get(patient_id: str):
    p = await asyncio.to_thread(patients.get, patient_id)
    if not p:
        raise HTTPException(404, "Patient not found")
    db.audit("api", "patient_view", {"patient": patient_id})
    return p


@api.get("/patients/{patient_id}/summary")
async def patient_summary(patient_id: str):
    """Chart snapshot for the Clinical Assistant: vitals with status, parsed medicines, and alerts (prescribing problems + care gaps)."""
    p = await asyncio.to_thread(patients.get, patient_id)
    if not p:
        raise HTTPException(404, "Patient not found")
    db.audit("api", "patient_summary", {"patient": patient_id})
    return clinical.summarize(p)


@api.get("/clinical/medcheck")
async def clinical_medcheck(patient_id: str, drug: str):
    """Is it safe to add `drug` for this patient? (allergies, interactions with current medicines, conditions, age)"""
    p = await asyncio.to_thread(patients.get, patient_id)
    if not p:
        raise HTTPException(404, "Patient not found")
    found = clinical.find_drugs(drug)
    if not found:
        return {"known": False, "message": f"'{drug}' is not in the curated drug list. Ask a pharmacist, or check a full interaction reference."}
    res = clinical.medication_check(p, found[0])
    db.audit("api", "medcheck", {"patient": patient_id, "drug": found[0], "verdict": res["verdict"]})
    return {"known": True, **res, "text": clinical.render_medcheck(p, res)}


@api.get("/clinical/interaction")
async def clinical_interaction(a: str, b: str):
    fa, fb = clinical.find_drugs(a), clinical.find_drugs(b)
    if not fa or not fb:
        return {"known": False, "message": "One of the drugs is not in the curated list. Check a full interaction reference."}
    res = clinical.pair_check(fa[0], fb[0])
    return {"known": True, **res, "text": clinical.render_pair(res)}


app.include_router(auth.router)
app.include_router(history.router, dependencies=[Depends(require_key)])
app.include_router(api)

_DIST = PROJECT_DIR / "src" / "frontend" / "dist"
if (_DIST / "index.html").exists():
    # Single-port deployment: `npm run build` once, then http://localhost:8000 serves the UI and the API together.
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="ui")
else:
    @app.get("/", include_in_schema=False)
    async def root():
        return {"service": "Vitalis AI API", "ui": "http://localhost:5173 (run `npm run dev` in frontend/)",
                "api_docs": "/docs", "health": "/api/health"}
