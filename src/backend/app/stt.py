"""Speech-to-text: faster-whisper (CTranslate2, int8 on CPU). Audio from the browser (webm/opus), the Pi (wav) or any file."""
import os
import tempfile
from threading import Lock

from .config import get_settings

_models: dict = {}
_lock = Lock()

# Biasing the decoder with clinical vocabulary measurably reduces drug-name errors.
MEDICAL_PROMPT = ("Doctor-patient consultation. Terms: hypertension, diabetes mellitus, HbA1c, metformin, lisinopril, "
                  "amlodipine, atorvastatin, paracetamol, ibuprofen, amoxicillin, asthma, COPD, ECG, SpO2, mg, mcg.")


def _get_model(name: str | None = None):
    with _lock:
        s = get_settings()
        name = name or s.whisper_model
        if name not in _models:
            from faster_whisper import WhisperModel
            _models[name] = WhisperModel(name, device="cpu", compute_type=s.whisper_compute_type, cpu_threads=os.cpu_count() or 4)
        return _models[name]


def preload() -> None:
    s = get_settings()
    _get_model()
    if s.whisper_fast_model and s.whisper_fast_model != s.whisper_model:
        _get_model(s.whisper_fast_model)


# Whisper invents text on noise: confident-sounding stock phrases, or the same phrase over and over. Drop those.
_STOCK = {"thank you very much", "thanks for watching", "thank you for watching"}      # "okay", "so", "thank you" are real answers


def looks_like_a_loop(text: str) -> bool:
    """The same 1-6 word phrase repeated three or more times in a row ("I have to say that I have to say that ...")."""
    w = text.lower().split()
    for n in range(1, 7):
        for i in range(len(w) - 3 * n + 1):
            if w[i:i + n] == w[i + n:i + 2 * n] == w[i + 2 * n:i + 3 * n]:
                return True
    return False


def clean_transcript(segments: list[tuple[str, float, float]]) -> str:
    """segments = (text, avg_logprob, no_speech_prob). Keeps only what the model was reasonably sure was speech."""
    kept = [t.strip() for t, logprob, no_speech in segments if logprob > -1.3 and not (no_speech > 0.6 and logprob < -0.8)]
    text = " ".join(k for k in kept if k).strip()
    bare = "".join(ch for ch in text.lower() if ch.isalpha() or ch == " ").strip()
    return "" if looks_like_a_loop(text) or bare in _STOCK else text


def _decode(model, path: str):
    segments, info = model.transcribe(
        path, beam_size=1, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500, "min_speech_duration_ms": 100, "speech_pad_ms": 300},   # keep one-word answers
        initial_prompt=MEDICAL_PROMPT, condition_on_previous_text=False, temperature=0.0)
    segs = [(seg.text, seg.avg_logprob, seg.no_speech_prob) for seg in segments]
    return segs, info


def transcribe(audio: bytes, suffix: str = ".webm") -> dict:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio)
        path = f.name
    try:
        s = get_settings()
        fast = s.whisper_fast_model and s.whisper_fast_model != s.whisper_model
        segs, info, used = None, None, s.whisper_model
        if fast:
            segs, info = _decode(_get_model(s.whisper_fast_model), path)
            used = s.whisper_fast_model
            sure = bool(segs) and all(lp >= s.whisper_fast_min_logprob for _, lp, _ in segs) and not looks_like_a_loop(" ".join(t for t, _, _ in segs))
            if not sure:                                   # unsure (noise, accent, loop): ask the accurate model
                segs, info = None, None
        if segs is None:
            segs, info = _decode(_get_model(), path)
            used = s.whisper_model
        return {"text": clean_transcript(segs), "language": info.language, "duration_s": round(info.duration, 2), "model": used}
    finally:
        os.unlink(path)


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False
