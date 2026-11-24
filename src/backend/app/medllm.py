"""Client for the *medical* small language model used by the patient consult (MedGemma-4B on Ollama).

Several Ollama endpoints can be configured (HVA_MED_OLLAMA_URLS); they are tried in order, so the Raspberry Pi hosts the
model and the laptop's own Ollama takes over only while the Pi is unreachable. Qwen is deliberately not used here.
"""
import time

import httpx

from .config import get_settings
from .llm import LLMUnavailable, parse_json

_clients: dict[str, httpx.AsyncClient] = {}
_checked: dict[str, tuple[float, bool]] = {}
last_endpoint: str = ""
last_ms: int = 0
last_notes: list[str] = []          # why preferred endpoints were skipped for the last successful call


def _client(url: str) -> httpx.AsyncClient:
    if url not in _clients:
        _clients[url] = httpx.AsyncClient(base_url=url, timeout=get_settings().med_timeout_s)
    return _clients[url]


async def _has_model(url: str) -> bool:
    """Cached probe: server up AND the medical model pulled. Failures are re-checked sooner so a Pi that boots is noticed."""
    now = time.monotonic()
    t, ok = _checked.get(url, (0.0, False))
    if now - t < (30 if ok else 6):
        return ok
    want = get_settings().med_model.lower()
    try:
        r = await _client(url).get("/api/tags", timeout=2.0)
        ok = any(m["name"].lower() == want for m in r.json().get("models", []))
    except Exception:
        ok = False
    _checked[url] = (now, ok)
    return ok


async def endpoint() -> str | None:
    for url in get_settings().med_ollama_urls:
        if await _has_model(url):
            return url
    return None


async def is_available() -> bool:
    return await endpoint() is not None


async def status() -> dict:
    s = get_settings()
    ep = await endpoint()
    return {"model": s.med_model, "available": ep is not None, "endpoint": ep or "",
            "endpoints": [{"url": u, "ready": await _has_model(u)} for u in s.med_ollama_urls],
            "last_ms": last_ms}


async def chat(messages: list[dict], *, json_mode: bool = False, max_tokens: int | None = None, temperature: float = 0.2) -> str:
    global last_endpoint, last_ms, last_notes
    s = get_settings()
    payload = {"model": s.med_model, "messages": messages, "stream": False, "keep_alive": s.med_keep_alive,
               "options": {"temperature": temperature, "num_predict": max_tokens or s.med_max_tokens,
                           "num_ctx": s.med_num_ctx, "top_p": 0.9}}
    if json_mode:
        payload["format"] = "json"
    last_err: Exception | None = None
    notes: list[str] = []
    for url in s.med_ollama_urls:
        host = url.split("//")[-1].split(":")[0]
        if not await _has_model(url):
            notes.append(f"{host} is not reachable or does not have the medical model")
            continue
        t0 = time.perf_counter()
        try:
            r = await _client(url).post("/api/chat", json=payload)
            r.raise_for_status()
            last_endpoint, last_ms, last_notes = url, int((time.perf_counter() - t0) * 1000), notes
            return r.json()["message"]["content"]
        except (httpx.HTTPError, KeyError) as e:
            _checked[url] = (time.monotonic(), False)          # fail over to the next endpoint
            last_err = e
            why = "did not answer within " + f"{s.med_timeout_s:.0f}s" if isinstance(e, httpx.TimeoutException) else type(e).__name__
            notes.append(f"{host} {why}")
    raise LLMUnavailable(f"medical model unavailable: {last_err or 'no endpoint has ' + s.med_model}")


async def chat_json(messages: list[dict], *, max_tokens: int | None = None, retries: int = 0) -> dict | None:
    for _ in range(retries + 1):
        out = parse_json(await chat(messages, json_mode=True, max_tokens=max_tokens))
        if out is not None:
            return out
    return None
