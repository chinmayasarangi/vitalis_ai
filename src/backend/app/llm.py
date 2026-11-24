"""Thin async client for a local Ollama server (free / open-source models)."""
import json
import re
import time

import httpx

from .config import get_settings

_client: httpx.AsyncClient | None = None


class LLMUnavailable(RuntimeError):
    pass


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(base_url=get_settings().ollama_url, timeout=get_settings().llm_timeout_s)
    return _client


_avail_cache: tuple[float, bool] = (0.0, False)


async def is_available() -> bool:
    """Cached for a few seconds so an offline LLM does not add a connect timeout to every request."""
    global _avail_cache
    now = time.monotonic()
    if now - _avail_cache[0] < (30 if _avail_cache[1] else 5):
        return _avail_cache[1]
    s = get_settings()
    try:
        r = await _http().get("/api/tags", timeout=1.0)
        names = [m["name"] for m in r.json().get("models", [])]
        base = s.llm_model.split(":")[0]
        ok = any(n == s.llm_model or n.split(":")[0] == base for n in names)
    except Exception:
        ok = False
    _avail_cache = (now, ok)
    return ok


async def chat(messages: list[dict], *, json_mode: bool = False, max_tokens: int = 350, temperature: float = 0.1) -> str:
    s = get_settings()
    payload = {
        "model": s.llm_model,
        "messages": messages,
        "stream": False,
        "keep_alive": s.llm_keep_alive,
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": s.llm_num_ctx, "top_p": 0.9},
    }
    if json_mode:
        payload["format"] = "json"
    try:
        r = await _http().post("/api/chat", json=payload)
        r.raise_for_status()
        return r.json()["message"]["content"]
    except (httpx.HTTPError, KeyError) as e:
        raise LLMUnavailable(str(e)) from e


def flatten_value(v) -> str:
    """Models sometimes return a list or a dict where a string was asked for; render those as readable text."""
    if isinstance(v, dict):
        return "; ".join(f"{k}: {flatten_value(x)}" for k, x in v.items() if x not in (None, "", [], {}))
    if isinstance(v, (list, tuple)):
        return ", ".join(s for s in (flatten_value(x) for x in v) if s)
    return "" if v is None else str(v)


def parse_json(text: str) -> dict | None:
    """Parse model JSON output, tolerating code fences and trailing prose."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


async def chat_json(messages: list[dict], *, max_tokens: int = 450, retries: int = 1) -> dict | None:
    for _ in range(retries + 1):
        out = parse_json(await chat(messages, json_mode=True, max_tokens=max_tokens))
        if out is not None:
            return out
    return None
