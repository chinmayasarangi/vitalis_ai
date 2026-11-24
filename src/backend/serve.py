"""Production launcher for the Raspberry Pi: one process serving the API + built UI over HTTPS, plus a tiny HTTP port that
redirects to it. HTTPS matters: browsers only allow the microphone (always-listening mode) on https:// or localhost.

    python serve.py                       # https on :8443 when config/tls/{cert,key}.pem exist, else plain http on :8000
Environment: HVA_HTTPS_PORT (8443), HVA_HTTP_PORT (8000), HVA_TLS_DIR (<repo>/config/tls).
"""
import asyncio
import os
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from starlette.applications import Starlette
from starlette.responses import RedirectResponse
from starlette.routing import Route

from app.config import PROJECT_DIR

HTTPS_PORT = int(os.getenv("HVA_HTTPS_PORT", "8443"))
HTTP_PORT = int(os.getenv("HVA_HTTP_PORT", "8000"))
TLS_DIR = Path(os.getenv("HVA_TLS_DIR", PROJECT_DIR / "config" / "tls"))


def _redirect_app() -> Starlette:
    async def bounce(request):
        host = urlsplit("//" + request.headers.get("host", "localhost")).hostname or "localhost"
        host = f"[{host}]" if ":" in host else host
        q = request.url.query
        return RedirectResponse(f"https://{host}:{HTTPS_PORT}{request.url.path}" + (f"?{q}" if q else ""))
    return Starlette(routes=[Route("/{path:path}", bounce)])


def _quiet(server: uvicorn.Server) -> uvicorn.Server:
    server.install_signal_handlers = lambda: None      # only the main server handles Ctrl+C / SIGTERM
    return server


async def main() -> None:
    cert, key = TLS_DIR / "cert.pem", TLS_DIR / "key.pem"
    if cert.exists() and key.exists():
        main_server = uvicorn.Server(uvicorn.Config("app.main:app", host="0.0.0.0", port=HTTPS_PORT,
                                                    ssl_certfile=str(cert), ssl_keyfile=str(key), proxy_headers=True))
        redirect = _quiet(uvicorn.Server(uvicorn.Config(_redirect_app(), host="0.0.0.0", port=HTTP_PORT, log_level="warning")))
        print(f"Vitalis AI: https://<this-device>:{HTTPS_PORT}   (http://<this-device>:{HTTP_PORT} redirects there)", flush=True)
        task = asyncio.create_task(redirect.serve())
        try:
            await main_server.serve()
        finally:
            redirect.should_exit = True
            await task
    else:
        print("No TLS certificate in", TLS_DIR, "- serving plain http (the microphone only works on localhost).", flush=True)
        await uvicorn.Server(uvicorn.Config("app.main:app", host="0.0.0.0", port=HTTP_PORT, proxy_headers=True)).serve()


if __name__ == "__main__":
    asyncio.run(main())
