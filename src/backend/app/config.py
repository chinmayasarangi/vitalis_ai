from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]          # <repo>/src/backend
PROJECT_DIR = BACKEND_DIR.parents[1]                       # <repo>: holds config/, data/, models/ next to src/


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HVA_", env_file=PROJECT_DIR / "config" / ".env", extra="ignore")

    # LLM
    ollama_url: str = "http://127.0.0.1:11434"   # not 'localhost': avoids a slow IPv6 attempt on Windows
    llm_model: str = "qwen2.5:3b-instruct"
    llm_timeout_s: float = 60.0
    llm_keep_alive: str = "30m"
    llm_num_ctx: int = 4096

    # Patient consult: a *medical* small model served by Ollama (never Qwen). Endpoints are tried in order, so the
    # Raspberry Pi is preferred and the laptop's own Ollama is the fallback while the Pi is unreachable.
    med_model: str = "hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M"      # Google MedGemma-4B-it (Gemma 3 architecture)
    med_ollama_urls: list[str] = ["http://hackteam:11434", "http://127.0.0.1:11434"]
    med_timeout_s: float = 300.0          # a 4B model on a Pi 4: ~8 tokens/s reading, ~1.4 tokens/s writing
    med_num_ctx: int = 2048
    med_max_tokens: int = 130
    med_keep_alive: str = "60m"

    # Patient consult: RAG over real patient-doctor conversations (Hugging Face datasets), own vector index
    dialogue_collection: str = "patient_doctor_dialogues"
    dialogue_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"    # sentence-similarity model: patient text <-> patient text
    dialogue_min_score: float = 0.66
    dialogue_top_k: int = 4

    # Patient consult: nearby specialists (OpenStreetMap; free, no key). Coordinates are rounded before leaving.
    geo_user_agent: str = "vitalis-ai/1.0 (research prototype)"
    geo_precision_digits: int = 2         # 2 decimals ~ 1.1 km
    doctors_max_results: int = 8

    # Answer routing
    llm_confidence_threshold: float = 0.85
    rag_min_score: float = 0.50
    rag_top_k: int = 4
    # Authoritative-source precedence: when the curated KB has a strong match, answer from it instead of trusting a
    # small model's memory (more accurate, and skips a wasted LLM call). Set HVA_STRICT_LLM_FIRST=true to always
    # let Tier 1 answer first when it is confident.
    strict_llm_first: bool = False
    kb_strong_score: float = 0.60

    # Embeddings / vector DB
    embed_model: str = "BAAI/bge-small-en-v1.5"
    data_dir: Path = PROJECT_DIR / "data"
    chroma_collection: str = "clinical_kb"

    # Speech
    whisper_model: str = "base.en"
    # Two-pass decoding: a small fast model answers first; only when it is unsure is the (slower, more accurate) main model used.
    # Empty = always use whisper_model. On a Pi 4: base.en ~2.5 s vs small.en ~7 s for a 3 s sentence.
    whisper_fast_model: str = ""
    whisper_fast_min_logprob: float = -0.5
    whisper_compute_type: str = "int8"
    piper_voice: Path = PROJECT_DIR / "models/piper/en_US-amy-medium.onnx"

    # Online fallback (free, no key): MedlinePlus, openFDA, Wikipedia
    fallback_timeout_s: float = 4.0
    fallback_enabled: bool = True
    # Patient sign-in with Google (put the values in backend/.env, never in code). Both AUTH_GOOGLE_* and HVA_GOOGLE_* work.
    google_client_id: str = Field("", validation_alias=AliasChoices("AUTH_GOOGLE_ID", "HVA_GOOGLE_CLIENT_ID"))
    google_client_secret: str = Field("", validation_alias=AliasChoices("AUTH_GOOGLE_SECRET", "HVA_GOOGLE_CLIENT_SECRET"))
    public_url: str = Field("", validation_alias=AliasChoices("HVA_PUBLIC_URL"))      # e.g. http://localhost:8000 (the OAuth redirect base)
    # Optional: the exact redirect URI registered in Google Cloud Console when it is not <HVA_PUBLIC_URL>/api/auth/google/callback
    # (e.g. http://localhost:3000/api/auth/callback/google). A small relay on that port then bounces the browser back to this server.
    google_redirect_uri: str = Field("", validation_alias=AliasChoices("HVA_GOOGLE_REDIRECT_URI"))
    auth_disabled: bool = False        # HVA_AUTH_DISABLED=true switches sign-in off (used by the automated test runs)
    # LAN deployment (Raspberry Pi): Google only redirects to localhost or a public domain, so devices that open the Pi by
    # its LAN address sign in with a name + email instead. Each email keeps its own private history. No password: LAN/demo use.
    local_auth: bool = False           # HVA_LOCAL_AUTH=true
    # Google refuses names like hackteam.local as a return address. So the Google step runs on the public-looking HVA_PUBLIC_URL
    # (e.g. https://vitalis.duckdns.org:8443) and the signed-in session is then handed back to one of these hosts.
    handoff_hosts: list[str] = []      # HVA_HANDOFF_HOSTS=["hackteam.local"]
    session_secret: str = Field("", validation_alias=AliasChoices("HVA_SESSION_SECRET"))

    # Security
    api_key: str = ""
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def db_path(self) -> Path:
        return self.data_dir / "patients.sqlite"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def dialogue_dir(self) -> Path:       # separate store: the 370k-row index is built offline and never touches clinical_kb
        return self.data_dir / "chroma_dialogues"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
