# Vitalis AI: Patient Consult + Clinical Assistant

Voice and text AI for clinics. Everything runs **locally with free / open-source components**, with no paid APIs.

| Capability | What it does |
|---|---|
| **Clinical Assistant** | For clinicians: ask clinical questions by voice or text (doses, guidelines, red flags) and, with a patient selected, get a **chart snapshot with alerts**, a **medication safety check** (allergies, interactions with current medicines, conditions, age) and **care-gap** flags. Answers carry sources and a confidence tag. |
| **Patient Consult** | A patient describes a problem by voice or text → a short interview → rule-based **severity** (self-care / see a doctor / urgent / emergency) → answer from one of **three knowledge sources** with links → the **specialist** to see and **nearby clinics/hospitals**. |
| **Answer pipeline** | Tier 0 exact EHR lookup → Tier 1 LLM → Tier 2 RAG (vector DB) → Tier 3 free online sources → safe abstention, with deterministic guards against invented facts and numbers. |

```
React UI (laptop mic)  ─┐                        ┌─ Tier 0  SQLite: 200k synthetic patients (exact facts)
Raspberry Pi + ext mic ─┼─► FastAPI ─► STT ─►    ├─ Tier 1  Ollama LLM (qwen2.5-3b-instruct) with self-rated confidence
  (pi_client.py)        ┘   faster-whisper       ├─ Tier 2  ChromaDB + bge-small (RAG) + entity gates
                                  └────► TTS ◄───┴─ Tier 3  MedlinePlus · openFDA, anonymised
                                        Piper
```

Design note: the curated KB takes precedence over the small model's memory when it has a strong match, and doses are
quoted verbatim. Both are deliberate departures from a literal "LLM first" flow, made after testing showed the 3B model
confidently stating wrong facts. `HVA_STRICT_LLM_FIRST=true` restores the literal order.

## Repository structure

```
README.md             this file
docs/                 architecture.png, ARCHITECTURE.md (design decisions), demo-flow.md, test-evidence/
src/
  backend/            FastAPI app (app/), build and evaluation scripts (scripts/), requirements.txt
  frontend/           React + Vite UI (Patient Consult · Clinical Assistant · Google sign-in · history)
  raspberry-pi/       edge client: external USB mic agent for the Pi
tests/                pytest unit tests (run from the repo root)
config/               .env.example (copy to .env), mic_config.json (microphone profiles)
deployment/           run.ps1, run_and_test.ps1, hva-client.service (systemd unit for the Pi), README.md
sample-data/          small synthetic samples: patients, doctor-patient cases, a consultation transcript
LICENSES.md           licences of the models, datasets, services and libraries used
SECURITY.md           security model, data handling, how to report a vulnerability
```

Generated at run time and git-ignored: `data/` (SQLite and vector indexes), `models/` (voice), `logs/`, `.venv/`, `config/.env`.

## Quick start (Windows / PowerShell)

Prerequisites: Python 3.11+, Node 18+, [Ollama](https://ollama.com).

```powershell
# 1. backend
cd healthcare-voice-ai
python -m venv .venv
.\.venv\Scripts\pip install -r src\backend\requirements.txt
.\.venv\Scripts\python src\backend\scripts\generate_patients.py   # 200,000 synthetic patients (~5 s) -> data/
.\.venv\Scripts\python src\backend\scripts\build_index.py         # clinical knowledge -> vector DB (~15 s, downloads a 130 MB embedding model once)
copy config\.env.example config\.env                                 # then edit it (Google sign-in, model endpoints)

# 2. LLM (once)
ollama pull qwen2.5:3b-instruct

# 3. run
cd src\backend; ..\..\.venv\Scripts\python -m uvicorn app.main:app --port 8000
# new terminal
cd src\frontend; npm install; npm run dev                              # -> http://localhost:5173 (or build once and open :8000)
```

Or run `.\deployment\run.ps1` from the repository root to start everything. The backend serves the built UI at http://localhost:8000.

### Sign-in (patients)

Patients sign in with Google (OAuth 2.0, server-side). Put `AUTH_GOOGLE_ID` and `AUTH_GOOGLE_SECRET` in `config/.env` and register
`http://localhost:8000/api/auth/google/callback` as an authorized redirect URI in Google Cloud Console. Leave them empty to run in demo
mode without sign-in. Every consultation and every Clinical Assistant chat is saved to the signed-in account's history and is
private to it. See [SECURITY.md](SECURITY.md).

Allow microphone access in the browser. On the **Clinical Assistant** tab click 🎤, speak, click again to stop.

### Measured results (dev laptop, CPU only, Qwen2.5-3B)

| What | Result |
|---|---|
| Unit tests | 404 passing (1 old, unrelated CRP-wording test fails) |
| Regression suite (132 cases: KB, drugs, 200k-patient lookups, paraphrases, fictional entities) | 130 / 132 = **98.5 %** |
| **Held-out set, first run before fixes** (22 unseen cases) | 19 / 22 = **86.4 %** (90.9 % after fixes, no longer independent) |
| Latency, no LLM needed (emergency, EHR lookup, quoted dose) | < 1 s including speech |
| Latency, LLM-backed answers | ≈ 4–8 s from the KB, ≈ 7–13 s via the online tier (CPU only) |

The ≥ 85 % target is met on this evidence, but the held-out sample is small (n = 22, ±15 pts). Treat it as a regression
floor, not clinical validation; see `docs/ARCHITECTURE.md` §7 for how to read the numbers and how to get a defensible
figure. Wrong-but-confident answers found during testing were fixed with deterministic guards (list in §3).

### Checks

```powershell
# from the repository root
.\.venv\Scripts\python -m pytest -q                                   # unit tests (pytest.ini points at tests/ and src/backend)
cd src\backend
..\..\.venv\Scripts\python scripts\smoke_test.py                    # end-to-end API test (backend running)
..\..\.venv\Scripts\python scripts\voice_roundtrip.py               # Piper speaks → Whisper hears → pipeline answers → Piper replies
..\..\.venv\Scripts\python scripts\evaluate.py --show-failures      # accuracy / abstention / latency report
..\..\.venv\Scripts\python scripts\evaluate.py --heldout            # the unseen generalisation set
```

## Clinical Assistant (for clinicians)

Answers clinical questions with sources and a confidence tag, using the tiers below. With a patient selected it adds **clinical decision
support** (`src/backend/app/clinical.py`), which is deterministic and curated like the dose table: a language model never decides whether a
combination is safe.

| Need | What it does |
|---|---|
| **"Can I prescribe X for this patient?"** | Checks X against the patient's **allergies** (incl. cross-reactivity, e.g. penicillin → cephalosporins, aspirin → NSAIDs), every **current medicine** (interactions, duplicates, dual RAAS blockade...), **conditions** (NSAID in CKD/HF, beta-blocker in asthma, metformin in CKD, steroid in diabetes...) and **age/sex** (65+, child-bearing age). Verdict: not recommended / use with caution / no problems found, with the reason and what to do. |
| **"Does warfarin interact with ibuprofen?"** | A curated interaction table (~65 rules, severity + effect + action); no patient needed. |
| **Chart snapshot + alerts** | Vitals with status, parsed medicines and allergies, and alerts sorted by severity: prescribing problems already in the chart (e.g. on ibuprofen despite an ibuprofen allergy) and **care gaps** from guideline thresholds (ACC/AHA blood pressure, ADA HbA1c, LDL, AF without anticoagulation, overdue review...). |
| **"Is her BP / HbA1c / LDL at target?"** | The value, its category and the goal. |
| Everything else | Tier 0 exact record lookup → Tier 1 model → Tier 2 knowledge base → Tier 3 online sources → safe abstention. |

The curated rules cover common drugs only, so "no problem found" means "none in these checks", never "safe". Verify against your formulary,
eGFR and local guidance.

## Patient Consult (symptoms → severity → sourced answer → nearby specialist)

```
patient ─► digital-doctor interview (rules, no model, instant): at every turn it picks the ONE most useful next question
             from what is known so far, never repeats a question and never asks what you already told it
        ─► severity (rules, never a model's opinion): self_care | see_doctor | urgent | emergency ─► specialist
        ─► what this could be (differential of ~20 common conditions, with the symptoms behind each; possibilities, not a diagnosis)
        ─► over-the-counter medicines, scaled to severity and screened against age / conditions / allergies / regular medicines
        ─► answer, chosen by complexity and escalating when a source has nothing reliable:
             1  minor problem            MedGemma-4B (medical SLM, runs on the Raspberry Pi's Ollama)  — own knowledge
             2  complex / not confident  RAG over ~100k real patient-doctor conversations (HF: ChatDoctor-HealthCareMagic,
                                         AI-Medical-Chatbot) + MedGemma writes the answer from the doctors' replies
             3  nothing relevant found   live web search on reputable sites (Mayo Clinic, NHS, MedlinePlus, CDC, Cleveland Clinic…),
                                         every answer lists the links it used
        ─► every answer ends with a referral to a doctor, then nearby specialists (OpenStreetMap, free): rounded location +
           speciality only; symptoms never leave the machine
```

**How the interview decides what to ask** ([clinic.py](src/backend/app/clinic.py), [interview.py](src/backend/app/interview.py))

1. *What do we know?* Everything the patient says becomes a symptom slot: **has it**, **explicitly does not have it** ("no chills"), or
   unknown. "I have a fever of 102 degree fahrenheit" fills both *fever* and *temperature*, so neither is asked.
2. *Which conditions fit so far?* A small differential (cold, flu, allergic rhinitis, sinusitis, strep throat, bronchitis, pneumonia,
   gastroenteritis, appendicitis, migraine, tension headache, UTI, kidney infection, dengue-like fever, reflux, strain, arthritis,
   skin reactions…) is re-scored after every answer.
3. *Which question is worth most?* A catalogue of ~65 questions, each with a clinical weight (red-flag screens highest), prerequisites
   (no question about the colour of phlegm without phlegm) and the conditions it helps separate. The best unanswered one is asked, then
   everything is recomputed, so two patients with the same first symptom get different questions depending on their answers
   (one-sided throbbing headache → light sensitivity, aura; band-like headache → stress, sleep).
4. *When to stop?* At most seven symptom questions, then age/conditions and the medicine-allergy check, then the assessment.
   A plain "yes" to a red flag (chest pain, stiff neck with fever, blood in stool/phlegm…) changes the urgency immediately.

Each question comes with a one-line *why I am asking*, and each answer is acknowledged ("Noted: fever of 102°F, no chills").

**Medicines.** Over-the-counter only (paracetamol, ibuprofen, cetirizine, saline drops, ORS, antacid, hydrocortisone 1%) with standard label
doses taken from a fixed table, never from a model. Each is screened against what the patient said; a medicine that is not safe for them
is shown under "not suggested for you, and why". Children get no doses; emergencies get none; urgent cases get paracetamol at most; no dosed
medicine is shown until the allergy / regular-medicine question has been answered. "Can I take ibuprofen?" is answered instantly from the
same screen. Prescription-only medicines (antibiotics, steroids, strong painkillers) are never prescribed. The bot says so, gives the sourced
facts, and every medicine answer ends with a doctor referral matched to the severity.

Safeguards: emergency phrases short-circuit to "call emergency services" (no model); the model never states drug doses
(a dose or any number the sources do not contain is replaced by the source's own words); an unconfident model escalates
instead of guessing; with no reliable source the bot says so. Qwen is not used by this feature.

Each patient turn is split so that nothing urgent waits for the slow model: **(1)** the severity level and specialist come back
instantly (rules), **(2)** nearby doctors load in parallel from the map, **(3)** the medical model's explanation arrives last
(`POST /api/consult/{id}/message` → `GET /api/consult/{id}/doctors` → `POST /api/consult/{id}/answer`).

**Setup (once)**
1. `ollama pull hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M` on the Pi (start it with `OLLAMA_HOST=0.0.0.0 ollama serve`) and, as a
   fallback, on the laptop. Point `HVA_MED_OLLAMA_URLS` at them (first = preferred; default `hackteam` then `127.0.0.1`).
2. `python src/backend/scripts/build_dialogue_index.py` (downloads two Hugging Face datasets, ≈99k cleaned cases, ≈20 min, resumable;
   never kill it mid-write: a force-killed Chroma index is unrecoverable and must be rebuilt).
3. `python src/backend/scripts/consult_probe.py` re-checks the whole flow against the real services (or `.\deployment\run_and_test.ps1 -Consult`).

**Measured on a Raspberry Pi 4 (8 GB), MedGemma-4B Q4_K_M** (Q4_0 is no faster on this CPU)

| Step | Time |
|---|---|
| Interview questions, severity level, specialist | instant (rules) |
| Nearby doctors (first lookup / cached) | ≈7-25 s / instant |
| Explanation from the model alone (minor case) | ≈50-135 s |
| Explanation grounded in doctor conversations or web pages | ≈160-250 s |
| A follow-up that escalates model → doctor conversations → web | ≈5-6 min |

The Pi reads prompts at ≈3.5 tokens/s and writes at ≈1.3 tokens/s. If speed matters more than running the model on the Pi, list the
laptop first in `HVA_MED_OLLAMA_URLS` (seconds instead of minutes) or move the Pi to a Pi 5 (≈2-3× faster). If the Pi does not answer
within `HVA_MED_TIMEOUT_S` the laptop answers instead and the answer's "how this was found" trail says so.

**Known limits.** The two datasets declare no licence: treat them as research/demo data. Doctor replies in them are crowd-sourced
advice, not guidelines. OpenStreetMap lists facilities, not availability, and rarely tags specialities outside a few countries, so
results are labelled *lists this speciality* / *hospital - usually has it* / *call to confirm*. The severity rules are a
transparent screen, not a validated clinical triage tool. MedGemma is a research model; a clinician must review its output.
The older **Clinical Assistant** tab still uses `HVA_LLM_MODEL` (Qwen by default); only the Patient Consult is Qwen-free.

## Raspberry Pi

Capture is isolated in one small client, so the move from laptop mic to the Pi's external mic is a single setting:
`HVA_MIC_DEVICE`. See [src/raspberry-pi/README.md](src/raspberry-pi/README.md).

## Your own documents

Drop `.md` / `.txt` guidelines, formulary or SOP files into `data/documents/` and re-run `src/backend/scripts/build_index.py`.
The bundled knowledge base is a small **sample** for demonstration; replace it with approved clinical content.

## Code map

```
src/backend/app/      config · db · auth · history · safety · llm · embeddings · vectorstore · grounding · fallback · rag · patients
                      stt · tts · consult · interview · clinic · triage · medicines · clinical · doctors · medllm · dialogues · websearch · main (FastAPI)
src/backend/scripts/  generate_patients · kb_seed · build_index · build_dialogue_index · evaluate · smoke_test · voice_roundtrip · consult_probe
src/frontend/src/     App · components/ (Consult, Assistant, Login, MicButton, PatientSnapshot, PatientPicker)
src/raspberry-pi/     pi_client · pi_mic_agent (USB mic on the Pi)
tests/                unit tests
```

## Important

This is a decision-support prototype built on **synthetic data**. It is not a medical device and has not been clinically
validated. A licensed clinician must review all output. See `docs/ARCHITECTURE.md` → *Limitations* before any real use.
