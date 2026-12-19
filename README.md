# AVA — AI Voice HR Assistant

**Smarter Candidate Detail Checks for the HR Interview**

**AVA** is an interactive, voice-first virtual HR assistant that verifies and updates a candidate's saved personal details (`Name`, `Email`, `Phone`, `Address`) before their HR interview begins.

---

## Key Features

- **Original Animated Avatar:** Custom SVG + CSS/JS character (`Idle`, `Listening`, `Thinking`, `Speaking`, `Completed`) with eye-tracking, lip-sync, and hands-free microphone capture (plus text fallback).
- **Dynamic AI Conversation:** Powered by **Groq LLM** (`openai/gpt-oss-120b` or `llama-3.3-70b-versatile`) with structured JSON outputs—supports natural replies, clarifications, and multiple updates in one sentence.
- **Full Voice Pipeline:** **Groq Whisper** (`whisper-large-v3-turbo`) for Speech-to-Text and **Groq Orpheus** (`canopylabs/orpheus-v1-english`) for Text-to-Speech.
- **Smart Validation:** Checks each field independently using `email-validator` and `phonenumbers`, skipping already-valid fields.
- **Safe Persistence:** Stores candidates, sessions, and `correction_history` in **SQLite**. Records are updated **only after explicit candidate confirmation**.

---

## Project Structure

```text
HR_assist/
├── app.py                        # Streamlit frontend (UI only)
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment template
├── data/ava_hr.db                # SQLite database (auto-created & seeded)
├── src/
│   ├── config.py                 # .env settings loader
│   ├── backend/service.py        # Backend facade for UI
│   ├── audio/groq_speech.py      # Groq Whisper STT + Orpheus TTS
│   ├── llm/                      # Groq LLM client & prompts
│   ├── domain/                   # Models, validators & question planner
│   ├── services/                 # Conversation & verification engine
│   ├── db/                       # SQLite schema & repository
│   └── ui/                       # AVA voice component, styles & views
└── tests/                        # Unit & scenario tests
```

---

## Quick Setup

1. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Configure `.env`**
   ```powershell
   copy .env.example .env
   ```
   Set your key in `.env`:
   ```env
   GROQ_API_KEY=gsk_your_key_here
   ```
   *(If using Groq Orpheus TTS for the first time, accept the model terms once in [Groq Console](https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english).)*

3. **Run the app**
   ```powershell
   streamlit run app.py
   ```
   Click **`Start Hands-Free Voice`** on AVA's card, allow microphone access, and speak naturally.

---

## Run Tests

```powershell
python -m unittest discover -s tests -v
```
