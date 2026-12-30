"""Groq Whisper STT and Groq Orpheus TTS backend speech service."""

from __future__ import annotations

import io
import re
import wave
from typing import Optional, Protocol

from groq import Groq
import numpy as np

from src.config import Settings

_EMAIL_SPOKEN_PATTERN = re.compile(
    r"\b([A-Za-z0-9._%+-]+(?:\s+(?:dot|underscore|dash|hyphen)\s+[A-Za-z0-9._%+-]+)*)"
    r"\s+(?:at\s+the\s+rate(?:\s+of)?|at)\s+"
    r"([A-Za-z0-9-]+(?:(?:\s+dot\s+|\.)[A-Za-z0-9-]+)+)\b",
    re.IGNORECASE,
)


def normalize_spoken_transcript(text: str) -> str:
    """Normalize spoken email phrasing (e.g. 'rahul dot k at gmail dot com') safely."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""

    def _replace_email(match: re.Match[str]) -> str:
        local = match.group(1)
        domain = match.group(2)
        local = re.sub(r"\s+dot\s+", ".", local, flags=re.IGNORECASE)
        local = re.sub(r"\s+underscore\s+", "_", local, flags=re.IGNORECASE)
        local = re.sub(r"\s+(?:dash|hyphen)\s+", "-", local, flags=re.IGNORECASE)
        local = re.sub(r"\s+", "", local)
        domain = re.sub(r"\s+dot\s+", ".", domain, flags=re.IGNORECASE)
        domain = re.sub(r"\s+", "", domain)
        return f"{local.lower()}@{domain.lower()}"

    return _EMAIL_SPOKEN_PATTERN.sub(_replace_email, cleaned)


def has_audible_speech(wav_bytes: bytes, min_duration_sec: float = 0.2, min_rms: float = 0.002) -> bool:
    """Quick local PCM energy check so empty/silent clicks don't trigger Whisper API calls."""
    if not wav_bytes or wav_bytes[:4] != b"RIFF":
        return bool(wav_bytes and len(wav_bytes) > 1000)

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            if framerate <= 0 or nframes / framerate < min_duration_sec:
                return False
            raw = wf.readframes(nframes)
        if sampwidth == 2:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return True
        rms = float(np.sqrt(np.mean(np.square(samples))))
        return rms >= min_rms
    except Exception:
        return len(wav_bytes) > 1000


_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

_PHONE_SPEECH_PATTERN = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s\-]?)?(?:\(?\d{2,5}\)?[\s\-]+){1,3}\d{3,5}(?!\w)|(?<!\d)\d{7,15}(?!\d)"
)


def format_phone_numbers_for_speech(text: str) -> str:
    """Convert phone numbers in text into natural digit-by-digit spoken phrasing for TTS."""
    if not text:
        return text

    def _replace_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            return raw

        digits_only = re.sub(r"\D", "", raw)
        has_plus = raw.lstrip().startswith("+")
        if len(digits_only) < 7 and not has_plus:
            return raw

        groups = [re.sub(r"\D", "", part) for part in re.split(r"[\s\-()]+", raw.lstrip("+")) if re.sub(r"\D", "", part)]
        if len(groups) == 1 and len(groups[0]) >= 7:
            d = groups[0]
            groups = [d[:5], d[5:]] if len(d) <= 11 else [d[i : i + 4] for i in range(0, len(d), 4)]

        spoken_groups = [" ".join(_DIGIT_WORDS[ch] for ch in grp) for grp in groups]
        spoken = ", ".join(spoken_groups)
        return f"plus {spoken}" if has_plus else spoken

    return _PHONE_SPEECH_PATTERN.sub(_replace_phone, text)


def split_tts_chunks(text: str, max_chars: int = 190) -> list[str]:
    """Split text into <=190-char chunks respecting Groq Orpheus TTS 200-char limit."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) <= max_chars:
            if not current:
                current = sentence
            elif len(current) + 1 + len(sentence) <= max_chars:
                current = f"{current} {sentence}"
            else:
                chunks.append(current)
                current = sentence
        else:
            if current:
                chunks.append(current)
                current = ""
            # Split long sentence by words
            words = sentence.split(" ")
            part = ""
            for word in words:
                if len(word) > max_chars:
                    if part:
                        chunks.append(part)
                        part = ""
                    for i in range(0, len(word), max_chars):
                        chunks.append(word[i : i + max_chars])
                elif not part:
                    part = word
                elif len(part) + 1 + len(word) <= max_chars:
                    part = f"{part} {word}"
                else:
                    chunks.append(part)
                    part = word
            if part:
                current = part

    if current:
        chunks.append(current)
    return chunks


def merge_wav_chunks(wav_chunks: list[bytes]) -> bytes:
    """Concatenate multiple WAV audio chunks into a single valid WAV byte stream."""
    if not wav_chunks:
        return b""
    if len(wav_chunks) == 1:
        return wav_chunks[0]

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as out_wf:
        for idx, chunk in enumerate(wav_chunks):
            with wave.open(io.BytesIO(chunk), "rb") as in_wf:
                if idx == 0:
                    out_wf.setparams(in_wf.getparams())
                out_wf.writeframes(in_wf.readframes(in_wf.getnframes()))
    return out_buf.getvalue()


class SpeechServiceProtocol(Protocol):
    """Protocol implemented by GroqSpeechService and test doubles."""

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        prompt_hint: str = "",
    ) -> tuple[str, Optional[str]]: ...

    def synthesize_speech(self, text: str) -> tuple[Optional[bytes], Optional[str]]: ...


class GroqSpeechService:
    """Speech processing backend powered by Groq Whisper STT and Groq Orpheus TTS."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Optional[Groq] = (
            Groq(
                api_key=(settings.groq_api_key or "").strip(),
                timeout=settings.groq_timeout_seconds,
            )
            if settings.has_valid_groq_key
            else None
        )

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        prompt_hint: str = "",
    ) -> tuple[str, Optional[str]]:
        """Convert candidate voice audio bytes to text using Groq Whisper."""
        if not audio_bytes:
            return "", None
        if not has_audible_speech(audio_bytes):
            return "", "No clear speech detected. Please speak into the microphone or type your reply."
        if self._client is None:
            return (
                "",
                "GROQ_API_KEY is not configured in Streamlit Secrets or .env for Groq Whisper STT.",
            )

        try:
            transcription = self._client.audio.transcriptions.create(
                file=("candidate.wav", audio_bytes),
                model=self.settings.groq_stt_model,
                language="en",
                prompt=prompt_hint or "Candidate verifying name, email address, phone number, and residential address.",
                response_format="json",
            )
            raw_text = getattr(transcription, "text", "") or ""
            return normalize_spoken_transcript(raw_text), None
        except Exception as exc:
            return "", f"Groq Whisper STT failed: {exc}"

    def synthesize_speech(self, text: str) -> tuple[Optional[bytes], Optional[str]]:
        """Generate spoken WAV audio for AVA using Groq TTS."""
        spoken_text = format_phone_numbers_for_speech(text)
        chunks = split_tts_chunks(spoken_text, max_chars=self.settings.groq_tts_max_chars)
        if not chunks:
            return None, None
        if self._client is None:
            return (
                None,
                "GROQ_API_KEY is not configured in Streamlit Secrets or .env for Groq TTS.",
            )

        wav_parts: list[bytes] = []
        try:
            for chunk in chunks:
                response = self._client.audio.speech.create(
                    model=self.settings.groq_tts_model,
                    voice=self.settings.groq_tts_voice,
                    input=chunk,
                    response_format="wav",
                )
                wav_parts.append(response.read())
            return merge_wav_chunks(wav_parts), None
        except Exception as exc:
            err_str = str(exc)
            if "model_terms_required" in err_str:
                return (
                    None,
                    "Accept Groq Orpheus TTS terms once at "
                    "https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english "
                    "(fallback voice active meanwhile).",
                )
            return None, f"Groq TTS failed: {err_str}"
