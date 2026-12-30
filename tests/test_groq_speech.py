"""Unit tests for Groq Whisper STT & Orpheus TTS helpers and API error handling."""

import io
import unittest
import wave
from unittest.mock import MagicMock

import numpy as np

from src.audio.groq_speech import (
    GroqSpeechService,
    format_phone_numbers_for_speech,
    has_audible_speech,
    merge_wav_chunks,
    normalize_spoken_transcript,
    split_tts_chunks,
)
from src.config import Settings


def _make_wav_bytes(samples: np.ndarray, framerate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(framerate)
        wf.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


class TestGroqSpeechService(unittest.TestCase):
    def test_spoken_email_normalization(self) -> None:
        self.assertEqual(
            normalize_spoken_transcript("My email is rahul dot kumar at gmail dot com"),
            "My email is rahul.kumar@gmail.com",
        )
        self.assertEqual(
            normalize_spoken_transcript("My email is rahul at gmail.com"),
            "My email is rahul@gmail.com",
        )
        self.assertEqual(
            normalize_spoken_transcript("I live at Flat 4B, Marine Drive, Kochi 682031"),
            "I live at Flat 4B, Marine Drive, Kochi 682031",
        )

    def test_silence_detection(self) -> None:
        silent_wav = _make_wav_bytes(np.zeros(16000, dtype=np.int16))
        self.assertFalse(has_audible_speech(silent_wav))

        loud_tone = (np.sin(np.linspace(0, 100, 16000)) * 8000).astype(np.int16)
        loud_wav = _make_wav_bytes(loud_tone)
        self.assertTrue(has_audible_speech(loud_wav))

    def test_tts_chunk_splitting_respects_200_char_limit(self) -> None:
        long_text = (
            "Hi Rahul! Before your HR interview begins, I'd like to verify your email address, "
            "phone number, and residential address. Could you please share your updated email "
            "address and confirm your mobile number when you are ready?"
        )
        chunks = split_tts_chunks(long_text, max_chars=190)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 190)

    def test_merge_wav_chunks_combines_audio_frames(self) -> None:
        c1 = _make_wav_bytes(np.ones(800, dtype=np.int16) * 500)
        c2 = _make_wav_bytes(np.ones(800, dtype=np.int16) * 700)
        merged = merge_wav_chunks([c1, c2])
        with wave.open(io.BytesIO(merged), "rb") as wf:
            self.assertEqual(wf.getnframes(), 1600)

    def test_missing_groq_key_handled_gracefully(self) -> None:
        settings = Settings(groq_api_key=None)
        speech = GroqSpeechService(settings)
        loud_wav = _make_wav_bytes((np.sin(np.linspace(0, 50, 16000)) * 6000).astype(np.int16))

        text, stt_err = speech.transcribe_audio(loud_wav)
        self.assertEqual(text, "")
        self.assertIsNotNone(stt_err)

        audio, tts_err = speech.synthesize_speech("Hello Rahul")
        self.assertIsNone(audio)
        self.assertIsNotNone(tts_err)

    def test_mocked_groq_stt_and_tts_calls(self) -> None:
        settings = Settings(groq_api_key="gsk_test_key")
        speech = GroqSpeechService(settings)

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = MagicMock(
            text="My email is rahul dot k at gmail dot com"
        )
        sample_wav = _make_wav_bytes(np.ones(400, dtype=np.int16) * 300)
        mock_client.audio.speech.create.return_value = MagicMock(read=lambda: sample_wav)
        speech._client = mock_client

        loud_wav = _make_wav_bytes((np.sin(np.linspace(0, 50, 16000)) * 6000).astype(np.int16))
        transcript, stt_err = speech.transcribe_audio(loud_wav)
        self.assertEqual(transcript, "My email is rahul.k@gmail.com")
        self.assertIsNone(stt_err)

        wav_out, tts_err = speech.synthesize_speech("Thank you, Rahul!")
        self.assertEqual(wav_out, sample_wav)
        self.assertIsNone(tts_err)

    def test_phone_numbers_formatted_for_human_speech(self) -> None:
        self.assertEqual(
            format_phone_numbers_for_speech("Confirm +91 98765 43210 please."),
            "Confirm plus nine one, nine eight seven six five, four three two one zero please.",
        )
        self.assertEqual(
            format_phone_numbers_for_speech("Your stored number 98765432101 needs updating."),
            "Your stored number nine eight seven six five, four three two one zero one needs updating.",
        )
        self.assertEqual(
            format_phone_numbers_for_speech("Address: MG Road, Kochi 682 016"),
            "Address: MG Road, Kochi 682 016",
        )


if __name__ == "__main__":
    unittest.main()
