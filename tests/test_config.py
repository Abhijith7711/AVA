"""Tests for environment-specific application configuration."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.errors import StreamlitSecretNotFoundError

from src.backend.service import AVABackendService
from src.config import get_settings


class TestSettingsConfiguration(unittest.TestCase):
    def test_streamlit_secret_is_used_for_groq_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("src.config.st.secrets", {"GROQ_API_KEY": "gsk_streamlit"}),
                patch.dict(os.environ, {"GROQ_API_KEY": "gsk_environment"}),
            ):
                settings = get_settings()
                settings.db_path = str(Path(temp_dir) / "ava.db")
                backend = AVABackendService(settings)

        self.assertEqual(backend.settings.groq_api_key, "gsk_streamlit")
        self.assertIs(backend.settings, backend.llm.settings)
        self.assertIs(backend.settings, backend.speech.settings)

    def test_streamlit_secrets_override_models_and_options(self) -> None:
        with patch(
            "src.config.st.secrets",
            {
                "GROQ_API_KEY": "gsk_streamlit",
                "GROQ_LLM_MODEL": "openai/gpt-oss-120b",
                "GROQ_STT_MODEL": "whisper-large-v3",
            },
        ):
            settings = get_settings()

        self.assertEqual(settings.groq_llm_model, "openai/gpt-oss-120b")
        self.assertEqual(settings.groq_stt_model, "whisper-large-v3")

    def test_local_environment_key_is_used_without_streamlit_secrets(self) -> None:
        missing_secrets = MagicMock()
        missing_secrets.get.side_effect = StreamlitSecretNotFoundError("missing")
        with (
            patch("src.config.st.secrets", missing_secrets),
            patch.dict(os.environ, {"GROQ_API_KEY": "gsk_environment"}),
        ):
            settings = get_settings()

        self.assertEqual(settings.groq_api_key, "gsk_environment")


if __name__ == "__main__":
    unittest.main()
