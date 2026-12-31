"""Application configuration loaded from Streamlit secrets and local environment."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit as st
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from streamlit.errors import StreamlitSecretNotFoundError

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for AVA backend services."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    groq_api_key: Optional[str] = Field(default=None, validation_alias="GROQ_API_KEY")
    groq_llm_model: str = Field(default="llama-3.3-70b-versatile", validation_alias="GROQ_LLM_MODEL")
    groq_stt_model: str = Field(default="whisper-large-v3", validation_alias="GROQ_STT_MODEL")
    groq_tts_model: str = Field(default="canopylabs/orpheus-v1-english", validation_alias="GROQ_TTS_MODEL")
    groq_tts_voice: str = Field(default="diana", validation_alias="GROQ_TTS_VOICE")
    groq_tts_max_chars: int = Field(default=190, validation_alias="GROQ_TTS_MAX_CHARS")
    groq_timeout_seconds: float = Field(default=30.0, validation_alias="GROQ_TIMEOUT_SECONDS")

    db_path: str = Field(default=str(BASE_DIR / "data" / "ava_hr.db"), validation_alias="AVA_DB_PATH")
    default_phone_region: str = Field(default="IN", validation_alias="AVA_DEFAULT_PHONE_REGION")
    max_history_turns: int = Field(default=8, validation_alias="AVA_MAX_HISTORY_TURNS")

    def resolved_db_path(self) -> Path:
        """Return an absolute Path to the SQLite database file."""
        path = Path(self.db_path)
        if not path.is_absolute():
            return BASE_DIR / path
        return path

    @property
    def has_valid_groq_key(self) -> bool:
        """Check whether a non-placeholder GROQ_API_KEY is configured."""
        key = (self.groq_api_key or "").strip()
        return bool(key) and key != "your_groq_api_key_here"


def get_settings() -> Settings:
    """Create settings, preferring Streamlit Cloud secrets when available."""
    overrides: dict[str, object] = {}
    for field_name, field_info in Settings.model_fields.items():
        alias = field_info.validation_alias or field_name.upper()
        if not isinstance(alias, str):
            continue
        try:
            val = st.secrets.get(alias)
        except StreamlitSecretNotFoundError:
            break
        if val is not None:
            overrides[field_name] = val
    return Settings(**overrides)
