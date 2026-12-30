"""Groq LLM service for dynamic contextual reasoning and structured dialogue."""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Protocol

from groq import Groq
from pydantic import BaseModel, Field, ValidationError

from src.config import Settings
from src.domain.models import (
    Candidate,
    ConversationState,
    ConversationTurn,
    FieldAssessment,
    FieldName,
    GroqTurnDecision,
    PendingProposal,
)
from src.llm.prompts import (
    AVA_PERSONA_PROMPT,
    build_reasoning_messages,
)


class _ReplyOnly(BaseModel):
    ava_reply: str = Field(min_length=2)


class LLMServiceProtocol(Protocol):
    """Protocol implemented by GroqLLMService and test doubles."""

    @property
    def mode_label(self) -> str: ...

    def is_configured(self) -> bool: ...

    def generate_reply(
        self,
        situation: str,
        fallback_text: str,
    ) -> tuple[str, Optional[str]]: ...

    def reason_turn(
        self,
        state: ConversationState,
        candidate: Candidate,
        assessments: dict[FieldName, FieldAssessment],
        active_field: Optional[FieldName],
        pending_proposals: list[PendingProposal],
        recent_turns: list[ConversationTurn],
        user_message: str,
    ) -> tuple[Optional[GroqTurnDecision], Optional[str]]: ...


class GroqLLMService:
    """Backend Groq LLM client with strict Pydantic JSON validation and graceful error handling."""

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

    @property
    def mode_label(self) -> str:
        if self._client is None:
            return "Groq API Key Missing"
        return f"Groq ({self.settings.groq_llm_model})"

    def is_configured(self) -> bool:
        return self._client is not None

    @staticmethod
    def _is_reasoning_model(model_name: str) -> bool:
        lower = model_name.lower()
        return lower.startswith(("openai/gpt-oss", "qwen/qwen3"))

    @staticmethod
    def _extract_json_object(raw_text: str) -> str:
        text = raw_text.strip()
        if text.startswith("{") and text.endswith("}"):
            return text
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return match.group(0) if match else text

    def _chat_json(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        if self._client is None:
            raise RuntimeError("GROQ_API_KEY is not configured in Streamlit Secrets or .env.")

        model_name = self.settings.groq_llm_model
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": temperature,
        }
        if self._is_reasoning_model(model_name):
            kwargs["reasoning_effort"] = "low"
            kwargs["max_completion_tokens"] = max(max_tokens, 1200)
        else:
            kwargs["max_completion_tokens"] = max_tokens

        try:
            completion = self._client.chat.completions.create(**kwargs)
            return self._extract_json_object(completion.choices[0].message.content or "")
        except Exception as exc:
            if "json_validate_failed" not in str(exc):
                raise
            # Retry once without strict json_object validation and extract JSON object
            kwargs.pop("response_format", None)
            completion = self._client.chat.completions.create(**kwargs)
            return self._extract_json_object(completion.choices[0].message.content or "")

    def generate_reply(
        self,
        situation: str,
        fallback_text: str,
    ) -> tuple[str, Optional[str]]:
        """Generate a warm, human-sounding AVA reply for any conversation step."""
        if self._client is None:
            return fallback_text, (
                "GROQ_API_KEY is not configured in Streamlit Secrets or .env. "
                "Add your key to enable Groq AI."
            )
        try:
            raw = self._chat_json(
                [
                    {"role": "system", "content": AVA_PERSONA_PROMPT},
                    {"role": "user", "content": situation},
                ],
                temperature=0.4,
                max_tokens=160,
            )
            parsed = _ReplyOnly.model_validate_json(raw)
            return parsed.ava_reply.strip(), None
        except Exception as exc:
            return fallback_text, f"Groq LLM error: {exc}"

    def reason_turn(
        self,
        state: ConversationState,
        candidate: Candidate,
        assessments: dict[FieldName, FieldAssessment],
        active_field: Optional[FieldName],
        pending_proposals: list[PendingProposal],
        recent_turns: list[ConversationTurn],
        user_message: str,
    ) -> tuple[Optional[GroqTurnDecision], Optional[str]]:
        """Interpret candidate utterance and return structured GroqTurnDecision."""
        if self._client is None:
            return None, "GROQ_API_KEY is missing. Configure it in Streamlit Secrets or .env."

        messages = build_reasoning_messages(
            state=state,
            candidate=candidate,
            assessments=assessments,
            active_field=active_field,
            pending_proposals=pending_proposals,
            recent_turns=recent_turns,
            user_message=user_message,
        )

        last_err: Optional[str] = None
        for _ in range(2):
            try:
                raw = self._chat_json(messages, temperature=0.2, max_tokens=450)
                decision = GroqTurnDecision.model_validate_json(raw)
                return decision, None
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_err = f"Invalid structured output from Groq LLM: {exc}"
            except Exception as exc:
                last_err = f"Groq LLM API error: {exc}"
                break

        return None, last_err
