"""Concrete AICore implementation for Ollama-compatible chat models."""

from typing import Any

from ai_config import AIConfig
from ai_core import AICore
from openai.types.chat.chat_completion import ChatCompletion


class OllamaAICore(AICore[str]):
    """Run chat completions against an Ollama OpenAI-compatible endpoint."""

    def __init__(
        self,
        config: AIConfig | None,
        system_behavior: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        """Initialize an Ollama-backed AI core.

        Parameters:
                config: Runtime configuration. Uses default config when None.
                system_behavior: Base system instructions for assistant behavior.
                temperature: Optional temperature override for response randomness.
                max_tokens: Optional completion length cap.
        """
        resolved_config: AIConfig = config if config is not None else AIConfig()
        if not resolved_config.base_url:
            resolved_config._base_url = "http://localhost:11434/v1"

        self._temperature: float | None = temperature
        self._max_tokens: int | None = max_tokens
        super().__init__(config=resolved_config, system_behavior=system_behavior)

    def _form_call_configuration(self, request: str) -> dict[str, Any]:
        """Build the Ollama chat completion call configuration.

        Parameters:
                request: User input text for the current turn.
        """
        call_configuration: dict[str, Any] = super()._form_call_configuration(request)
        if self._temperature is not None:
            call_configuration["temperature"] = self._temperature
        if self._max_tokens is not None:
            call_configuration["max_tokens"] = self._max_tokens
        return call_configuration

    def _process_response(self, response: ChatCompletion) -> str:
        """Convert an Ollama chat completion response into plain text.

        Parameters:
                response: Raw completion returned by the chat API.
        """
        if not response.choices:
            return ""

        first_choice = response.choices[0]
        if first_choice.message.content is None:
            return ""
        return first_choice.message.content.strip()
