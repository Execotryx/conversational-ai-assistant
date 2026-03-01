"""Gradio chat interface for the Ollama-backed conversational assistant."""

from collections.abc import Iterator
from typing import Any

import gradio as gr

from ollama_core import OllamaAICore

DEFAULT_SYSTEM_BEHAVIOR: str = (
    "You are a helpful conversational AI assistant. "
    "Be concise, accurate, and practical. "
    "If information is missing or uncertain, say so clearly."
)


class GradioChatInterface:
    """Encapsulate Gradio UI and handlers for the conversational assistant."""

    def __init__(self, default_system_behavior: str = DEFAULT_SYSTEM_BEHAVIOR) -> None:
        """Initialize interface-level defaults."""
        self._default_system_behavior: str = default_system_behavior

    def _create_assistant(self, system_behavior: str) -> OllamaAICore:
        """Create a new Ollama-backed assistant instance for one user session."""
        return OllamaAICore(
            config=None,
            system_behavior=system_behavior,
        )

    def respond(
        self,
        message: str,
        chat_history: list[dict[str, str]],
        assistant_state: dict[str, Any] | None,
        system_behavior: str,
    ) -> Iterator[tuple[str, list[dict[str, str]], dict[str, Any]]]:
        """Handle one chat turn and stream updated UI state."""
        user_message: str = message.strip()
        if not user_message:
            yield "", chat_history, assistant_state or {}
            return

        if (
            assistant_state is None
            or "assistant" not in assistant_state
            or assistant_state.get("system_behavior") != system_behavior
        ):
            assistant_state = {
                "assistant": self._create_assistant(system_behavior),
                "system_behavior": system_behavior,
            }

        assistant: OllamaAICore = assistant_state["assistant"]
        updated_history: list[dict[str, str]] = chat_history + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": ""},
        ]

        yield "", updated_history, assistant_state

        try:
            assistant_chunks: list[str] = []
            for delta in assistant.ask_stream(user_message):
                assistant_chunks.append(delta)
                updated_history[-1]["content"] = "".join(assistant_chunks)
                yield "", updated_history, assistant_state
        except Exception as exc:
            updated_history[-1]["content"] = f"⚠️ Request failed: {exc}"
            yield "", updated_history, assistant_state

    def clear_chat(self) -> tuple[str, list[dict[str, str]], None]:
        """Clear visible chat history and reset assistant session state."""
        return "", [], None

    def create_app(self) -> gr.Blocks:
        """Create the Gradio app for chatting with the Ollama assistant."""
        with gr.Blocks(title="Conversational AI Assistant") as app:
            gr.Markdown("# Conversational AI Assistant")
            gr.Markdown(
                "Chat with your Ollama model using the existing `OllamaAICore` backend."
            )

            system_behavior = gr.Textbox(
                label="System behavior",
                value=self._default_system_behavior,
                lines=2,
            )
            chatbot = gr.Chatbot(label="Assistant")
            user_input = gr.Textbox(
                label="Your message",
                placeholder="Ask anything...",
            )

            with gr.Row():
                send_button = gr.Button("Send", variant="primary")
                clear_button = gr.Button("Clear")

            assistant_state = gr.State(value=None)

            send_button.click(
                fn=self.respond,
                inputs=[user_input, chatbot, assistant_state, system_behavior],
                outputs=[user_input, chatbot, assistant_state],
            )
            user_input.submit(
                fn=self.respond,
                inputs=[user_input, chatbot, assistant_state, system_behavior],
                outputs=[user_input, chatbot, assistant_state],
            )
            clear_button.click(
                fn=self.clear_chat,
                inputs=None,
                outputs=[user_input, chatbot, assistant_state],
            )

        return app


def create_app() -> gr.Blocks:
    """Create the Gradio app using the default interface class."""
    return GradioChatInterface().create_app()


def main() -> None:
    """Run the Gradio development server."""
    app = create_app()
    app.launch()


if __name__ == "__main__":
    main()