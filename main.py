"""Unified entry point for CLI and Gradio conversational assistant modes."""

import argparse

from gradio_app import create_app
from ollama_core import OllamaAICore


def run_cli() -> None:
    """Run a minimal interactive chat loop backed by Ollama."""
    system_behavior: str = (
        "You are a helpful conversational AI assistant. "
        "Be concise, accurate, and practical. "
        "If information is missing or uncertain, say so clearly."
    )
    assistant: OllamaAICore = OllamaAICore(
        config=None,
        system_behavior=system_behavior,
    )

    print("Conversational AI Assistant (Ollama). Type 'exit' to quit.")
    while True:
        user_input: str = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        if not user_input:
            continue

        print("Assistant: ", end="", flush=True)
        try:
            for delta in assistant.ask_stream(user_input):
                print(delta, end="", flush=True)
            print()
        except Exception as exc:
            print(f"⚠️ Request failed: {exc}")


def run_gradio() -> None:
    """Run the Gradio web UI backed by Ollama."""
    app = create_app()
    app.launch()


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for UI mode selection."""
    parser = argparse.ArgumentParser(
        description="Conversational AI Assistant (CLI or Gradio UI)",
    )
    parser.add_argument(
        "--ui",
        choices=["cli", "gradio"],
        default="cli",
        help="Interface mode to launch (default: cli).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the selected assistant interface."""
    args = _parse_args()
    if args.ui == "gradio":
        run_gradio()
        return
    run_cli()


if __name__ == "__main__":
    main()
