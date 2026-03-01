"""Command-line entry point for the conversational Ollama assistant."""

from ollama_core import OllamaAICore


def main() -> None:
    """Run a minimal interactive chat loop backed by Ollama."""
    system_behavior: str = "You are a concise and helpful coding assistant."
    assistant: OllamaAICore = OllamaAICore(
        config=None,
        system_behavior=system_behavior,
        stream_to_stdout=True,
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
        answer: str = assistant.ask(user_input)
        if assistant.stream_to_stdout:
            print()
        else:
            print(answer)


if __name__ == "__main__":
    main()
