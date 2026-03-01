# Conversational AI Assistant

Conversational assistant powered by `OllamaAICore` (built on top of `AICore`) using Ollama's OpenAI-compatible endpoint.

## Features

- CLI and Gradio Web UI
- Token-by-token streaming responses in both interfaces
- Conversation history with automatic pair-based compaction/summarization
- Ollama local endpoint support out of the box

## Requirements

- Python `>=3.13`
- Ollama running locally (default URL: `http://localhost:11434/v1`)
- A pulled model (example: `ollama pull smollm2:latest`)

## Configuration

Create a `.env` file in the project root.

Required:

- `MODEL_NAME` (example: `smollm2:latest`)

Optional API settings:

- `OPENAI_BASE_URL` (defaults to local Ollama URL in `OllamaAICore`)
- `OPENAI_API_KEY` (not required for local Ollama; defaults to `dummy`)

Optional history compaction settings:

- `PAIR_COMPACTION_ENABLED` (default: `true`)
- `MAX_PAIRS_BEFORE_COMPACTION` (default: `12`)
- `PAIRS_TO_KEEP_RECENT` (default: `4`)
- `COMPACTION_MAX_RETRIES` (default: `1`)

Example `.env`:

```dotenv
MODEL_NAME="smollm2:latest"
PAIR_COMPACTION_ENABLED=true
MAX_PAIRS_BEFORE_COMPACTION=5
PAIRS_TO_KEEP_RECENT=2
COMPACTION_MAX_RETRIES=1
```

## Install

Using `uv`:

```bash
uv sync
```

Using `pip`:

```bash
pip install -e .
```

## Run

CLI:

```bash
uv run .\main.py --ui cli
```

Gradio Web UI:

```bash
uv run .\main.py --ui gradio
```

Then open the local URL shown in terminal (typically `http://127.0.0.1:7860`).

Alternative Gradio entrypoint:

```bash
uv run .\gradio_app.py
```

## Notes

- Type `exit` or `quit` to stop CLI chat.
- If the model context window is exceeded, compaction retries can run automatically based on your compaction settings.
