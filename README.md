# Conversational AI Assistant

This project now includes `OllamaAICore`, a concrete descendant of `AICore` that works with Ollama's OpenAI-compatible endpoint.

## Requirements

- Run Ollama locally (default URL: `http://localhost:11434/v1`)
- Pull a model, for example: `ollama pull llama3.2`
- Set environment variables:
	- `MODEL_NAME` (for example `llama3.2`)
	- Optional `OPENAI_BASE_URL` (defaults to local Ollama URL in `OllamaAICore`)
	- Optional `OPENAI_API_KEY` (not required by local Ollama; defaults to `dummy`)

## Run

```bash
python main.py
```

Type `exit` or `quit` to stop the interactive chat.
