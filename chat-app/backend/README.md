# DotNet Office AI API (Ep 14): FastAPI with real-time streaming

Our fine-tuned model from Ep 13 (Qwen3-4B-Instruct-2507 + our LoRA adapter) behind an HTTP API.
The Angular app in Ep 15 talks to this API.

| File | What it does |
|---|---|
| `app/main.py` | the FastAPI app: `/health`, `/chat` (streamed with Server-Sent Events, or one JSON reply), start-up |
| `app/engine.py` | loads the base model and the adapter ONCE, merges them, streams new text; a fake engine for laptops |
| `app/history.py` | trims old messages so the chat fits the context window |
| `app/security.py` | API keys: `Authorization: Bearer <key>`; `python -m app.security` makes a new key |
| `app/schemas.py` | the request and reply shapes (Pydantic checks every request) |
| `app/settings.py` | every setting, read from environment variables |
| `run_server.py` | starts the server (run it from VS Code, PyCharm or a terminal) |
| `client.py` | a Python client that prints the answer as it streams in |
| `api_report.py` | tests a running server from the outside and writes `outputs/ep14_api_report.md` |
| `notebooks/ep14_api_streaming.ipynb` | the whole thing on a free Colab T4 GPU |
| `tests/test_ep14_api.py` | offline tests (fake engine + a tiny random Qwen3 model with a LoRA adapter) |

## Hardware
- The real model: **Colab T4 (16 GB) or any NVIDIA GPU with 12 GB or more**. Qwen3-4B in 16 bits uses about 8 GB of GPU memory, plus about 1 GB while answering. Disk: about 8 GB for the model download, 130 MB for the adapter. Start-up on a Colab T4: 102 seconds the first time, about 54 of them downloading the model.
- `LLM_ENGINE=fake`: any laptop, no GPU, no download. The API works the same, with fixed text instead of a model.

## Run it
```
cd chat-app/backend
python -m app.security                 # prints a new key, for example dno_Xy...
```
Then set the environment variables (in a terminal, or in your IDE's run configuration) and start the server:

| Variable | Value |
|---|---|
| `LLM_API_KEYS` | the key you just made (several keys: comma-separated). Required. |
| `LLM_ENGINE` | `hf` (the real model, default) or `fake` |
| `LLM_ADAPTER` | `auto` (adapters/v2, else v1 from Ep 13), a folder, or `none` |
| `LLM_PRECISION` | `auto` (fp16 on a T4, bf16 on newer GPUs), or `4bit` |
| `LLM_MAX_CONTEXT_TOKENS` | `2048`: system prompt + history + answer must fit |

```
python run_server.py                   # http://127.0.0.1:8000, interactive docs at /docs
```

## Call it
```
curl -N http://127.0.0.1:8000/chat -H "Authorization: Bearer $LLM_API_KEY" -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"What is a record in C#?\"}]}"
python client.py "What is a record in C#?"        # needs LLM_API_KEY
python client.py --chat                           # a conversation
python api_report.py                              # the full check, with numbers
```

The stream is Server-Sent Events: `meta` (prompt tokens, old messages left out), then one `token` event per
piece of text, then `done` (tokens, time to first token, tokens per second, why it stopped). Each `data:` line is JSON.

## Rules this API follows
- The model is loaded once, at start-up, never per request.
- The system prompt is the server's: a client message with role `system` is refused (422).
- Old messages are left out, oldest first, when a chat does not fit; the newest user message always stays. A message that alone is too long gets 413.
- When the client hangs up, generation stops, so the GPU is free for the next user.
- One GPU answers one chat at a time; other requests wait their turn. Ep 16 serves many users at once.
- API keys come from the environment, never from the code. Never commit a key.

Expected output: `docs/ep14-expected-output.md`.
