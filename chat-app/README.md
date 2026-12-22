# Chat app

FastAPI backend (Ep 14), Angular frontend (Ep 15) and Docker files (Ep 16).

- `backend/`: our own LLM API: the Ep 13 model behind a `/chat` endpoint that streams its answer token by token. See `backend/README.md`.
- `frontend/`: the Angular chat app: answers appear token by token, saved conversations, Stop, clear errors and an honest disclaimer. See `frontend/README.md`.
- `docker/`: the three containers (nginx + Angular, the API, vLLM) with `docker compose`. See `docker/README.md`.
- `serve_vllm.sh`: serve the model and our adapter with vLLM (Ep 16).
- `load_test.py`: several users at once against a running API: time to first token, tokens per second, chats per minute.
- `cost_calc.py`: turns a load test and a GPU price per hour into a cost per 1,000 chats.
