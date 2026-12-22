# Docker: the whole chat app in three containers (Ep 16)

| Container | What it runs | Port |
|---|---|---|
| `web` | nginx + the Angular app (Ep 15). Adds the API key on the server, limits each visitor's IP address | the only one open: `WEB_PORT` (8080) |
| `api` | our FastAPI app (Ep 14): API keys, limits per key, system prompt, history trimming | internal only |
| `vllm` | the model: Qwen3-4B-Instruct-2507 + our Ep 13 LoRA adapter, served by vLLM | internal only, GPU |

The browser talks to `web` only. `api` and `vllm` cannot be reached from outside: there is no port for them.

## 1. Try it on any laptop (no GPU, fixed text)
Needs Docker Desktop (Windows, Mac) or Docker Engine (Linux).
```
cd chat-app/docker
copy example.env .env            (Windows)      cp example.env .env      (Mac, Linux)
```
Make two keys (`python -m app.security` in `chat-app/backend`, twice), put both in `LLM_API_KEYS`
(comma-separated) and the first one in `WEB_API_KEY`. Keep `LLM_ENGINE=fake`. Then:
```
docker compose up --build -d
docker compose ps
```
Open http://localhost:8080. Stop everything with `docker compose down`.

## 2. The real model on a GPU machine
Needs Linux, an NVIDIA GPU with 16 GB or more (a T4, L4, A10 or bigger), the NVIDIA driver and the
NVIDIA Container Toolkit, and about 30 GB of free disk (the vLLM image and the model).

1. Copy the adapter from Ep 13 into `projects/dotnet-office-ai/adapters/v2/` (or `v1`, and set `ADAPTER_NAME=v1`).
2. In `.env`: `LLM_ENGINE=vllm`, and a long random `LLM_VLLM_API_KEY`.
3. Start it:
```
docker compose --profile gpu up --build -d
docker compose logs -f vllm          # the first start downloads the model: several minutes
```
The `api` container waits until `vllm` reports healthy, and `web` waits for `api`.

## 3. A public address for a demo
```
docker compose --profile gpu --profile public up -d
docker compose logs public           # look for the https address ending in trycloudflare.com
```
This is a Cloudflare quick tunnel: free, no account, a new address every time, and it ends when the
container stops. Anyone with the address can use the app, so the limits matter: nginx allows each
IP address 10 chats a minute and 2 at once, and the API counts tokens per key per day.
For a permanent address, use your own domain with HTTPS instead of a quick tunnel.

## 4. Renting a GPU: before you start one
A rented GPU is billed for every hour it is switched on, busy or not. Before you rent:
- check the price per hour on the provider's own pricing page, and set a spending limit there
- run `load_test.py` and `cost_calc.py` (in `chat-app/`) to know your cost per 1,000 chats
- stop the machine as soon as the demo ends: `docker compose down` does not stop the bill, stopping the machine does

## Files
| File | What it does |
|---|---|
| `docker-compose.yml` | the three containers, the `gpu` and `public` profiles, health checks and start order |
| `api.Dockerfile` | Python 3.12 slim + FastAPI, no PyTorch (about 200 MB); runs as a normal user, not root |
| `web.Dockerfile` | builds the Angular app with Node, then keeps only the built files in an nginx image (about 90 MB) |
| `nginx.conf.template` | serves the app, forwards `/api/chat` and `/api/health` with the key added, limits per IP |
| `requirements-api.txt` | the four packages the API container needs |
| `example.env` | every setting, with safe example values: copy it to `.env` |

Expected output: `chat-app/backend/docs/ep16-expected-output.md`.
