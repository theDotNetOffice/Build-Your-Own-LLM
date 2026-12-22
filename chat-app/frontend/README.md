# DotNet Office AI chat app (Ep 15): Angular

A chat screen for our own LLM API from Ep 14. You type a question, and the answer appears on the
screen token by token, the moment the server sends each piece. Chats are saved in your browser.

| File (in `src/app/`) | What it does |
|---|---|
| `chat.models.ts` | the shapes of messages, conversations and stream events (they match the Ep 14 API) |
| `sse-parser.ts` | cuts the streamed text into Server-Sent Events, even when a network chunk ends mid-event |
| `chat-api.service.ts` | talks to the API with `fetch()`: `health()` and `streamChat()` (an Observable of events; unsubscribe = Stop) |
| `chat.service.ts` | sends a question, puts each token into the answer, handles Stop, errors and Try again |
| `conversation.store.ts` | all conversations in Angular signals, saved in `localStorage` |
| `app.ts`, `app.html` | the page: saved chats on the left, the open chat on the right, the honest disclaimer |
| `message-list.ts` | the messages, typing dots, the growing answer with a cursor, code boxes with Copy |
| `message-blocks.ts` | splits an answer into text and ``` code blocks (no `innerHTML`, so model output can never run as code) |
| `composer.ts` | the input box: Enter sends, Shift+Enter is a new line, Stop while an answer streams |
| `conversation-list.ts` | the saved chats in the sidebar |
| `*.spec.ts` | 41 unit tests (`npm test`) |
| `../e2e/chat.e2e-spec.ts` | the end-to-end test against the real API (`npm run e2e`) |
| `proxy.conf.mjs` (this folder) | forwards `/api` to FastAPI and adds the API key, so the key never reaches the browser |

## Hardware
CPU only: any laptop. The app itself needs no GPU. The answers come from the Ep 14 API, which runs
either with the real model (a GPU, see `../backend/README.md`) or with `LLM_ENGINE=fake` on any laptop.

## Install (once)
You need **Node.js 22.22.3 or newer** (Node 24 LTS also works) and the Python setup from Ep 1.
```
cd chat-app/frontend
npm install
```
The package versions are pinned in `package.json` and `package-lock.json`, so everyone gets the same ones.

## Run it: two terminals
**Terminal 1, the API (Ep 14).** On a laptop, use the fake engine (no model, fixed text):
```
cd chat-app/backend
python -m app.security                      # prints a new key, for example dno_Xy...
```
Set `LLM_ENGINE=fake` and `LLM_API_KEYS=<that key>` (in the terminal, or in the IDE run configuration), then:
```
python run_server.py                        # http://127.0.0.1:8000
```
| Set a variable | for one terminal |
|---|---|
| Windows PowerShell | `$env:LLM_ENGINE="fake"; $env:LLM_API_KEYS="dno_..."` |
| Windows cmd | `set LLM_ENGINE=fake` and `set LLM_API_KEYS=dno_...` |
| macOS / Linux | `export LLM_ENGINE=fake LLM_API_KEYS=dno_...` |

**Terminal 2, the app.** Copy `example.env` to `.env` in this folder and put the same key in it
(`.env` is in `.gitignore`, so it is never committed). Then:
```
npm start                                   # http://localhost:4200
```
Open http://localhost:4200 in your browser. The badge at the top right says what is answering:
"Fake engine: fixed text, no model", or the model and adapter when the real model runs.

`LLM_API_URL` in `.env` changes where the API is (default `http://127.0.0.1:8000`).

## Test it
```
npm test          # 41 unit tests, no server needed
npm run e2e       # end to end: needs both terminals above running; writes outputs/ep15_e2e_report.md
npm run build     # the production build in dist/
```
The end-to-end test runs the real app in a simulated browser page, types questions, watches the answer
grow on the screen, presses Stop, opens a second chat and sends a message that is too long.
Expected output: `docs/ep15-expected-output.md`.

## Rules this app follows
- The API key is never in the Angular code. The dev-server proxy adds it, from `.env` or the environment.
- The answer is shown as text with `{{ }}`, never with `innerHTML`: whatever the model writes, nothing can run in the page.
- A stopped or failed answer is not sent back to the model as history.
- The disclaimer is always on screen: the model is small and makes mistakes, including invented APIs.
- Chats are saved in this browser's `localStorage` only. Clearing the browser's site data deletes them.
- `npm start` is for your own computer. Putting the app on the internet for real users is Ep 16.
