# Ep 15 expected output

Everything here ran on 22 Dec 2026 on a laptop-class CPU, with the Ep 14 API on the fake engine
(`LLM_ENGINE=fake`: fixed text, one word every 0.03 s). The times are the fake engine's, not a model's.
With the real model on a GPU the screen works the same way; Ep 14 measured 14 to 17.6 tokens/s on a Colab T4.

## 1. `npm start`

    [proxy] /api -> http://127.0.0.1:8000 (API key set)
      ➜  Local:   http://localhost:4200/

Without a key, the proxy warns instead:

    [proxy] /api -> http://127.0.0.1:8000 (API key NOT set)
    [proxy] LLM_API_KEY is not set, so the API will answer 401 (missing key).
    [proxy] Put it in a .env file here (see example.env) or in an environment variable, then run npm start again.

## 2. `npm test`

     Test Files  6 passed (6)
          Tests  41 passed (41)

## 3. `npm run e2e` (both servers running): `outputs/ep15_e2e_report.md`

    # Ep 15 end-to-end report
    
    Run on 2026-12-22 08:30 UTC against http://localhost:4200
    - API engine: fake, model: none (fixed text), adapter: none
    
    ## 1. The page and the API key
    - http://localhost:4200 serves the app (1 script file, 155 kB of JavaScript)
    - no API key and no "Bearer" header in that JavaScript: the dev-server proxy adds the key
    
    ## 2. One question, watched on the screen
    Q: What is a record in C#?
    A: This is the fake engine, so no model wrote this answer. You asked: What is a record in C#? The real model streams its answer like this, one piece at a time.
    - the badge said: Fake engine: fixed text, no model
    - typing dots and a Stop button showed until the first token
    - first text on screen after 0.048 s, finished after 1.009 s
    - the answer grew in 32 steps on the screen, for example:
        "This"
        "This is"
        "This is the"
        "This is the fake engine, so no model wrote this answer. You asked: What is a record"
    - under the answer: 32 tokens · 32.3 tokens/s · first text after 0.03 s
    
    ## 3. The chat remembers
    - the second request sent 3 messages: user, assistant, user
    - second answer: This is the fake engine, so no model wrote this answer. You asked: What is my API called? The real model streams its answer like this, one piece at a time.
    
    ## 4. Stop
    - stopped after: "This is the fake"
    - nothing more arrived after Stop (checked 0.3 s later)
    - the next question's first text came after 0.038 s: the server was free again
    
    ## 5. New and saved conversations
    - sidebar after two chats: "What is the difference between WHERE an…", "What is a record in C#?"
    - localStorage holds 2 conversations (1434 characters)
    - clicking the older chat opened it again with its messages
    
    ## 6. Errors on screen
    - a 3,000-word message: red banner "Your message is too long: 3058 tokens with the system prompt, and the limit is 1664. Please shorten it." with a Try again button
    - a conversation that ends with an assistant message: HTTP 422, "The server refused the request: Value error, the last message must have role 'user': the model answers the user"

     Test Files  1 passed (1)
          Tests  7 passed (7)

If the servers are not running, the test stops at once with:

    Error: Nothing answers at http://localhost:4200. Start the API (python run_server.py) and the app (npm start) first.

## 4. What the screen shows for each problem

| Problem | Banner on the screen |
|---|---|
| FastAPI is not running | Cannot reach the API server. Is it running? Start it with: python run_server.py |
| no key, or the wrong key, in `.env` | The API key is missing or wrong. Set LLM_API_KEY to the key the server has in LLM_API_KEYS, then restart npm start. |
| the server has no keys (`LLM_API_KEYS` empty) | The server has no API keys configured. Set LLM_API_KEYS and restart it. |
| a message too long for the context window | the server's own words (HTTP 413), as in the report above |
| the model fails while it answers | The model failed: (the server's error) |
