# Ep 14 expected output

## 1. Offline, with the fake engine (any laptop, no GPU)

```
python -m app.security
LLM_ENGINE=fake LLM_API_KEYS=<your key> PORT=8014 python run_server.py
LLM_API_URL=http://127.0.0.1:8014 LLM_API_KEY=<your key> python api_report.py
```

Real output from 19 Dec 2026 (the fake engine sends one word every 0.03 s, so the times are its own, not a model's):

    # Ep 14 API report
    
    ## 1. Health
    - status: ok
    - engine: fake
    - model: none (fixed text)
    - adapter: None
    - max_context_tokens: 2048
    - api_keys_configured: True
    
    ## 2. API keys
    - no key: HTTP 401 Missing or wrong API key.
    - wrong key: HTTP 401 Missing or wrong API key.
    
    ## 3. A client tries to send its own system prompt
    - HTTP 422: Input should be 'user' or 'assistant'
    
    ## 4. One JSON answer vs a streamed answer (same question, greedy)
    Q: In two sentences, what is dependency injection in ASP.NET Core?
    A: This is the fake engine, so no model wrote this answer. You asked: In two sentences, what is dependency injection in ASP.NET Core? The real model streams its answer like this, one piece at a time.
    - JSON: the user sees nothing for 1.086 s, then the whole answer (36 tokens, 68 prompt tokens)
    - streamed: first text after 0.032 s, all done after 1.101 s, 32.7 tokens/s, 36 token events
    - same text both ways: True
    
    ## 5. More answers, streamed (sampling settings from the model card)
    Q: Write a C# method that checks if a string is a palindrome.
    A: This is the fake engine, so no model wrote this answer. You asked: Write a C# method that checks if a string is a palindrome. The real model streams its answer like this, one piece at a time.
    [first text after 0.033 s, 38 tokens, 32.6 tokens/s, stop]
    
    Q: What is the difference between WHERE and HAVING in SQL?
    A: This is the fake engine, so no model wrote this answer. You asked: What is the difference between WHERE and HAVING in SQL? The real model streams its answer like this, one piece at a time.
    [first text after 0.033 s, 36 tokens, 32.5 tokens/s, stop]
    
    ## 6. The chat remembers (the client sends the history)
    - turn 1 answer: This is the fake engine, so no model wrote this answer. You asked: I am building an ASP.NET Core Web API called OrderHub. Reply with one short sentence. The real model streams its answer like this, one piece at a time.
    - turn 2 answer: This is the fake engine, so no model wrote this answer. You asked: What is my API called, and which framework does it use? The real model streams its answer like this, one piece at a time.
    
    ## 7. History trimmed to the context window
    - sent 25 messages; the server kept 15, left out the oldest 10, prompt 1752 tokens (limit 2048 minus 96 for the answer)
    - answer: This is the fake engine, so no model wrote this answer. You asked: In one sentence, what is cache invalidation? The real model streams its answer like this, one piece at a time.
    - one message of 3,000 words: HTTP 413 Your message is too long: 3058 tokens with the system prompt, and the limit is 1664. Please shorten it.
    
    ## 8. The client hangs up after 5 pieces
    - closed after 0.16 s; the next request's first text came after 0.061 s (it did not wait for a 1,024-token answer)
    
    ## 9. Two users at the same time
    - user A: first text after 0.033 s, done after 1.11 s
    - user B: first text after 0.935 s, done after 2.07 s
    - one GPU answers one chat at a time here; Ep 16 serves many users at once with vLLM
    

curl, the stream on the wire:

```
event: meta
data: {"prompt_tokens": 64, "dropped_messages": 0, "max_new_tokens": 6}

event: token
data: {"text": "This"}

event: token
data: {"text": " is"}

...

event: done
data: {"new_tokens": 6, "first_token_seconds": 0.03, "seconds": 0.184, "tokens_per_second": 32.5, "finish_reason": "length"}
```

## 2. The real model on a Colab T4

`notebooks/ep14_api_streaming.ipynb`, run on 20 Dec 2026 on a free Colab Tesla T4, serving Qwen3-4B-Instruct-2507 with the Ep 13 v2 adapter (read from Google Drive, merged, fp16). The answers are the model's own, mistakes included: see the notes after the report.

### api_report.py

    # Ep 14 API report
    
    ## 1. Health
    - status: ok
    - engine: hf
    - model: Qwen/Qwen3-4B-Instruct-2507
    - adapter: /content/Build-Your-Own-LLM/projects/dotnet-office-ai/adapters/v2
    - adapter_merged: True
    - precision: fp16
    - device: cuda
    - gpu: Tesla T4
    - load_seconds: 102.1
    - gpu_memory_gb: 8.11
    - context_length: 262144
    - max_context_tokens: 2048
    - api_keys_configured: True
    
    ## 2. API keys
    - no key: HTTP 401 Missing or wrong API key.
    - wrong key: HTTP 401 Missing or wrong API key.
    
    ## 3. A client tries to send its own system prompt
    - HTTP 422: Input should be 'user' or 'assistant'
    
    ## 4. One JSON answer vs a streamed answer (same question, greedy)
    Q: In two sentences, what is dependency injection in ASP.NET Core?
    A: Dependency injection is a design pattern where a class receives its dependencies from outside, instead of creating them itself, so the same class can be used in many places with different implementations.
    
    ASP.NET Core provides built-in support through `IServiceProvider`, which you register services in `Program.cs` and resolve with `builder.Services.BuildServiceProvider().GetService<T>()`.
    - JSON: the user sees nothing for 3.903 s, then the whole answer (71 tokens, 88 prompt tokens)
    - streamed: first text after 0.067 s, all done after 4.947 s, 14.3 tokens/s, 51 token events
    - same text both ways: True
    
    ## 5. More answers, streamed (sampling settings from the model card)
    Q: Write a C# method that checks if a string is a palindrome.
    A: A palindrome reads the same forwards and backwards, so compare the string with its reverse.
    A: 
    A: ```csharp
    A: public static bool IsPalindrome(string s)
    A: {
    A:     if (string.IsNullOrEmpty(s)) return true;
    A:     return s.SequenceEqual(s.Reverse());
    A: }
    A: ```
    A: 
    A: - `SequenceEqual` compares each character in order.
    A: - `Reverse()` returns an `IEnumerable<char>` that yields the characters in reverse.
    A: - This is case-sensitive and ignores whitespace and punctuation by default. For a robust version, normalise the string first.
    [first text after 0.067 s, 104 tokens, 17.6 tokens/s, stop]
    
    Q: What is the difference between WHERE and HAVING in SQL?
    A: `WHERE` filters rows before grouping, while `HAVING` filters groups after grouping.
    A: 
    A: - `WHERE` can use column names and aggregate functions like `SUM`, `COUNT`, `AVG`.
    A: - `HAVING` can only use aggregate functions.
    A: - Use `HAVING` when you want to keep only groups that meet a condition on a total, such as "show only departments with more than 10 employees".
    A: 
    A: ```sql
    A: SELECT Department, COUNT(*) AS EmployeeCount
    A: FROM Employees
    A: WHERE IsActive = 1
    A: GROUP BY Department
    A: HAVING COUNT(*) > 10;
    A: ```
    [first text after 0.229 s, 122 tokens, 15.6 tokens/s, stop]
    
    ## 6. The chat remembers (the client sends the history)
    - turn 1 answer: Create a class that inherits from `Hub<T>` and add endpoints with `MapHub<T>()` in the `Program.cs` endpoint map.
    
    ```csharp
    app.MapHub<OrderHub>("/orderhub");
    ```
    
    - Clients connect with `await hub.Client.ConnectAsync()`.
    - Clients send messages with `await hub.Client.SendAsync(...)`.
    - The server sends messages with `await hub.Clients.All.SendAsync(...)`.
    - turn 2 answer: The API is called OrderHub, and it uses ASP.NET Core SignalR.
    
    ## 7. History trimmed to the context window
    - sent 25 messages; the server kept 13, left out the oldest 12, prompt 1801 tokens (limit 2048 minus 96 for the answer)
    - answer: Cache invalidation is the process of removing or marking a cached item so it is not used when the data it represents has changed.
    - one message of 3,000 words: HTTP 413 Your message is too long: 3076 tokens with the system prompt, and the limit is 1664. Please shorten it.
    
    ## 8. The client hangs up after 5 pieces
    - closed after 0.29 s; the next request's first text came after 0.36 s (it did not wait for a 1,024-token answer)
    
    ## 9. Two users at the same time
    - user A: first text after 0.247 s, done after 8.17 s
    - user B: first text after 8.014 s, done after 13.76 s
    - one GPU answers one chat at a time here; Ep 16 serves many users at once with vLLM
    

### curl (first lines and the last event)

```
event: meta
data: {"prompt_tokens": 87, "dropped_messages": 0, "max_new_tokens": 60}

event: token
data: {"text": "A"}

event: token
data: {"text": " record"}

event: token
data: {"text": " is"}

...
event: done
data: {"new_tokens": 60, "first_token_seconds": 0.197, "seconds": 4.333, "tokens_per_second": 14.3, "finish_reason": "length"}

```

### client.py

    You: In two sentences, what is middleware in ASP.NET Core?
    AI:  Middleware is a component that processes HTTP requests and responses as they pass through the request pipeline, such as adding headers, authentication, or logging.
    
    ```csharp
    app.UseAuthentication();
    app.UseAuthorization();
    app.UseRouting();
    app.MapGet("/secret", () => "Secret");
    ```
    
    The order matters: later middleware runs after earlier middleware.
    [87 prompt tokens, 69 new tokens, first text after 0.228 s, 17.5 tokens/s, 0 old messages left out]
    
    Saved: chat-app/backend/outputs/client_last_chat.json

### What to notice

- Streaming: first text after 0.067 s against 3.9 s of nothing for the JSON reply; the same text both ways. 71 tokens came in 51 events (the streamer sends whole words).
- Speed 14.3 to 17.6 tokens/s with the merged adapter, about the base model's speed in Ep 11.
- Hanging up stops the GPU: the next request's first text came after 0.36 s.
- Two users: user B waited 8 s for user A. One GPU answers one chat at a time.
- The API does not make the model correct. Mistakes in these answers: a C# record is called a value type (it is a reference type unless declared `record struct`; Ep 13's fact check fc05), "WHERE can use aggregate functions" (it cannot), the memory test's first answer is about SignalR and uses a client method that does not exist, the DI answer resolves services with `BuildServiceProvider().GetService<T>()` instead of constructor injection, and the middleware example calls `UseRouting` after the auth middleware.
- An earlier run of the same notebook with the v1 adapter gave the same status codes and trimming (13 kept, 12 left out, 1,801 tokens), 13.2 to 16.9 tokens/s, and user B waited 7.5 s.

Tests: `pytest chat-app` gives 24 passed on a CPU. Quiz: `ep14-quiz.md` and `ep14-quiz-answers.md`.
