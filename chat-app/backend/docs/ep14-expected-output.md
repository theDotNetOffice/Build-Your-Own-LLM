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

Tests: `pytest chat-app` gives 24 passed on a CPU.

## 2. The real model on a Colab T4

Pending: the numbers from `notebooks/ep14_api_streaming.ipynb` go here after the Colab run.
