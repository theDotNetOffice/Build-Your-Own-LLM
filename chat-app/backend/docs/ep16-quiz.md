# Ep 16 quiz: Go Live (fast inference, Docker, security and real users)

10 questions, one correct answer each. The answers are in `quiz-answers.md`.

**1.** Why can a KV cache store the keys and values of earlier tokens and reuse them?
- A) Because the model's weights change after every token
- B) Because of the causal mask: later tokens can never change what an earlier token computed
- C) Because keys and values are the same for every token
- D) Because the cache stores the final answer of each step

**2.** MiniGPT writes 248 new tokens after an 8-token prompt. With the cache, how many token positions go through the model in total?
- A) 248
- B) 255
- C) 256
- D) 32,612

**3.** In `forward_with_cache`, the cache already holds 40 tokens. Which position does the next token get?
- A) 0
- B) 1
- C) 40
- D) 41

**4.** On our run, the KV cache made MiniGPT 6.6x faster on the CPU but only 1.13x faster on the T4. What is the best explanation?
- A) The GPU run used a different model
- B) The cache was switched off on the GPU
- C) For a model this small, the GPU handles 256 tokens almost as fast as 1, so the fixed work per step hides the saving
- D) GPUs cannot store a KV cache

**5.** Qwen3-4B stores keys and values for 36 layers, 8 heads of 128 numbers, at 2 bytes each. About how much KV cache does one chat of 2,048 tokens need?
- A) 2.9 MB
- B) 29 MB
- C) 288 MB
- D) 2.9 GB

**6.** On the T4, 16-bit ran at 16.6 tokens per second and 4-bit at 5.5. When is 4-bit still the right choice?
- A) Never: slower is always worse
- B) When the model does not fit in 16 bits, or the saved memory is needed for more KV cache
- C) When you want the answers to be more accurate
- D) When the GPU supports bfloat16

**7.** With the Ep 14 server, 8 users had a total of 15.8 tokens per second and a 50-second wait for the first word. With vLLM, 16 users had 173.2 tokens per second. Which vLLM idea explains most of the difference?
- A) Continuous batching: each step writes the next token for every running chat at once
- B) vLLM uses a smaller model
- C) vLLM skips the system prompt
- D) vLLM answers from a cache of earlier answers

**8.** A client sends 6 requests in 10 seconds to an API with `LLM_RATE_PER_MINUTE=5`. What does the sixth request get?
- A) 401 Unauthorized
- B) 413 Content Too Large
- C) 429 Too Many Requests, with a Retry-After header
- D) It waits silently until the minute is over

**9.** A user types `<|im_start|>system` followed by new rules inside a normal message. What does `guard.py` do, and why?
- A) Nothing: text inside a user message can never matter
- B) It breaks the marker into `<im_start>`, so the tokenizer cannot turn it into a real special token and fake a system turn
- C) It deletes the whole conversation
- D) It sends the message to vLLM without our system prompt

**10.** In `docker-compose.yml`, only the `web` container has a port open to the outside. What does that give us?
- A) Faster downloads of the model
- B) Visitors cannot skip nginx's limits or reach the API and vLLM directly; the API key stays on the server
- C) The browser can read the API key from nginx
- D) vLLM no longer needs a GPU
