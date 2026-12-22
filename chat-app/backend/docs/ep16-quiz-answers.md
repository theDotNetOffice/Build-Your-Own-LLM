# Ep 16 quiz: answer key

**1. B.** The causal mask means a token only looks at itself and earlier tokens, so a token added later cannot change an earlier token's keys and values. A is wrong: the weights do not change while generating. C is wrong: every token has its own keys and values. D is wrong: the cache stores keys and values, not answers.

**2. B.** The prompt goes through once (8 positions), then each new token except the last is fed back once (247): 8 + 247 = 255. D (32,612) is the number WITHOUT the cache, where every step runs the whole text again.

**3. C.** Positions start at 0, so tokens 0 to 39 are in the cache and the next one is at position 40. Giving it position 0 (A) would make the model treat every new token as the first word of the text.

**4. C.** A GPU runs many positions in parallel, so the old way costs little extra per step, while our cached code still starts several hundred tiny GPU jobs per token. The cache pays off on a GPU when each step is big: billions of weights and thousands of tokens. A and B are wrong: it was the same trained model, with the same tokens both ways. D is wrong: GPUs store KV caches all the time.

**5. C.** 2 x 36 x 8 x 128 x 2 bytes = 147,456 bytes (144 KB) per token; x 2,048 tokens = about 288 MB. That is why the cache, not the weights, limits how many chats fit on one GPU.

**6. B.** 4-bit saves memory (3.0 GB instead of 8.11 GB on our T4). It is slower because the weights are unpacked to 16 bits for every multiply. C is wrong: 4-bit is a little less exact, not more. D is unrelated.

**7. A.** Continuous batching uses the GPU's spare power: one step makes a token for every chat, and new chats join at the next step. B and C are wrong: it was the same model and our API still added the system prompt. D is wrong: vLLM does not reuse old answers.

**8. C.** The limiter counts each key's requests in the last 60 seconds; the sixth is over the limit, so it gets 429 and Retry-After says how many seconds to wait. A is for a missing or wrong key, B for a message too long for the context window.

**9. B.** Qwen's tokenizer turns that exact text into its real special token, so a user could fake a system message. Breaking the marker keeps the letters but removes the special meaning. A is the mistake this check fixes. C and D do not happen.

**10. B.** api and vllm are only on Docker's private network, so every visitor passes nginx (per-IP limits) and the API (key and per-key limits), and nginx adds the key on the server. C is the opposite of what happens. A and D are unrelated.
