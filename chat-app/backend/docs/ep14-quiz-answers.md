# Ep 14 quiz: answer key

**1. B) Load once, share everywhere.** On the Colab T4 the first start took 102 seconds (about a minute of download, about 30 seconds to move the weights) and the model used 8.11 GB. Inside a request, every user would wait that long and two users would run out of memory. Request functions can use PyTorch (A); both run in the same process (C). One shared copy is the point, not a copy per user (D).

**2. C) No extra work per token.** Merging adds the scaled B·A into each weight once, so the served model is a normal model: 14 to 17.6 tokens/s, about the base model's speed in Ep 11. The download is the same (A). Merging does not change what the adapter learned (B). After merging, the adapter can no longer be switched off (D).

**3. C) 422.** The `Message` schema allows only `user` and `assistant`, so Pydantic refuses the request before our code runs. The real run got: "Input should be 'user' or 'assistant'". The server's own system prompt always goes first (A, B). The key was not the problem (D).

**4. B) An empty line.** SSE is plain text: `event:` and `data:` lines, then an empty line ends the event. The JSON brace is only inside the data (A). The next event starts after the empty line (C). The response stays open for many events (D).

**5. B) The status was already sent.** HTTP sends the status code before the body. Once the first event has gone out with status 200, an error can only be reported in the stream. SSE responses do have a status code (A), browsers do not ignore 500 (C), and FastAPI can return 500 before a stream starts (D).

**6. B) Whole words.** `TextIteratorStreamer` holds text until a word is complete, so a word or a multi-byte character is never cut in half. Nothing was lost (A, D): the streamed text was exactly the same as the JSON answer. The client prints events as they come (C).

**7. C) 413.** The budget is 2,048 − 384 = 1,664 tokens for the prompt. With only the newest message left there is nothing more to drop, so the server refuses clearly instead of answering half a question (A). The system prompt is never dropped (B), and 0 new tokens would be no answer (D).

**8. B) Oldest first.** The newest messages matter most for the next answer. The kept history also never starts with an assistant answer whose question was dropped. In the real run, 25 messages became 13, with a prompt of 1,801 tokens.

**9. C) Timing attacks.** `==` stops at the first wrong character, so a key that starts correctly is rejected a tiny bit later. `compare_digest` removes that signal. It is not about speed (A) or expiry (B); `==` can compare bytes (D).

**10. B) One GPU, one answer at a time.** A lock queues requests so two answers do not fight for GPU memory, so user B waited for user A's 8-second answer. HTTPS (A), keys (C) and trimming (D) take milliseconds. vLLM in Ep 16 batches many chats on the same GPU.
