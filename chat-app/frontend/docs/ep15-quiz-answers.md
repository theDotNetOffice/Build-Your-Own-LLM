# Ep 15 quiz: answer key

**1. B) GET only.** EventSource opens a GET request and cannot send a body or an Authorization header. Our `/chat` is a POST with the whole conversation in its body, so we use fetch(), read `response.body` piece by piece and parse the events ourselves. EventSource can carry JSON in its data lines (A), it is not slower or faster in any way that matters (C), and Angular has nothing against it (D).

**2. C) Nothing yet.** An SSE event ends with an empty line. The parser keeps " rec in its buffer, and when chunk 2 brings `ord"}` and the empty line, it returns one event with " record". Real networks cut chunks anywhere, which is why the unit test feeds the parser 7-character chunks. It never parses half an event (A, B), and lines are not events (D).

**3. C) `.env` and the proxy.** Anything in the Angular code is sent to every browser that opens the page, so a key there (A) is a key for everyone. localStorage (B) and the URL (D) are just as visible. The end-to-end test checks that no key and no "Bearer" text is in the JavaScript the browser gets.

**4. B) Unsubscribe, abort, the server stops.** The Observable's teardown calls `AbortController.abort()`, fetch closes the connection, and the Ep 14 server's `finally` sets its stop event. In the end-to-end run, nothing more arrived after Stop and the next question's first text came after 0.04 s. Hiding the answer while the server goes on (A) would waste the GPU; there is no `/stop` endpoint (C); other sites are not touched (D).

**5. B) Left out.** `historyForApi()` sends only finished messages. A half answer would make the model continue a broken sentence or treat it as complete. The stopped text stays on the screen with the note "Stopped. This answer is not sent back to the model."

**6. B) Text stays text.** A model's output is not trusted input: a prompt can trick it into writing HTML. Angular's interpolation escapes everything, so `<script>` shows as the characters `<script>`. That is why `splitIntoBlocks()` only finds ``` fences and does no Markdown-to-HTML. Speed (A), signals (C) and Markdown (D) are not the reason.

**7. B) `waiting`.** After Send, the server first reads the prompt (time to first token). The dots show that something is happening. With the first token the status becomes `streaming` (C) and the dots give way to the growing text and the cursor.

**8. B) The server's words.** The fake engine's count was 3,058 tokens against a limit of 1,664, and the server answered 413. The service turns the HTTP error into a sentence, and the banner shows it with Try again. Nothing is answered (C), and the app never uses `alert()` (D).

**9. B) localStorage.** Every change goes through `ConversationStore.update()`, which saves the list; the constructor loads it again. The chats stay in this browser only: the server keeps nothing (A), signals live only in memory (C), and the proxy only forwards requests (D).

**10. B) Fake engine.** The app calls `/health` at start-up and shows what it says. Being honest about what answers is part of the UI, just like the disclaimer under the input box. A missing adapter (C) or a wrong key (D) would show different messages.
