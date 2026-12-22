# Ep 15 quiz: the chat app in Angular

10 questions. Choose one answer for each. The answer key is in `ep15-quiz-answers.md` (in the docs folder).

**1. Why does our app read the stream with `fetch()` and not with the browser's `EventSource`?**
A) EventSource cannot read JSON
B) EventSource can only send GET requests with no body and no custom headers, and `/chat` needs a POST with the conversation
C) fetch() is faster than EventSource
D) Angular does not support EventSource

**2. The network delivers these two chunks. What does `SseParser.push()` return after the first chunk?**
```
chunk 1:  event: token\ndata: {"text": " rec
chunk 2:  ord"}\n\n
```
A) One event with the text " rec"
B) An error, because the JSON is broken
C) Nothing yet: it keeps the half event in its buffer until the empty line arrives
D) Two events, one per line

**3. Where does the API key live while you run the app with `npm start`?**
A) In `chat-api.service.ts`, as a constant
B) In `localStorage`, so the user can change it
C) In `.env` or an environment variable, read by `proxy.conf.mjs`, which adds the Authorization header on the way to FastAPI
D) In the URL, as `?key=...`

**4. The user presses Stop while tokens arrive. What happens, in order?**
A) The app hides the answer, and the server keeps generating it
B) `unsubscribe()` runs, which aborts the fetch; the server sees the closed connection and stops generating
C) The app sends a second request to `/stop`
D) The browser closes the tab's network connection to every site

**5. A stopped answer stays on the screen. What does the app do with it when the user asks the next question?**
A) Sends it as an assistant message, so the model can finish it
B) Leaves it out of the history it sends, because the model should not build on half an answer
C) Deletes it from the screen
D) Sends it as a user message

**6. Why does the app show the answer with `{{ block.content }}` and not with `[innerHTML]`?**
A) innerHTML is slower
B) `{{ }}` always shows text as text, so even if the model writes `<script>` or HTML, nothing can run in the page
C) innerHTML does not work with signals
D) `{{ }}` adds Markdown formatting

**7. Which status shows the typing dots?**
A) `idle`
B) `waiting`: the question is sent and no token has arrived yet
C) `streaming`
D) `error`

**8. A user's message has 3,000 words. What does the screen show?**
A) Nothing: the request is dropped
B) A red banner with the server's own words (HTTP 413: too long, with the token count and the limit) and a Try again button
C) The first 384 words of an answer
D) A browser alert

**9. You refresh the page. Why are your chats still in the sidebar?**
A) The server saved them
B) `ConversationStore` saves every change to the browser's `localStorage` and loads it when the app starts
C) Angular keeps signals after a refresh
D) The proxy caches them

**10. The badge at the top right says "Fake engine: fixed text, no model". What does that tell you?**
A) The model is broken
B) The API runs with `LLM_ENGINE=fake`, so the answers are fixed text and no model wrote them; the app reads this from `/health`
C) The adapter was not found
D) The API key is wrong
