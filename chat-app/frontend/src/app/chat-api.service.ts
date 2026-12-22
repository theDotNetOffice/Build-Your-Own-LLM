import { Injectable, InjectionToken, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { ApiMessage, ChatEvent, DoneStats, HealthInfo } from './chat.models';
import { SseParser, SseEvent } from './sse-parser';

/**
 * Where the API is, as the browser sees it. '/api' goes to the Angular dev server, whose proxy
 * (proxy.conf.mjs) forwards it to FastAPI and adds the API key. Tests can provide another address.
 */
export const API_BASE_URL = new InjectionToken<string>('API_BASE_URL', {
  factory: () => '/api',
});

/** An error the screen can show as it is: a plain sentence, plus the HTTP status (0 = no response). */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

/**
 * Talks to our Ep 14 API. One job each:
 *   health()      is the server up, and which model does it serve?
 *   streamChat()  send the conversation, get the answer back event by event.
 */
@Injectable({ providedIn: 'root' })
export class ChatApiService {
  private readonly baseUrl = inject(API_BASE_URL);

  async health(): Promise<HealthInfo> {
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}/health`);
    } catch {
      throw cannotReachServer();
    }
    if (!response.ok) throw await errorFromResponse(response);
    return (await response.json()) as HealthInfo;
  }

  /**
   * Streams the answer to a conversation. Nothing is sent until someone subscribes.
   * Unsubscribing (the Stop button) aborts the request; the server notices the closed connection
   * and stops generating, so the GPU is free for the next person (we built that in Ep 14).
   */
  streamChat(messages: ApiMessage[]): Observable<ChatEvent> {
    return new Observable<ChatEvent>((subscriber) => {
      const abort = new AbortController();

      const run = async () => {
        let response: Response;
        try {
          response = await fetch(`${this.baseUrl}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
            body: JSON.stringify({ messages, stream: true }),
            signal: abort.signal,
          });
        } catch (err) {
          if (abort.signal.aborted) return;
          throw cannotReachServer();
        }
        if (!response.ok) throw await errorFromResponse(response);
        if (!response.body) throw new ApiError(0, 'The server sent an empty answer.');

        // read the body piece by piece, the moment each piece arrives
        const reader = response.body.getReader();
        const decoder = new TextDecoder(); // bytes -> text; {stream: true} keeps a letter that is split across chunks
        const parser = new SseParser();
        let finished = false;

        const handle = (events: SseEvent[]) => {
          for (const raw of events) {
            const event = toChatEvent(raw);
            if (!event) continue;
            if (event.type === 'error')
              throw new ApiError(200, `The model failed: ${event.detail}`);
            subscriber.next(event);
            if (event.type === 'done') finished = true;
          }
        };

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          handle(parser.push(decoder.decode(value, { stream: true })));
        }
        handle(parser.push(decoder.decode()));
        handle(parser.flush());
        if (!finished) throw new ApiError(0, 'The connection closed before the answer finished.');
        subscriber.complete();
      };

      run().catch((err) => {
        if (abort.signal.aborted) return; // the user pressed Stop: that is not an error
        subscriber.error(
          err instanceof ApiError ? err : new ApiError(0, String(err?.message ?? err)),
        );
      });

      return () => abort.abort(); // runs on unsubscribe
    });
  }
}

/** One SSE event -> one typed ChatEvent. Unknown event names are ignored, so a newer server can add some. */
export function toChatEvent(raw: SseEvent): ChatEvent | null {
  let data: Record<string, unknown>;
  try {
    data = JSON.parse(raw.data);
  } catch {
    return null;
  }
  switch (raw.event) {
    case 'meta':
      return {
        type: 'meta',
        promptTokens: Number(data['prompt_tokens'] ?? 0),
        droppedMessages: Number(data['dropped_messages'] ?? 0),
        maxNewTokens: Number(data['max_new_tokens'] ?? 0),
      };
    case 'token':
      return { type: 'token', text: String(data['text'] ?? '') };
    case 'done':
      return { type: 'done', stats: data as unknown as DoneStats };
    case 'error':
      return { type: 'error', detail: String(data['detail'] ?? 'unknown error') };
    default:
      return null;
  }
}

function cannotReachServer(): ApiError {
  return new ApiError(
    0,
    'Cannot reach the API server. Is it running? Start it with: python run_server.py',
  );
}

/** Turn an HTTP error into one plain sentence. FastAPI sends {"detail": "..."} (a list for 422). */
async function errorFromResponse(response: Response): Promise<ApiError> {
  let detail = '';
  try {
    const body = await response.json();
    detail = Array.isArray(body?.detail)
      ? body.detail.map((d: { msg?: string }) => d.msg).join('; ')
      : String(body?.detail ?? '');
  } catch {
    // not JSON: for example the dev server's own page when FastAPI is not running
  }
  switch (response.status) {
    case 401:
      return new ApiError(
        401,
        'The API key is missing or wrong. Set LLM_API_KEY to the key the server has in LLM_API_KEYS, then restart npm start.',
      );
    case 413:
      return new ApiError(
        413,
        detail || 'Your message is too long for the model. Please shorten it.',
      );
    case 422:
      return new ApiError(422, `The server refused the request: ${detail || 'invalid request'}`);
    case 503:
      return new ApiError(503, detail || 'The server is not ready yet. Try again in a moment.');
    default:
      if (response.status >= 500 && !detail) return cannotReachServer();
      return new ApiError(
        response.status,
        detail || `The server answered HTTP ${response.status}.`,
      );
  }
}
