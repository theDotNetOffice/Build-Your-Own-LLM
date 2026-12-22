import { TestBed } from '@angular/core/testing';
import { firstValueFrom, toArray } from 'rxjs';
import { ApiError, ChatApiService } from './chat-api.service';
import { ChatEvent } from './chat.models';
import { DONE, jsonResponse, sseEvent, streamResponse } from './testing';

describe('ChatApiService', () => {
  let api: ChatApiService;
  const fetchMock = vi.fn();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
    api = TestBed.inject(ChatApiService);
  });
  afterEach(() => vi.unstubAllGlobals());

  const messages = [{ role: 'user' as const, content: 'What is a record in C#?' }];

  it('POSTs the conversation to /api/chat and emits meta, every token, then done', async () => {
    const wire =
      sseEvent('meta', { prompt_tokens: 64, dropped_messages: 0, max_new_tokens: 384 }) +
      sseEvent('token', { text: 'A' }) +
      sseEvent('token', { text: ' record' }) +
      sseEvent('token', { text: ' is' }) +
      sseEvent('done', DONE);
    // cut the wire into 7-character chunks: events arrive split in the middle, like on a real network
    const chunks = wire.match(/[\s\S]{1,7}/g)!;
    fetchMock.mockResolvedValue(streamResponse(chunks));

    const events = await firstValueFrom(api.streamChat(messages).pipe(toArray()));

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/chat');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ messages, stream: true });
    expect(init.headers.Authorization).toBeUndefined(); // the key is added by the dev-server proxy, never here
    expect(events).toEqual<ChatEvent[]>([
      { type: 'meta', promptTokens: 64, droppedMessages: 0, maxNewTokens: 384 },
      { type: 'token', text: 'A' },
      { type: 'token', text: ' record' },
      { type: 'token', text: ' is' },
      { type: 'done', stats: DONE },
    ]);
  });

  it('turns a 401 into a sentence about the API key', async () => {
    fetchMock.mockResolvedValue(jsonResponse(401, { detail: 'Missing or wrong API key.' }));
    const error = await firstValueFrom(api.streamChat(messages)).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(401);
    expect(error.message).toContain('LLM_API_KEY');
  });

  it("shows the server's own words for a 413 (message too long)", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(413, { detail: 'Your message is too long: 3058 tokens.' }),
    );
    const error = await firstValueFrom(api.streamChat(messages)).catch((e) => e);
    expect(error.status).toBe(413);
    expect(error.message).toBe('Your message is too long: 3058 tokens.');
  });

  it('joins the messages of a 422 validation error', async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(422, { detail: [{ msg: "Input should be 'user' or 'assistant'" }] }),
    );
    const error = await firstValueFrom(api.streamChat(messages)).catch((e) => e);
    expect(error.message).toBe(
      "The server refused the request: Input should be 'user' or 'assistant'",
    );
  });

  it('says the server is not running when fetch itself fails', async () => {
    fetchMock.mockRejectedValue(new TypeError('Failed to fetch'));
    const error = await firstValueFrom(api.streamChat(messages)).catch((e) => e);
    expect(error.status).toBe(0);
    expect(error.message).toContain('Cannot reach the API server');
  });

  it('reports an error event sent in the middle of a stream', async () => {
    fetchMock.mockResolvedValue(
      streamResponse([
        sseEvent('token', { text: 'Hi' }),
        sseEvent('error', { detail: 'CUDA out of memory' }),
      ]),
    );
    const error = await firstValueFrom(api.streamChat(messages).pipe(toArray())).catch((e) => e);
    expect(error.message).toBe('The model failed: CUDA out of memory');
  });

  it('reports a stream that ends without its done event', async () => {
    fetchMock.mockResolvedValue(streamResponse([sseEvent('token', { text: 'Hi' })]));
    const error = await firstValueFrom(api.streamChat(messages).pipe(toArray())).catch((e) => e);
    expect(error.message).toContain('closed before the answer finished');
  });

  it('aborts the HTTP request when the subscriber unsubscribes (the Stop button)', async () => {
    let signal: AbortSignal | undefined;
    fetchMock.mockImplementation((_url: string, init: RequestInit) => {
      signal = init.signal ?? undefined;
      return new Promise(() => {}); // never answers
    });
    const subscription = api.streamChat(messages).subscribe();
    await Promise.resolve();
    expect(signal?.aborted).toBe(false);
    subscription.unsubscribe();
    expect(signal?.aborted).toBe(true);
  });

  it('health() returns what /health says', async () => {
    const info = {
      status: 'ok',
      engine: 'fake',
      model: 'none (fixed text)',
      adapter: null,
      max_context_tokens: 2048,
      api_keys_configured: true,
    };
    fetchMock.mockResolvedValue(jsonResponse(200, info));
    expect(await api.health()).toEqual(info);
    expect(fetchMock.mock.calls[0][0]).toBe('/api/health');
  });
});
