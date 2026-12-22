import { TestBed } from '@angular/core/testing';
import { Observable, Subject } from 'rxjs';
import { ApiError, ChatApiService } from './chat-api.service';
import { ApiMessage, ChatEvent } from './chat.models';
import { ChatService, historyForApi } from './chat.service';
import { ConversationStore } from './conversation.store';
import { DONE } from './testing';

/** A stand-in for the API: each streamChat() call gives us a Subject we push events into by hand. */
class FakeApi {
  calls: { messages: ApiMessage[]; events: Subject<ChatEvent>; unsubscribed: boolean }[] = [];
  streamChat(messages: ApiMessage[]): Observable<ChatEvent> {
    const call = { messages, events: new Subject<ChatEvent>(), unsubscribed: false };
    this.calls.push(call);
    return new Observable<ChatEvent>((sub) => {
      const s = call.events.subscribe(sub);
      return () => {
        call.unsubscribed = true;
        s.unsubscribe();
      };
    });
  }
  get last() {
    return this.calls.at(-1)!;
  }
}

describe('ChatService', () => {
  let chat: ChatService;
  let store: ConversationStore;
  let api: FakeApi;

  beforeEach(() => {
    localStorage.clear();
    api = new FakeApi();
    TestBed.configureTestingModule({ providers: [{ provide: ChatApiService, useValue: api }] });
    chat = TestBed.inject(ChatService);
    store = TestBed.inject(ConversationStore);
  });

  const answer = () => store.active()!.messages.at(-1)!;

  it('waiting -> streaming -> idle, with the answer growing token by token', () => {
    chat.send('  What is a record?  ');
    expect(api.last.messages).toEqual([{ role: 'user', content: 'What is a record?' }]);
    expect(chat.status()).toBe('waiting');
    expect(answer()).toMatchObject({ role: 'assistant', content: '', status: 'streaming' });

    api.last.events.next({ type: 'meta', promptTokens: 60, droppedMessages: 0, maxNewTokens: 384 });
    api.last.events.next({ type: 'token', text: 'A' });
    expect(chat.status()).toBe('streaming');
    api.last.events.next({ type: 'token', text: ' record' });
    expect(answer().content).toBe('A record');

    api.last.events.next({ type: 'done', stats: DONE });
    api.last.events.complete();
    expect(chat.status()).toBe('idle');
    expect(answer()).toMatchObject({ content: 'A record', status: 'done', stats: DONE });
  });

  it('sends the whole conversation, so the model remembers earlier turns', () => {
    chat.send('My API is called OrderHub.');
    api.last.events.next({ type: 'token', text: 'Nice.' });
    api.last.events.next({ type: 'done', stats: DONE });
    api.last.events.complete();
    chat.send('What is my API called?');
    expect(api.last.messages).toEqual([
      { role: 'user', content: 'My API is called OrderHub.' },
      { role: 'assistant', content: 'Nice.' },
      { role: 'user', content: 'What is my API called?' },
    ]);
  });

  it('ignores a second question while an answer is still coming', () => {
    chat.send('First');
    chat.send('Second');
    expect(api.calls.length).toBe(1);
  });

  it('Stop unsubscribes (which aborts the request) and keeps the text so far', () => {
    chat.send('Explain LINQ');
    api.last.events.next({ type: 'token', text: 'LINQ is' });
    chat.stop();
    expect(api.last.unsubscribed).toBe(true);
    expect(chat.status()).toBe('idle');
    expect(answer()).toMatchObject({ content: 'LINQ is', status: 'stopped' });
  });

  it('shows the error, and Try again asks once more with the same history', () => {
    chat.send('Hello');
    api.last.events.error(new ApiError(401, 'The API key is missing or wrong.'));
    expect(chat.error()).toBe('The API key is missing or wrong.');
    expect(answer().status).toBe('error');

    chat.retry();
    expect(api.calls.length).toBe(2);
    expect(api.last.messages).toEqual([{ role: 'user', content: 'Hello' }]);
    expect(chat.error()).toBeNull();
    expect(store.active()!.messages.length).toBe(2); // the failed answer was replaced, not kept
  });

  it('tells the user when the server left old messages out', () => {
    chat.send('Hello');
    api.last.events.next({
      type: 'meta',
      promptTokens: 1800,
      droppedMessages: 12,
      maxNewTokens: 384,
    });
    expect(chat.notice()).toContain('12 older messages were left out');
  });

  it('refuses a message longer than the API allows, before sending it', () => {
    chat.send('x'.repeat(20001));
    expect(api.calls.length).toBe(0);
    expect(chat.error()).toContain('limit is 20000');
  });

  it('new chat and deleting the open chat stop a running answer', () => {
    chat.send('Hello');
    const id = store.active()!.id;
    chat.remove(id);
    expect(api.last.unsubscribed).toBe(true);
    expect(store.conversations()).toEqual([]);
    chat.send('Again');
    chat.newConversation();
    expect(api.last.unsubscribed).toBe(true);
    expect(store.active()).toBeNull();
  });
});

describe('historyForApi', () => {
  it('leaves out stopped, failed and empty answers', () => {
    const m = (
      role: 'user' | 'assistant',
      content: string,
      status: 'done' | 'stopped' | 'error' | 'streaming',
    ) => ({
      id: content,
      role,
      content,
      status,
      createdAt: 0,
    });
    expect(
      historyForApi([
        m('user', 'Q1', 'done'),
        m('assistant', 'half', 'stopped'),
        m('user', 'Q2', 'done'),
        m('assistant', 'broken', 'error'),
        m('user', 'Q3', 'done'),
      ]),
    ).toEqual([
      { role: 'user', content: 'Q1' },
      { role: 'user', content: 'Q2' },
      { role: 'user', content: 'Q3' },
    ]);
  });
});
