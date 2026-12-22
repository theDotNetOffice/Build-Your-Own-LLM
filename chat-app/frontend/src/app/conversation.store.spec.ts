import { TestBed } from '@angular/core/testing';
import { ChatMessage } from './chat.models';
import { ConversationStore, STORAGE_KEY, makeTitle } from './conversation.store';

function msg(
  role: 'user' | 'assistant',
  content: string,
  status: ChatMessage['status'] = 'done',
): ChatMessage {
  return { id: crypto.randomUUID(), role, content, status, createdAt: Date.now() };
}

describe('ConversationStore', () => {
  beforeEach(() => localStorage.clear());

  it('makes a chat on the first message, titled with the question, and saves it', () => {
    const store = TestBed.inject(ConversationStore);
    expect(store.active()).toBeNull();
    const id = store.addMessage(msg('user', 'What is a record in C#?'));
    expect(store.active()?.id).toBe(id);
    expect(store.active()?.title).toBe('What is a record in C#?');
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY)!);
    expect(saved[0].messages[0].content).toBe('What is a record in C#?');
  });

  it('loads saved chats after a page refresh, and marks an answer that was streaming as stopped', () => {
    const half = msg('assistant', 'A record is', 'streaming');
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify([
        {
          id: 'c1',
          title: 'Old chat',
          createdAt: 1,
          updatedAt: 1,
          messages: [msg('user', 'Hi'), half],
        },
      ]),
    );
    const store = TestBed.inject(ConversationStore);
    expect(store.conversations().map((c) => c.title)).toEqual(['Old chat']);
    expect(store.active()?.messages[1].status).toBe('stopped');
  });

  it('starts fresh when the saved data is broken', () => {
    localStorage.setItem(STORAGE_KEY, '{not json');
    expect(TestBed.inject(ConversationStore).conversations()).toEqual([]);
  });

  it('new chat, select and delete', () => {
    const store = TestBed.inject(ConversationStore);
    const first = store.addMessage(msg('user', 'First question'));
    store.newConversation();
    expect(store.active()).toBeNull();
    const second = store.addMessage(msg('user', 'Second question'));
    expect(second).not.toBe(first);
    expect(store.conversations().map((c) => c.title)).toEqual([
      'Second question',
      'First question',
    ]);
    store.select(first);
    expect(store.active()?.id).toBe(first);
    store.delete(first);
    expect(store.active()?.id).toBe(second);
    expect(JSON.parse(localStorage.getItem(STORAGE_KEY)!).length).toBe(1);
  });

  it('updates one message, for example the next token', () => {
    const store = TestBed.inject(ConversationStore);
    const answer = msg('assistant', 'A', 'streaming');
    const id = store.addMessage(msg('user', 'Q'));
    store.addMessage(answer);
    store.updateMessage(id, answer.id, (m) => ({ ...m, content: m.content + ' record' }));
    expect(store.active()?.messages[1].content).toBe('A record');
  });

  it('makeTitle keeps the first 40 characters on one line', () => {
    expect(makeTitle('  How does\n dependency injection work in ASP.NET Core?  ')).toBe(
      'How does dependency injection work in A…',
    );
    expect(makeTitle('   ')).toBe('New chat');
  });
});
