import { Injectable, computed, signal } from '@angular/core';
import { ChatMessage, Conversation } from './chat.models';

/** localStorage key. The ".v1" lets a later version change the saved shape without reading old data wrongly. */
export const STORAGE_KEY = 'dotnet-office-chat.conversations.v1';
const TITLE_LENGTH = 40;

/**
 * Every conversation, kept in Angular signals and saved in the browser's localStorage,
 * so the chats are still there after a page refresh. Nothing is sent to a server:
 * the saved chats stay on this computer, in this browser.
 */
@Injectable({ providedIn: 'root' })
export class ConversationStore {
  private readonly all = signal<Conversation[]>(load());
  private readonly activeId = signal<string | null>(this.all()[0]?.id ?? null);

  /** Newest first, for the sidebar. Two chats changed in the same millisecond: the later-made one first. */
  readonly conversations = computed(() =>
    this.all()
      .map((c, index) => ({ c, index }))
      .sort((a, b) => b.c.updatedAt - a.c.updatedAt || b.index - a.index)
      .map(({ c }) => c),
  );
  readonly active = computed(() => this.all().find((c) => c.id === this.activeId()) ?? null);

  /** Start an empty chat. The empty one is only saved once it has a first message. */
  newConversation(): void {
    this.activeId.set(null);
  }

  select(id: string): void {
    if (this.all().some((c) => c.id === id)) this.activeId.set(id);
  }

  delete(id: string): void {
    this.update((list) => list.filter((c) => c.id !== id));
    if (this.activeId() === id) this.activeId.set(this.conversations()[0]?.id ?? null);
  }

  /** Add a message to the open chat (making the chat first if needed). Returns the chat's id. */
  addMessage(message: ChatMessage): string {
    let id = this.activeId();
    if (!id || !this.all().some((c) => c.id === id)) {
      const now = Date.now();
      const conversation: Conversation = {
        id: newId(),
        title: makeTitle(message.content),
        createdAt: now,
        updatedAt: now,
        messages: [],
      };
      id = conversation.id;
      this.update((list) => [...list, conversation]);
      this.activeId.set(id);
    }
    this.updateConversation(id, (c) => ({ ...c, messages: [...c.messages, message] }));
    return id;
  }

  /** Change one message, for example to add the next token of an answer. */
  updateMessage(
    conversationId: string,
    messageId: string,
    change: (m: ChatMessage) => ChatMessage,
  ): void {
    this.updateConversation(conversationId, (c) => ({
      ...c,
      messages: c.messages.map((m) => (m.id === messageId ? change(m) : m)),
    }));
  }

  removeMessage(conversationId: string, messageId: string): void {
    this.updateConversation(conversationId, (c) => ({
      ...c,
      messages: c.messages.filter((m) => m.id !== messageId),
    }));
  }

  private updateConversation(id: string, change: (c: Conversation) => Conversation): void {
    this.update((list) =>
      list.map((c) => (c.id === id ? { ...change(c), updatedAt: Date.now() } : c)),
    );
  }

  private update(change: (list: Conversation[]) => Conversation[]): void {
    this.all.update(change);
    save(this.all());
  }
}

/** The first words of the first question become the chat's title in the sidebar. */
export function makeTitle(text: string): string {
  const oneLine = text.replace(/\s+/g, ' ').trim();
  return oneLine.length > TITLE_LENGTH
    ? oneLine.slice(0, TITLE_LENGTH - 1).trimEnd() + '…'
    : oneLine || 'New chat';
}

export function newId(): string {
  return crypto.randomUUID();
}

function load(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const list = raw ? (JSON.parse(raw) as Conversation[]) : [];
    if (!Array.isArray(list)) return [];
    // an answer that was still streaming when the page closed can never finish now
    return list.map((c) => ({
      ...c,
      messages: c.messages.map((m) =>
        m.status === 'streaming' ? { ...m, status: 'stopped' as const } : m,
      ),
    }));
  } catch {
    return []; // broken or old data: start fresh rather than crash
  }
}

function save(list: Conversation[]): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
  } catch {
    // storage full or blocked (private window): the chat still works, it just is not saved
  }
}
