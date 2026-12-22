import { Injectable, computed, inject, signal } from '@angular/core';
import { Subscription } from 'rxjs';
import { ApiError, ChatApiService } from './chat-api.service';
import { ApiMessage, ChatMessage } from './chat.models';
import { ConversationStore, newId } from './conversation.store';

/** The API takes at most 64 messages; it trims further by tokens to fit the context window. */
export const MAX_HISTORY_MESSAGES = 64;
/** The API's limit for one message (schemas.py), so we stop a too-long message before sending it. */
export const MAX_MESSAGE_CHARS = 20000;

/**
 * idle      nothing is happening, the user can type
 * waiting   the question is sent, no token yet (the model reads the prompt): show the typing dots
 * streaming tokens are arriving: show them one by one, offer Stop
 */
export type ChatStatus = 'idle' | 'waiting' | 'streaming';

/** Sends a question, streams the answer into the open conversation, and lets the user stop it. */
@Injectable({ providedIn: 'root' })
export class ChatService {
  private readonly api = inject(ChatApiService);
  private readonly store = inject(ConversationStore);
  private running: {
    subscription: Subscription;
    conversationId: string;
    messageId: string;
  } | null = null;

  readonly status = signal<ChatStatus>('idle');
  readonly busy = computed(() => this.status() !== 'idle');
  /** A sentence for the red banner, or null. */
  readonly error = signal<string | null>(null);
  /** A sentence for the grey note, for example when old messages were left out. */
  readonly notice = signal<string | null>(null);

  send(text: string): void {
    const content = text.trim();
    if (!content || this.busy()) return;
    if (content.length > MAX_MESSAGE_CHARS) {
      this.error.set(
        `Your message has ${content.length} characters; the limit is ${MAX_MESSAGE_CHARS}. Please shorten it.`,
      );
      return;
    }
    const conversationId = this.store.addMessage(message('user', content, 'done'));
    this.answer(conversationId);
  }

  /** The Stop button. Unsubscribing aborts the HTTP request, and the server stops generating. */
  stop(): void {
    if (!this.running) return;
    const { subscription, conversationId, messageId } = this.running;
    this.running = null;
    subscription.unsubscribe();
    this.store.updateMessage(conversationId, messageId, (m) => ({ ...m, status: 'stopped' }));
    this.status.set('idle');
  }

  /** After an error: remove the failed answer and ask again with the same history. */
  retry(): void {
    const conversation = this.store.active();
    const last = conversation?.messages.at(-1);
    if (!conversation || this.busy()) return;
    if (last?.role === 'assistant' && last.status === 'error')
      this.store.removeMessage(conversation.id, last.id);
    if (this.store.active()?.messages.at(-1)?.role === 'user') this.answer(conversation.id);
  }

  newConversation(): void {
    this.stop();
    this.error.set(null);
    this.notice.set(null);
    this.store.newConversation();
  }

  select(id: string): void {
    this.stop();
    this.error.set(null);
    this.notice.set(null);
    this.store.select(id);
  }

  /** Delete a saved chat (stopping its answer first if it is still streaming). */
  remove(id: string): void {
    if (this.running?.conversationId === id) this.stop();
    this.store.delete(id);
  }

  private answer(conversationId: string): void {
    const history = historyForApi(this.store.active()?.messages ?? []);
    const reply = message('assistant', '', 'streaming');
    this.store.addMessage(reply);
    this.error.set(null);
    this.notice.set(null);
    this.status.set('waiting');

    const subscription = this.api.streamChat(history).subscribe({
      next: (event) => {
        switch (event.type) {
          case 'meta':
            if (event.droppedMessages > 0) {
              this.notice.set(
                `${event.droppedMessages} older message${event.droppedMessages === 1 ? ' was' : 's were'} left out, ` +
                  'so the chat fits in what the model can read at once.',
              );
            }
            break;
          case 'token':
            this.status.set('streaming');
            this.store.updateMessage(conversationId, reply.id, (m) => ({
              ...m,
              content: m.content + event.text,
            }));
            break;
          case 'done':
            this.store.updateMessage(conversationId, reply.id, (m) => ({
              ...m,
              content: m.content.trim(),
              status: 'done',
              stats: event.stats,
            }));
            break;
        }
      },
      error: (err: unknown) => {
        this.running = null;
        this.store.updateMessage(conversationId, reply.id, (m) => ({ ...m, status: 'error' }));
        this.error.set(
          err instanceof ApiError ? err.message : 'Something went wrong. Please try again.',
        );
        this.status.set('idle');
      },
      complete: () => {
        this.running = null;
        this.status.set('idle');
      },
    });
    // a stream can end inside subscribe() (for example a test's instant reply); only keep it if still running
    if (this.status() !== 'idle')
      this.running = { subscription, conversationId, messageId: reply.id };
  }
}

/**
 * What we send back to the API: the finished messages, oldest first, the last ones only.
 * A stopped or failed answer is left out, because the model should not build on half an answer.
 */
export function historyForApi(messages: ChatMessage[]): ApiMessage[] {
  return messages
    .filter((m) => m.status === 'done' && m.content.trim() !== '')
    .map(({ role, content }) => ({ role, content }))
    .slice(-MAX_HISTORY_MESSAGES);
}

function message(
  role: ChatMessage['role'],
  content: string,
  status: ChatMessage['status'],
): ChatMessage {
  return { id: newId(), role, content, status, createdAt: Date.now() };
}
