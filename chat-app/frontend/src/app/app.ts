import { Component, computed, inject, signal } from '@angular/core';
import { ApiError, ChatApiService } from './chat-api.service';
import { HealthInfo } from './chat.models';
import { ChatService } from './chat.service';
import { Composer } from './composer';
import { ConversationList } from './conversation-list';
import { ConversationStore } from './conversation.store';
import { MessageList } from './message-list';

/** The page: saved chats on the left, the open chat on the right. */
@Component({
  selector: 'app-root',
  imports: [ConversationList, MessageList, Composer],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  protected readonly chat = inject(ChatService);
  protected readonly store = inject(ConversationStore);
  private readonly api = inject(ChatApiService);

  protected readonly health = signal<HealthInfo | null>(null);
  protected readonly healthError = signal<string | null>(null);

  /** The badge in the top bar says honestly what is answering. */
  protected readonly modelLabel = computed(() => {
    const h = this.health();
    if (!h) return this.healthError() ? 'API not reachable' : 'Connecting…';
    if (h.engine === 'fake') return 'Fake engine: fixed text, no model';
    const adapter = h.adapter ? ` + adapter ${h.adapter.split(/[\\/]/).pop()}` : ' (no adapter)';
    return `${h.model}${adapter}`;
  });

  constructor() {
    void this.checkHealth();
  }

  protected async checkHealth(): Promise<void> {
    this.healthError.set(null);
    try {
      this.health.set(await this.api.health());
    } catch (err) {
      this.health.set(null);
      this.healthError.set(err instanceof ApiError ? err.message : 'Cannot reach the API server.');
    }
  }
}
