import {
  Component,
  ElementRef,
  afterRenderEffect,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';
import { ChatMessage } from './chat.models';
import { ChatStatus } from './chat.service';
import { MessageBlocksPipe } from './message-blocks.pipe';

/** Questions a new user can click, so the empty screen is never a dead end. */
export const EXAMPLE_QUESTIONS = [
  'What is a record in C#?',
  'How does dependency injection work in ASP.NET Core?',
  'What is the difference between WHERE and HAVING in SQL?',
  'When should I use a signal instead of an RxJS Observable in Angular?',
];

/** The conversation: every message, the answer growing token by token, and the typing dots. */
@Component({
  selector: 'app-message-list',
  imports: [MessageBlocksPipe],
  templateUrl: './message-list.html',
  styleUrl: './message-list.css',
})
export class MessageList {
  readonly messages = input.required<ChatMessage[]>();
  readonly status = input<ChatStatus>('idle');
  readonly pick = output<string>();

  protected readonly examples = EXAMPLE_QUESTIONS;
  protected readonly copiedId = signal<string | null>(null);
  private readonly scroller = viewChild.required<ElementRef<HTMLElement>>('scroller');
  private stickToBottom = true;

  constructor() {
    // after every screen update caused by new messages or tokens: keep the newest text in view,
    // unless the user has scrolled up to read something older
    afterRenderEffect(() => {
      this.messages();
      const el = this.scroller().nativeElement;
      if (this.stickToBottom) el.scrollTop = el.scrollHeight;
    });
  }

  protected onScroll(): void {
    const el = this.scroller().nativeElement;
    this.stickToBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  }

  protected async copy(code: string, id: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(code);
      this.copiedId.set(id);
      setTimeout(() => this.copiedId.set(null), 1500);
    } catch {
      // the browser did not allow it (for example a page that is not on localhost or https)
    }
  }
}
