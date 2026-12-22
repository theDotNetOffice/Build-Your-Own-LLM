import {
  Component,
  ElementRef,
  afterNextRender,
  computed,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';
import { MAX_MESSAGE_CHARS } from './chat.service';

/** The box at the bottom: Enter sends, Shift+Enter makes a new line, Stop ends an answer early. */
@Component({
  selector: 'app-composer',
  template: `
    <form class="composer" (submit)="submit($event)">
      <textarea
        #box
        rows="1"
        [value]="text()"
        (input)="onInput(box)"
        (keydown.enter)="onEnter($any($event))"
        [attr.maxlength]="maxChars"
        placeholder="Ask about C#, .NET, ASP.NET Core, Angular, SQL or system design…"
        aria-label="Your message"
      ></textarea>
      @if (busy()) {
        <button type="button" class="stop" (click)="stop.emit()">Stop</button>
      } @else {
        <button type="submit" class="send" [disabled]="!canSend()">Send</button>
      }
    </form>
    @if (text().length > maxChars * 0.9) {
      <p class="count">{{ text().length }} / {{ maxChars }} characters</p>
    }
  `,
  styles: `
    .composer {
      display: flex;
      gap: 10px;
      align-items: flex-end;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 10px;
      box-shadow: 0 2px 10px rgb(0 0 0 / 6%);
    }
    textarea {
      flex: 1;
      border: 0;
      outline: 0;
      resize: none;
      font: inherit;
      line-height: 1.5;
      max-height: 200px;
      background: transparent;
      color: inherit;
      padding: 4px 6px;
    }
    button {
      border: 0;
      border-radius: 10px;
      padding: 9px 18px;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
    }
    .send {
      background: var(--accent);
      color: #fff;
    }
    .send:disabled {
      background: var(--border);
      color: var(--muted);
      cursor: default;
    }
    .stop {
      background: var(--danger-soft);
      color: var(--danger);
    }
    .count {
      margin: 6px 4px 0;
      font-size: 12px;
      color: var(--muted);
      text-align: right;
    }
  `,
})
export class Composer {
  readonly busy = input(false);
  readonly send = output<string>();
  readonly stop = output<void>();

  protected readonly maxChars = MAX_MESSAGE_CHARS;
  protected readonly text = signal('');
  protected readonly canSend = computed(() => this.text().trim().length > 0 && !this.busy());
  private readonly box = viewChild.required<ElementRef<HTMLTextAreaElement>>('box');

  constructor() {
    afterNextRender(() => this.box().nativeElement.focus());
  }

  protected onInput(box: HTMLTextAreaElement): void {
    this.text.set(box.value);
    box.style.height = 'auto'; // grow with the text, up to max-height
    box.style.height = `${box.scrollHeight}px`;
  }

  protected onEnter(event: KeyboardEvent): void {
    if (event.shiftKey || event.isComposing) return; // Shift+Enter = new line; isComposing = an IME is still typing
    event.preventDefault();
    this.submit();
  }

  protected submit(event?: Event): void {
    event?.preventDefault();
    if (!this.canSend()) return;
    this.send.emit(this.text().trim());
    this.text.set('');
    const box = this.box().nativeElement;
    box.value = '';
    box.style.height = 'auto';
    box.focus();
  }
}
