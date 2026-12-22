import { Component, input, output } from '@angular/core';
import { Conversation } from './chat.models';

/** The saved chats in the sidebar: click one to open it, x to delete it. */
@Component({
  selector: 'app-conversation-list',
  template: `
    <nav aria-label="Saved chats">
      @for (c of conversations(); track c.id) {
        <div class="item" [class.active]="c.id === activeId()">
          <button
            class="open"
            type="button"
            (click)="select.emit(c.id)"
            [attr.aria-current]="c.id === activeId() ? 'page' : null"
          >
            {{ c.title }}
          </button>
          <button
            class="delete"
            type="button"
            (click)="remove.emit(c.id)"
            [attr.aria-label]="'Delete chat: ' + c.title"
            title="Delete"
          >
            ×
          </button>
        </div>
      } @empty {
        <p class="empty">No saved chats yet.</p>
      }
    </nav>
  `,
  styles: `
    nav {
      display: flex;
      flex-direction: column;
      gap: 4px;
      overflow-y: auto;
    }
    .item {
      display: flex;
      align-items: center;
      border-radius: 8px;
    }
    .item:hover,
    .item.active {
      background: var(--sidebar-hover);
    }
    .open {
      flex: 1;
      min-width: 0;
      text-align: left;
      padding: 9px 10px;
      background: none;
      border: 0;
      color: inherit;
      font: inherit;
      cursor: pointer;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .delete {
      visibility: hidden;
      background: none;
      border: 0;
      color: var(--muted-on-dark);
      font-size: 18px;
      padding: 0 10px;
      cursor: pointer;
    }
    .item:hover .delete,
    .item.active .delete,
    .delete:focus-visible {
      visibility: visible;
    }
    .empty {
      color: var(--muted-on-dark);
      font-size: 13px;
      padding: 8px 10px;
      margin: 0;
    }
  `,
})
export class ConversationList {
  readonly conversations = input.required<Conversation[]>();
  readonly activeId = input<string | null>(null);
  readonly select = output<string>();
  readonly remove = output<string>();
}
