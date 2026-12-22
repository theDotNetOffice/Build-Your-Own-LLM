import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Observable, Subject } from 'rxjs';
import { App } from './app';
import { ApiError, ChatApiService } from './chat-api.service';
import { ChatEvent, HealthInfo } from './chat.models';
import { DONE } from './testing';

const FAKE_HEALTH: HealthInfo = {
  status: 'ok',
  engine: 'fake',
  model: 'none (fixed text)',
  adapter: null,
  max_context_tokens: 2048,
  api_keys_configured: true,
};

class FakeApi {
  health = vi.fn(async () => FAKE_HEALTH);
  events = new Subject<ChatEvent>();
  streamChat = vi.fn(() => new Observable<ChatEvent>((sub) => this.events.subscribe(sub)));
}

describe('App (the whole screen, with a fake API)', () => {
  let fixture: ComponentFixture<App>;
  let api: FakeApi;
  let page: HTMLElement;

  beforeEach(async () => {
    localStorage.clear();
    api = new FakeApi();
    TestBed.configureTestingModule({
      imports: [App],
      providers: [{ provide: ChatApiService, useValue: api }],
    });
    fixture = TestBed.createComponent(App);
    page = fixture.nativeElement;
    await fixture.whenStable();
  });

  const text = (selector: string) =>
    page.querySelector(selector)?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
  const all = (selector: string) =>
    [...page.querySelectorAll(selector)].map((e) => e.textContent!.replace(/\s+/g, ' ').trim());
  async function type(question: string) {
    const box = page.querySelector('textarea')!;
    box.value = question;
    box.dispatchEvent(new Event('input'));
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    await fixture.whenStable();
  }
  async function push(event: ChatEvent) {
    api.events.next(event);
    await fixture.whenStable();
  }

  it('always shows the honest disclaimer, and says when the fake engine answers', () => {
    expect(text('.disclaimer')).toContain('It makes mistakes');
    expect(text('.disclaimer')).toContain('invent methods and APIs');
    expect(text('.badge')).toBe('Fake engine: fixed text, no model');
  });

  it('shows the model and adapter when the real model answers', async () => {
    api.health.mockResolvedValue({
      ...FAKE_HEALTH,
      engine: 'hf',
      model: 'Qwen/Qwen3-4B-Instruct-2507',
      adapter: '/content/adapters/v2',
    });
    fixture = TestBed.createComponent(App);
    page = fixture.nativeElement;
    await fixture.whenStable();
    expect(text('.badge')).toBe('Qwen/Qwen3-4B-Instruct-2507 + adapter v2');
  });

  it('starts with example questions; clicking one sends it', async () => {
    expect(all('.examples button')[0]).toBe('What is a record in C#?');
    (page.querySelector('.examples button') as HTMLButtonElement).click();
    await fixture.whenStable();
    expect(api.streamChat).toHaveBeenCalledWith([
      { role: 'user', content: 'What is a record in C#?' },
    ]);
  });

  it('shows typing dots, then the answer token by token, then the numbers; Stop only while busy', async () => {
    await type('What is a record in C#?');
    expect(all('.user .bubble')).toEqual(['What is a record in C#?']);
    expect(page.querySelector('.typing')).not.toBeNull();
    expect(text('.stop')).toBe('Stop');

    const seen: string[] = [];
    for (const piece of ['A', ' record', ' is', ' a', ' type.']) {
      await push({ type: 'token', text: piece });
      seen.push(text('.assistant .bubble'));
    }
    expect(seen).toEqual(['A', 'A record', 'A record is', 'A record is a', 'A record is a type.']);
    expect(page.querySelector('.typing')).toBeNull();
    expect(page.querySelector('.bubble.streaming')).not.toBeNull();

    await push({ type: 'done', stats: { ...DONE, new_tokens: 5 } });
    api.events.complete();
    await fixture.whenStable();
    expect(text('.assistant .meta')).toBe('5 tokens · 14.3 tokens/s · first text after 0.05 s');
    expect(page.querySelector('.stop')).toBeNull();
    expect(page.querySelector('.bubble.streaming')).toBeNull();
    expect(all('app-conversation-list .open')).toEqual(['What is a record in C#?']);
  });

  it('shows code in its own box with the language', async () => {
    await type('Show a record');
    await push({
      type: 'token',
      text: 'Like this:\n```csharp\npublic record Point(int X, int Y);\n```',
    });
    expect(text('.code-head span')).toBe('csharp');
    expect(text('pre code')).toBe('public record Point(int X, int Y);');
  });

  it('shows an error with Try again, which asks again', async () => {
    await type('Hello');
    api.events.error(new ApiError(401, 'The API key is missing or wrong.'));
    await fixture.whenStable();
    expect(text('.banner.error')).toContain('The API key is missing or wrong.');
    api.events = new Subject<ChatEvent>();
    (page.querySelector('.banner.error button') as HTMLButtonElement).click();
    await fixture.whenStable();
    expect(api.streamChat).toHaveBeenCalledTimes(2);
    expect(page.querySelector('.banner.error')).toBeNull();
  });

  it('Shift+Enter does not send', async () => {
    const box = page.querySelector('textarea')!;
    box.value = 'line one';
    box.dispatchEvent(new Event('input'));
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', shiftKey: true }));
    await fixture.whenStable();
    expect(api.streamChat).not.toHaveBeenCalled();
  });

  it('New chat clears the screen and keeps the old chat in the list', async () => {
    await type('First question');
    await push({ type: 'done', stats: DONE });
    api.events.complete();
    (page.querySelector('.new-chat') as HTMLButtonElement).click();
    await fixture.whenStable();
    expect(page.querySelector('.welcome')).not.toBeNull();
    expect(all('app-conversation-list .open')).toEqual(['First question']);
  });
});
