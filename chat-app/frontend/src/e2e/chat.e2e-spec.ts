/**
 * End-to-end test: the real app, through the real Angular dev-server proxy, to the real FastAPI server.
 *
 *   browser code (our App, ChatApiService, SseParser)  ->  http://localhost:4200/api  (npm start, adds the key)
 *                                                       ->  http://127.0.0.1:8000     (python run_server.py)
 *
 * Start both first (see README.md), then:   npm run e2e
 * It runs the app in a simulated browser page (jsdom), types questions like a user, watches the
 * screen change, and writes what it saw to outputs/ep15_e2e_report.md.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { App } from '../app/app';
import { API_BASE_URL, ApiError, ChatApiService } from '../app/chat-api.service';
import { HealthInfo } from '../app/chat.models';
import { STORAGE_KEY } from '../app/conversation.store';

const APP_URL = (process.env['E2E_APP_URL'] || 'http://localhost:4200').replace(/\/$/, '');
const report: string[] = [];
const log = (line = '') => report.push(line);
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

describe('Ep 15 end to end: Angular app -> dev-server proxy -> FastAPI', () => {
  let fixture: ComponentFixture<App>;
  let page: HTMLElement;
  let health: HealthInfo;

  beforeAll(async () => {
    let html = '';
    try {
      html = await (await fetch(APP_URL)).text();
    } catch {
      throw new Error(
        `Nothing answers at ${APP_URL}. Start the API (python run_server.py) and the app (npm start) first.`,
      );
    }
    if (!html.includes('<app-root>')) throw new Error(`${APP_URL} does not serve the Angular app.`);
    const response = await fetch(`${APP_URL}/api/health`);
    if (!response.ok)
      throw new Error(
        `${APP_URL}/api/health answered HTTP ${response.status}: is the API running?`,
      );
    health = await response.json();
    log('# Ep 15 end-to-end report');
    log();
    log(`Run on ${new Date().toISOString().slice(0, 16).replace('T', ' ')} UTC against ${APP_URL}`);
    log(
      `- API engine: ${health.engine}, model: ${health.model}, adapter: ${health.adapter ?? 'none'}`,
    );
  });

  afterAll(() => {
    mkdirSync('outputs', { recursive: true });
    writeFileSync('outputs/ep15_e2e_report.md', report.join('\n') + '\n');
    console.log('\n' + report.join('\n') + '\n\nSaved to outputs/ep15_e2e_report.md');
  });

  beforeEach(async () => {
    localStorage.clear();
    TestBed.configureTestingModule({
      imports: [App],
      providers: [{ provide: API_BASE_URL, useValue: `${APP_URL}/api` }],
    });
    fixture = TestBed.createComponent(App);
    page = fixture.nativeElement;
    await fixture.whenStable();
    await waitFor(() => !text('.badge').startsWith('Connecting'), 5000);
  });

  function text(selector: string, root: ParentNode = page): string {
    return root.querySelector(selector)?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
  }
  function lastAnswer(): Element | undefined {
    return [...page.querySelectorAll('.assistant')].at(-1);
  }
  async function waitFor(check: () => boolean, ms: number): Promise<void> {
    const end = Date.now() + ms;
    while (!check()) {
      if (Date.now() > end) throw new Error('timed out waiting for the screen to change');
      await sleep(5);
      fixture.detectChanges();
    }
  }
  /** Type a question and press Enter, like a user. */
  async function ask(question: string): Promise<number> {
    const box = page.querySelector('textarea')!;
    box.value = question;
    box.dispatchEvent(new Event('input'));
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    fixture.detectChanges();
    return performance.now();
  }
  /** Watch the answer on screen until it is finished; record every different text we saw. */
  async function watchAnswer(started: number) {
    const frames: string[] = [];
    let firstTextAt = 0;
    await waitFor(() => {
      const bubble = text('.bubble', lastAnswer() ?? page);
      if (bubble && bubble !== frames.at(-1)) {
        if (!frames.length) firstTextAt = performance.now();
        frames.push(bubble);
      }
      return !!lastAnswer()?.querySelector('.meta');
    }, 60000);
    return {
      frames,
      firstText: (firstTextAt - started) / 1000,
      total: (performance.now() - started) / 1000,
    };
  }

  it('serves the app and keeps the API key out of the code sent to the browser', async () => {
    const html = await (await fetch(APP_URL)).text();
    const scripts = [...html.matchAll(/src="([^"]+\.js)"/g)].map((m) => m[1]);
    let code = '';
    for (const src of scripts)
      code += await (await fetch(`${APP_URL}/${src.replace(/^\//, '')}`)).text();
    expect(scripts.length).toBeGreaterThan(0);
    expect(code).not.toMatch(/dno_[A-Za-z0-9_-]{20,}/); // no key in the JavaScript
    expect(code).not.toContain('Bearer ');
    log();
    log('## 1. The page and the API key');
    log(
      `- ${APP_URL} serves the app (${scripts.length} script file${scripts.length === 1 ? '' : 's'}, ${Math.round(code.length / 1024)} kB of JavaScript)`,
    );
    log(
      '- no API key and no "Bearer" header in that JavaScript: the dev-server proxy adds the key',
    );
  });

  it('streams the answer onto the screen token by token, then shows the numbers', async () => {
    expect(text('.disclaimer')).toContain('It makes mistakes');
    const question = 'What is a record in C#?';
    const started = await ask(question);
    // before any token: the question is on screen and the typing dots show
    expect(text('.user .bubble')).toBe(question);
    expect(page.querySelector('.typing')).not.toBeNull();
    expect(text('.stop')).toBe('Stop');

    const run = await watchAnswer(started);
    const answer = text('.bubble', lastAnswer()!);
    const meta = text('.meta', lastAnswer()!);
    expect(run.frames.length).toBeGreaterThanOrEqual(10); // it grew in many steps, not in one jump
    for (let i = 1; i < run.frames.length; i++)
      expect(run.frames[i].startsWith(run.frames[i - 1].slice(0, -1))).toBe(true);
    expect(answer.length).toBeGreaterThan(0);
    expect(meta).toMatch(/^\d+ tokens · [\d.]+ tokens\/s · first text after [\d.]+ s/);
    expect(page.querySelector('.stop')).toBeNull();

    log();
    log('## 2. One question, watched on the screen');
    log(`Q: ${question}`);
    log(`A: ${answer}`);
    log(`- the badge said: ${text('.badge')}`);
    log(`- typing dots and a Stop button showed until the first token`);
    log(
      `- first text on screen after ${run.firstText.toFixed(3)} s, finished after ${run.total.toFixed(3)} s`,
    );
    log(`- the answer grew in ${run.frames.length} steps on the screen, for example:`);
    for (const frame of [
      run.frames[0],
      run.frames[1],
      run.frames[2],
      run.frames[Math.floor(run.frames.length / 2)],
    ]) {
      log(`    "${frame}"`);
    }
    log(`- under the answer: ${meta}`);
  });

  it('remembers the conversation: the second question is sent with the first one', async () => {
    let started = await ask('I am building an ASP.NET Core Web API called OrderHub.');
    await watchAnswer(started);
    const sent: unknown[] = [];
    const realFetch = globalThis.fetch;
    globalThis.fetch = ((url: string, init?: RequestInit) => {
      if (String(url).endsWith('/chat')) sent.push(JSON.parse(String(init?.body)));
      return realFetch(url, init);
    }) as typeof fetch;
    try {
      started = await ask('What is my API called?');
      await watchAnswer(started);
    } finally {
      globalThis.fetch = realFetch;
    }
    const body = sent[0] as { messages: { role: string; content: string }[] };
    expect(body.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user']);
    log();
    log('## 3. The chat remembers');
    log(
      `- the second request sent ${body.messages.length} messages: ${body.messages.map((m) => m.role).join(', ')}`,
    );
    log(`- second answer: ${text('.bubble', lastAnswer()!)}`);
  });

  it('Stop ends the answer, and the next question gets an answer right away', async () => {
    await ask('Explain LINQ in detail, with many examples.');
    await waitFor(() => text('.bubble', lastAnswer() ?? page).split(' ').length >= 4, 30000);
    (page.querySelector('.stop') as HTMLButtonElement).click();
    fixture.detectChanges();
    const kept = text('.bubble', lastAnswer()!);
    expect(text('.meta', lastAnswer()!)).toContain('Stopped');
    await sleep(300);
    fixture.detectChanges();
    expect(text('.bubble', lastAnswer()!)).toBe(kept); // nothing more arrived after Stop

    const started = await ask('What is a delegate in C#?');
    const run = await watchAnswer(started);
    expect(run.firstText).toBeLessThan(5);
    log();
    log('## 4. Stop');
    log(`- stopped after: "${kept}"`);
    log('- nothing more arrived after Stop (checked 0.3 s later)');
    log(
      `- the next question's first text came after ${run.firstText.toFixed(3)} s: the server was free again`,
    );
  });

  it('keeps several conversations, saved in the browser', async () => {
    await watchAnswer(await ask('What is a record in C#?'));
    (page.querySelector('.new-chat') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(page.querySelector('.welcome')).not.toBeNull();
    await watchAnswer(await ask('What is the difference between WHERE and HAVING in SQL?'));
    const titles = [...page.querySelectorAll('app-conversation-list .open')].map((e) =>
      e.textContent!.trim(),
    );
    expect(titles).toEqual(['What is the difference between WHERE an…', 'What is a record in C#?']);
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY)!);
    expect(saved.length).toBe(2);

    (page.querySelectorAll('app-conversation-list .open')[1] as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(text('.user .bubble')).toBe('What is a record in C#?');
    log();
    log('## 5. New and saved conversations');
    log(`- sidebar after two chats: ${titles.map((t) => `"${t}"`).join(', ')}`);
    log(
      `- localStorage holds ${saved.length} conversations (${JSON.stringify(saved).length} characters)`,
    );
    log('- clicking the older chat opened it again with its messages');
  });

  it("shows the server's own error when a message is too long (HTTP 413)", async () => {
    await ask(Array.from({ length: 3000 }, (_, i) => `word${i % 10}`).join(' '));
    await waitFor(() => !!page.querySelector('.banner.error'), 10000);
    const banner = text('.banner.error');
    expect(banner).toContain('too long');
    expect(text('.meta', lastAnswer()!)).toContain('No answer');
    log();
    log('## 6. Errors on screen');
    log(
      `- a 3,000-word message: red banner "${banner.replace(/ Try again$/, '')}" with a Try again button`,
    );
  });

  it('the server refuses a request that breaks its rules (HTTP 422), and the app says why', async () => {
    const api = TestBed.inject(ChatApiService);
    const error = await new Promise<unknown>((resolve) =>
      api
        .streamChat([{ role: 'assistant', content: 'The last message must be from the user.' }])
        .subscribe({ error: resolve }),
    );
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(422);
    log(
      `- a conversation that ends with an assistant message: HTTP 422, "${(error as ApiError).message}"`,
    );
  });
});
