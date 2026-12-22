import { SseParser } from './sse-parser';

describe('SseParser', () => {
  it('reads complete events', () => {
    const parser = new SseParser();
    const events = parser.push(
      'event: token\ndata: {"text": "Hi"}\n\nevent: token\ndata: {"text": " there"}\n\n',
    );
    expect(events).toEqual([
      { event: 'token', data: '{"text": "Hi"}' },
      { event: 'token', data: '{"text": " there"}' },
    ]);
  });

  it('keeps half an event until the rest arrives (chunks can be cut anywhere)', () => {
    const parser = new SseParser();
    expect(parser.push('event: tok')).toEqual([]);
    expect(parser.push('en\ndata: {"text"')).toEqual([]);
    expect(parser.push(': "A"}\n')).toEqual([]);
    expect(parser.push('\n')).toEqual([{ event: 'token', data: '{"text": "A"}' }]);
  });

  it('accepts \\r\\n line endings, comments and data with no space after the colon', () => {
    const parser = new SseParser();
    const events = parser.push(': keep-alive\r\n\r\nevent: done\r\ndata:{"x":1}\r\n\r\n');
    expect(events).toEqual([{ event: 'done', data: '{"x":1}' }]);
  });

  it('joins several data lines with a newline and names an unnamed event "message"', () => {
    const parser = new SseParser();
    expect(parser.push('data: line 1\ndata: line 2\n\n')).toEqual([
      { event: 'message', data: 'line 1\nline 2' },
    ]);
  });

  it('flush() returns a last event that had no empty line after it', () => {
    const parser = new SseParser();
    expect(parser.push('event: done\ndata: {}')).toEqual([]);
    expect(parser.flush()).toEqual([{ event: 'done', data: '{}' }]);
    expect(parser.flush()).toEqual([]);
  });
});
