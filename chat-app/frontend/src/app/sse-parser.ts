/**
 * A small parser for Server-Sent Events (SSE).
 *
 * Why not the browser's EventSource? EventSource can only send GET requests and cannot add headers,
 * and our /chat endpoint needs a POST with the conversation in its body. So we read the response
 * with fetch() and cut the text into events ourselves.
 *
 * The network gives us the stream in chunks of any size: one chunk can hold three events, or half
 * of one. So the parser keeps the unfinished end of the text in `buffer` until the rest arrives.
 *
 * The format (one event):
 *     event: token
 *     data: {"text": " Hello"}
 *     (an empty line ends the event)
 */

export interface SseEvent {
  event: string; // the "event:" line; "message" when the server sends none
  data: string; // every "data:" line of the event, joined with newlines
}

export class SseParser {
  private buffer = '';

  /** Add the next chunk of text and get back every event that is now complete. */
  push(chunk: string): SseEvent[] {
    this.buffer += chunk;
    // a server may end lines with \r\n, \n or \r; make them all \n first
    this.buffer = this.buffer.replace(/\r\n?/g, '\n');
    const events: SseEvent[] = [];
    let end: number;
    while ((end = this.buffer.indexOf('\n\n')) !== -1) {
      const block = this.buffer.slice(0, end);
      this.buffer = this.buffer.slice(end + 2);
      const event = parseBlock(block);
      if (event) events.push(event);
    }
    return events;
  }

  /** The stream has ended: return a last event that had no empty line after it, if any. */
  flush(): SseEvent[] {
    const rest = this.buffer.trim();
    this.buffer = '';
    const event = rest ? parseBlock(rest) : null;
    return event ? [event] : [];
  }
}

function parseBlock(block: string): SseEvent | null {
  let event = 'message';
  const data: string[] = [];
  for (const line of block.split('\n')) {
    if (line === '' || line.startsWith(':')) continue; // a line starting with ':' is a comment (keep-alive)
    const colon = line.indexOf(':');
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1); // "data: x" and "data:x" mean the same
    if (field === 'event') event = value;
    else if (field === 'data') data.push(value);
  }
  return data.length ? { event, data: data.join('\n') } : null;
}
