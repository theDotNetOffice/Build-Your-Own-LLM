/**
 * The shapes our chat app works with. They match the Ep 14 API exactly
 * (chat-app/backend/app/schemas.py and the Server-Sent Events it sends).
 */

/** One message as the API wants it. The system prompt is NOT here: it belongs to the server. */
export interface ApiMessage {
  role: 'user' | 'assistant';
  content: string;
}

/** One message as the app shows it: the API fields plus what the screen needs. */
export interface ChatMessage extends ApiMessage {
  id: string;
  createdAt: number;
  /** 'streaming' while tokens arrive, 'done' when finished, 'stopped' if the user pressed Stop,
   *  'error' if the answer failed. Only finished answers are sent back to the API as history. */
  status: 'done' | 'streaming' | 'stopped' | 'error';
  /** Numbers from the server's final 'done' event, shown under the answer. */
  stats?: DoneStats;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessage[];
}

/** The final 'done' event of a stream. */
export interface DoneStats {
  new_tokens: number;
  first_token_seconds: number;
  seconds: number;
  tokens_per_second: number;
  /** stop = the model finished, length = cut at max_new_tokens, cancelled = the client hung up */
  finish_reason: 'stop' | 'length' | 'cancelled' | string;
}

/** What /health returns. */
export interface HealthInfo {
  status: string;
  engine: string;
  model: string;
  adapter: string | null;
  max_context_tokens: number;
  api_keys_configured: boolean;
}

/** The four kinds of event the stream can carry, already parsed from JSON. */
export type ChatEvent =
  | { type: 'meta'; promptTokens: number; droppedMessages: number; maxNewTokens: number }
  | { type: 'token'; text: string }
  | { type: 'done'; stats: DoneStats }
  | { type: 'error'; detail: string };
