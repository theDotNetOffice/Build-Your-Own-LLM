// The Angular dev server (npm start) forwards every request that starts with /api to our FastAPI server
// from Ep 14, and adds the API key on the way. So:
//   - the browser talks to ONE address (http://localhost:4200), so there is no cross-origin (CORS) problem
//   - the API key stays on your computer: it is never written in the Angular code, so it is never sent
//     to anyone's browser.
//
// Two settings, read from environment variables or from a file named .env in this folder
// (copy example.env to .env; .env is in .gitignore, so the key is never committed):
//   LLM_API_KEY   the key you made with `python -m app.security` and gave the server in LLM_API_KEYS
//   LLM_API_URL   where the FastAPI server runs (default http://127.0.0.1:8000)
import { existsSync, readFileSync } from 'node:fs';

function readDotEnv(path) {
  if (!existsSync(path)) return {};
  const values = {};
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/)) {
    const match = line.match(/^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*?)\s*$/);
    if (match) values[match[1]] = match[2].replace(/^(['"])(.*)\1$/, '$2');
  }
  return values;
}

const file = readDotEnv(new URL('./.env', import.meta.url));
const setting = (name, fallback = '') => (process.env[name] || file[name] || fallback).trim();

const target = setting('LLM_API_URL', 'http://127.0.0.1:8000');
const apiKey = setting('LLM_API_KEY');

console.log(`[proxy] /api -> ${target} (API key ${apiKey ? 'set' : 'NOT set'})`);
if (!apiKey) {
  console.warn(
    '[proxy] LLM_API_KEY is not set, so the API will answer 401 (missing key).\n' +
      '[proxy] Put it in a .env file here (see example.env) or in an environment variable, then run npm start again.',
  );
}

export default {
  '/api': {
    target,
    changeOrigin: true,
    pathRewrite: { '^/api': '' }, // /api/chat in the browser is /chat on the FastAPI server
    headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {},
  },
};
