"""
API keys for our own API.

Every request to /chat must send a header:   Authorization: Bearer <your key>
The server reads the allowed keys from the environment variable LLM_API_KEYS (comma-separated),
so no key is ever written in the code or committed to Git.

Make a new key:   python -m app.security
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

KEY_PREFIX = "dno_"          # makes our keys easy to recognise in logs and secret scanners

bearer = HTTPBearer(auto_error=False)   # also adds the "Authorize" button to the /docs page


def new_api_key() -> str:
    """32 random bytes from the operating system's secure generator: impossible to guess."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8")).digest()


def key_is_valid(given: str, allowed: list[str]) -> bool:
    """compare_digest takes the same time whether the first or the last character is wrong,
    so an attacker cannot guess a key one character at a time by measuring response times."""
    given_digest = _digest(given)
    found = False
    for key in allowed:
        found |= hmac.compare_digest(given_digest, _digest(key))
    return found


def key_id(key: str) -> str:
    """A short name for a key in logs and limits: the start of its SHA-256. The key itself is never logged."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]


def require_api_key(request: Request,
                    credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    """Checks the key and returns its key_id, so the limits (Ep 16) can count per key."""
    allowed = request.app.state.settings.api_keys
    if not allowed:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "The server has no API keys configured. Set LLM_API_KEYS and restart it.")
    if credentials is None or not key_is_valid(credentials.credentials, allowed):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong API key.",
                            headers={"WWW-Authenticate": "Bearer"})
    return key_id(credentials.credentials)


if __name__ == "__main__":
    print(new_api_key())
