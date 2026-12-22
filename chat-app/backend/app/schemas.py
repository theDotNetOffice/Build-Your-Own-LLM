"""
The shape of every request and response. Pydantic checks each request before our code sees it,
so a wrong request gets a clear 422 error and never reaches the model.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .settings import project


class Message(BaseModel):
    # only "user" and "assistant": the system prompt belongs to the server (see main.py)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)   # about 5,000 words


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=64)   # the whole conversation so far
    stream: bool = True                                             # True = Server-Sent Events, False = one JSON
    max_new_tokens: int = Field(default=project.CHAT.max_new_tokens, ge=1, le=1024)
    temperature: float = Field(default=project.CHAT.temperature, ge=0.0, le=1.5)   # 0 = greedy
    top_p: float = Field(default=project.CHAT.top_p, gt=0.0, le=1.0)

    @field_validator("messages")
    @classmethod
    def last_message_is_from_the_user(cls, messages: list[Message]) -> list[Message]:
        if messages[-1].role != "user":
            raise ValueError("the last message must have role 'user': the model answers the user")
        return messages


class ChatReply(BaseModel):
    """The answer when stream is False."""
    reply: str
    prompt_tokens: int
    new_tokens: int
    dropped_messages: int        # old messages left out so the chat fits the context window
    seconds: float
    finish_reason: str           # "stop" = the model ended its answer, "length" = cut at max_new_tokens
    flagged: list[str] = []      # Ep 16: prompt-injection patterns found in the request (policy "flag")
