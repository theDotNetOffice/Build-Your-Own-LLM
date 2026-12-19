"""
Keep a long chat inside the model's context window.

The model reads the WHOLE conversation every time it answers, and everything must fit in
max_context_tokens: the system prompt + the history + the new answer. When a chat grows too long,
we leave out the OLDEST messages first, because the newest ones matter most for the next answer.
The system prompt and the user's newest message are always kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


class PromptTooLong(ValueError):
    """Even the system prompt plus the newest message alone do not fit."""

    def __init__(self, tokens: int, budget: int):
        super().__init__(f"Your message is too long: {tokens} tokens with the system prompt, "
                         f"and the limit is {budget}. Please shorten it.")
        self.tokens = tokens
        self.budget = budget


@dataclass
class Trimmed:
    messages: list[dict]       # system prompt + the messages we kept, ready for the chat template
    prompt_tokens: int
    dropped: int               # how many old messages were left out


def trim_history(system_prompt: str, chat: list[dict], count_tokens: Callable[[list[dict]], int],
                 budget: int) -> Trimmed:
    """Drop the oldest messages until the prompt fits in `budget` tokens.

    chat          the conversation without a system message, oldest first, ending with a user message
    count_tokens  how many tokens the model would read for these messages (chat template included)
    budget        max_context_tokens - max_new_tokens: room left after reserving space for the answer
    """
    system = [{"role": "system", "content": system_prompt}]
    start = 0
    while True:
        kept = chat[start:]
        tokens = count_tokens(system + kept)
        if tokens <= budget:
            return Trimmed(messages=system + kept, prompt_tokens=tokens, dropped=start)
        if start >= len(chat) - 1:              # only the newest message is left, and it still does not fit
            raise PromptTooLong(tokens, budget)
        start += 1
        # never begin the kept history with an assistant answer whose question was dropped
        while start < len(chat) - 1 and chat[start]["role"] != "user":
            start += 1
