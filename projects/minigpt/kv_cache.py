"""
Ep 16: the KV cache, added to our MiniGPT and measured.

The problem. To write token number 200, MiniGPT (Ep 9) runs the WHOLE text again: all 199 earlier
tokens go through every block, just to get scores for one new position. Then for token 201 it does
it all again. But the keys and values of the earlier tokens never change: a token can only look
backwards (the causal mask, Ep 6), so nothing that comes later can change what an earlier token
computed. We are paying again and again for the same numbers.

The fix. Keep each head's keys and values in a cache. For every new token we compute its own query,
key and value only, add its key and value to the cache, and let its query look at everything in the
cache. Each step then handles ONE token instead of the whole text.

    without the cache: step n processes n tokens   ->  n(n+1)/2 token passes for n tokens
    with the cache:    step n processes 1 token    ->  n token passes (after one pass over the prompt)

The price is memory: 2 (key and value) x layers x tokens x embed_dim numbers, for every chat.

This file does not change model.py. It reuses the same weights (the same MiniGPT object, the same
query, key and value layers), so the answers must be EXACTLY the same; the tests check that.

Run it from VS Code, PyCharm or a terminal:
    python kv_cache.py                       # MiniGPT-S: your trained model if checkpoints/tinystories/best.pt
                                             # exists, otherwise the same size with random weights
    python kv_cache.py --preset sample       # the tiny model: a few seconds
    python kv_cache.py --device cuda         # on a GPU (Colab)
The report is printed and also saved in outputs/kv_cache_<preset>_<device>.txt (and .json).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from config import ACTIVE_PRESET, CHECKPOINT_DIR, OUTPUT_DIR, PRESETS, get_preset
from model import MiniGPT


# ---------------------------------------------------------------------------
# 1. The cache: one list of keys and one of values for every head in every block
# ---------------------------------------------------------------------------
class KVCache:
    def __init__(self, num_layers: int, num_heads: int):
        self.keys: list[list[torch.Tensor | None]] = [[None] * num_heads for _ in range(num_layers)]
        self.values: list[list[torch.Tensor | None]] = [[None] * num_heads for _ in range(num_layers)]

    @property
    def length(self) -> int:
        """How many tokens are already in the cache."""
        first = self.keys[0][0]
        return 0 if first is None else first.shape[1]

    def add(self, layer: int, head: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Put the new tokens' keys and values at the end, and return ALL keys and values so far."""
        if self.keys[layer][head] is not None:
            k = torch.cat([self.keys[layer][head], k], dim=1)      # (batch, tokens so far, head_size)
            v = torch.cat([self.values[layer][head], v], dim=1)
        self.keys[layer][head], self.values[layer][head] = k, v
        return k, v

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for row in self.keys + self.values for t in row if t is not None)


# ---------------------------------------------------------------------------
# 2. A forward pass that only handles the NEW tokens
# ---------------------------------------------------------------------------
@torch.no_grad()
def forward_with_cache(model: MiniGPT, new_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """new_ids: (batch, t) tokens that are NOT in the cache yet -> scores (batch, t, vocab_size).
    The first call passes the whole prompt (t = prompt length, the "prefill"); every later call
    passes one token (t = 1). The same maths as MiniGPT.forward, using the same weights."""
    start, t = cache.length, new_ids.shape[1]
    if start + t > model.config.context_length:
        raise ValueError(f"the cache is full: MiniGPT has {model.config.context_length} positions")
    # each new token gets the position it really has in the text: start, start + 1, ...
    positions = torch.arange(start, start + t, device=new_ids.device)
    x = model.token_embedding(new_ids) + model.position_embedding(positions)
    # new token i (at position start + i) may look at every cached position and at itself, not further
    mask = torch.ones(t, start + t, dtype=torch.bool, device=new_ids.device).tril(diagonal=start)
    for layer, block in enumerate(model.blocks):
        h = block.norm1(x)
        outputs = []
        for head_no, head in enumerate(block.attention.heads):
            q = head.query(h)                                        # only the new tokens ask
            k, v = cache.add(layer, head_no, head.key(h), head.value(h))   # ... and look at everything so far
            outputs.append(F.scaled_dot_product_attention(q, k, v, attn_mask=None if t == 1 else mask))
        x = x + block.attention.dropout(block.attention.mix(torch.cat(outputs, dim=-1)))
        x = x + block.feed_forward(block.norm2(x))
    return model.to_scores(model.final_norm(x))


# ---------------------------------------------------------------------------
# 3. Generating with and without the cache (greedy, so both must pick the same tokens)
# ---------------------------------------------------------------------------
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()       # GPU work runs in the background: wait for it before reading the clock


@torch.no_grad()
def generate_without_cache(model: MiniGPT, ids: list[int], n_new: int) -> list[int]:
    """What Ep 9 does: run the whole text through the model for every new token."""
    device = next(model.parameters()).device
    ids = list(ids)
    for _ in range(n_new):
        scores = model(torch.tensor([ids], device=device))[0, -1]
        ids.append(int(scores.argmax()))
    return ids


@torch.no_grad()
def generate_with_cache(model: MiniGPT, ids: list[int], n_new: int) -> tuple[list[int], KVCache]:
    """Prefill: the prompt once. Then one token per step, reading the keys and values from the cache."""
    device = next(model.parameters()).device
    cfg = model.config
    cache = KVCache(cfg.num_layers, cfg.num_heads)
    ids = list(ids)
    scores = forward_with_cache(model, torch.tensor([ids], device=device), cache)[0, -1]
    for step in range(n_new):
        ids.append(int(scores.argmax()))
        if step < n_new - 1:
            scores = forward_with_cache(model, torch.tensor([[ids[-1]]], device=device), cache)[0, -1]
    return ids, cache


def token_passes(prompt: int, n_new: int) -> tuple[int, int]:
    """How many token positions go through the model in total, without and with the cache."""
    without = sum(prompt + step for step in range(n_new))
    with_cache = prompt + (n_new - 1)
    return without, with_cache


# ---------------------------------------------------------------------------
# 4. How much memory a KV cache needs (MiniGPT, and the model we serve in Project 2)
# ---------------------------------------------------------------------------
def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, bytes_per_number: int) -> int:
    """2 (a key AND a value) x layers x heads that store keys and values x numbers per head x bytes."""
    return 2 * layers * kv_heads * head_dim * bytes_per_number


# Qwen3-4B-Instruct-2507, from its config.json: 36 layers, 8 key-value heads of 128 numbers
# (32 query heads share those 8: "grouped-query attention"), served in 16-bit numbers.
QWEN3_4B = dict(layers=36, kv_heads=8, head_dim=128, bytes_per_number=2)


@dataclass
class Timing:
    seconds: float
    tokens_per_second: float


def timed(fn, device: torch.device, n_new: int, repeats: int) -> tuple[list[int], Timing]:
    best = float("inf")
    out = None
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        out = fn()
        _sync(device)
        best = min(best, time.perf_counter() - start)
    return out, Timing(round(best, 3), round(n_new / best, 1))


def load_model(preset_name: str, checkpoint: Path | None, device: torch.device):
    """The trained model if a checkpoint exists, else the same size with random weights.
    Speed does not depend on what the weights have learned, only on their sizes."""
    preset = get_preset(preset_name)
    path = checkpoint or CHECKPOINT_DIR / preset.name / "best.pt"
    if path.exists():
        from train import model_from_checkpoint
        model, state = model_from_checkpoint(path, device)
        return model, preset, f"trained checkpoint {path.name} (step {state['step']:,})"
    torch.manual_seed(preset.seed)
    model = MiniGPT(preset.model).to(device).eval()
    return model, preset, "random weights (no checkpoint found; speed is the same, the text is nonsense)"


def prompt_ids(preset, model: MiniGPT, prompt: str) -> tuple[list[int], object | None]:
    try:
        from data import load_tokenizer
        tok = load_tokenizer(preset)
        return tok.encode(prompt), tok
    except FileNotFoundError:
        g = torch.Generator().manual_seed(0)          # no tokenizer yet: 12 fixed token ids
        return torch.randint(0, model.config.vocab_size, (12,), generator=g).tolist(), None


def run(preset_name: str = ACTIVE_PRESET, device_name: str = "auto", n_new: int | None = None,
        checkpoint: Path | None = None, prompt: str = "Once upon a time, a little robot",
        repeats: int = 2, log=print) -> dict:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available()
                          else ("cpu" if device_name == "auto" else device_name))
    model, preset, source = load_model(preset_name, checkpoint, device)
    cfg = model.config
    ids, tok = prompt_ids(preset, model, prompt)
    n_new = min(n_new or cfg.context_length, cfg.context_length - len(ids))
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    torch.set_grad_enabled(False)

    log(f"Ep 16: the KV cache in MiniGPT (preset: {preset.name}, device: {gpu})")
    log(f"   model: {source}")
    log(f"   {cfg.num_layers} blocks, {cfg.num_heads} heads of {cfg.embed_dim // cfg.num_heads}, "
        f"{cfg.context_length} positions, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    log(f"   prompt: {len(ids)} tokens, then {n_new} new tokens, greedy (always the most likely token)\n")

    # warm up once, so the first timing does not include one-time start-up work
    generate_without_cache(model, ids, 4)
    generate_with_cache(model, ids, 4)

    log("1. The same text, two ways")
    plain, t_plain = timed(lambda: generate_without_cache(model, ids, n_new), device, n_new, repeats)
    (cached, cache), t_cache = timed(lambda: generate_with_cache(model, ids, n_new), device, n_new, repeats)
    same = plain == cached
    log(f"   without the cache: {t_plain.seconds:>7.3f} s   {t_plain.tokens_per_second:>8.1f} tokens/s")
    log(f"   with the cache:    {t_cache.seconds:>7.3f} s   {t_cache.tokens_per_second:>8.1f} tokens/s")
    speedup = round(t_plain.seconds / t_cache.seconds, 2)
    log(f"   {speedup}x faster, and the {n_new} new tokens are identical: {same}")
    if tok is not None and source.startswith("trained"):
        log(f"   text: {tok.decode(cached)!r}")

    without, with_cache = token_passes(len(ids), n_new)
    log("\n2. Why: the work per step")
    log(f"   token positions pushed through the model: {without:,} without the cache, {with_cache:,} with it "
        f"({without / with_cache:.0f}x fewer)")
    log("   the gap grows with the text: step n without the cache handles n tokens, with the cache always 1")

    log("\n3. The longer the answer, the bigger the saving")
    curve = []
    for n in sorted({n_new // 8, n_new // 4, n_new // 2, n_new} - {0}):
        _, a = timed(lambda: generate_without_cache(model, ids, n), device, n, repeats)
        _, b = timed(lambda: generate_with_cache(model, ids, n), device, n, repeats)
        curve.append({"new_tokens": n, "without_s": a.seconds, "with_s": b.seconds,
                      "speedup": round(a.seconds / b.seconds, 2)})
        log(f"   {n:>4} new tokens: {a.seconds:>7.3f} s without, {b.seconds:>7.3f} s with  "
            f"-> {curve[-1]['speedup']}x")

    per_token = kv_bytes_per_token(cfg.num_layers, cfg.num_heads, cfg.embed_dim // cfg.num_heads, 4)
    log("\n4. What the cache costs: memory")
    log(f"   measured: {cache.length} tokens in the cache = {cache.bytes() / 1024:.0f} KB "
        f"(2 x {cfg.num_layers} blocks x {cfg.embed_dim} numbers x 4 bytes = {per_token / 1024:.0f} KB per token)")
    qwen = kv_bytes_per_token(**QWEN3_4B)
    log(f"   Qwen3-4B (Project 2): 2 x 36 layers x 8 heads x 128 numbers x 2 bytes = {qwen / 1024:.0f} KB per token")
    log(f"   one chat of 2,048 tokens: {qwen * 2048 / 1024**2:.0f} MB.   20 chats at once: "
        f"{20 * qwen * 2048 / 1024**3:.1f} GB, on top of the 8 GB of weights")
    log("   that is why a server must manage cache memory carefully: vLLM does it in small pages")

    log("\n5. The limit of OUR cache")
    log(f"   MiniGPT has learned positions 0 to {cfg.context_length - 1} only. When the cache is full, "
        "generation must stop or start a new cache from the last part of the text.")
    room = cfg.context_length - cache.length          # the last new token is not in the cache yet
    try:
        forward_with_cache(model, torch.zeros(1, room + 1, dtype=torch.long, device=device), cache)
        log("   (no error)")
    except ValueError as exc:
        log(f"   {room + 1} more tokens into a cache with room for {room}: ValueError: {exc}")

    return {"preset": preset.name, "device": gpu, "model": source, "prompt_tokens": len(ids), "new_tokens": n_new,
            "without_cache": t_plain.__dict__, "with_cache": t_cache.__dict__, "speedup": speedup,
            "identical": same, "token_passes": {"without": without, "with": with_cache}, "curve": curve,
            "cache_bytes": cache.bytes(), "bytes_per_token": per_token, "qwen3_4b_bytes_per_token": qwen}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ep 16: the KV cache in MiniGPT, measured")
    parser.add_argument("--preset", default=ACTIVE_PRESET, choices=sorted(PRESETS))
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--tokens", type=int, default=None, help="new tokens (default: fill the context)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: checkpoints/<preset>/best.pt")
    args = parser.parse_args()
    lines: list[str] = []

    def log(line: str = "") -> None:
        print(line, flush=True)
        lines.append(line)

    result = run(args.preset, args.device, args.tokens, args.checkpoint, log=log)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"kv_cache_{result['preset']}_{'gpu' if result['device'] != 'CPU' else 'cpu'}"
    (OUTPUT_DIR / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUTPUT_DIR / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nReport saved to outputs/{name}.txt")


if __name__ == "__main__":
    main()
