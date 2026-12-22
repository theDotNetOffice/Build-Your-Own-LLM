"""
Size sums for a real open model (Ep 10, Ep 11 and Ep 16), used by Q10, Q11 and Q12.

Qwen3-4B-Instruct-2507's settings, copied from its config.json (the numbers that decide its size).
GB here means 1,000,000,000 bytes, the way GPU makers print memory sizes.
"""

from __future__ import annotations

GB = 1e9

QWEN3_4B = {
    "vocab_size": 151_936,
    "hidden_size": 2560,
    "intermediate_size": 9728,     # the feed-forward layer's inner size
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,      # 8 key/value heads shared by the 32 query heads
    "head_dim": 128,
    "tie_word_embeddings": True,   # the output layer reuses the embedding table
}

BYTES_PER_WEIGHT = {               # one fp32 scale per 64 weights for the 8-bit and 4-bit formats
    "fp32": 4.0,
    "bf16 / fp16": 2.0,
    "int8": 1 + 4 / 64,
    "4-bit": 0.5 + 4 / 64,
}
ADAM_BYTES = 16    # per TRAINED parameter: bf16 weight 2 + bf16 gradient 2 + fp32 copy 4 + Adam's two averages 8


def linear_shapes(cfg: dict = QWEN3_4B) -> list[tuple[int, int]]:
    """(inputs, outputs) of the 7 Linear layers in one block: query, key, value, attention output,
    MLP gate, MLP up, MLP down. Qwen3's Linear layers have no biases."""
    d, ff, hd = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    q_out, kv_out = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    return [(d, q_out), (d, kv_out), (d, kv_out), (q_out, d), (d, ff), (d, ff), (ff, d)]


def qwen_counts(cfg: dict = QWEN3_4B) -> dict[str, int]:
    """Every parameter, counted from the config (RMSNorms: 2 per block + query and key norms + final)."""
    d, hd, layers = cfg["hidden_size"], cfg["head_dim"], cfg["num_hidden_layers"]
    linear = sum(i * o for i, o in linear_shapes(cfg)) * layers
    embedding = cfg["vocab_size"] * d
    output = 0 if cfg["tie_word_embeddings"] else embedding
    norms = (2 * d + 2 * hd) * layers + d
    return {"linear": linear, "embedding": embedding, "norms": norms,
            "total": embedding + output + linear + norms}


def lora_count(rank: int, cfg: dict = QWEN3_4B) -> int:
    """LoRA on every Linear layer of every block: rank x (inputs + outputs) for each layer."""
    return sum(rank * (i + o) for i, o in linear_shapes(cfg)) * cfg["num_hidden_layers"]


def kv_bytes_per_token(cfg: dict = QWEN3_4B, bytes_per_number: int = 2) -> int:
    """Every layer keeps one key and one value vector per key/value head for every token."""
    return 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"] * bytes_per_number
