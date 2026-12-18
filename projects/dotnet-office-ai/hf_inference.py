"""
Ep 11: load an open-weight model with Hugging Face Transformers, chat with it, and measure its speed.

What it does, step by step:
  1. print the versions of the Hugging Face libraries and the GPU we have
  2. read the model's licence and gated flag from the Hub (skipped for a local folder)
  3. load the tokenizer and show how it splits a sentence into tokens
  4. load the model in the best number format for this GPU, and check its first output is finite
  5. turn a chat (system + user messages) into one string with the model's chat template
  6. answer three questions greedily, timing the first token and the tokens per second
  7. answer once more with the sampling settings from the model card

Hardware: Colab (a GPU with about 10 GB free for Qwen3-4B-Instruct in 16 bits).
Run:      python hf_inference.py                      (Qwen/Qwen3-4B-Instruct-2507, about 8 GB download)
          python hf_inference.py --precision 4bit     (if 16 bits gives errors or runs out of memory)
Writes:   outputs/hf_inference_<model>.txt
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.generation.streamers import BaseStreamer

import config

DEMO_QUESTIONS = [
    "In one sentence, what is ASP.NET Core?",
    "Write a C# method that returns the largest number in a List<int>.",
    "Explain the difference between a process and a thread to a junior developer.",
]

SAMPLE_SENTENCE = "DotNet Office explains ASP.NET Core dependency injection."


# ---------------------------------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------------------------------
def library_versions() -> dict[str, str]:
    """The Hugging Face libraries we use in Project 2, and what each one does."""
    versions = {}
    for name in ["torch", "transformers", "tokenizers", "huggingface-hub", "datasets",
                 "accelerate", "peft", "bitsandbytes"]:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def pick_precision(requested: str = "auto") -> str:
    """fp32 on a CPU. On a GPU: bf16 if it supports it (Ampere, compute capability 8 or newer),
    otherwise fp16 (the T4 is capability 7.5). '4bit' loads the weights with bitsandbytes."""
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "fp32"
    major, _ = torch.cuda.get_device_capability()
    return "bf16" if major >= 8 else "fp16"


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


# ---------------------------------------------------------------------------------------------
# 2. Licence check on the Hub
# ---------------------------------------------------------------------------------------------
def hub_licence(model_id: str) -> dict:
    """Read the licence tag and the gated flag from the model's page on the Hub.
    Returns {} for a local folder, or when the Hub cannot be reached."""
    if Path(model_id).exists():
        return {}
    try:
        from huggingface_hub import model_info
        info = model_info(model_id, expand=["cardData", "gated"], timeout=20)
    except Exception:
        return {}
    card = getattr(info, "card_data", None) or {}
    licence = card.get("license") if hasattr(card, "get") else getattr(card, "license", None)
    return {"licence": licence or "unknown", "gated": getattr(info, "gated", False)}


# ---------------------------------------------------------------------------------------------
# 3 and 4. Load the tokenizer and the model
# ---------------------------------------------------------------------------------------------
def load_model(model_id: str, precision: str = "auto"):
    """Load the tokenizer and the model. Returns (tokenizer, model, info)."""
    precision = pick_precision(precision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    start = time.perf_counter()
    if precision == "4bit":
        if device != "cuda":
            raise SystemExit("4-bit loading needs an NVIDIA GPU (bitsandbytes). Use a GPU runtime.")
        from transformers import BitsAndBytesConfig
        major, _ = torch.cuda.get_device_capability()
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            # the maths runs in bf16 where the GPU supports it, otherwise in fp32 (safe on a T4)
            bnb_4bit_compute_dtype=torch.bfloat16 if major >= 8 else torch.float32,
        )
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPES[precision])
        model.to(device)
    model.eval()
    load_seconds = time.perf_counter() - start

    info = {
        "model_id": model_id,
        "device": device,
        "precision": precision,
        "load_seconds": load_seconds,
        "parameters": sum(p.numel() for p in model.parameters()),
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "",
        "gpu_memory_gb": torch.cuda.memory_allocated() / 1e9 if device == "cuda" else 0.0,
        "context_length": getattr(model.config, "max_position_embeddings", None),
    }
    return tokenizer, model, info


@torch.no_grad()
def outputs_are_finite(tokenizer, model) -> bool:
    """One forward pass on a short text. fp16 can overflow in some models and give inf or NaN;
    then every answer would be rubbish, so we check once, at the start."""
    ids = tokenizer("Hello, world.", return_tensors="pt").to(model.device)
    logits = model(**ids).logits
    return bool(torch.isfinite(logits).all())


# ---------------------------------------------------------------------------------------------
# 5. The chat template
# ---------------------------------------------------------------------------------------------
def build_messages(question: str, system_prompt: str | None = config.SYSTEM_PROMPT) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages.append({"role": "user", "content": question})
    return messages


def render_chat(tokenizer, messages: list[dict]) -> str:
    """The chat template turns a list of messages into the exact text the model was trained on.
    add_generation_prompt=True adds the start of the assistant's turn, so the model answers."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------------------------------------
# 6 and 7. Generate, with timing
# ---------------------------------------------------------------------------------------------
class TimingStreamer(BaseStreamer):
    """generate() hands each new token to a streamer the moment it is made.
    We only record the clock: the first call is the prompt, every later call is a new token."""

    def __init__(self) -> None:
        self.calls = 0
        self.first_token_time: float | None = None

    def put(self, value) -> None:
        self.calls += 1
        if self.calls == 2 and self.first_token_time is None:
            self.first_token_time = time.perf_counter()

    def end(self) -> None:
        pass


@dataclass
class Reply:
    text: str
    prompt_tokens: int
    new_tokens: int
    seconds: float              # the whole generate() call
    first_token_seconds: float  # reading the prompt + making the first token
    tokens_per_second: float    # speed of the tokens after the first one
    finished: bool              # True if the model ended its answer itself (not cut at max_new_tokens)


def make_generation_config(model, tokenizer, settings: config.GenerationSettings) -> GenerationConfig:
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (
        eos[0] if isinstance(eos, list) else eos)
    if settings.do_sample:
        return GenerationConfig(max_new_tokens=settings.max_new_tokens, do_sample=True,
                                temperature=settings.temperature, top_p=settings.top_p,
                                top_k=settings.top_k, eos_token_id=eos, pad_token_id=pad)
    return GenerationConfig(max_new_tokens=settings.max_new_tokens, do_sample=False,
                            eos_token_id=eos, pad_token_id=pad)


@torch.no_grad()
def chat(tokenizer, model, messages: list[dict], settings: config.GenerationSettings) -> Reply:
    """Answer one chat and measure it."""
    text = render_chat(tokenizer, messages)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]
    gen_config = make_generation_config(model, tokenizer, settings)
    torch.manual_seed(settings.seed)

    streamer = TimingStreamer()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    output = model.generate(**inputs, generation_config=gen_config, streamer=streamer)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()

    new_ids = output[0, prompt_tokens:].tolist()
    eos = gen_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    finished = bool(new_ids) and new_ids[-1] in eos_ids
    first = (streamer.first_token_time or end) - start
    decode_seconds = end - (streamer.first_token_time or start)
    tps = (len(new_ids) - 1) / decode_seconds if len(new_ids) > 1 and decode_seconds > 0 else 0.0
    return Reply(
        text=tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
        prompt_tokens=prompt_tokens,
        new_tokens=len(new_ids),
        seconds=end - start,
        first_token_seconds=first,
        tokens_per_second=tps,
        finished=finished,
    )


# ---------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Load an open-weight model, chat with it, measure speed.")
    parser.add_argument("--model", default=config.MODEL_ID, help="Hub id or local folder")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16", "4bit"])
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--question", action="append", help="ask your own question (can repeat)")
    args = parser.parse_args()

    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    say(f"Ep 11: Hugging Face inference with {args.model}")
    say()
    say("1. Libraries")
    for name, version in library_versions().items():
        say(f"   {name:16} {version}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        say(f"   GPU: {props.name}, {props.total_memory / 1e9:.1f} GB")
    else:
        say("   GPU: none (CPU only)")
    say()

    say("2. Licence on the Hub")
    lic = hub_licence(args.model)
    if lic:
        say(f"   licence: {lic['licence']}   gated: {lic['gated']}")
    else:
        say("   skipped (local folder or no connection to the Hub)")
    say()

    say("3 and 4. Load the tokenizer and the model")
    tokenizer, model, info = load_model(args.model, args.precision)
    say(f"   device: {info['device']}   precision: {info['precision']}   "
        f"load time: {info['load_seconds']:.1f} s")
    say(f"   parameters: {info['parameters']:,}   context length: {info['context_length']:,}")
    if info["device"] == "cuda":
        say(f"   GPU memory used by the weights: {info['gpu_memory_gb']:.2f} GB")
    say(f"   tokenizer: {type(tokenizer).__name__}, vocabulary {len(tokenizer):,} tokens")
    pieces = tokenizer.tokenize(SAMPLE_SENTENCE)
    say(f"   '{SAMPLE_SENTENCE}' -> {len(pieces)} tokens:")
    say("   " + " | ".join(tokenizer.convert_tokens_to_string([p]) for p in pieces))
    if not outputs_are_finite(tokenizer, model):
        say("   WARNING: the first forward pass gave inf or NaN in this number format.")
        say("   Run again with --precision 4bit (the maths then runs in fp32 on a T4).")
        raise SystemExit(1)
    say("   first forward pass: all outputs finite")
    say()

    say("5. The chat template")
    messages = build_messages(DEMO_QUESTIONS[0])
    say("   messages = " + repr(messages))
    say("   becomes this text (the model only ever sees text):")
    for row in render_chat(tokenizer, messages).splitlines():
        say("   | " + row)
    say()

    questions = args.question or DEMO_QUESTIONS
    greedy = config.GenerationSettings(max_new_tokens=args.max_new_tokens, do_sample=False)
    say(f"6. Greedy answers (max {args.max_new_tokens} new tokens)")
    speeds = []
    for q in questions:
        r = chat(tokenizer, model, build_messages(q), greedy)
        speeds.append(r.tokens_per_second)
        say(f"   Q: {q}")
        for row in r.text.splitlines():
            say("   A: " + row)
        say(f"   [{r.prompt_tokens} prompt tokens, {r.new_tokens} new tokens, first token after "
            f"{r.first_token_seconds:.2f} s, {r.tokens_per_second:.1f} tokens/s, "
            f"{'ended by itself' if r.finished else 'cut at the token limit'}]")
        say()

    c = config.CHAT
    sampled = config.GenerationSettings(max_new_tokens=args.max_new_tokens, do_sample=True,
                                        temperature=c.temperature, top_p=c.top_p, top_k=c.top_k)
    say(f"7. Sampled answer (temperature {c.temperature}, top-p {c.top_p}, top-k {c.top_k}, seed {c.seed})")
    r = chat(tokenizer, model, build_messages(questions[0]), sampled)
    say(f"   Q: {questions[0]}")
    for row in r.text.splitlines():
        say("   A: " + row)
    say(f"   [{r.new_tokens} new tokens, {r.tokens_per_second:.1f} tokens/s]")
    say()
    avg = sum(speeds) / len(speeds)
    say(f"Average greedy speed: {avg:.1f} tokens per second on {info['gpu_name'] or 'CPU'} ({info['precision']})")
    if torch.cuda.is_available():
        say(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = config.OUTPUT_DIR / f"hf_inference_{config.model_slug(args.model)}.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
