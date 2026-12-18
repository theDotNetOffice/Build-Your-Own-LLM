"""
MiniGPT project settings. Every size and every path lives here, so a bigger model or
another dataset is a change of numbers, not a change of code.

Two presets:
  "tinystories"  the real project: the TinyStories dataset (version 2, stories written by GPT-4),
                 our own BPE tokenizer with 4,096 tokens, and MiniGPT-S (about 21 million
                 parameters), which we train in Ep 9 on a GPU (Google Colab)
  "sample"       a few hundred made-up stories in data/sample and a tiny model, so every
                 script runs in seconds on any laptop with no download (the tests use it)

Pick one by changing ACTIVE_PRESET below, or run a script with:  --preset sample
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ACTIVE_PRESET = "tinystories"

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"              # downloads go here (never committed to Git)
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned text, tokenizer and token files (never committed)
SAMPLE_DIR = DATA_DIR / "sample"        # the small made-up stories that ship with the code
OUTPUT_DIR = PROJECT_DIR / "outputs"    # every script writes its report here
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"   # saved models from train.py (never committed)

STORY_SEPARATOR = "<|endoftext|>"       # how stories are separated in the TinyStories text files


@dataclass(frozen=True)
class DataSettings:
    """Where the stories come from and how we clean and tokenize them."""
    source: str                     # "huggingface" (download) or "local" (files in data/sample)
    train_file: str
    valid_file: str
    hf_repo: str = ""               # Hugging Face dataset id, only for source="huggingface"
    licence: str = ""
    min_words: int = 20             # shorter stories are dropped while cleaning
    vocab_size: int = 4096          # size of OUR tokenizer's vocabulary (bytes + merges + special tokens)
    tokenizer_stories: int | None = 20_000   # train the tokenizer on this many stories (None = all)
    max_train_stories: int | None = None     # use only this many training stories (None = all)


@dataclass
class GPTConfig:
    """The model's sizes. The same class as Ep 7, with one new switch: tie_weights."""
    vocab_size: int = 4096
    context_length: int = 256
    embed_dim: int = 512
    num_heads: int = 8
    num_layers: int = 6
    dropout: float = 0.0
    tie_weights: bool = True        # the output layer shares its weights with the token embedding


@dataclass(frozen=True)
class TrainSettings:
    """How train.py trains (Ep 9). One "step" = one batch, one backward pass, one optimizer update."""
    max_steps: int = 15_000         # total optimizer steps
    warmup_steps: int = 500         # the learning rate climbs from 0 to learning_rate over these steps
    learning_rate: float = 8e-4     # the highest learning rate, reached at the end of warmup
    min_lr: float = 8e-5            # the cosine curve ends here at max_steps
    weight_decay: float = 0.1       # AdamW weight decay, only on weight matrices and embeddings
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0          # gradients are scaled down if their total length is above this
    mixed_precision: str = "auto"   # "auto", "bf16", "fp16" or "off" (CPU always trains in fp32)
    log_every: int = 100            # print one training line every N steps
    eval_every: int = 500           # measure train and validation loss, save a checkpoint
    eval_batches: int = 50          # batches per loss measurement


@dataclass(frozen=True)
class Preset:
    name: str
    data: DataSettings
    model: GPTConfig = field(default_factory=GPTConfig)
    batch_size: int = 32
    seed: int = 2026
    train: TrainSettings = field(default_factory=TrainSettings)

    @property
    def raw_dir(self) -> Path:
        return SAMPLE_DIR if self.data.source == "local" else RAW_DIR / self.name

    @property
    def processed_dir(self) -> Path:
        return PROCESSED_DIR / self.name


PRESETS = {
    "tinystories": Preset(
        name="tinystories",
        data=DataSettings(
            source="huggingface",
            hf_repo="roneneldan/TinyStories",
            train_file="TinyStoriesV2-GPT4-train.txt",
            valid_file="TinyStoriesV2-GPT4-valid.txt",
            licence="CDLA-Sharing-1.0",
            vocab_size=4096,
            tokenizer_stories=20_000,
        ),
        # MiniGPT-S: 6 blocks, 8 heads of size 64, 256 tokens of context
        model=GPTConfig(vocab_size=4096, context_length=256, embed_dim=512, num_heads=8,
                        num_layers=6, dropout=0.0),
        batch_size=32,
        # about 15,000 x 32 x 256 = 123 million training tokens, roughly a quarter of the dataset
        train=TrainSettings(max_steps=15_000, warmup_steps=500, learning_rate=8e-4, min_lr=8e-5,
                            log_every=100, eval_every=500, eval_batches=50),
    ),
    "sample": Preset(
        name="sample",
        data=DataSettings(
            source="local",
            train_file="stories-train.txt",
            valid_file="stories-valid.txt",
            licence="made-up stories written for this course (MIT, like the code)",
            vocab_size=512,
            tokenizer_stories=None,
        ),
        model=GPTConfig(vocab_size=512, context_length=64, embed_dim=64, num_heads=4,
                        num_layers=2, dropout=0.1),
        batch_size=16,
        # a few seconds on any laptop; long enough to see the model start to memorise the sample
        train=TrainSettings(max_steps=600, warmup_steps=40, learning_rate=3e-3, min_lr=3e-4,
                            weight_decay=0.1, log_every=50, eval_every=100, eval_batches=20),
    ),
}


def get_preset(name: str | None = None) -> Preset:
    name = name or ACTIVE_PRESET
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose one of {sorted(PRESETS)}")
    return PRESETS[name]


def preset_from_command_line(description: str) -> Preset:
    """Every script accepts  --preset NAME ; with no argument it uses ACTIVE_PRESET."""
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--preset", default=ACTIVE_PRESET, choices=sorted(PRESETS))
    return get_preset(parser.parse_args().preset)
