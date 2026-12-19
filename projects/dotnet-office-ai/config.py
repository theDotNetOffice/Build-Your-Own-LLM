"""
DotNet Office AI project settings (Project 2). Every name, number and path lives here,
so Ep 11 to Ep 16 all use the same model, the same system prompt and the same test set.

Ep 12 adds SOURCE_DIR, PROCESSED_DIR, TOPICS, VALID_FRACTION, SFT_MAX_TOKENS and IGNORE_INDEX
(the instruction dataset and how it is prepared for training).

Ep 11 uses:
  MODEL_ID        the open-weight model we picked (see pick_model.py for why)
  SYSTEM_PROMPT   the instruction every chat starts with (the same before and after fine-tuning)
  BASELINE        generation settings for the baseline test (greedy, so every run gives the same answers)
  CHAT            sampling settings for a normal chat (the values the model card recommends)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
EVAL_FILE = DATA_DIR / "eval" / "heldout_questions.jsonl"   # the 50 test questions: NEVER train on these
OUTPUT_DIR = PROJECT_DIR / "outputs"                         # every script writes its report here

# Ep 12: our own instruction dataset
SOURCE_DIR = DATA_DIR / "source"          # the Q&A pairs we write and review, one Markdown file per topic
PROCESSED_DIR = DATA_DIR / "processed"    # built files (not committed to Git): rebuild them with the scripts
TRAIN_FILE = PROCESSED_DIR / "train.jsonl"
VALID_FILE = PROCESSED_DIR / "valid.jsonl"   # our eval split: eval loss in Ep 13 (NOT the 50 held-out questions)
TOPICS = ["C#", ".NET", "ASP.NET Core", "Angular", "SQL", "System Design", "AI basics"]
VALID_FRACTION = 0.10      # 10% of each topic goes to the eval split
SFT_MAX_TOKENS = 1024      # longest example we keep: QLoRA on a 16 GB T4 is planned for 1,024 tokens or fewer
IGNORE_INDEX = -100        # label value PyTorch's cross-entropy skips: "no loss on this token"

# The base model for Project 2. Licence Apache-2.0, not gated (checked on its model card, 18 Dec 2026).
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

SYSTEM_PROMPT = (
    "You are DotNet Office AI, a helpful assistant for developers who work with C#, .NET, "
    "ASP.NET Core, Angular, SQL, system design and AI. Answer in simple, correct English. "
    "Start with a direct answer, then give the key points. Add a short code example only "
    "when it helps."
)


@dataclass(frozen=True)
class GenerationSettings:
    """How the model picks each next token (the same ideas as our MiniGPT generate.py in Ep 9)."""
    max_new_tokens: int = 384
    do_sample: bool = False         # False = greedy: always the most likely token
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int = 1234


# Baseline test: greedy, so the same model always gives the same answers and Ep 13 can compare fairly.
BASELINE = GenerationSettings(max_new_tokens=384, do_sample=False)

# A normal chat: the sampling values recommended on the Qwen3-4B-Instruct-2507 model card.
CHAT = GenerationSettings(max_new_tokens=384, do_sample=True, temperature=0.7, top_p=0.8, top_k=20)

# A free Colab T4 has 16 GB of memory, of which about 15 GB can be used.
T4_USABLE_GB = 15.0


def model_slug(model_id: str) -> str:
    """'Qwen/Qwen3-4B-Instruct-2507' -> 'qwen3-4b-instruct-2507' (used in output file names)."""
    return Path(str(model_id).rstrip("/\\")).name.lower().replace(" ", "-")
