"""
Ep 11: pick an open-weight model by licence, size and GPU memory.

Three questions, in this order:
  1. Licence: may we fine-tune it, share it and use it commercially, with no special conditions?
  2. Access:  can anyone download it, or is it gated behind a form?
  3. Memory:  does it fit on our GPU (a free Colab T4, about 15 GB usable)?

The facts for each candidate come from its model card on the Hugging Face Hub (checked 18 Dec 2026).
With --online, the script also asks the Hub for the licence tag, the gated flag and the exact
parameter count, and uses those numbers instead.

Run:  python pick_model.py            (no download, works offline, any CPU)
      python pick_model.py --online   (also reads the live facts from the Hub)
Writes: outputs/pick_model.txt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

import config

PERMISSIVE = {"apache-2.0", "mit"}      # licences with no extra conditions for our use

# Bytes per parameter for each number format. 4-bit is more than 0.5 because of the scales
# stored with each block of numbers, and because some layers usually stay in 16 bits.
BYTES_PER_PARAM = {"fp16/bf16": 2.0, "8-bit": 1.0, "4-bit": 0.6}


@dataclass(frozen=True)
class Candidate:
    repo_id: str
    params_b: float        # parameters, in billions
    licence: str           # the Hub's licence tag
    gated: bool            # must you accept terms (and share your details) before downloading?
    note: str              # one fact from the model card that matters for us


CANDIDATES = [
    Candidate("Qwen/Qwen3-4B-Instruct-2507", 4.0, "apache-2.0", False,
              "instruct model, no thinking mode, 262,144-token context"),
    Candidate("microsoft/Phi-4-mini-instruct", 3.8, "mit", False, "128K-token context"),
    Candidate("HuggingFaceTB/SmolLM3-3B", 3.0, "apache-2.0", False, "64K-token context"),
    Candidate("Qwen/Qwen3-8B", 8.2, "apache-2.0", False, "thinking mode is on by default"),
    Candidate("meta-llama/Llama-3.2-3B-Instruct", 3.2, "llama3.2", True,
              "community licence: 'Built with Llama', model names must start with Llama"),
    Candidate("google/gemma-3-4b-it", 4.0, "gemma", True, "Gemma terms; also reads images"),
]


def memory_gb(params_b: float, fmt: str) -> float:
    """Rule of thumb for inference: the weights, plus 20% for activations and buffers, plus 1 GB
    for the CUDA libraries. (Ep 10's memory_calc.py does the full maths.)"""
    weights = params_b * BYTES_PER_PARAM[fmt]
    return weights * 1.2 + 1.0


def best_format(params_b: float, budget_gb: float) -> str | None:
    """The highest-quality format that fits: 16-bit first, then 8-bit, then 4-bit."""
    for fmt in BYTES_PER_PARAM:
        if memory_gb(params_b, fmt) <= budget_gb:
            return fmt
    return None


def check(c: Candidate, budget_gb: float) -> tuple[bool, list[str]]:
    """Return (passes, reasons). A model passes only with a permissive licence, open access,
    and a 16-bit fit, so the fine-tuning in Ep 13 still has room on the same GPU."""
    reasons = []
    if c.licence not in PERMISSIVE:
        reasons.append(f"licence '{c.licence}' has extra conditions")
    if c.gated:
        reasons.append("gated download")
    fmt = best_format(c.params_b, budget_gb)
    if fmt is None:
        reasons.append("does not fit even in 4-bit")
    elif fmt != "fp16/bf16":
        reasons.append(f"fits only in {fmt}")
    return not reasons, reasons


def read_from_hub(c: Candidate) -> tuple[Candidate, str]:
    """Ask the Hub for the live licence tag, gated flag and exact parameter count."""
    from huggingface_hub import model_info
    info = model_info(c.repo_id, expand=["cardData", "gated", "safetensors"], timeout=20)
    licence = c.licence
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    if card is not None:
        licence = (card.get("license") if hasattr(card, "get") else getattr(card, "license", None)) or licence
    gated = bool(getattr(info, "gated", c.gated))          # False, "auto" or "manual" on the Hub
    params_b = c.params_b
    st = getattr(info, "safetensors", None)
    if st is not None and getattr(st, "total", None):
        params_b = round(st.total / 1e9, 2)
    return replace(c, licence=str(licence).lower(), gated=gated, params_b=params_b), "Hub"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick an open-weight model by licence, size and memory.")
    parser.add_argument("--online", action="store_true", help="read live facts from the Hugging Face Hub")
    parser.add_argument("--budget-gb", type=float, default=config.T4_USABLE_GB,
                        help="usable GPU memory in GB (default: a free Colab T4)")
    args = parser.parse_args()

    lines = []

    def say(text: str = "") -> None:
        print(text)
        lines.append(text)

    say("Ep 11: pick an open-weight model by licence, size and GPU memory")
    say(f"GPU budget: {args.budget_gb:g} GB usable (free Colab T4)")
    say("Memory rule of thumb: weights x 1.2 + 1 GB.  Bytes per parameter: "
        + ", ".join(f"{k} {v:g}" for k, v in BYTES_PER_PARAM.items()))
    say()

    rows, source = [], "model cards, checked 18 Dec 2026"
    for c in CANDIDATES:
        if args.online:
            try:
                c, _ = read_from_hub(c)
                source = "Hugging Face Hub (live)"
            except Exception as exc:  # no network, or the Hub refused: keep the saved facts
                say(f"  (Hub not reachable for {c.repo_id}: {type(exc).__name__}; using the saved facts)")
        rows.append(c)
    say(f"Facts from: {source}")
    say()

    header = f"{'Model':34} {'Params':>7} {'Licence':11} {'Gated':6} {'16-bit':>7} {'4-bit':>6}  Result"
    say(header)
    say("-" * len(header))
    passed = []
    for c in rows:
        ok, reasons = check(c, args.budget_gb)
        if ok:
            passed.append(c)
        result = "PASS" if ok else "no: " + "; ".join(reasons)
        say(f"{c.repo_id:34} {c.params_b:6.1f}B {c.licence:11} {'yes' if c.gated else 'no':6} "
            f"{memory_gb(c.params_b, 'fp16/bf16'):6.1f}G {memory_gb(c.params_b, '4-bit'):5.1f}G  {result}")
    say()
    say("Notes from the model cards:")
    for c in rows:
        say(f"  {c.repo_id}: {c.note}")
    say()
    say(f"{len(passed)} of {len(rows)} models pass all three checks: " + ", ".join(c.repo_id for c in passed))
    chosen = next((c for c in rows if c.repo_id == config.MODEL_ID), None)
    if chosen is not None and chosen in passed:
        say(f"Our choice: {chosen.repo_id}. It is the largest model that passes, it still runs in")
        say(f"16 bits on a T4 ({memory_gb(chosen.params_b, 'fp16/bf16'):.1f} GB of {args.budget_gb:g} GB), "
            "it answers directly with no thinking mode,")
        say("and its licence lets us fine-tune it and share the result.")

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = config.OUTPUT_DIR / "pick_model.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
