"""
Ep 16: 16-bit vs 4-bit inference, measured on YOUR GPU.

In Ep 10 we did the memory maths: 4 billion weights x 2 bytes = 8 GB in 16 bits, about a quarter of that
in 4 bits. This script loads our real model (Qwen3-4B + the Ep 13 adapter) both ways, asks the same
questions greedily (temperature 0, so the only difference is the number format), and measures:
GPU memory, load time, tokens per second, and whether the answers stay the same.

Run it on a GPU (Colab T4 or better), from VS Code, PyCharm or a terminal:
    python precision_bench.py
It uses the same settings as the server (LLM_ADAPTER, LLM_BASE_MODEL). The report is printed and
saved in outputs/ep16_precision.md and .json.
"""

from __future__ import annotations

import gc
import json
import threading

import torch

from app.engine import GenParams, HFEngine, StreamStats
from app.settings import OUTPUT_DIR, Settings

QUESTIONS = [
    "What is a record in C#?",
    "What does the [ApiController] attribute do in ASP.NET Core?",
    "What is the difference between WHERE and HAVING in SQL?",
]
SYSTEM = Settings().system_prompt


def measure(precision: str, max_new: int) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    settings = Settings.from_env()
    settings.engine, settings.precision = "hf", precision
    engine = HFEngine(settings)
    loaded_gb = torch.cuda.memory_allocated() / 1e9
    answers, speeds = [], []
    for q in QUESTIONS:
        stats = StreamStats()
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        text = "".join(engine.stream(messages, GenParams(max_new, 0.0, 1.0), threading.Event(), stats))
        answers.append(text.strip())
        speeds.append(stats.as_dict()["tokens_per_second"])
    result = {"precision": engine.info["precision"], "load_seconds": engine.info["load_seconds"],
              "weights_gb": round(loaded_gb, 2), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              "tokens_per_second": round(sum(speeds) / len(speeds), 1), "answers": answers}
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return result


def cut(text: str, n: int = 400) -> str:
    """The first n characters, on one line, so a cut code block cannot break the report."""
    return " ".join(text[:n].split()) + (" ..." if len(text) > n else "")


def same_start(a: str, b: str, words: int = 12) -> bool:
    return a.split()[:words] == b.split()[:words]


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("This comparison needs an NVIDIA GPU (4-bit loading uses bitsandbytes on CUDA).")
    max_new = 96
    gpu = torch.cuda.get_device_name(0)
    print(f"Ep 16: 16-bit vs 4-bit on {gpu}", flush=True)
    runs = [measure("auto", max_new), measure("4bit", max_new)]
    a, b = runs
    lines = [f"# Ep 16: 16-bit vs 4-bit inference on {gpu}", "",
             "| | 16-bit | 4-bit |", "|---|---|---|",
             f"| number format | {a['precision']} | 4bit (NF4) |",
             f"| GPU memory after loading (GB) | {a['weights_gb']} | {b['weights_gb']} |",
             f"| GPU memory peak while answering (GB) | {a['peak_gb']} | {b['peak_gb']} |",
             f"| load time (s) | {a['load_seconds']} | {b['load_seconds']} |",
             f"| tokens per second, one user | {a['tokens_per_second']} | {b['tokens_per_second']} |", ""]
    for i, q in enumerate(QUESTIONS):
        lines += [f"## {q}", "",
                  f"- first 12 words the same: {same_start(a['answers'][i], b['answers'][i])}",
                  f"- 16-bit: {cut(a['answers'][i])}", f"- 4-bit: {cut(b['answers'][i])}", ""]
    lines.append("4-bit saves memory, so a smaller GPU can serve the model or more memory is left for the KV cache. "
                 "It is not automatically faster: the weights are unpacked to 16 bits for every multiply.")
    text = "\n".join(lines) + "\n"
    print(text)
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "ep16_precision.md").write_text(text, encoding="utf-8")
    (OUTPUT_DIR / "ep16_precision.json").write_text(json.dumps({"gpu": gpu, "runs": runs}, indent=2), encoding="utf-8")
    print("Saved outputs/ep16_precision.md and .json")


if __name__ == "__main__":
    main()
