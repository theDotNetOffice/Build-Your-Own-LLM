"""
Ep 16: what does one chat cost us?

A rented GPU costs money for every hour it is switched on, busy or not. So the cost of a chat is

    cost per 1,000 chats = price per hour / chats per hour x 1,000

and "chats per hour" comes from a REAL load test (load_test.py), not from a guess. Two more facts matter:
  - a server is never busy 100% of the time. At 25% busy, every chat costs 4 times more.
  - more users at once (vLLM batching) means more chats per hour from the same GPU, so a lower cost.

Run it from VS Code, PyCharm or a terminal:
    python cost_calc.py outputs/ep16_load_test_vllm.json --gpu-price 0.40
The price is YOUR provider's price per GPU hour in US dollars: look it up on their pricing page.
The report is printed and saved in outputs/ep16_cost_<label>.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
BUSY_SHARES = (1.0, 0.5, 0.25, 0.1)       # how much of the time the GPU really has work


def cost_per_1000(price_per_hour: float, chats_per_minute: float, busy: float = 1.0) -> float:
    chats_per_hour = chats_per_minute * 60 * busy
    return price_per_hour / chats_per_hour * 1000 if chats_per_hour > 0 else float("inf")


def report(load: dict, price: float, gpu_name: str) -> str:
    h = load["health"]
    lines = [f"# Ep 16: cost per 1,000 chats ({load['label']})", "",
             f"- GPU: {gpu_name}, at {price:.2f} US dollars per hour (the price you typed)",
             f"- server: engine {h.get('engine')}, adapter {h.get('adapter')}",
             f"- a chat here: about {load['levels'][-1]['new_tokens_per_chat']:.0f} new tokens "
             f"(at most {load['settings']['max_new_tokens']})", "",
             "| users at once | chats per minute (measured) | cost per 1,000 chats, GPU always busy | "
             "50% busy | 25% busy | 10% busy |",
             "|---|---|---|---|---|---|"]
    for lv in load["levels"]:
        cells = [f"${cost_per_1000(price, lv['chats_per_minute'], b):.2f}" for b in BUSY_SHARES]
        lines.append(f"| {lv['users']} | {lv['chats_per_minute']} | " + " | ".join(cells) + " |")
    best = max(load["levels"], key=lambda lv: lv["chats_per_minute"])
    lines += ["", f"Best measured: {best['chats_per_minute']} chats per minute with {best['users']} users at once, "
              f"= {best['chats_per_minute'] * 60:,.0f} chats per hour when the GPU is always busy.",
              "Only the GPU is counted: disk, network and your own time are extra. "
              "Switch the GPU off when nobody uses it: an idle GPU costs the same as a busy one."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ep 16: cost per 1,000 chats from a real load test")
    parser.add_argument("load_test_json", type=Path, help="a file from load_test.py, e.g. outputs/ep16_load_test_vllm.json")
    parser.add_argument("--gpu-price", type=float, required=True, help="US dollars per GPU hour at your provider")
    parser.add_argument("--gpu-name", default="the GPU the load test ran on")
    args = parser.parse_args()
    load = json.loads(args.load_test_json.read_text(encoding="utf-8"))
    text = report(load, args.gpu_price, args.gpu_name)
    print(text)
    OUTPUT_DIR.mkdir(exist_ok=True)
    out = OUTPUT_DIR / f"ep16_cost_{load['label']}.md"
    out.write_text(text, encoding="utf-8")
    print(f"Saved outputs/{out.name}")


if __name__ == "__main__":
    main()
