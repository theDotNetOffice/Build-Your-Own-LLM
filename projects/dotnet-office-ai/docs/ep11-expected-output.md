# Ep 11: expected output

Every number below comes from a real run. Sections 1 and 2 ran on a CPU (18 Dec 2026, Python 3.13, the pinned packages). Section 3 comes from the Google Colab run of `notebooks/ep11_hf_baseline.ipynb` and is added when that run is done.

## 1. `python pick_model.py` (offline, facts from the model cards)

```
Ep 11: pick an open-weight model by licence, size and GPU memory
GPU budget: 15 GB usable (free Colab T4)
Memory rule of thumb: weights x 1.2 + 1 GB.  Bytes per parameter: fp16/bf16 2, 8-bit 1, 4-bit 0.6

Facts from: model cards, checked 18 Dec 2026

Model                               Params Licence     Gated   16-bit  4-bit  Result
------------------------------------------------------------------------------------
Qwen/Qwen3-4B-Instruct-2507           4.0B apache-2.0  no       10.6G   3.9G  PASS
microsoft/Phi-4-mini-instruct         3.8B mit         no       10.1G   3.7G  PASS
HuggingFaceTB/SmolLM3-3B              3.0B apache-2.0  no        8.2G   3.2G  PASS
Qwen/Qwen3-8B                         8.2B apache-2.0  no       20.7G   6.9G  no: fits only in 8-bit
meta-llama/Llama-3.2-3B-Instruct      3.2B llama3.2    yes       8.7G   3.3G  no: licence 'llama3.2' has extra conditions; gated download
google/gemma-3-4b-it                  4.0B gemma       yes      10.6G   3.9G  no: licence 'gemma' has extra conditions; gated download

Notes from the model cards:
  Qwen/Qwen3-4B-Instruct-2507: instruct model, no thinking mode, 262,144-token context
  microsoft/Phi-4-mini-instruct: 128K-token context
  HuggingFaceTB/SmolLM3-3B: 64K-token context
  Qwen/Qwen3-8B: thinking mode is on by default
  meta-llama/Llama-3.2-3B-Instruct: community licence: 'Built with Llama', model names must start with Llama
  google/gemma-3-4b-it: Gemma terms; also reads images

3 of 6 models pass all three checks: Qwen/Qwen3-4B-Instruct-2507, microsoft/Phi-4-mini-instruct, HuggingFaceTB/SmolLM3-3B
Our choice: Qwen/Qwen3-4B-Instruct-2507. It is the largest model that passes, it still runs in
16 bits on a T4 (10.6 GB of 15 GB), it answers directly with no thinking mode,
and its licence lets us fine-tune it and share the result.
```

`--online` reads the same facts live from the Hub, so the parameter counts become exact (for example 4.02B instead of 4.0B). The results stay the same.

## 2. `pytest` (CPU, no download)

```
11 passed   (projects/dotnet-office-ai/tests/test_ep11_hf.py, a few seconds)
```

The tests build a tiny Qwen3 model (2 layers, random weights) and a word-level tokenizer with a ChatML chat template, then run the real code: load, chat template, greedy and sampled generation with timing, and `baseline_eval.py` on 3 questions. They also check that every reference answer in the test set covers its own three key points.

## 3. Google Colab run (T4 GPU)

Waiting for the run of `notebooks/ep11_hf_baseline.ipynb`: `pick_model.py --online`, `hf_inference.py` (chat template, three answers, tokens per second) and `baseline_eval.py` (the 50-question baseline).
