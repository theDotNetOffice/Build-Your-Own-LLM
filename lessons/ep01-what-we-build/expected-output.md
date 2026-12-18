# Ep 1: expected output

Both outputs below are real runs of `check_env.py` on 18 Dec 2026, on a Linux machine with no GPU. Your numbers (system, timing, free disk, GPU) will be different. What matters is the RESULT line.

## Run 1: inside the course virtual environment

Command:

```
python check_env.py
```

Output (exit code 0):

```
Build Your Own LLM - environment check
==================================================
Checked at : 2026-12-18 07:55 UTC
System     : Linux 6.18.44-fc-v2836 (x86_64)
Running on : local machine

[OK  ] Python 3.13.18 (needs 3.12 or newer)
[OK  ] PyTorch 2.16.0+cu132
       Device: CPU (no GPU found)
[OK  ] Maths test on cpu: 256x256 matrix multiply in 3.3 ms, same as CPU: True, gradient correct: True
[OK  ] Free disk: 50.0 GB (course needs about 10.0 GB)

Packages (installed vs pinned in requirements.txt)
  OK        torch            installed 2.16.0         pinned 2.16.0
  OK        numpy            installed 2.5.5          pinned 2.5.5
  OK        matplotlib       installed 3.11.2         pinned 3.11.2
  OK        tqdm             installed 4.70.2         pinned 4.70.2
  OK        pytest           installed 9.2.0          pinned 9.2.0
  OK        transformers     installed 5.27.1         pinned 5.27.1
  OK        tokenizers       installed 0.23.3         pinned 0.23.3
  OK        huggingface-hub  installed 2.8.0          pinned 2.8.0
  OK        datasets         installed 5.2.0          pinned 5.2.0
  OK        accelerate       installed 1.16.0         pinned 1.16.0
  OK        peft             installed 0.22.0         pinned 0.22.0
  OK        trl              installed 1.20.0         pinned 1.20.0
  OK        bitsandbytes     installed 0.51.0         pinned 0.51.0
  OK        safetensors      installed 0.8.0          pinned 0.8.0
  OK        sentencepiece    installed 0.2.3          pinned 0.2.3
  OK        fastapi          installed 0.168.3        pinned 0.168.3
  OK        uvicorn          installed 0.58.0         pinned 0.58.0
  OK        sse-starlette    installed 4.0.1          pinned 4.0.1
  OK        httpx            installed 0.29.0         pinned 0.29.0
  OK        pydantic         installed 2.14.4         pinned 2.14.4

Hardware tags
  CPU    ready
  Colab  use free Google Colab (no GPU found here)
  GPU16  needs a 16 GB GPU or a paid cloud GPU

RESULT: READY
```

The script also prints `Saved: .../outputs/env_report.txt` and writes `outputs/env_report.json` with the same data.

## Run 2: the common mistake (virtual environment not active)

Same command, run with the system Python instead of the course virtual environment. PyTorch is missing, so the result is NOT READY and the exit code is 1:

```
Build Your Own LLM - environment check
==================================================
Checked at : 2026-12-18 07:55 UTC
System     : Linux 6.18.44-fc-v2836 (x86_64)
Running on : local machine

[OK  ] Python 3.13.18 (needs 3.12 or newer)
[FAIL] PyTorch is not installed
[OK  ] Free disk: 50.0 GB (course needs about 10.0 GB)

Packages (installed vs pinned in requirements.txt)
  MISSING   torch            installed -              pinned 2.16.0
  DIFFERENT numpy            installed 2.5.3          pinned 2.5.5
  MISSING   matplotlib       installed -              pinned 3.11.2
  MISSING   tqdm             installed -              pinned 4.70.2
  DIFFERENT pytest           installed 9.1.1          pinned 9.2.0
  MISSING   transformers     installed -              pinned 5.27.1
  MISSING   tokenizers       installed -              pinned 0.23.3
  MISSING   huggingface-hub  installed -              pinned 2.8.0
  MISSING   datasets         installed -              pinned 5.2.0
  MISSING   accelerate       installed -              pinned 1.16.0
  MISSING   peft             installed -              pinned 0.22.0
  MISSING   trl              installed -              pinned 1.20.0
  MISSING   bitsandbytes     installed -              pinned 0.51.0
  MISSING   safetensors      installed -              pinned 0.8.0
  MISSING   sentencepiece    installed -              pinned 0.2.3
  MISSING   fastapi          installed -              pinned 0.168.3
  DIFFERENT uvicorn          installed 0.54.0         pinned 0.58.0
  DIFFERENT sse-starlette    installed 3.4.11         pinned 4.0.1
  MISSING   httpx            installed -              pinned 0.29.0
  DIFFERENT pydantic         installed 2.13.5         pinned 2.14.4

Hardware tags
  CPU    ready
  Colab  use free Google Colab (no GPU found here)
  GPU16  needs a 16 GB GPU or a paid cloud GPU

RESULT: NOT READY
Warnings: torch, numpy, matplotlib, tqdm, pytest, transformers, tokenizers, huggingface-hub, datasets, accelerate, peft, trl, bitsandbytes, safetensors, sentencepiece, fastapi, uvicorn, sse-starlette, httpx, pydantic
Fix: run  pip install -r requirements.txt  inside your virtual environment.
```

Fix: activate the virtual environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS and Linux), run `pip install -r requirements.txt`, then run the check again.

## On a GPU

On an NVIDIA GPU the device line shows the GPU name, its memory and bf16 support. Real output from a Colab GPU run is added here in Ep 9, the first lesson that uses a GPU.
