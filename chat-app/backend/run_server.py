"""
Start the DotNet Office AI API (Ep 14).

Run this file from VS Code or PyCharm, or:   python run_server.py
Settings come from environment variables (see app/settings.py and example.env):

  LLM_API_KEYS=dno_...                  required: the keys clients must send (make one: python -m app.security)
  LLM_ENGINE=fake                       no model, no GPU: fixed text, to try the API on any laptop
  LLM_ADAPTER=auto | <folder> | none    the LoRA adapter from Ep 13 (auto = adapters/v2, else v1)
  LLM_PRECISION=auto | fp16 | bf16 | 4bit
  LLM_MAX_CONTEXT_TOKENS=2048           history is trimmed to fit this
  PORT=8000

On a laptop without the model:   LLM_ENGINE=fake  LLM_API_KEYS=dno_test  python run_server.py
"""

import os
import sys
from pathlib import Path

import uvicorn

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)     # so "app.main" is found from any working folder
    sys.path.insert(0, os.getcwd())
    uvicorn.run("app.main:app", host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8000")), log_level="info")
