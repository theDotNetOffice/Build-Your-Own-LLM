"""
Every setting of the API in one place. Values come from environment variables, so the same code runs
on a laptop, in Colab and in Docker (Ep 16) without changes. Secrets (the API keys) are never
written in the code: they are read from LLM_API_KEYS when the server starts.

The model name, the system prompt and the sampling values are NOT repeated here: they are read from the
project's config.py (projects/dotnet-office-ai), the same file Ep 11 to Ep 13 used.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]
PROJECT_DIR = REPO_ROOT / "projects" / "dotnet-office-ai"
OUTPUT_DIR = BACKEND_DIR / "outputs"


def load_project_config():
    """Load projects/dotnet-office-ai/config.py under its own name, so it never clashes with another 'config'."""
    spec = importlib.util.spec_from_file_location("dotnet_office_config", PROJECT_DIR / "config.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses in config.py look their module up here
    spec.loader.exec_module(module)
    return module


project = load_project_config()


def _int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _list(name: str, default: str = "") -> list[str]:
    return [item.strip() for item in os.environ.get(name, default).split(",") if item.strip()]


@dataclass
class Settings:
    engine: str = "hf"                           # "hf" = the real model in this process, "vllm" = a vLLM server
                                                 # (Ep 16), "fake" = a stand-in for laptops and tests
    base_model: str = project.MODEL_ID           # Qwen/Qwen3-4B-Instruct-2507, or a local folder
    adapter: str = "auto"                        # "auto" = newest adapter from Ep 13, a folder path, or "none"
    precision: str = "auto"                      # auto = bf16 or fp16 on a GPU, fp32 on a CPU; or 4bit
    api_keys: list[str] = field(default_factory=list)
    max_context_tokens: int = 2048               # system prompt + history + new answer must fit in this
    max_new_tokens: int = project.CHAT.max_new_tokens   # the longest answer a client may ask for
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:4200"])   # the Angular app (Ep 15)
    system_prompt: str = project.SYSTEM_PROMPT   # set by the server, never by the client
    fake_delay: float = 0.03                     # seconds between words of the fake engine
    # Ep 16: the vLLM server (serve_vllm.sh) and the limits every API key gets
    vllm_url: str = "http://127.0.0.1:8001"     # where vLLM's OpenAI-style server runs
    vllm_model: str = "dotnet-office"            # the name vLLM serves our LoRA adapter under
    vllm_api_key: str = ""                       # the key between our API and vLLM (never given to users)
    vllm_wait_seconds: int = 900                 # how long to wait for vLLM to finish loading at start-up
    rate_per_minute: int = 30                    # requests per key per minute (0 = no limit)
    max_streams_per_key: int = 2                 # answers running at the same time per key (0 = no limit)
    daily_tokens: int = 200_000                  # prompt + answer tokens per key per day (0 = no limit)
    injection_policy: str = "flag"               # "flag" = answer but log it, "block" = refuse with 400

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            engine=os.environ.get("LLM_ENGINE", "hf").strip().lower(),
            base_model=os.environ.get("LLM_BASE_MODEL", project.MODEL_ID).strip(),
            adapter=os.environ.get("LLM_ADAPTER", "auto").strip(),
            precision=os.environ.get("LLM_PRECISION", "auto").strip().lower(),
            api_keys=_list("LLM_API_KEYS"),
            max_context_tokens=_int("LLM_MAX_CONTEXT_TOKENS", 2048),
            max_new_tokens=_int("LLM_MAX_NEW_TOKENS", project.CHAT.max_new_tokens),
            cors_origins=_list("LLM_CORS_ORIGINS", "http://localhost:4200"),
            fake_delay=float(os.environ.get("LLM_FAKE_DELAY", "0.03") or 0.03),
            vllm_url=os.environ.get("LLM_VLLM_URL", "http://127.0.0.1:8001").strip().rstrip("/"),
            vllm_model=os.environ.get("LLM_VLLM_MODEL", "dotnet-office").strip(),
            vllm_api_key=os.environ.get("LLM_VLLM_API_KEY", "").strip(),
            vllm_wait_seconds=_int("LLM_VLLM_WAIT_SECONDS", 900),
            rate_per_minute=_int("LLM_RATE_PER_MINUTE", 30),
            max_streams_per_key=_int("LLM_MAX_STREAMS_PER_KEY", 2),
            daily_tokens=_int("LLM_DAILY_TOKENS", 200_000),
            injection_policy=os.environ.get("LLM_INJECTION_POLICY", "flag").strip().lower(),
        )

    def adapter_path(self) -> Path | None:
        """Which LoRA adapter to load. 'auto' picks the newest one Ep 13 saved: v2 (after the data fixes), else v1."""
        if self.adapter.lower() == "none":
            return None
        if self.adapter.lower() != "auto":
            path = Path(self.adapter)
            if not (path / "adapter_config.json").is_file():
                raise SystemExit(f"No adapter in {path}: adapter_config.json is missing.")
            return path
        for name in ("v2", "v1"):
            path = project.ADAPTER_DIR / name
            if (path / "adapter_config.json").is_file():
                return path
        raise SystemExit(
            "No fine-tuned adapter found in projects/dotnet-office-ai/adapters/ (v2 or v1).\n"
            "Train one with Ep 13 (python finetune.py --name v1), point LLM_ADAPTER at a folder, "
            "or set LLM_ADAPTER=none to serve the base model."
        )
