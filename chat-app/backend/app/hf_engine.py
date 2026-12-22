"""
The real model in this process: Qwen3-4B from the Hub + our LoRA adapter from Ep 13, loaded once (Ep 14).

In Ep 16 this engine moved out of engine.py into its own file, because it is the only part of the API
that needs PyTorch and Transformers (several GB). The vLLM and fake engines do not, so the API's
Docker image for them has no PyTorch inside.
"""

from __future__ import annotations

import threading
import time

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList,
                          TextIteratorStreamer)

from .engine import Engine, StreamStats
from .settings import Settings


# ---------------------------------------------------------------------------------------------
# The real engine: base model + LoRA adapter, loaded once
# ---------------------------------------------------------------------------------------------
class HFEngine(Engine):
    name = "hf"

    def __init__(self, settings: Settings):
        start = time.perf_counter()
        precision = pick_precision(settings.precision)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(settings.base_model)

        # 1. the base model, in the number format this GPU handles best
        if precision == "4bit":
            from transformers import BitsAndBytesConfig
            major, _ = torch.cuda.get_device_capability()
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.bfloat16 if major >= 8 else torch.float32)
            model = AutoModelForCausalLM.from_pretrained(settings.base_model, quantization_config=quant,
                                                         device_map="auto")
        else:
            dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
            model = AutoModelForCausalLM.from_pretrained(settings.base_model, dtype=dtype).to(device)

        # 2. our LoRA adapter from Ep 13 on top. In 16 bits we merge it into the weights once
        #    (W + B @ A becomes one matrix), so every answer is as fast as the base model.
        adapter = settings.adapter_path()
        merged = False
        if adapter is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter))
            if precision != "4bit":
                model = model.merge_and_unload()
                merged = True
        model.eval()
        self.model = model
        self.lock = threading.Lock()     # one GPU, one answer at a time

        if not self._outputs_are_finite():
            raise SystemExit("The first forward pass gave inf or NaN in this number format. "
                             "Restart with LLM_PRECISION=4bit.")
        self.info = {
            "engine": "hf",
            "model": settings.base_model,
            "adapter": str(adapter) if adapter else None,
            "adapter_merged": merged,
            "precision": precision,
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "",
            "load_seconds": round(time.perf_counter() - start, 1),
            "gpu_memory_gb": round(torch.cuda.memory_allocated() / 1e9, 2) if device == "cuda" else 0.0,
            "context_length": getattr(self.model.config, "max_position_embeddings", None),
        }

    def _outputs_are_finite(self) -> bool:
        with torch.no_grad():
            ids = self.tokenizer("Hello, world.", return_tensors="pt").to(self.model.device)
            return bool(torch.isfinite(self.model(**ids).logits).all())

    def render(self, messages: list[dict]) -> str:
        """The chat template: the exact text format the model was trained on (Ep 11 and Ep 12)."""
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def count_tokens(self, messages: list[dict]) -> int:
        return len(self.tokenizer(self.render(messages), add_special_tokens=False)["input_ids"])

    def stream(self, messages, params, stop, stats):
        inputs = self.tokenizer(self.render(messages), return_tensors="pt",
                                add_special_tokens=False).to(self.model.device)
        streamer = CountingStreamer(self.tokenizer, stats)

        class StopWhenAsked(StoppingCriteria):
            """Checked after every new token: ends generation when the client has gone away."""
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), stop.is_set(), dtype=torch.bool, device=input_ids.device)

        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=params.max_new_tokens,
                      stopping_criteria=StoppingCriteriaList([StopWhenAsked()]),
                      eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id or eos)
        if params.temperature > 0:
            kwargs.update(do_sample=True, temperature=params.temperature, top_p=params.top_p, top_k=params.top_k)
        else:
            kwargs.update(do_sample=False)

        error: list[BaseException] = []

        def run() -> None:
            # generate() blocks until the whole answer is done, so it runs in its own thread
            # and hands every new piece to the streamer, which we read below as it arrives
            try:
                with self.lock, torch.no_grad():
                    stats.started = time.perf_counter()
                    self.model.generate(**kwargs)
            except BaseException as exc:   # pass the error to the request instead of hanging it
                error.append(exc)
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        for text in streamer:
            if text:
                yield text
        thread.join()
        stats.ended = time.perf_counter()
        if error:
            raise RuntimeError(f"generation failed: {error[0]}") from error[0]
        if stop.is_set():
            stats.finish_reason = "cancelled"
        elif stats.new_tokens >= params.max_new_tokens:
            stats.finish_reason = "length"


def pick_precision(requested: str) -> str:
    """fp32 on a CPU. On a GPU: bf16 where supported (compute capability 8+), else fp16 (a T4 is 7.5)."""
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "fp32"
    major, _ = torch.cuda.get_device_capability()
    return "bf16" if major >= 8 else "fp16"


class CountingStreamer(TextIteratorStreamer):
    """TextIteratorStreamer turns new token ids into text and puts it in a queue we can loop over.
    It waits for a whole word before sending text, so a word or a multi-byte character is never cut.
    We also count the tokens and note when the first one arrived."""

    def __init__(self, tokenizer, stats: StreamStats):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.stats = stats

    def put(self, value) -> None:
        if not self.next_tokens_are_prompt:          # the first call is the prompt: not counted
            if self.stats.first_token_at is None:
                self.stats.first_token_at = time.perf_counter()
            self.stats.new_tokens += int(value.numel())
        super().put(value)
