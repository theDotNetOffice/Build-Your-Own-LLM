# Ep 11 quiz: answer key

**1. B) Transformers.** `AutoTokenizer` and `AutoModelForCausalLM` load the model, and `model.generate()` writes the answer. Datasets (A) loads data, PEFT (C) adds adapters for fine-tuning, and huggingface_hub (D) talks to the Hub (downloads, model info) but does not run models.

**2. C) Training only a small number of extra parameters, such as LoRA adapters.** PEFT means parameter-efficient fine-tuning, which we use in Ep 13. Downloading (A) is huggingface_hub, fast tokenizing (B) is Tokenizers, and JSON Lines files (D) are loaded with Datasets.

**3. B) It fails on licence and access.** `check()` needs all three: a permissive licence (Apache-2.0 or MIT), an open download, and a 16-bit fit. A fit in memory (A) is not enough on its own. Size (C) is not the problem here: 3.2B fits. A gated download (D) is not "safer", it adds a step and terms for every student.

**4. C) 10.6 GB.** 4 billion × 2 bytes = 8 GB of weights, × 1.2 = 9.6 GB, + 1 GB = 10.6 GB. 8.0 GB (B) is the weights alone. 16 GB (D) would be fp32 weights. 4.8 GB (A) is 4 × 1.2: it forgets the 2 bytes per parameter.

**5. B) The T4 has no fast bf16 support.** `pick_precision()` asks the GPU for its compute capability: 8 or newer gets bf16, the T4 (7.5) gets fp16. fp16 keeps more digits than bf16 but has a smaller range (A is wrong: neither is always better). bf16 and fp16 both use 2 bytes (C). Transformers loads bf16 weights fine (D): it converts them.

**6. C) One string with the model's special tokens.** The chat template is a small Jinja program saved with the tokenizer. With `tokenize=False` it returns text, not IDs (B). It does not run the model, so there is no answer yet (A), and it includes every message, not only the system prompt (D).

**7. B) The model may continue the user's message.** Without the opening of the assistant's turn at the end, the text looks unfinished, so the most likely next tokens can be more of the user's message. Loading (C) is not affected. "Nothing changes" (A) and "shorter but correct" (D) are wrong: the model only sees text, so the missing marker changes what it predicts.

**8. C) About 10 seconds.** 0.4 s for the first token, then 199 tokens at 20 tokens per second is about 10 s. 0.4 s (A) is only the first token. 4 s (B) would need 50 tokens per second. 40 s (D) would be 5 tokens per second.

**9. B) Same answers every run.** Greedy always takes the most likely token, so the baseline does not change by chance, and in Ep 13 any change comes from fine-tuning. Greedy answers can still be wrong (A). Sampling is allowed (C): the model card even recommends settings for it. Memory (D) is the same either way.

**10. B) It covers the three key points, and may still contain a mistake.** The score only checks for accepted phrases, so a wrong sentence that uses the right words still scores. That is why the script also writes a review form. A 100% score does not prove memorising (C) or a leak into training data (D): a good answer naturally uses these phrases.
