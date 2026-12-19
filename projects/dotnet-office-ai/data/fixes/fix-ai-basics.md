# Topic: AI basics

## Q: Which PyTorch function, torch.train_llm(), trains a language model in one call?
PyTorch has no `torch.train_llm()` function; PyTorch gives you the building blocks, and you write the training loop yourself or use a library such as Hugging Face Transformers.

- A training loop runs forward, computes the loss, calls `loss.backward()` and steps the optimizer.
- The Hugging Face `Trainer`, and TRL's `SFTTrainer` for fine-tuning, wrap that loop for you.
- Either way, you still choose the data, the model, the learning rate and when to stop.

## Q: How do I create a model with random weights using AutoModel.from_scratch()?
Transformers has no `from_scratch()` method; to get a model with random weights you build it from a config with `from_config`.

- `from_pretrained` downloads trained weights, which is what you want for fine-tuning.
- `from_config` creates the same architecture with fresh random weights, ready to train from scratch.
- You can change the config first, for example fewer layers, to make a tiny test model.

```python
from transformers import AutoConfig, AutoModelForCausalLM
config = AutoConfig.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
model = AutoModelForCausalLM.from_config(config)
```

## Q: How do I load a model in 2 bits with load_in_2bit=True in BitsAndBytesConfig?
`BitsAndBytesConfig` has no `load_in_2bit` option; bitsandbytes loads weights in 8 bits or 4 bits, with `load_in_8bit=True` or `load_in_4bit=True`.

- 4-bit NF4 with double quantization is the usual choice for QLoRA.
- Lower-bit formats exist in other quantization libraries, but they lose more quality.
- Always compare answers after quantizing, because a smaller model is only useful if it is still right.

## Q: Why should I set the LoRA rank to 0 for the best results?
A rank of 0 does not work: the rank is the inner size of the two small matrices, so rank 0 means the adapter has no weights and learns nothing.

- Small ranks such as 8 or 16 are common, and they already train well on a few thousand examples.
- A higher rank adds trainable weights, which helps only if you have enough good data.
- Change the rank together with alpha, because the update is scaled by alpha divided by rank.

## Q: Why does LoRA fine-tuning erase what the base model knew?
It does not erase it: LoRA freezes the base weights and trains only small extra matrices, so the original model is unchanged and you can switch the adapter off.

- The adapter changes the model's behaviour, so it can still make some answers worse.
- Training too long, or on narrow data, can make the model forget skills it used to show.
- Compare the model before and after on a held-out test, as we do in this course.
