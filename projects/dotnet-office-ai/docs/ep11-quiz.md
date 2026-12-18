# Ep 11 quiz: Hugging Face, pick, load and run an open-weight model

10 questions. Choose one answer for each. The answer key is in `ep11-quiz-answers.md`.

**1. Which Hugging Face library do you use to load a pretrained model and call `generate()` on it?**
A) Datasets
B) Transformers
C) PEFT
D) huggingface_hub

**2. In Project 2, what is the PEFT library for?**
A) Downloading files from the Hub
B) Splitting text into tokens quickly
C) Training only a small number of extra parameters, such as LoRA adapters
D) Loading JSON Lines files

**3. A model's licence is "llama3.2" and its download is gated. What does `pick_model.py` report?**
A) PASS, because it fits in 16 bits on a T4
B) It fails, because the licence has extra conditions and the download is gated
C) It fails only because it is too big
D) PASS, because gated models are safer

**4. Using the rule of thumb in `pick_model.py` (weights × 1.2 + 1 GB), how much memory does a 4-billion-parameter model need in 16 bits?**
A) 4.8 GB
B) 8.0 GB
C) 10.6 GB
D) 16.0 GB

**5. Why does `hf_inference.py` choose fp16, and not bf16, on a Colab T4?**
A) fp16 is always more accurate
B) The T4 (compute capability 7.5) has no fast bf16 support; bf16 needs capability 8 or newer
C) bf16 uses more memory than fp16
D) Transformers cannot load bf16 weights

**6. What does `apply_chat_template(messages, tokenize=False, add_generation_prompt=True)` return?**
A) The model's answer
B) A list of token IDs for the answer
C) One string with every message wrapped in the model's special tokens, ending with the start of the assistant's turn
D) The system prompt only

**7. You leave out `add_generation_prompt=True`. What is the most likely result?**
A) Nothing changes
B) The model may continue the user's message instead of answering it
C) The model refuses to load
D) The answer becomes shorter but still correct

**8. `hf_inference.py` reports "first token after 0.4 s" and "20 tokens/s". A 200-token answer takes about how long?**
A) 0.4 s
B) About 4 seconds
C) About 10 seconds
D) About 40 seconds

**9. Why does `baseline_eval.py` use greedy decoding?**
A) Greedy answers are always correct
B) The same model gives the same answers every run, so the Ep 13 comparison is fair
C) Sampling is not allowed for this model
D) Greedy uses less GPU memory

**10. An answer gets a keyword score of 100%. What can you conclude?**
A) The answer is correct
B) The answer contains at least one accepted phrase for each of the three key points; it may still contain a mistake
C) The model has memorised the reference answer
D) The question was in the training data
