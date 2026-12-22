# Ep 17 quiz: LLM Interview Questions, Answered Live with Code

10 questions. Choose one answer for each. The answer key is in `quiz-answers.md`.

**1. Our MiniGPT writes a 100-token answer. How many times does it run the model, and why?**
- A. Once: the model writes the whole answer in one pass
- B. 100 times: each pass predicts one next token, which is added to the text before the next pass
- C. 10 times: once per sentence
- D. Twice: once to plan, once to write

**2. In Q2 the Hindi sentence took 123 tokens and the English note 16. What is the main reason?**
- A. Hindi words are always longer than English words
- B. Our tokenizer never saw Hindi, so it has no merges for it and falls back to single bytes, 3 per letter
- C. The tokenizer removes English words it knows
- D. Hindi needs a special token for every word

**3. In Q3, after training, the token nearest to '·passed' is '·failed'. What does that tell you about embeddings?**
- A. The model thinks "passed" and "failed" mean the same thing
- B. Training failed
- C. Embeddings put tokens close when they are used in the same places, which is not the same as having the same meaning
- D. Cosine similarity only works on names

**4. Without dividing by the square root of d, what happened to the attention scores at d = 256 in Q4?**
- A. They stayed at spread 1, like with the division
- B. Their spread was about 16, softmax put over 95% of its weight on one key in 70% of the rows, and the gradient was about 6 times smaller
- C. They all became zero
- D. The softmax output no longer added up to 1

**5. You train a model and the training loss falls to 0.06 within 600 steps, but its text is poor. In Q5 this happened when we removed the causal mask. What is the best explanation?**
- A. The model is very good; the text quality check is wrong
- B. Each position could see the token it had to predict, so it learned to copy instead of predict
- C. The learning rate was too small
- D. The tokenizer was trained on the wrong data

**6. Your team needs to sort 1 million support tickets a day into 12 categories, cheaply. Which model family fits best?**
- A. A large GPT-style decoder writing a paragraph for each ticket
- B. A BERT-style encoder (or embeddings) with a small classifier on top, because the job is understanding, not writing
- C. A model with no attention
- D. MiniGPT with temperature 1.5

**7. What does this code from Q7 do?**
```python
before = torch.cumsum(sorted_p, dim=0) - sorted_p
sorted_p[before >= top_p] = 0.0
```
- A. Keeps only the smallest set of top tokens whose probabilities add up to top_p, and sets the rest to zero
- B. Divides every probability by the temperature
- C. Keeps exactly top_p tokens
- D. Sorts the tokens alphabetically

**8. In Q8, run B's training loss fell to 0.065 while its validation loss rose from 1.107 (step 150) to 2.717. What should you do first?**
- A. Train longer, because the training loss is still falling
- B. Keep the weights from step 150 (early stopping), then fix the cause: more data, dropout or a smaller model
- C. Raise the learning rate
- D. Delete the validation set

**9. A Qwen3-4B model has 4,022,468,096 parameters. About how much memory do its weights take in bf16, and what does the KV cache add for 8 users with 4,096 tokens each (144 KB per token)?**
- A. 4 GB, and nothing
- B. About 8 GB, plus about 4.8 GB of KV cache
- C. About 16 GB, plus about 0.6 GB
- D. About 64 GB, because of Adam

**10. Your chat API answers one request at a time on one GPU. In Q15's load test with 8 users at once, what happened, and what is the fix?**
- A. Every user waited the same short time; nothing to fix
- B. The slowest user waited about 3.6 seconds for the first token while the total output stayed flat; batch requests with a serving engine such as vLLM and limit the queue
- C. The server crashed; add more API keys
- D. Every request got 429; raise the rate limit
