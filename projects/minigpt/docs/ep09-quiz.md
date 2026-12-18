# Ep 9 quiz: MiniGPT Part 2, Train, Generate, Evaluate

10 questions. Choose one answer for each. The answer key is in `ep09-quiz-answers.md`.

**1. Why does `train.py` start with a warmup, where the learning rate climbs from almost zero?**
- A. To save GPU memory in the first steps
- B. At the start the weights are random and AdamW's running averages are empty, so full-size steps can throw the model far off course; small steps first make the start stable
- C. Because the cosine curve cannot start at the top
- D. Warmup is only needed for fp16 training

**2. With `warmup_steps=100`, `max_steps=1000`, `learning_rate=1e-3` and `min_lr=1e-4`, what does `lr_at(550, s)` return?**
- A. 1e-3
- B. 1e-4
- C. 5.5e-4, halfway between the two
- D. 5e-4

**3. Gradient clipping with `grad_clip = 1.0`. The gradients of all parameters together have a length (norm) of 4.0. What happens?**
- A. The step is skipped
- B. Every gradient is divided by 4, so the direction stays the same and the length becomes 1.0
- C. Every gradient above 1.0 is set to exactly 1.0, one number at a time
- D. Nothing, clipping only acts when the loss is NaN

**4. Training on a T4 GPU in fp16, why does `train.py` use a `GradScaler`?**
- A. fp16 cannot store very small numbers, so tiny gradients would become zero; the scaler multiplies the loss before backward and divides the gradients again before the update
- B. To make the learning rate bigger
- C. Because fp16 is slower than fp32 without it
- D. The scaler is needed with bf16 too

**5. You run `python train.py --resume`. Which of these does the checkpoint NOT need for the run to continue exactly as if it had never stopped?**
- A. The optimizer state (AdamW's running averages)
- B. The step number
- C. The random number generator states
- D. The loss curve image

**6. The training loss falls to 0.01 after 150 steps, but the stories are nonsense and the validation loss is 11. What is the most likely bug?**
- A. The learning rate is too low
- B. The targets were not moved one token on (y = x), so the model only learned to copy the token it can already see
- C. The tokenizer is too big
- D. Mixed precision is off

**7. `next_token_probs(scores, temperature=0.5)` compared with temperature 1.0. What changes?**
- A. The most likely token gets an even larger share of the probability, so the text becomes safer and more repetitive
- B. The probabilities become flatter, so rare tokens are chosen more often
- C. Only the top 50% of tokens are kept
- D. Nothing, temperature only matters above 1.0

**8. The probabilities of the top tokens are 0.64, 0.23, 0.09, 0.03, 0.01. With `top_p = 0.8`, which tokens can be drawn?**
- A. Only the first
- B. The first two
- C. The first three
- D. All five

**9. MiniGPT-S has a validation loss of 1.0 (a made-up number for this question). What is its perplexity, and what does it mean?**
- A. 1.0: the model is always right
- B. About 2.72: at each step the model is about as unsure as if it picked evenly between 2.7 tokens
- C. 10: it gets 1 token in 10 right
- D. 4,096: it guesses evenly over the whole vocabulary

**10. `evaluate.py` shows a low perplexity. Why does it still print five stories and a form for you to fill in?**
- A. Because perplexity is often wrong on a GPU
- B. Perplexity only measures how well the model predicts the next token on text like its training data; it cannot tell whether a story makes sense, keeps its characters or reaches an ending
- C. The form is needed to compute perplexity
- D. To make the report longer
