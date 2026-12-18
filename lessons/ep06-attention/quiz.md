# Ep 6 quiz: Attention Explained and Coded

10 questions. Choose one answer for each. The answer key is in `quiz-answers.md`.

**1. Why did RNNs struggle with long text?**
- A. They could not use embeddings
- B. They squeeze everything read so far into one running memory, updated one token at a time, so early words fade and the steps cannot run in parallel
- C. They need a causal mask and do not have one
- D. They only work with characters, not tokens

**2. In the library-card example, what plays the part of the key?**
- A. The request slip you write: what you are looking for
- B. The label on each catalogue card: what each item offers to be found by
- C. The book you take home: the information that is handed over
- D. The shelf number: the position of the token

**3. The query of "service" is [2, 0] and the key of "login" is [2, 0], with d_k = 2. What is the scaled score?**
- A. 4
- B. 2
- C. 4 / √2 ≈ 2.83
- D. 4 / 2 = 2

**4. With d = 512 and no scaling, the biggest softmax weight was 0.96 on average. After dividing by √d it was 0.36. Why does that matter?**
- A. Without scaling, softmax gives almost all the weight to one token, and its gradients become tiny, so the model learns slowly
- B. Scaling makes the vocabulary smaller
- C. Scaling makes the weights add up to more than 1
- D. It does not matter; scaling only saves memory

**5. `x` has the shape (1, 5, 16) and the head size is 16. What is the shape of the attention matrix `weights`?**
- A. (1, 5, 16)
- B. (1, 16, 16)
- C. (1, 5, 5)
- D. (5,)

**6. What does this line do?**
```python
scores = scores.masked_fill(~mask, float("-inf"))
```
- A. It deletes the hidden tokens from the sequence
- B. It sets the score of every position a token may not look at to minus infinity, so softmax gives it a weight of exactly 0
- C. It makes all scores negative so softmax is faster
- D. It turns the scores into probabilities

**7. In our test we change only the last token of the sentence. With the causal mask, the outputs of the first 4 tokens change by 0.000000. Without the mask they change by 0.716. What does the test prove?**
- A. The model is trained
- B. With the mask, no token can see a token that comes after it
- C. The last token is always ignored
- D. Softmax rows add up to 1

**8. Without attention, the model got the day after "...service on" right 7 of 16 times and always guessed Tuesday. With one head it got 16 of 16. Why?**
- A. The head has many more parameters
- B. The right day depends on the day name at the start of the line, many tokens back; only attention can look that far, and the trained head puts 0.95 of its weight on it
- C. The model with attention was trained for longer
- D. The model without attention cannot read the word "on"

**9. A teammate removes the causal mask and is happy: training loss is now 0.016 instead of about 0.8. What is wrong?**
- A. Nothing; lower loss is always better
- B. The learning rate is too low
- C. Every token can now see the next token, which is the answer, so the model learns to copy it; when the answer is hidden, as in real generation, its loss is 3.938 and it writes nonsense
- D. The model is too small to overfit

**10. Our `AttentionHead` makes `query`, `key` and `value` with `nn.Linear(embed_dim, head_size, bias=False)`. With embed_dim 16 and head_size 16, how many parameters does the head have?**
- A. 256
- B. 768
- C. 816
- D. 48
