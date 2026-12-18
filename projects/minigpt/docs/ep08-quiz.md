# Ep 8 quiz: MiniGPT Part 1, Dataset, Data Pipeline and Model

10 questions. Choose one answer for each. The answer key is in `ep08-quiz-answers.md`.

**1. Why does `prepare_data.py` drop a validation story when the same story is also in the training split?**
- A. To make the validation file smaller so training is faster
- B. Because a story the model has trained on would make the validation loss look better than it really is
- C. Because the tokenizer cannot encode the same story twice
- D. Because duplicate stories break the uint16 file format

**2. `clean_story` turns `“Don’t worry,” said Bolt.` into `"Don't worry," said Bolt.` What is the main reason?**
- A. Curly quotes are not allowed in Python strings
- B. The same word written with two kinds of quote marks becomes two different token sequences, so the model would learn the same thing twice with less data for each
- C. The model cannot learn punctuation at all
- D. Straight quotes make the file twice as small

**3. Which two stories get the same `story_key`?**
- A. "Mia had a ball." and "Mia had a kite."
- B. "Mia had  a ball." and "MIA HAD A BALL.  "
- C. "Mia had a ball." and "Mia had a red ball."
- D. None: every story gets its own key

**4. Our TinyStories tokenizer has 4,096 tokens. Why can every token ID be saved as uint16?**
- A. uint16 holds whole numbers from 0 to 65,535, and every ID is below 4,096; it also uses half the disk space of int32
- B. uint16 can hold any number, including negative ones
- C. PyTorch can only read uint16 files
- D. uint16 is needed because the IDs have decimals

**5. A training window has `x = [12, 40, 7, 99]` for its first four positions. What are the first three values of `y` for the same window?**
- A. [12, 40, 7]
- B. [40, 7, 99]
- C. [99, 7, 40]
- D. [13, 41, 8]

**6. What does this line in `MiniGPT.__init__` do?**
```python
self.to_scores.weight = self.token_embedding.weight
```
- A. It copies the embedding once; after training the two tables are different
- B. It makes the output layer and the token embedding one shared table of weights, which saves vocab_size x embed_dim parameters (2,097,152 for MiniGPT-S)
- C. It freezes the token embedding so it is never trained
- D. It doubles the number of parameters

**7. With a vocabulary of 4,096 tokens, the untrained MiniGPT-S should give a loss close to ln(4,096) = 8.318. What would a first loss of 25 most likely mean?**
- A. Training has already finished
- B. The model is very sure of wrong answers, usually because the starting weights are too large
- C. The data was cleaned too well
- D. The batch size is too small

**8. Why does `init_weights` give the mixing layer and the second feed-forward layer a smaller standard deviation, 0.02 / sqrt(2 x num_layers)?**
- A. Those layers are not trained
- B. Each block adds two changes into the residual path, so with many blocks the added-up numbers would grow layer by layer; a smaller start keeps them steady
- C. It makes the model use less memory
- D. It is needed for weight tying to work

**9. `model.py` checks that `F.scaled_dot_product_attention` gives the same scores as our own `attention()` from Ep 6 (largest difference about 3e-07). Why switch to the PyTorch version at all?**
- A. Ours is wrong for long sentences
- B. It is the same maths in one fused, faster operation that uses less memory, which matters for MiniGPT-S, which has about 380 times the parameters of Ep 7's MiniGPT (21,134,336 against 55,928); the test proves nothing changed
- C. PyTorch's version does not need a causal mask
- D. Ours cannot run on a CPU

**10. You change `vocab_size` to 8,192 in `config.py` and run `python data.py` straight away. It stops with a ValueError: "the data was prepared with 4096 tokens but the model expects 8192". What should you do?**
- A. Delete the check from `data.py`
- B. Run `prepare_data.py` again, so the tokenizer and the token files are made with the new vocabulary
- C. Lower the batch size
- D. Nothing; the model will learn the extra tokens by itself
