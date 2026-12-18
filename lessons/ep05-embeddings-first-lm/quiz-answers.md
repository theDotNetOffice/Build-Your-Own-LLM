# Ep 5 quiz: answer key

**1. B.** An embedding table is a lookup table: row 364 is the vector for token 364. The 16 numbers start random and are learned during training. A describes the model's output scores, not the table. C is wrong: bytes belong to the tokenizer. D is wrong: the count table holds counts, not the embedding table.

**2. C.** Each of the 5 token IDs is swapped for its row of 16 numbers, so the shape becomes (5, 16). A is the shape of the whole table. B is the shape of the IDs before the lookup. D has the two sizes the wrong way round.

**3. B.** A token always gets the same vector, wherever it is. Both phrases give the vector for "build" and the vector for "failed", just in a different order. Once a model mixes the vectors together (as attention does in Ep 6), the order is gone. Adding a position vector makes "build at position 0" different from "build at position 1": the cosine similarity fell from 1.000 to 0.099 in our run. A is wrong: the token IDs are the same IDs. C and D are wrong.

**4. A.** Each token is an input, and the token right after it is its target, so 4 tokens give 3 examples. In code, inputs are `ids[:-1]` and targets are `ids[1:]`. B skips a token. C predicts the same token. D ignores the middle of the sentence.

**5. C.** The loss is the average of minus the log probability of each real next token. One pair that was never counted has probability 0, and minus the log of 0 is infinity, so the whole loss is infinity. Adding a small number to every count (smoothing) fixes it: the loss became 3.112 with 0.01 added. The trained model gave 3.085 without any trick. A, B and D are wrong: every token is in the vocabulary and the sentence is short.

**6. A.** Every extra token of context multiplies the table by the vocabulary size (440), and almost all of the cells would be empty. A neural model with embeddings keeps one row per token and shares what it learns between similar tokens. B is wrong. C is not what the numbers show. D is wrong: counting is fast, it just needs too much memory.

**7. C.** Nobody labels the tokens. The model only learns to predict the next token. Names are followed by "asked", "will", "wrote" and similar tokens, so the gradients push their vectors to give similar predictions, and similar predictions need similar vectors. A is wrong: the model never saw any labels. B is wrong: the tokenizer only gives IDs. D is wrong: cosine similarity measures the angle between vectors.

**8. B.** The scores are divided by 0.5 before softmax, which stretches the gaps between them. In our run "·asked" went from 0.26 to 0.39, and "·restarted" fell to 0.00. A is what a very high temperature moves towards. C describes Top-K with K = 5. D is wrong: temperature is a generation setting.

**9. C.** Top-P keeps tokens from the top until their probabilities add up to at least 0.5: 0.26 + 0.21 = 0.47 is not enough, so "·wrote" is added and the total is 0.63. Our run printed "keeps 3 tokens". A and B stop too early. D is what p = 0.9 kept.

**10. B.** Greedy always picks the single most likely token, and our model only looks at one token, so once it reaches "." it goes back to "The invoice service." for ever. Sampling adds controlled randomness, and Top-P stops it from picking very unlikely tokens. A does not change greedy's choice much. C is greedy again. D does not fix the loop.
