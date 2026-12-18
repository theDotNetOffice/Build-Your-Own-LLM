# Ep 5 quiz: Embeddings and Next-Token Prediction

10 questions. Choose one answer for each. The answer key is in `quiz-answers.md`.

**1. Our embedding table has the shape (440, 16). What does one row hold?**
- A. The 16 most likely next tokens for one token
- B. 16 learned numbers that stand for one token ID
- C. The token's 16 bytes in UTF-8
- D. The counts of one token in 16 training days

**2. `ids` has the shape (5,). What is the shape of `nn.Embedding(440, 16)(ids)`?**
- A. (440, 16)
- B. (5,)
- C. (5, 16)
- D. (16, 5)

**3. Without positional embeddings, why are "build failed" and "failed build" a problem for a model that mixes token vectors together?**
- A. The tokenizer gives them different token IDs
- B. They give the same two vectors, only swapped, so the order is lost when the vectors are mixed
- C. "failed" has no embedding
- D. Positional embeddings make the vocabulary smaller

**4. The token IDs of a sentence are [364, 429, 268, 309]. Which (input, target) pairs does next-token prediction make from it?**
- A. (364, 429), (429, 268), (268, 309)
- B. (364, 268), (429, 309)
- C. (364, 364), (429, 429), (268, 268), (309, 309)
- D. Only (364, 309)

**5. The plain count model gives "Ravi tested the payment cache." a loss of infinity. Why?**
- A. The sentence is longer than the context length
- B. "Ravi" is not in the vocabulary
- C. "·payment" was never followed by "·cache" in training, so that probability is 0, and the log of 0 is minus infinity
- D. The model has too many parameters

**6. A count table for a context of 1 token has 193,600 cells, and for 3 tokens it has 37,480,960,000. What does this show?**
- A. Counting does not scale to longer contexts, which is one reason we learn embeddings with a neural network instead
- B. Our tokenizer is broken
- C. A longer context always gives a lower loss
- D. The count model needs a GPU

**7. Before training, the nearest token to "·Priya" was "·passed". After training it is "·Karthik", then "·Anita" and "·Meera". What made the names move close together?**
- A. We told the model which tokens are names
- B. The tokenizer put them next to each other
- C. Names are followed by the same kinds of tokens (asked, will, wrote), so training pushed their vectors in the same direction
- D. Cosine similarity sorts tokens alphabetically

**8. After "·Priya", the probabilities are asked 0.26, will 0.21, wrote 0.16, to 0.14, added 0.11, tested 0.03, and smaller ones after that. What does temperature 0.5 do?**
- A. Makes all the tokens equally likely
- B. Makes "·asked" more likely and the rare tokens even less likely
- C. Removes every token except the top 5
- D. Nothing, temperature only matters during training

**9. With the same probabilities as question 8, how many tokens does Top-P with p = 0.5 keep?**
- A. 1
- B. 2
- C. 3
- D. 6

**10. Greedy generation from "Tuesday stand-up." prints "The invoice service." again and again. What is the best fix?**
- A. Train for more steps
- B. Sample instead of always picking the top token, for example temperature 0.8 with Top-P 0.9
- C. Set the temperature to 0
- D. Make the embedding table bigger
