# Ep 6 quiz: answer key

**1. B.** An RNN keeps one running memory and updates it one token at a time. In our demo, after 10 tokens only 0.000977 of the first token is left, and 20 tokens need 20 steps one after another. A is wrong: RNNs use embeddings too. C mixes up the topics: the causal mask belongs to attention. D is wrong: RNNs work with any tokens.

**2. B.** The key is the label on each card: what a token offers to be found by. A is the query (what a token is looking for). C is the value (what is handed over when a token is picked). D describes position, which comes from positional embeddings, not from keys.

**3. C.** The dot product is 2 × 2 + 0 × 0 = 4, and we divide by √d_k = √2 ≈ 1.414, giving 2.83. A forgets the scaling. D divides by d_k instead of its square root.

**4. A.** When scores are large, softmax puts nearly all the weight on the largest one, so the other tokens are ignored and the gradients through softmax become very small. Dividing by √d brings the spread of the scores back to about 1, whatever d is. B and D are wrong: scaling changes neither the vocabulary nor memory use. C is wrong: softmax rows always add up to 1.

**5. C.** The scores are `q @ k^T`: (1, 5, 16) times (1, 16, 5) gives (1, 5, 5), one row per token that looks and one column per token it looks at. A is the shape of the output after multiplying by the values.

**6. B.** e to the power of minus infinity is 0, so after softmax a hidden position gets a weight of exactly 0, and the other weights in the row still add up to 1. A is wrong: the tokens stay in the sequence; they are only hidden from earlier tokens. D is what softmax does on the next line.

**7. B.** If no earlier output changes at all when a later token changes, the earlier tokens could not have looked at it. The same change leaks backwards when the mask is removed, which shows the test can fail. A is wrong: the head in this test is untrained.

**8. B.** The day after "on" is the day after the stand-up day, and that day name is the first token of the line. The model without attention sees only the current token and its position, so it can only guess the most common answer (Tuesday, right 7 times). The trained head's row for "·on" puts 0.95 of its weight on "Monday". A is wrong: the head adds only 3,072 parameters (30,648 vs 33,720). C is wrong: both were trained the same way.

**9. C.** Without the mask, the token at each position can see the next token, which is exactly what it must predict. The trained head puts 0.72 of its weight on the next token on average. Its validation loss is 0.140 while the answer is visible but 3.938 when it is hidden, and its generated text is "Priya deployed. Priya deployed. ..." A loss that looks too good to be true usually is.

**10. B.** Three weight matrices of 16 × 16 = 256 each: 768. A counts only one matrix. C adds biases, but `bias=False` means there are none. D adds instead of multiplying.
