# Ep 7 quiz: answer key

**1. B.** The width is split between the heads: 32 / 4 = 8 per head. Each head outputs (1, 10, 8), and the four are joined side by side into (1, 10, 32), the same shape as the input. A forgets to split the width. C is one head's output. D mixes up heads with the batch.

**2. B.** In our trained MiniGPT, one head in block 2 puts 0.92 of its weight on the day name "Monday" while another looks at the verb "fix". Four heads of size 8 have the same 3,072 query, key and value parameters as one head of size 32, plus a 1,056-parameter mixing layer. A is wrong: the cost is about the same, not much smaller. C and D are wrong: each head still uses the causal mask.

**3. A.** The feed-forward layer works on each token by itself, so only token 5's output changes. Causal attention lets every later token look back at token 5, so tokens 5 to 9 change, and tokens 0 to 4 do not, because they may not look forward.

**4. B.** This is a residual connection: the block only adds a change to x. A describes the block without the "x +", which is what makes deep stacks hard to train. D is wrong: the mask is inside each attention head.

**5. A.** Without the shortcut, the learning signal shrinks a little in every layer on its way back, and after 24 layers it is about 1e-21, so layer 1 learns almost nothing. With "x = x + layer(x)" the signal has a direct path and stays about 0.68 on both layer 1 and layer 24. B is wrong: residuals add no parameters. D is wrong: the run uses a fixed seed and the effect is huge.

**6. B.** LayerNorm subtracts the mean and divides by the spread for each token, then applies a learned scale and shift (16 parameters for 8 numbers). This keeps the numbers in each block in a steady range. A, C and D describe embeddings, softmax and the causal mask.

**7. C.** The output layer is 32 × 440 + 440 = 14,520, just above the token embedding (440 × 32 = 14,080). At the GPT-2 small settings the output layer alone is 38.6 million parameters, which is why GPT models usually share it with the token embedding (weight tying, Ep 8).

**8. B.** A training loss that keeps falling while the validation loss climbs is overfitting: the model is memorising the training text. With dropout 0.1, a learning rate of 0.001 and keeping the weights from the step with the lowest validation loss (step 1750), MiniGPT reached 0.777. A is the opposite problem. C and D are not what the loss curves show.

**9. B.** Both models are the same size and had the same training. The only difference is the mask. The decoder sees only the words up to "Anita", so it guesses a common verb ("asked", p = 0.33). The encoder also reads "fix ... on Tuesday", which only fits "will". Over 59 such gaps, the encoder was right 46 times and the decoder 15 times.

**10. B.** Writing happens left to right: when you write the next word, the words after it do not exist yet. A decoder is trained for exactly that. An encoder needs the words on both sides of a gap, so it is used for understanding tasks such as search, classification and finding names.
