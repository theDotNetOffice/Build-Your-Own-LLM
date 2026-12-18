# Ep 7 quiz: The Transformer and GPT Architecture

10 questions. Choose one answer for each. The answer key is in `quiz-answers.md`.

**1. Our MultiHeadAttention uses 4 heads with embed_dim = 32. What is the size of each head, and what is the shape after the heads are joined, for an input of shape (1, 10, 32)?**
- A. Each head is 32; joined (1, 10, 128)
- B. Each head is 8; joined (1, 10, 32)
- C. Each head is 8; joined (1, 10, 8)
- D. Each head is 4; joined (4, 10, 32)

**2. What is the main reason to use several smaller heads instead of one big head?**
- A. Several heads always use far fewer parameters
- B. Each head can learn to look for something different (for example one head for the day name, one for the verb) at about the same cost
- C. Several heads remove the need for the causal mask
- D. Several heads let the model see tokens after the current one

**3. In the demo we change only token 5 and look at which outputs change. Which result is right?**
- A. Feed-forward: only token 5 changes. Causal attention: tokens 5 to 9 change
- B. Feed-forward: tokens 5 to 9 change. Causal attention: only token 5 changes
- C. Both: every token changes
- D. Both: only token 5 changes

**4. What does this line in `TransformerBlock.forward` do?**
```python
x = x + self.attention(self.norm1(x))
```
- A. It replaces the token's vector with what attention found
- B. It normalises x, runs attention, and ADDS the result to the original x, so the token's own vector always gets through (a residual connection)
- C. It doubles x
- D. It applies the causal mask

**5. In a stack of 24 feed-forward layers, the gradient on layer 1 was 1.69e-21 without residual connections and 0.675 with them. What does that tell you?**
- A. Without residuals, almost no learning signal reaches the first layers, so they barely learn
- B. Residual connections make the model smaller
- C. Without residuals the model trains faster
- D. The numbers are random and mean nothing

**6. LayerNorm turns one token's vector [3.10, 7.72, 2.65, ...] into numbers with mean 0 and spread 1. Why is that useful in a deep model?**
- A. It removes the need for embeddings
- B. It keeps every token's numbers in a steady range from block to block, so training stays stable
- C. It turns scores into probabilities
- D. It hides future tokens

**7. Our MiniGPT has vocabulary 440, width 32, context 64 and 2 blocks. Which part has the MOST parameters?**
- A. The position embedding (2,048)
- B. One block's attention (4,128)
- C. The output layer (14,520)
- D. The final LayerNorm (64)

**8. You train MiniGPT with no dropout and a learning rate of 0.003. The training loss falls to 0.467, but the validation loss goes 0.803 → 0.852 → 0.950 → 1.163. What is happening, and what helped in our run?**
- A. The model is underfitting; train for fewer steps with no other change
- B. The model is overfitting (memorising the 180 training days); dropout 0.1, a smaller learning rate and keeping the weights with the lowest validation loss
- C. The tokenizer is broken; retrain it
- D. The causal mask is missing; add it

**9. In "Anita [MASK] fix the search service on Tuesday." the encoder (causal=False) guessed "will" with p = 1.00, the decoder (causal=True) guessed "asked". Why?**
- A. The encoder has more parameters
- B. The decoder can only look back and sees just "Anita"; the encoder also reads "fix ... on Tuesday" to the right of the gap
- C. The decoder was trained for fewer steps
- D. The encoder uses a different tokenizer

**10. You need a model that WRITES answers in a chat app. Which kind of Transformer, and why?**
- A. An encoder like BERT, because it reads both directions
- B. A decoder like GPT, because it is trained to predict the next token from the tokens before it, which is exactly how text is written one token at a time
- C. Either one, there is no difference
- D. Neither; chat apps do not use Transformers
