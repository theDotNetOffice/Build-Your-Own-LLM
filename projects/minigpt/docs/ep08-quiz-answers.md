# Ep 8 quiz: answer key

**1. B.** Validation tells us how the model does on text it has never seen. If a validation story is also in training, the model may have memorised it, and the validation loss looks better than the model really is. A is wrong: the reason is honesty, not speed. C is wrong: the tokenizer can encode any text any number of times. D is wrong: duplicates have nothing to do with the file format.

**2. B.** `’` and `'` are different characters, so "Don’t" and "Don't" become different tokens. The model would have to learn the same word twice, with half the examples for each. A is wrong: Python strings can hold any character. C is wrong: the model learns punctuation like any other token. D is wrong: the file size barely changes.

**3. B.** `story_key` makes the text lowercase and joins the words with single spaces before hashing, so different capitals and extra spaces give the same key. A and C are different stories, so their keys differ. D is wrong for exactly the reason in B.

**4. A.** uint16 stores whole numbers from 0 to 65,535 in 2 bytes. Our largest ID is 4,095, so it fits, and the file is half the size of int32 (4 bytes). `prepare_data.py` stops with an error if the vocabulary is ever bigger than 65,536. B is wrong: uint16 has no negative numbers. C is wrong: `data.py` reads the file with NumPy and turns it into int64 tensors. D is wrong: token IDs are whole numbers.

**5. B.** y is the same window moved one token to the right: at every position, y holds the token that comes next. So y starts 40, 7, 99. A is x itself. C is reversed. D adds 1 to each ID, which means nothing.

**6. B.** After this line both names point to the same tensor, so there is one table, trained by both ends of the model. The token embedding has shape (4,096, 512) and so does the output layer's weight, which saves 4,096 x 512 = 2,097,152 parameters, 9.0% of MiniGPT-S. A is wrong: it is not a copy, it is the same tensor. C is wrong: it is still trained. D is the opposite of what happens.

**7. B.** An untrained model should spread its guess almost evenly over all tokens, which gives a loss near ln(vocabulary). A much higher loss means it puts a large probability on wrong tokens, which happens when the starting weights are too large. A is wrong: nothing has trained yet. C and D do not change the first loss in this way.

**8. B.** Each Transformer block adds two changes into the residual path (after attention and after the feed-forward layer). MiniGPT-S has 6 blocks, so 12 changes are added up. Starting those two layers with std 0.02 / sqrt(12) = 0.0058 keeps the sum from growing as the model gets deeper. A is wrong: they are trained like every other layer. C is wrong: the number of parameters is the same. D is wrong: tying concerns the embedding and output layer.

**9. B.** `F.scaled_dot_product_attention` computes the same softmax(QK^T / sqrt(d)) V with the causal mask, but in one fused operation: faster, and without keeping the whole attention matrix in memory, which matters when MiniGPT-S trains in Ep 9. The test shows the two agree to about 3e-07, which is rounding, so nothing in the model changed. A is wrong: ours is correct. C is wrong: we pass `is_causal=True`. D is wrong: both run on a CPU.

**10. B.** The tokenizer, `train.bin` and `val.bin` were all made with 4,096 tokens. A model with 8,192 outputs would get IDs that do not match its vocabulary, so `data.py` stops early on purpose. Run `prepare_data.py` again to train a tokenizer with 8,192 tokens and encode the stories again. A hides the problem instead of fixing it. C has nothing to do with the vocabulary. D is wrong: the extra tokens would never appear in the data.
