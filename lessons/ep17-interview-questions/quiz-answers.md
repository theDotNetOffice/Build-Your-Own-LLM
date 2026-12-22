# Ep 17 quiz: answer key

**1. B.** An LLM writes one token per pass: it scores every token in the vocabulary, picks one, adds it to the text and runs again. In Q1 twelve new tokens took twelve passes. A and D describe planning the whole answer first, which the model never does. C confuses tokens with sentences.

**2. B.** Our BPE tokenizer was trained only on the English team log. A Devanagari letter is 3 bytes in UTF-8, and with no learned merges each byte is its own token, so 10 Hindi words became 123 tokens. A is not the reason: the same would happen to any text the tokenizer never saw. Real tokenizers see far more languages, but the rule holds: text unlike the training text costs more tokens, more money and more context.

**3. C.** Embeddings are learned from where tokens appear. "Passed" and "failed" both follow "The search tests ..." in the notes, so their vectors end up close (cosine 0.94). A is the common wrong reading. B is wrong: names, days, services and actions all formed clean groups. D is wrong: cosine similarity works on any vectors.

**4. B.** A dot product of 256 random numbers with spread 1 has a spread of about the square root of 256, which is 16. Softmax of such big scores is nearly one-hot, and a nearly one-hot softmax passes back very little gradient, so learning slows. Dividing by 16 brings the spread back to 1. D is wrong: softmax always adds up to 1.

**5. B.** Without the causal mask, position 5 can read token 6, the very token it must predict, so training becomes copying and the loss looks wonderful (0.063 against 0.764 with the mask). In the fair check, where each prediction sees only the past, its loss was 2.832, 3.6 times worse. A loss that looks too good to be true often means the model can see the answer.

**6. B.** Sorting tickets is an understanding job: read the whole text, give a label. Encoders read both ways and are small and fast; their embeddings with a classifier on top are a common, cheap choice. A works, but costs far more per ticket and writes text nobody needs. C and D are not sensible choices.

**7. A.** `before` is the total probability of the tokens ranked above each token. A token is kept while that total is still below top_p, so the kept set is the smallest top set that reaches P. With probabilities 0.5, 0.3, 0.15, 0.05 and top_p = 0.7, the first two are kept and become 0.625 and 0.375. B is temperature. C confuses Top-P with Top-K.

**8. B.** Training loss falling while validation loss climbs is overfitting: the model memorises its 20 days of notes. Early stopping keeps the weights from the best validation step, and the lasting fix is more data, dropout or weight decay, or a smaller model. A makes it worse, as the table showed. D hides the problem.

**9. B.** 4.02 billion parameters times 2 bytes is about 8.04 GB. The KV cache is 8 users × 4,096 tokens × 144 KB, about 4.83 GB, for 12.88 GB in total, which still fits a 16 GB T4. C is the fp32 size with one user's cache. D is the memory for full fine-tuning (16 bytes per parameter), not for serving.

**10. B.** With one answer at a time, each user waits for everyone ahead in the line: in our run the fastest user got the first token after 0.08 s and the slowest after 3.5 s, while the tokens per second for everyone stayed about the same (your seconds depend on your CPU). Serving engines such as vLLM batch many users into one pass to fix that, and a queue limit keeps the wait bounded. C and D describe tests that went differently: the server stayed up, and the rate limit refused only the 11th and 12th request from one key.
